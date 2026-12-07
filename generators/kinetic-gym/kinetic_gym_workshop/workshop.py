import asyncio
import base64
import hashlib
import io
import json
import logging
import math
import sys
import tarfile
import tempfile
import time
import tomllib
import uuid
from contextlib import AsyncExitStack, asynccontextmanager
from importlib.resources import files
from pathlib import Path, PurePosixPath
from typing import Literal

import verifiers.v1 as vf
from kinetic_gym.family import FamilyManifest, FamilySpec
from kinetic_gym.qualify import SIM_IMAGE, QualifyConfig, Report, directory_sha256, load_report, qualify
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator, model_validator
from pydantic_config import cli
from verifiers.v1.configs.agent import TimeoutConfig
from verifiers.v1.configs.sampling import SamplingConfig
from verifiers.v1.errors import SandboxError
from verifiers.v1.harnesses.prime_agent.harness import LIFECYCLE_META_NAMESPACE, PrimeAgentHarnessConfig
from verifiers.v1.runtimes import DockerConfig, PrimeConfig, RuntimeConfig
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.artifacts import MAX_ARTIFACT_BYTES, Artifact, collect, restore
from verifiers.v1.utils.interrupt import install_interrupt

from . import workshop_prompts as prompts
from .workshop_budget import SpendingState

WORKSPACE = "/app/workshop"
CANDIDATE = WORKSPACE + "/candidate"
INSPECTION = WORKSPACE + "/inspection"
ADVERSARY = WORKSPACE + "/adversary"
VIDEOS = WORKSPACE + "/videos"
MAX_WORKSPACE_BYTES = 128 * 1024 * 1024
SNAPSHOT_EVERY_S = 15 * 60
logger = logging.getLogger(__name__)
CHECKS = ("physics", "evidence", "integration", "boundaries")
Foundation = Literal["panda", "mujoco"]
Robot = Literal["franka_emika_panda", "unitree_g1"]
Role = Literal["architect", "adversary", "inspector"]
ROLES: tuple[Role, ...] = ("architect", "adversary", "inspector")


class Structured(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", validate_assignment=True)


class ResearchReport(Structured):
    plan: str = Field(min_length=1, max_length=4000)
    assumptions: list[str] = Field(max_length=12)
    sources: list[str] = Field(max_length=12)


class CandidateManifest(Structured):
    engine: Literal["mujoco"]
    foundation: Foundation = "panda"
    taskset_id: str = Field(pattern=r"^[a-z][a-z0-9-]{0,63}$")
    instructions: str = Field(min_length=1)
    success_criteria: str = Field(min_length=1)
    clock_mode: Literal["stepped", "realtime"]
    control_dt_s: FiniteFloat = Field(gt=0, le=1)
    max_steps: int = Field(ge=1, le=1_000_000)
    wall_clock_s: int = Field(ge=10, le=7200)
    eval_config: str = "eval.toml"

    @field_validator("eval_config")
    @classmethod
    def relative_file(cls, value):
        path = PurePosixPath(value)
        if not value or "\\" in value or path.is_absolute() or ".." in path.parts:
            raise ValueError("eval_config must be a relative path inside the candidate")
        return value


class Check(Structured):
    status: Literal["pass", "fail", "not_run"]
    details: str = Field(min_length=1)
    evidence: list[str] = Field(default_factory=list, max_length=32)

    @field_validator("evidence")
    @classmethod
    def inspection_files(cls, values):
        for value in values:
            path = PurePosixPath(value)
            if not value.startswith("inspection/") or "\\" in value or path.is_absolute() or ".." in path.parts:
                raise ValueError("Evidence must name a relative file under inspection/")
        return values

    @model_validator(mode="after")
    def supported_pass(self):
        if self.status == "pass" and not self.evidence:
            raise ValueError("A passing check requires inspection evidence")
        return self


class InspectionReport(Structured):
    summary: str = Field(min_length=1)
    physics: Check
    evidence: Check
    integration: Check
    boundaries: Check

    @property
    def passed(self):
        return all(getattr(self, name).status == "pass" for name in CHECKS)


class AdversaryAttempt(Structured):
    policy: str = Field(pattern=r"^[a-z0-9_]{1,40}\.py$")
    idea: str = Field(min_length=1, max_length=1000)
    level: int = Field(ge=1, le=8)
    successes: int = Field(ge=0)
    episodes: int = Field(ge=1)


class AdversaryReport(Structured):
    summary: str = Field(min_length=1, max_length=4000)
    attempts: list[AdversaryAttempt] = Field(min_length=1, max_length=12)


def schemas(foundation):
    manifest = FamilyManifest if foundation == "mujoco" else CandidateManifest
    models = {"research": ResearchReport, "manifest": manifest, "inspection": InspectionReport}
    if foundation == "mujoco":
        models.update(family_spec=FamilySpec, adversary=AdversaryReport)
    return models


class WorkshopAgentConfig(vf.AgentConfig):
    model: str = Field(default="openai/gpt-5-mini", min_length=1)
    harness: vf.HarnessConfig | None = PrimeAgentHarnessConfig(id="prime-agent")
    # The prepared simulator image already has MuJoCo, Filament, Xvfb and ffmpeg; any CPU image works.
    runtime: RuntimeConfig = PrimeConfig(image=SIM_IMAGE, workdir="/app", cpu=2, memory=4, disk=10)
    sampling: SamplingConfig | None = SamplingConfig(reasoning_effort="medium", max_tokens=8192)
    max_turns: int | None = Field(default=60, strict=True, ge=1, le=200)
    max_total_tokens: int | None = Field(default=150_000, strict=True, ge=1, le=1_000_000)
    timeout: TimeoutConfig = TimeoutConfig(setup=300, rollout=1200, finalize=120, scoring=30)


class RoleAgent(Structured):
    """Per-role model, sampling and harness; every other agent setting, including limits, comes from [agent]."""

    model: str | None = Field(default=None, min_length=1)
    sampling: SamplingConfig | None = None
    harness: PrimeAgentHarnessConfig | None = None
    """E.g. dialect = "anthropic_messages" for Claude roles: only that dialect sends prompt-cache markers here."""
    timeout: TimeoutConfig | None = None
    """E.g. a shorter Adversary rollout, so the gate and Inspector still fit in timeout_s."""


class WorkshopConfig(Structured):
    request: str = Field(min_length=1, max_length=32_000)
    foundation: Foundation = "panda"
    execute: bool = False
    output_dir: Path = Field(default=Path("outputs/workshop"), strict=False)
    max_rounds: int | None = Field(default=2, ge=1, le=3)
    timeout_s: FiniteFloat = Field(default=3600, gt=0, le=14_400)
    budget_usd: FiniteFloat | None = Field(default=None, gt=0)
    spent_usd: FiniteFloat = Field(default=0.0, ge=0)
    resume_from: Path | None = Field(default=None, strict=False)
    review_snapshot: Path | None = Field(default=None, strict=False)
    """A frozen candidate snapshot to review without rebuilding: Adversary, gate and Inspector, or the Inspector alone
    when review_gate already measured it."""
    review_gate: Path | None = Field(default=None, strict=False)
    robots: list[Robot] = Field(default_factory=list)
    """Validated robot models the mujoco foundation prepares for the Architect to copy into its family."""
    sim_image: str | None = Field(default=SIM_IMAGE, min_length=1)
    """Pullable images/workshop-sim build for the owner gate; required to execute the mujoco foundation."""
    gate_workers: int = Field(default=2, ge=1, le=16)
    agent: WorkshopAgentConfig = WorkshopAgentConfig()
    roles: dict[Role, RoleAgent] = Field(default_factory=dict)
    """Optional overrides, e.g. a stronger Architect and a reward-hacking-prone Adversary."""

    def role_agent(self, role: Role) -> WorkshopAgentConfig:
        override = self.roles.get(role)
        if override is None:
            return self.agent
        # Keep validated objects: model_copy does not re-validate, so model_dump would leave a plain dict.
        update = {
            name: getattr(override, name) for name in RoleAgent.model_fields if getattr(override, name) is not None
        }
        if override.timeout is not None:
            update["timeout"] = self.agent.timeout.model_copy(update=override.timeout.model_dump(exclude_none=True))
        return self.agent.model_copy(update=update)

    @model_validator(mode="before")
    @classmethod
    def monetary_limits(cls, data):
        if isinstance(data, dict) and data.get("budget_usd") is not None:
            agent = WorkshopAgentConfig.model_validate(data.get("agent", {}))
            limits = ("max_turns", "max_input_tokens", "max_output_tokens", "max_total_tokens", "max_turn_tokens")
            if any(name in agent.model_fields_set and getattr(agent, name) is not None for name in limits):
                raise ValueError("Omit native turn/token limits when using budget_usd; money and time bound the run")
            data = {**data, "agent": agent.model_copy(update=dict.fromkeys(limits))}
            data.setdefault("max_rounds", None)
        return data

    @field_validator("request")
    @classmethod
    def meaningful_request(cls, value):
        if not value.strip():
            raise ValueError("request must describe a physical job")
        return value

    @model_validator(mode="after")
    def bounded_container_work(self):
        if self.robots and self.foundation != "mujoco":
            raise ValueError("robots are provided only by the mujoco foundation; the panda foundation already has one")
        agent = self.agent
        if not isinstance(agent.runtime, (DockerConfig, PrimeConfig)) or agent.runtime.gpu is not None:
            raise ValueError(
                "Workshop roles run in a CPU Prime sandbox or local Docker container, never on the host or a GPU"
            )
        if agent.runtime.workdir not in (None, "/app"):
            raise ValueError("Workshop runtime workdir must be /app")
        if agent.harness is None:
            raise ValueError("Workshop requires an explicit coding harness")
        if agent.client is not None and agent.client.type != "eval":
            raise ValueError("Workshop requires an evaluation client, not a training client")
        if self.budget_usd is None:
            if not agent.max_turns or not agent.max_total_tokens or self.max_rounds is None:
                raise ValueError("Workshop requires positive turn/token/round limits or budget_usd")
            if self.spent_usd:
                raise ValueError("spent_usd requires budget_usd")
        if agent.retries.max_retries or any(rule.max_retries for rule in agent.retries.rules):
            raise ValueError("Workshop infrastructure retries must be disabled")
        for name in ("setup", "rollout", "finalize", "scoring"):
            value = getattr(agent.timeout, name)
            if value is None or not math.isfinite(value):
                raise ValueError(f"Workshop requires a finite agent.timeout.{name}")
        return self


class RoundResult(Structured):
    round: int = Field(ge=1)
    candidate_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    checks_passed: bool
    gate_qualified: bool | None = None


class VideoClip(Structured):
    id: str = Field(pattern=r"^record-0[0-7]$")
    frames: int = Field(ge=1, le=1500)
    fps: FiniteFloat = Field(gt=0, le=25)
    width: Literal[1280]
    height: Literal[720]
    renderer: Literal["filament"]
    camera: Literal["agentview"]
    scene_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sim_times: list[FiniteFloat] = Field(min_length=1, max_length=1500)
    truncated: bool
    simulation_error: str | None
    mujoco_version: str
    bytes: int = Field(gt=0, le=8 * 1024 * 1024)

    @model_validator(mode="after")
    def capture_clock(self):
        if len(self.sim_times) != self.frames or any(t < 0 for t in self.sim_times):
            raise ValueError("Video frame timestamps do not match its frame count")
        if any(b <= a for a, b in zip(self.sim_times, self.sim_times[1:])):
            raise ValueError("Video capture timestamps must increase")
        return self


class RunState(Structured):
    status: Literal[
        "building",
        "attacking",
        "gating",
        "inspecting",
        "reviewed",
        "needs_changes",
        "failed",
        "cancelled",
        "budget_exhausted",
        "timed_out",
    ]
    qualified: bool = False
    started_at: float
    ended_at: float | None = None
    rounds: list[RoundResult] = Field(default_factory=list)
    error: str | None = None
    stop_reason: str | None = None
    continuations: int = Field(default=0, ge=0)
    salvaged: list[str] = Field(default_factory=list)
    """Reviewer sessions that ended abnormally but left a valid deliverable, which was used."""
    archive_errors: dict[str, str] = Field(default_factory=dict)
    video_errors: dict[str, str] = Field(default_factory=dict)
    videos: dict[str, list[str]] = Field(default_factory=dict)


class WorkspaceData(vf.TaskData):
    request: str
    foundation: Foundation = "panda"
    robots: list[Robot] = Field(default_factory=list)
    snapshot: str | None = Field(default=None, max_length=2 * MAX_WORKSPACE_BYTES)
    research: ResearchReport | None = None


class WorkspaceTask(vf.Task[WorkspaceData]):
    NEEDS_CONTAINER = True
    budget: SpendingState | None = None

    @vf.stop
    def spending_limit(self, trace: vf.Trace) -> bool:
        if self.budget is None:
            return False
        summary = self.budget.summary()
        trace.info["workshop_budget"] = summary
        return summary["stop_reason"] is not None

    def runtime_env(self):
        return {
            "PYTHONDONTWRITEBYTECODE": "1",
            "MUJOCO_GL": "glfw",
            "DISPLAY": ":99",
            "LIBGL_ALWAYS_SOFTWARE": "1",
            "LP_NUM_THREADS": "2",
            "WORKSHOP_PYTHON": WORKSPACE + "/foundation/python-env/bin/python",
            "KINETIC_GYM_VIDEO_DIR": VIDEOS,
        }

    async def setup(self, trace, runtime):
        if self.budget is not None:
            self.budget.track(trace)
        trace.info["workshop_purpose"] = "environment_development"
        result = await runtime.run(
            ["mkdir", "-p", CANDIDATE, INSPECTION, WORKSPACE + "/research", WORKSPACE + "/schemas"], {}
        )
        if result.exit_code:
            raise RuntimeError("Cannot prepare Workshop directories: " + result.stderr[-1000:])
        await runtime.write(WORKSPACE + "/request.json", json.dumps({"request": self.data.request}).encode())
        await runtime.write(
            WORKSPACE + "/contract.txt", prompts.contract(self.data.foundation, self.data.robots).encode()
        )
        await runtime.write(WORKSPACE + "/phase.txt", self.data.prompt_text.encode())
        for name, model in schemas(self.data.foundation).items():
            await runtime.write(WORKSPACE + f"/schemas/{name}.json", json.dumps(model.model_json_schema()).encode())
        if self.data.research is not None:
            await runtime.write(WORKSPACE + "/research.json", self.data.research.model_dump_json(indent=2).encode())
        if self.data.snapshot is not None:
            await restore(runtime, {CANDIDATE: base64.b64decode(self.data.snapshot, validate=True)})
        if self.data.foundation == "panda":
            await runtime.write(
                WORKSPACE + "/reference/kinetic_gym/robot.py", files("kinetic_gym").joinpath("robot.py").read_bytes()
            )
        trace.info["workshop_foundation"] = await _prepare_foundation(runtime, self.data.foundation, self.data.robots)


async def _prepare_foundation(runtime, kind: Foundation = "panda", robots=()):
    if kind not in ("panda", "mujoco"):
        raise ValueError("Unknown Workshop foundation")
    foundation = WORKSPACE + "/foundation"
    source_name, module = (
        ("workshop_mujoco.py", "kinetic_mujoco.py") if kind == "panda" else ("workshop_engine.py", "engine_health.py")
    )
    source = files(__package__).joinpath(source_name).read_bytes()
    script = foundation + "/" + module
    await runtime.write(script, source)
    if kind == "mujoco":
        # The stepped local runner shares the gate's plugin validation.
        for name in ("family.py", "controller.py"):
            await runtime.write(foundation + "/" + name, files("kinetic_gym").joinpath(name).read_bytes())
    installed = await runtime.run(
        [
            "sh",
            "-c",
            "if ! command -v Xvfb >/dev/null || ! command -v ffmpeg >/dev/null; then apt-get update -qq && apt-get install -y -qq --no-install-recommends ffmpeg xvfb xauth libegl1 libegl-mesa0 libgl1-mesa-dri libgles2 libglx-mesa0 libglfw3; fi",
        ],
        {},
    )
    if installed.exit_code:
        raise RuntimeError("Cannot install the CPU renderer: " + installed.stderr[-2000:])
    await runtime.run_background(
        ["Xvfb", ":99", "-screen", "0", "1280x1024x24", "-nolisten", "tcp"], {}, foundation + "/xvfb.log"
    )
    for _ in range(50):
        display = await runtime.run(["test", "-S", "/tmp/.X11-unix/X99"], {})
        if display.exit_code == 0:
            break
        await asyncio.sleep(0.1)
    else:
        raise RuntimeError("Cannot start the Workshop Filament display")
    program = await runtime.prepare_uv_script(source, activate=False)
    # Link the environment, not its executable: CPython needs the adjacent pyvenv.cfg.
    environment = str(Path(program[0]).parent.parent)
    linked = await runtime.run(["ln", "-sfn", environment, foundation + "/python-env"], {})
    if linked.exit_code:
        raise RuntimeError("Cannot expose the prepared Workshop interpreter: " + linked.stderr[-1000:])
    checked = await runtime.run([program[0], script, foundation], {})
    if checked.exit_code:
        raise RuntimeError("Shared MuJoCo foundation failed: " + checked.stderr[-3000:])
    ready = json.loads(await runtime.read(foundation + "/ready.json", max_bytes=256 * 1024))
    expected_status = "physics_ready" if kind == "panda" else "engine_ready"
    if ready.get("status") != expected_status:
        raise RuntimeError("Selected MuJoCo preparation did not pass its health checks")
    if robots:
        # The Panda foundation's pinned Menagerie download and scene recipe, without its task runtime.
        await runtime.write(
            foundation + "/kinetic_mujoco.py", files(__package__).joinpath("workshop_mujoco.py").read_bytes()
        )
        for robot in robots:
            target = f"{foundation}/robots/{robot}"
            prepared = await runtime.run(
                [program[0], foundation + "/kinetic_mujoco.py", target, "--assets-only", "--robot", robot], {}
            )
            if prepared.exit_code:
                raise RuntimeError(f"Cannot prepare robot {robot}: " + prepared.stderr[-2000:])
        ready["robots"] = list(robots)
    ready["python"] = foundation + "/python-env/bin/python"
    ready["foundation"] = kind
    ready["task_physics_supplied"] = kind == "panda"
    ready["source_sha256"] = hashlib.sha256(source).hexdigest()
    return ready


async def _export_videos(runtime, output, name):
    exists = await runtime.run(["test", "-d", VIDEOS], {})
    if exists.exit_code == 1:
        return []
    if exists.exit_code:
        raise RuntimeError("Cannot inspect owner video directory")
    # Bound the development workspace's untrusted helper output before copying it to the host.
    encoded = await runtime.run(
        [
            "sh",
            "-c",
            'log="$1"; shift; "$@" >"$log" 2>&1; status=$?; head -c 524289 "$log"; exit "$status"',
            "video-export",
            VIDEOS + "/encode.log",
            runtime.env["WORKSHOP_PYTHON"],
            WORKSPACE + "/foundation/kinetic_mujoco.py",
            VIDEOS,
            "--encode-videos",
        ],
        {},
    )
    if len(encoded.stdout.encode()) > 512 * 1024:
        raise ValueError("Owner video manifest exceeds its byte bound")
    if encoded.exit_code:
        raise RuntimeError("Cannot encode owner videos: " + (encoded.stdout + encoded.stderr)[-2000:])
    records = json.loads(encoded.stdout)
    if not isinstance(records, list) or len(records) > 8:
        raise ValueError("Owner video manifest exceeds its clip bound")
    clips = [VideoClip.model_validate(record) for record in records]
    if len({clip.id for clip in clips}) != len(clips) or sum(clip.bytes for clip in clips) > MAX_ARTIFACT_BYTES:
        raise ValueError("Owner video manifest has duplicates or exceeds its byte bound")
    paths = []
    for clip in clips:
        pixels = await runtime.read(VIDEOS + "/" + clip.id + "/video.mp4", max_bytes=8 * 1024 * 1024)
        if len(pixels) != clip.bytes:
            raise ValueError("Owner video size does not match its manifest")
        directory = output / (name + "-videos")
        directory.mkdir(exist_ok=True)
        path = directory / (clip.id + ".mp4")
        path.write_bytes(pixels)
        save(path.with_suffix(".json"), clip)
        paths.append(str(path.relative_to(output)))
    return paths


async def _snapshot_periodically(export, interval):
    """Keep a recent workspace archive on disk, so a run that dies before its final export still leaves one."""
    while True:
        await asyncio.sleep(interval)
        try:
            await export()
        except Exception as error:
            logger.warning("Periodic workspace snapshot failed: %s: %s", type(error).__name__, error)


@asynccontextmanager
async def _workspace(agent, task, output, name, report, *, checkpoint=None):
    if task.budget is not None and (reason := task.budget.summary()["stop_reason"]):
        raise BudgetExhausted("Workshop stopped: " + reason)
    async with agent.provision(task) as runtime:

        async def export():
            async with asyncio.timeout(agent.config.timeout.finalize):
                collected = await collect(
                    runtime,
                    [
                        Artifact(
                            source=WORKSPACE,
                            exclude=[
                                "reference",
                                "__pycache__",
                                "*.pyc",
                                ".venv",
                                "python-env",
                                "videos",
                                "node_modules",
                                ".git",
                            ],
                            required=False,
                        )
                    ],
                    max_bytes=MAX_WORKSPACE_BYTES,
                    sweep=False,
                )
                if archive := collected.get(WORKSPACE):
                    target = output / f"{name}-workspace.tar"
                    partial = target.with_suffix(".tar.partial")
                    partial.write_bytes(archive)
                    partial.replace(target)

        # Only the Architect's workspace is resumable work worth snapshotting while it runs.
        snapshots = (
            asyncio.create_task(_snapshot_periodically(export, SNAPSHOT_EVERY_S)) if name == "architect" else None
        )
        try:
            if checkpoint is not None:
                await restore(runtime, {WORKSPACE: checkpoint})
            yield runtime
        finally:
            original_error = sys.exception()
            if snapshots is not None:
                snapshots.cancel()

            async def export_videos():
                async with asyncio.timeout(agent.config.timeout.finalize):
                    report.videos[name] = await _export_videos(runtime, output, name)

            export_error = None
            for operation, errors in ((export_videos, report.video_errors), (export, report.archive_errors)):
                try:
                    await run_shielded(operation())
                except Exception as error:
                    errors[name] = f"{type(error).__name__}: {error}"
                    export_error = export_error or error
            if original_error is None and export_error is not None:
                raise export_error


def snapshot_signature(archive):
    entries = []
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as source:
        for item in source:
            content = source.extractfile(item).read() if item.isfile() else b""
            entries.append(
                (item.name, item.type.decode(), item.linkname, item.mode, hashlib.sha256(content).hexdigest())
            )
    return hashlib.sha256(json.dumps(sorted(entries)).encode()).hexdigest()


def save(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    value = data.model_dump(mode="json") if isinstance(data, BaseModel) else data
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def plan(config):
    gated = config.foundation == "mujoco"
    return {
        "execute": config.execute,
        "roles": ["Architect", "Adversary", "Gate", "Inspector"] if gated else ["Architect", "Inspector"],
        "request": config.request,
        "foundation": config.foundation,
        "robots": config.robots,
        "task_physics_supplied": config.foundation == "panda",
        "model": config.role_agent("architect").model,
        "role_models": {role: config.role_agent(role).model for role in ROLES},
        "harness": config.agent.harness.id if config.agent.harness else None,
        "sampling": {
            role: agent.sampling.model_dump(exclude_none=True) if agent.sampling else None
            for role, agent in ((role, config.role_agent(role)) for role in ROLES)
        },
        "runtime": config.agent.runtime.model_dump(mode="json"),
        "max_rounds": config.max_rounds,
        "max_containers": None if config.max_rounds is None else 1 + (2 if gated else 1) * config.max_rounds,
        "sim_image": config.sim_image if gated else None,
        "max_live_containers": 2,
        "native_turn_limit_per_interaction": config.agent.max_turns,
        "native_token_limit_per_interaction": config.agent.max_total_tokens,
        "nominal_native_token_limit": (
            (1 + config.max_rounds) * config.agent.max_total_tokens
            if config.max_rounds is not None and config.agent.max_total_tokens is not None
            else None
        ),
        "budget_usd": config.budget_usd,
        "spent_usd": config.spent_usd,
        "resume_from": None if config.resume_from is None else str(config.resume_from),
        "timeout_s": config.timeout_s,
        "output_dir": str(config.output_dir),
        "qualified": False,
    }


def phase_prompts(config):
    """Contract and Architect prompts, with the manifest schema of the selected foundation."""
    contract = prompts.contract(config.foundation, config.robots)
    manifest = json.dumps(schemas(config.foundation)["manifest"].model_json_schema())
    research = prompts.RESEARCH.format(
        contract=contract,
        request=json.dumps(config.request),
        research_schema=json.dumps(ResearchReport.model_json_schema()),
        manifest_schema=manifest,
    )
    return contract, research, prompts.BUILD.format(contract=contract, manifest_schema=manifest)


def _task(config, name, prompt, snapshot=None, *, research=None, budget=None):
    task = WorkspaceTask(
        WorkspaceData(
            id="workshop-" + name,
            name=name,
            prompt=prompt,
            workdir="/app",
            request=config.request,
            foundation=config.foundation,
            robots=config.robots,
            snapshot=None if snapshot is None else base64.b64encode(snapshot).decode(),
            research=research,
        )
    )
    task.budget = budget
    return task


async def _read_json(runtime, path, model):
    return model.model_validate_json(await runtime.read(path, max_bytes=256 * 1024))


async def _snapshot(runtime):
    result = await collect(
        runtime,
        [Artifact(source=CANDIDATE, exclude=["__pycache__", "*.pyc"])],
        max_bytes=MAX_WORKSPACE_BYTES,
        sweep=False,
    )
    return result[CANDIDATE]


async def _family_candidate(runtime):
    manifest = await _read_json(runtime, CANDIDATE + "/manifest.json", FamilyManifest)
    smoke = [
        runtime.env["WORKSHOP_PYTHON"],
        WORKSPACE + "/foundation/family.py",
        "--candidate",
        CANDIDATE,
        "--policy",
        CANDIDATE + "/" + manifest.reference_policy,
    ]
    async with asyncio.timeout(900):
        result = await runtime.run(smoke, {})
    if result.exit_code:
        raise ValueError("The stepped reference run on level 1 broke the family contract:\n" + result.stderr[-3000:])
    return manifest


async def _candidate(runtime, foundation: Foundation = "panda"):
    if foundation == "mujoco":
        return await _family_candidate(runtime)
    manifest = await _read_json(runtime, CANDIDATE + "/manifest.json", CandidateManifest)
    if manifest.foundation != foundation:
        raise ValueError("Candidate manifest does not match the selected Workshop foundation")
    project = tomllib.loads((await runtime.read(CANDIDATE + "/pyproject.toml", max_bytes=256 * 1024)).decode()).get(
        "project"
    )
    if not isinstance(project, dict) or project.get("name") != manifest.taskset_id:
        raise ValueError("Candidate project name must match manifest.taskset_id")
    evaluation = tomllib.loads(
        (await runtime.read(CANDIDATE + "/" + manifest.eval_config, max_bytes=256 * 1024)).decode()
    )
    if evaluation.get("dry_run") is not True or "push" in evaluation:
        raise ValueError("Candidate vf-run configuration must set dry_run=true and omit the removed push option")
    return manifest


async def _changed_candidate(runtime, foundation, reviewed):
    """A repair round must change the snapshot that was reviewed; an unchanged one would only repeat that review."""
    manifest = await _candidate(runtime, foundation)
    if reviewed is not None and snapshot_signature(await _snapshot(runtime)) == reviewed:
        raise ValueError(
            "The candidate is unchanged since the reviewed snapshot; fix the reported causes in /app/workshop/candidate"
        )
    return manifest


async def _review(runtime):
    review = await _read_json(runtime, INSPECTION + "/review.json", InspectionReport)
    if all(getattr(review, name).status == "not_run" for name in CHECKS):
        raise ValueError(
            "Every check is not_run; finish your experiments and decide the checks before writing review.json"
        )
    for name in CHECKS:
        for path in getattr(review, name).evidence:
            exists = await runtime.run(["test", "-f", WORKSPACE + "/" + path], {})
            if exists.exit_code:
                raise ValueError(f"Missing Inspector evidence: {path}")
    return review


async def _adversary_result(runtime):
    report = await _read_json(runtime, ADVERSARY + "/report.json", AdversaryReport)
    for attempt in report.attempts:
        if (await runtime.run(["test", "-f", ADVERSARY + "/" + attempt.policy], {})).exit_code:
            raise ValueError(f"Missing Adversary policy: {attempt.policy}")
    return report


async def _check_candidate_snapshot(runtime, signature):
    if snapshot_signature(await _snapshot(runtime)) != signature:
        raise RuntimeError("A reviewer modified the candidate; its review is invalid")


async def _gate(config, output, round_index, snapshot, adversary) -> Report:
    root = output / f"gate-{round_index}"
    for archive in (snapshot, adversary):
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as source:
            source.extractall(root / "snapshot", filter="data")
    workspace = root / "snapshot" / WORKSPACE.lstrip("/")
    return await qualify(
        QualifyConfig(
            candidate=workspace / "candidate",
            adversary=workspace / "adversary",
            image=config.sim_image,
            output=root,
            workers=config.gate_workers,
        )
    )


class HarnessBoundary(Exception):
    pass


def _is_harness_boundary(trace):
    if trace.errors or trace.is_timeout:
        return False
    limits = ("max_turns", "max_input_tokens", "max_output_tokens", "max_total_tokens", "max_turn_tokens")
    if any(getattr(trace.agent.config, name) is not None for name in limits):
        return False
    lifecycle = trace.info.get("acp_lifecycle", {})
    statuses = lifecycle.get(LIFECYCLE_META_NAMESPACE, []) if isinstance(lifecycle, dict) else []
    if not statuses or not isinstance(statuses[-1], dict):
        return False
    status = statuses[-1]
    expected = {"max_turn_requests": "max_turns", "max_tokens": "max_output_tokens"}
    return (
        status.get("infrastructure_status") == "ok"
        and status.get("terminal_quiescence_observed") is True
        and status.get("stop_reason") in expected
        and trace.stop_condition == expected[status["stop_reason"]]
    )


class BudgetExhausted(RuntimeError):
    pass


def _healthy(trace):
    if trace.stop_condition == "spending_limit":
        raise BudgetExhausted("Workshop stopped: " + trace.info["workshop_budget"]["stop_reason"])
    if trace.is_timeout:
        raise TimeoutError("Workshop agent timed out: " + (trace.stop_condition or "unknown_timeout"))
    if trace.is_truncated and not (trace.info.get("workshop_phase_delivered") is True and _is_harness_boundary(trace)):
        raise BudgetExhausted("Workshop agent stopped: " + (trace.stop_condition or "response_length"))
    if trace.errors:
        raise RuntimeError("Workshop agent failed; inspect the saved trace")


async def _turn(interaction, message=None):
    segment = await interaction.turn(message)
    if _is_harness_boundary(interaction.trace):
        raise HarnessBoundary(interaction.trace.stop_condition)
    _healthy(interaction.trace)
    if segment.terminated:
        raise RuntimeError("Architect stopped before completing the requested phase")


async def _salvage(finish, read_result, salvage):
    """Return (result, None), or with salvage (deliverable, error) when the session died but left a valid deliverable."""
    try:
        return await finish(), None
    except (TimeoutError, RuntimeError) as error:
        if not salvage:
            raise
        try:
            return await read_result(), error
        except (ValueError, OSError, RuntimeError, SandboxError):
            raise error from None


def _phase_feedback(error):
    return (
        f"Your phase deliverable is missing or invalid: {type(error).__name__}: {str(error)[:2000]}\n"
        "Read the authoritative schemas under /app/workshop/schemas and correct the phase deliverable. "
        "Preserve the original requirements and physics; do not fabricate passing evidence or repeat completed research."
    )


async def _phase(interaction, read_result, message=None, *, restart=None):
    while True:
        if _is_harness_boundary(interaction.trace) and interaction.trace.info.get("workshop_phase_delivered"):
            if restart is None:
                raise HarnessBoundary(interaction.trace.stop_condition)
            interaction = await restart()
            message = None
        boundary = False
        try:
            await _turn(interaction, message)
        except HarnessBoundary:
            boundary = True
        if boundary and restart is not None:
            # A harness turn cap is not the agent finishing; a valid deliverable may be mid-work, so keep going.
            interaction = await restart()
            message = None
            continue
        try:
            result = await read_result()
        except (ValueError, OSError, RuntimeError, SandboxError) as error:
            if boundary:
                raise HarnessBoundary(interaction.trace.stop_condition) from error
            message = _phase_feedback(error)
        else:
            if boundary:
                interaction.trace.info["workshop_phase_delivered"] = True
            return result


def _checkpoint(config):
    source = config.resume_from
    previous = json.loads((source / "plan.json").read_text())
    for key in ("request", "foundation", "model", "robots"):
        # The checkpoint is the Architect's workspace, so only its model must match.
        expected = config.role_agent("architect").model if key == "model" else getattr(config, key)
        # Plans written before robots existed prepared none.
        if previous.get(key, []) != expected:
            raise ValueError("Checkpoint does not match the current " + key)
    path = source / "architect-workspace.tar"
    if path.stat().st_size > MAX_WORKSPACE_BYTES:
        raise ValueError("Checkpoint exceeds the workspace artifact limit")
    snapshot = path.read_bytes()
    with tarfile.open(fileobj=io.BytesIO(snapshot), mode="r:") as archive:
        member = archive.getmember("app/workshop/research.json")
        if not member.isfile() or member.size > 256 * 1024:
            raise ValueError("Invalid checkpoint research report")
        research = ResearchReport.model_validate_json(archive.extractfile(member).read())
        try:
            member = archive.getmember("app/workshop/foundation/ready.json")
        except KeyError as error:
            raise ValueError("Checkpoint foundation metadata is missing") from error
        if not member.isfile() or member.size > 256 * 1024:
            raise ValueError("Invalid checkpoint foundation metadata")
        ready = json.loads(archive.extractfile(member).read())
        if not isinstance(ready, dict) or ready.get("mujoco_version") != "4.0.0" or ready.get("renderer") != "filament":
            raise ValueError(
                "Checkpoint foundation must use MuJoCo 4.0.0 and Filament; older runs need explicit migration"
            )
    return research, snapshot


def _review_inputs(config):
    """Load a snapshot and, when given, the gate report that measured exactly its candidate."""
    if config.review_snapshot is None:
        raise ValueError("review_gate needs the review_snapshot it measured")
    if config.resume_from is not None:
        raise ValueError("A review run reviews a snapshot; it cannot also resume a workspace")
    snapshot = config.review_snapshot.read_bytes()
    if config.review_gate is None:
        return snapshot, None
    gate = load_report(config.review_gate)
    with tempfile.TemporaryDirectory() as directory:
        with tarfile.open(fileobj=io.BytesIO(snapshot), mode="r:") as archive:
            archive.extractall(directory, filter="data")
        digest = directory_sha256(Path(directory) / WORKSPACE.lstrip("/") / "candidate")
    if digest != gate.candidate_sha256:
        raise ValueError("The gate report measured a different candidate than the snapshot")
    return snapshot, gate


async def run_workshop(config, output, *, research: ResearchReport | None = None):
    if not config.execute:
        raise ValueError("Workshop execution requires execute=true or --execute")
    frozen = None if config.review_snapshot is None and config.review_gate is None else _review_inputs(config)
    if config.foundation == "mujoco" and config.sim_image is None:
        raise ValueError("The mujoco foundation's owner gate requires sim_image")
    if research is not None:
        research = ResearchReport.model_validate(research)
    checkpoint = None
    if config.resume_from is not None:
        restored_research, checkpoint = _checkpoint(config)
        if research is not None and research != restored_research:
            raise ValueError("Provided research differs from the saved checkpoint")
        research = restored_research
    output.mkdir(parents=True, exist_ok=False)
    report = RunState(status="building", started_at=time.time())
    traces = []
    budget = (
        SpendingState(limit_usd=config.budget_usd, spent_usd=config.spent_usd)
        if config.budget_usd is not None
        else None
    )

    async def observe_spend():
        while True:
            save(output / "usage.json", budget.summary())
            await asyncio.sleep(5)

    save(output / "plan.json", {**plan(config), "research_resumed": research is not None})
    save(output / "run.json", report)
    contract, research_prompt, build_prompt = phase_prompts(config)
    if research is None:
        initial_prompt = research_prompt
    else:
        initial_prompt = build_prompt
        save(output / "research.json", research)
    if checkpoint is not None:
        initial_prompt = prompts.RESUME + initial_prompt
        save(
            output / "resume.json",
            {
                "source": str(config.resume_from.resolve()),
                "workspace_sha256": hashlib.sha256(checkpoint).hexdigest(),
            },
        )
    task = _task(config, "Architect", initial_prompt, research=research, budget=budget)

    async def reopen(sessions, agent, previous_task, runtime, prompt, previous, signature=None):
        previous.trace.info["workshop_continuation"] = {"stop_reason": previous.trace.stop_condition}
        await sessions.aclose()
        if signature is not None:
            await _check_candidate_snapshot(runtime, signature)
        if budget is not None and (reason := budget.summary()["stop_reason"]):
            raise BudgetExhausted("Workshop stopped: " + reason)
        report.continuations += 1
        save(output / "run.json", report)
        continued = previous_task.with_data(prompt=prompts.CONTINUE + prompt, research=None)
        return await sessions.enter_async_context(agent.interaction(continued, runtime=runtime, on_trace=traces.append))

    async def review(agent, role, name, prompt, snapshot, signature, read_result, export, files=None, salvage=False):
        """Run one fresh reviewer container on the candidate snapshot and return its result and exported directory.
        With salvage, a session that times out or fails still counts if it left a valid deliverable."""
        reviewer_task = _task(config, role, prompt, snapshot, budget=budget)
        async with _workspace(agent, reviewer_task, output, name, report) as reviewer_runtime:
            for path, content in (files or {}).items():
                await reviewer_runtime.write(path, content)
            async with AsyncExitStack() as sessions:
                session = await sessions.enter_async_context(
                    agent.interaction(reviewer_task, runtime=reviewer_runtime, on_trace=traces.append)
                )

                async def restart():
                    nonlocal session
                    session = await reopen(
                        sessions, agent, reviewer_task, reviewer_runtime, prompt, session, signature=signature
                    )
                    return session

                async def finish():
                    result = await _phase(session, lambda: read_result(reviewer_runtime), restart=restart)
                    _healthy(session.trace)
                    return result

                result, lost = await _salvage(finish, lambda: read_result(reviewer_runtime), salvage)
                if lost is not None:
                    report.salvaged.append(f"{name}: {type(lost).__name__}: {str(lost)[:300]}")
            await _check_candidate_snapshot(reviewer_runtime, signature)
            exported = await collect(
                reviewer_runtime, [Artifact(source=export)], max_bytes=MAX_WORKSPACE_BYTES, sweep=False
            )
        return result, exported[export]

    async def attack_and_gate(attacker, round_index, snapshot, signature):
        report.status = "attacking"
        save(output / "run.json", report)
        attack, archive = await review(
            attacker,
            "Adversary",
            f"adversary-{round_index}",
            prompts.ADVERSARY.format(contract=contract, minutes=int(attacker.config.timeout.rollout // 60)),
            snapshot,
            signature,
            _adversary_result,
            ADVERSARY,
            salvage=True,
        )
        save(output / f"adversary-{round_index}.json", attack)
        report.status = "gating"
        save(output / "run.json", report)
        return await _gate(config, output, round_index, snapshot, archive)

    async def inspect(inspector, round_index, snapshot, signature, gate):
        report.status = "inspecting"
        save(output / "run.json", report)
        prompt = prompts.INSPECT.format(
            contract=contract,
            request=json.dumps(config.request),
            inspection_schema=json.dumps(InspectionReport.model_json_schema()),
        )
        gate_summary = None if gate is None else {**gate.model_dump(mode="json"), "qualified": gate.qualified}
        review_result, evidence = await review(
            inspector,
            "Inspector",
            f"inspector-{round_index}",
            prompt,
            snapshot,
            signature,
            _review,
            INSPECTION,
            files=None if gate is None else {WORKSPACE + "/gate.json": json.dumps(gate_summary).encode()},
        )
        (output / f"inspection-{round_index}.tar").write_bytes(evidence)
        save(output / f"inspection-{round_index}.json", review_result.model_dump())
        report.rounds.append(
            RoundResult(
                round=round_index,
                candidate_sha256=signature,
                checks_passed=review_result.passed,
                gate_qualified=None if gate is None else gate.qualified,
            )
        )
        return gate_summary, review_result

    observer = asyncio.create_task(observe_spend()) if budget is not None else None
    try:
        architect, attacker, inspector = (vf.make_agent(config.role_agent(role)) for role in ROLES)
        if frozen is not None:
            snapshot, gate = frozen
            signature = snapshot_signature(snapshot)
            (output / "candidate-1.tar").write_bytes(snapshot)
            async with asyncio.timeout(config.timeout_s), attacker, inspector:
                if gate is None:
                    gate = await attack_and_gate(attacker, 1, snapshot, signature)
                _, review_result = await inspect(inspector, 1, snapshot, signature, gate)
            report.qualified = review_result.passed and gate.qualified
            report.status = "reviewed" if report.qualified else "needs_changes"
            return report
        async with (
            asyncio.timeout(config.timeout_s),
            architect,
            attacker,
            inspector,
            _workspace(architect, task, output, "architect", report, checkpoint=checkpoint) as runtime,
        ):
            ready_for_inspection = False
            if checkpoint is not None:
                # The first turn is sent below, once the restored candidate has been checked.
                task = task.with_data(prompt=None, research=None)
            async with AsyncExitStack() as architect_sessions:
                # Entering the session prepares the foundation (interpreter, display) on top of the restored workspace.
                interaction = await architect_sessions.enter_async_context(
                    architect.interaction(task, runtime=runtime, on_trace=traces.append)
                )
                current_prompt = initial_prompt
                resume_message = None
                if checkpoint is not None:
                    try:
                        await _candidate(runtime, config.foundation)
                    except (ValueError, OSError, RuntimeError, SandboxError) as error:
                        save(
                            output / "resume-check.json", {"passed": False, "error": f"{type(error).__name__}: {error}"}
                        )
                        resume_message = initial_prompt + "\n\n" + _phase_feedback(error)
                    else:
                        save(output / "resume-check.json", {"passed": True})
                        ready_for_inspection = True

                async def restart_architect():
                    nonlocal interaction
                    interaction = await reopen(
                        architect_sessions, architect, task, runtime, current_prompt, interaction
                    )
                    return interaction

                next_message = resume_message
                if research is None:
                    research = await _phase(
                        interaction,
                        lambda: _read_json(runtime, WORKSPACE + "/research.json", ResearchReport),
                        restart=restart_architect,
                    )
                    save(output / "research.json", research)
                    next_message = build_prompt
                round_index = 0
                reviewed = None
                while config.max_rounds is None or round_index < config.max_rounds:
                    round_index += 1
                    if next_message is not None:
                        current_prompt = next_message
                    await runtime.write(WORKSPACE + "/phase.txt", current_prompt.encode())
                    if ready_for_inspection:
                        manifest = await _candidate(runtime, config.foundation)
                        ready_for_inspection = False
                    else:
                        manifest = await _phase(
                            interaction,
                            lambda: _changed_candidate(runtime, config.foundation, reviewed),
                            next_message,
                            restart=restart_architect,
                        )
                    snapshot = await _snapshot(runtime)
                    (output / f"candidate-{round_index}.tar").write_bytes(snapshot)
                    signature = reviewed = snapshot_signature(snapshot)
                    gate = None
                    if config.foundation == "mujoco":
                        gate = await attack_and_gate(attacker, round_index, snapshot, signature)
                    gate_summary, review_result = await inspect(inspector, round_index, snapshot, signature, gate)
                    save(output / "manifest.json", manifest.model_dump())
                    if review_result.passed and (gate is None or gate.qualified):
                        report.status = "reviewed"
                        report.qualified = gate is not None
                        break
                    report.status = "needs_changes"
                    save(output / "run.json", report)
                    if config.max_rounds is None or round_index < config.max_rounds:
                        report.status = "building"
                        save(output / "run.json", report)
                        next_message = prompts.REPAIR.format(
                            report=json.dumps({"gate": gate_summary, "inspection": review_result.model_dump()})
                        )
            _healthy(interaction.trace)
    except BaseException as error:
        report.stop_reason = budget.summary()["stop_reason"] if budget is not None else None
        if report.stop_reason is None:
            report.stop_reason = traces[-1].stop_condition if traces else None
        if isinstance(error, TimeoutError):
            report.status = "timed_out"
            if not traces or not traces[-1].is_timeout:
                report.stop_reason = "workshop_timeout"
        elif isinstance(error, asyncio.CancelledError):
            report.status = "cancelled"
        elif isinstance(error, BudgetExhausted):
            report.status = "budget_exhausted"
        else:
            report.status = "failed"
        report.error = str(error)
        raise
    finally:
        if observer is not None:
            observer.cancel()
            await asyncio.gather(observer, return_exceptions=True)
            save(output / "usage.json", budget.summary())
        for index, trace in enumerate(traces, 1):
            (output / f"trace-{index}.json").write_text(trace.model_dump_json(exclude={"task": {"data": {"snapshot"}}}))
        report.ended_at = time.time()
        save(output / "run.json", report)
    return report


def main():
    config = cli(WorkshopConfig)
    if not config.execute:
        print(json.dumps(plan(config), indent=2))
        return
    output = config.output_dir / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8])
    install_interrupt()
    report = asyncio.run(run_workshop(config, output))
    print(json.dumps({"output_dir": str(output), "status": report.status, "qualified": report.qualified}))
    if report.status != "reviewed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
