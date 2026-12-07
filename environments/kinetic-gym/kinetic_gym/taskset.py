"""Evaluation and RL tasks over gate-qualified Workshop families.

Each task is one (family, level, seed) episode on held-out seeds. The simulator, hidden parameters and admin
token stay root-only on the workspace VM; the agent runs as the unprivileged `solver` user and reaches the robot
service over loopback, so realtime control keeps millisecond latency. Seeds never enter a command line, because
other users can read /proc/<pid>/cmdline.
"""

import asyncio
import json
import random
import time
from collections import Counter
from importlib.resources import files
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf
from pydantic import BaseModel, Field, model_validator
from verifiers.v1.task import TaskResources

from .family import SEED_SPLITS, FamilyManifest, FamilySpec
from .qualify import SIM_FILES, SIM_IMAGE, candidate_files, directory_sha256, load_report
from .release import REPO, REVISION, download

AGENT_USER = "solver"
WORKDIR = "/app"
ADMIN = ["python", "/srv/family_service.py", "admin"]
AGENT_FILES = {"robot.py": "robot.py", "run_controller.py": "controller.py"}


class Budget(BaseModel):
    """The solver's session budget. The prompt states it, every tool result reports what is used, and the session
    stops before the model call that would exceed it. env.agent's limits stay as outer caps at least this large."""

    turns: int = Field(default=100, ge=1)
    tokens: int = Field(default=600_000, ge=1)
    minutes: float = Field(default=30, gt=0)
    usd: float | None = Field(default=None, gt=0)
    """Model spend as the provider reports it; None leaves money out."""

    def scaled(self, fraction: float) -> "Budget":
        return Budget(
            turns=max(1, round(self.turns * fraction)),
            tokens=max(1, round(self.tokens * fraction)),
            minutes=self.minutes * fraction,
            usd=self.usd and self.usd * fraction,
        )


def spent(trace: vf.Trace) -> dict[str, float]:
    usage = trace.usage
    return {
        "turns": trace.num_turns,
        "tokens": trace.num_total_tokens,
        "minutes": (time.time() - start) / 60 if (start := trace.timing.agent.start) else 0.0,
        "usd": (usage.cost or 0.0) if usage else 0.0,
    }


class WorkshopData(vf.TaskData):
    family: str
    level: int = Field(ge=1, le=8)
    seed: int = Field(ge=0)
    module: str
    candidate: str
    """Host path of the frozen, gate-qualified candidate; its digest was checked when the taskset loaded."""
    time_scale: float = Field(default=1.0, ge=1.0, le=100.0)
    rehearsal_seeds: list[int] = Field(default_factory=list)
    public: str = "public"
    """Candidate folder copied into the workspace, e.g. a kinematics table the task text refers to."""
    progress: str | None = None
    partial_credit: float = 0.0
    budget: Budget = Budget()


class HubRelease(BaseModel):
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    """Dataset commit; a branch or tag would let the tasks change under a run."""
    repo: str = REPO


class WorkshopTasksetConfig(vf.TasksetConfig):
    release: HubRelease | None = None
    """Published families on Hugging Face, every level each serves; the alternative to local gate outputs. With no
    source set, the published release at REVISION loads."""
    families: list[str] = Field(default_factory=list)
    """Gate outputs under candidates/, each a directory with candidate/ and qualification.json; every qualified level of
    each loads (every declared level with gated_only false). The alternative to one candidate and qualification."""
    gated_only: bool = True
    """False loads every declared level of each candidate, including levels the gate rejected or never ran."""
    # Optional so the runner can build a default config from the id alone.
    candidate: Path | None = None
    qualification: Path | None = None
    """qualification.json written by the gate for exactly this candidate."""
    image: str = Field(default=SIM_IMAGE, min_length=1)
    """Pullable images/workshop-sim build."""
    levels: list[int] | None = None
    """Levels to load; None loads every qualified level (every declared level with gated_only false)."""
    unqualified_levels: list[int] = Field(default_factory=list)
    """Declared levels the gate rejected, loaded instead of the qualified ones for a separately reported run."""
    split: Literal["train", "dev", "test"] = "test"
    seeds_per_level: int = Field(default=10, ge=1, le=100_000)
    budget: Budget = Budget()
    budget_min_fraction: float = Field(default=1.0, gt=0, le=1)
    """Below 1, each task's budget is scaled by a fraction in [budget_min_fraction, 1] drawn from its id, so an RL
    run sees many budgets while every rollout of one task shares the same one."""
    time_scale: float = Field(default=1.0, ge=1.0, le=100.0)
    """Wall seconds per simulated second. 1 is the realtime benchmark; larger values slow the world down for an RL
    curriculum, and results at different scales are not comparable."""
    rehearsals: int = Field(default=0, ge=0, le=5)
    """Practice episodes on other train seeds of the same level before the scored one. The solver sees each one's
    verdict but never its hidden parameters; results with and without rehearsals are reported separately."""
    progress: Path | None = None
    """Owner file defining progress(episode, memory) -> 0..1 for this family; it stays outside the candidate."""
    partial_credit: float = Field(default=0.0, ge=0, lt=1)
    """Reward of a failed episode is partial_credit * progress: a training signal only, never for benchmark numbers."""

    @model_validator(mode="after")
    def one_source(self):
        single = (self.candidate, self.qualification, self.levels, self.unqualified_levels, self.progress)
        if self.release and (self.families or any(single[:2]) or self.unqualified_levels or self.progress):
            raise ValueError(
                "release loads published families; set it without families, candidate, qualification, "
                "unqualified_levels or progress"
            )
        if self.families and any(single):
            raise ValueError(
                "families loads every qualified level of each gate output; set it without candidate, "
                "qualification, levels, unqualified_levels or progress"
            )
        return self

    def gate_outputs(self) -> list[tuple[Path, Path]]:
        """(candidate, qualification) of every family this taskset loads."""
        if self.families:
            return [
                (Path("candidates", name, "candidate"), Path("candidates", name, "qualification.json"))
                for name in self.families
            ]
        return [(self.candidate, self.qualification)]


REHEARSAL_BASE = SEED_SPLITS["train"][0] + 500_000
REHEARSAL_SPAN = 50_000


def rehearsal_seeds(level: int, index: int, count: int) -> list[int]:
    """Train seeds for one task's rehearsals, disjoint across tasks and levels and from the low train seeds RL uses."""
    first = REHEARSAL_BASE + (level - 1) * REHEARSAL_SPAN + index * count
    return list(range(first, first + count))


def prompt(spec: FamilySpec, level: int, budget: Budget, time_scale: float = 1.0, rehearsals: int = 0) -> str:
    cameras = ", ".join(f"{camera.name} ({camera.width}x{camera.height})" for camera in spec.cameras)
    sensors = ", ".join(f"{name}[{size}]" for name, size in spec.sensors.items()) or "none"
    actions = ", ".join(
        f"{name} in [{low:g}, {high:g}]"
        for name, low, high in zip(spec.action.names, spec.action.low, spec.action.high)
    )
    pace = "realtime" if time_scale == 1 else f"slowed-down (1/{time_scale:g} of real time)"
    money = f" and ${budget.usd:.2f} of model spend" if budget.usd else ""
    episodes = "There is exactly one episode; it cannot be restarted."
    if rehearsals:
        episodes = (
            f"Only the scored episode counts and it cannot be restarted, but before it you may run up to {rehearsals} "
            "rehearsals on other seeds of this level: `python run_controller.py solution.py --rehearse` runs one in "
            "realtime and prints its verdict and metrics. Fix solution.py from what it prints, then run "
            "`python run_controller.py solution.py` once for the scored episode. Your session ends as soon as you reply "
            "without calling a tool, so run each rehearsal in the foreground and wait for its verdict before replying."
        )
    return f"""{spec.title}, level {level}.

{spec.instructions}

This episode's instruction is in {WORKDIR}/task.txt (also Robot().spec()["task"]).
Success: {spec.success_criteria}

Interface: robot.py in {WORKDIR} provides Robot() with spec(), state() (time, tick, sensors, latest frame numbers),
image(camera) -> HxWx3 uint8 RGB with Robot.last_camera_meta capture time, act(action) and start().
Action ({len(spec.action.names)} values, clipped to bounds): {actions}. An action is held until the next one.
Cameras at {spec.camera_fps:g} Hz: {cameras}. Sensors: {sensors}.
No object poses, reference controller or simulator access is provided.

Timing: before start() the scene is frozen, so inspect cameras, plan and test your code first. start() begins one
{pace} episode of {spec.duration_s:g} simulated seconds at {1 / spec.control_dt_s:g} Hz control. Physics then runs
whether or not you act, and your reasoning does not pause it. {episodes}
`python run_controller.py solution.py` calls act(obs) from solution.py every control period with
obs = {{"t", "tick", "task", "sensors", "images", "image_t"}} and sends non-None results.
The verdict is computed by the simulator after the horizon; nothing you print or save affects it.
Robot().camera(name, "frame.png") saves a camera's current frame as a PNG.
run_controller.py first calls act() once on the frozen scene and refuses to start the episode if that call raises
or returns a malformed action: fix what it prints and run it again. It cannot catch errors that only appear later.
Budget: {budget.turns} turns, {budget.tokens:,} tokens, {budget.minutes:g} minutes of wall time{money}. The session
ends when any of them runs out, and every tool result ends with a [budget] line showing what is used so far.
Start the episode well before then: if your session ends first, the scored episode runs once with your last
solution.py, and without one it scores zero.
"""


async def _run(runtime, argv, what, seconds=120):
    async with asyncio.timeout(seconds):
        result = await runtime.run(argv, {})
    if result.exit_code:
        raise RuntimeError(f"{what} failed: {(result.stderr or result.stdout)[-2000:]}")
    return result.stdout


class WorkshopTask(vf.Task[WorkshopData]):
    NEEDS_CONTAINER = True

    @property
    def key(self) -> str:
        return self.data.id

    async def setup(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        package = files("kinetic_gym")
        for name in SIM_FILES:
            await runtime.write(f"/srv/{name}", package.joinpath(name).read_bytes())
        for name, content in candidate_files(Path(self.data.candidate)).items():
            await runtime.write(f"/opt/family/{name}", content)
        lock = f"id -u {AGENT_USER} >/dev/null 2>&1 || useradd -m {AGENT_USER}; chmod 700 /srv /opt/family"
        await _run(runtime, ["sh", "-c", lock], "Owner lockdown")
        serve = ["xvfb-run", "-a", "python", "/srv/family_service.py", "serve", "--module", self.data.module]
        if self.data.progress:
            await runtime.write("/srv/progress.py", Path(self.data.progress).read_bytes())
            serve += ["--progress", "/srv/progress.py"]
        await runtime.run_background(serve, {}, "/srv/service.log")
        deadline = time.monotonic() + 180
        while (await runtime.run(["test", "-f", "/run/kinetic/ready"], {})).exit_code:
            if time.monotonic() > deadline:
                log = (await runtime.read("/srv/service.log", max_bytes=64 * 1024)).decode(errors="replace")
                raise RuntimeError("Simulator service did not become ready:\n" + log[-3000:])
            await asyncio.sleep(1)
        load = {
            "level": self.data.level,
            "seed": self.data.seed,
            "blind": False,
            "time_scale": self.data.time_scale,
            "rehearsal_seeds": self.data.rehearsal_seeds,
        }
        await _run(runtime, [*ADMIN, "load", json.dumps(load)], "Episode load", 300)
        public = json.loads(await _run(runtime, [*ADMIN, "spec"], "Public spec"))
        session = json.loads(await runtime.read("/run/kinetic/actor.json"))
        session["url"] = "http://127.0.0.1:8080"
        await runtime.write(f"{WORKDIR}/robot-session.json", json.dumps(session).encode())
        await runtime.write(f"{WORKDIR}/task.txt", public["task"].encode())
        for target, source in AGENT_FILES.items():
            await runtime.write(f"{WORKDIR}/{target}", package.joinpath(source).read_bytes())
        for name, content in candidate_files(Path(self.data.candidate) / self.data.public).items():
            await runtime.write(f"{WORKDIR}/{name}", content)
        await _run(runtime, ["chown", "-R", f"{AGENT_USER}:{AGENT_USER}", WORKDIR], "Workspace ownership")
        trace.info["workshop"] = {"family": self.data.family, "level": self.data.level, "seed": self.data.seed}

    @vf.stop
    def budget_exhausted(self, trace: vf.Trace) -> bool:
        budget, used = self.data.budget, spent(trace)
        if budget.usd and trace.usage and trace.usage.cost is None:
            raise ValueError("The provider reports no cost, so the usd budget cannot be enforced; unset it")
        over = [name for name, limit in budget if limit is not None and used[name] >= limit]
        if over:
            trace.info["budget_exhausted"] = over
        return bool(over)

    @vf.intercept
    def report_budget(self, request: vf.Request, trace: vf.Trace) -> vf.Request | None:
        last = request.messages[-1]
        if not isinstance(last, vf.ToolMessage | vf.UserMessage):
            return None
        # Before a tool runs, Verifiers asks every interceptor about an empty result for it; rewriting that probe
        # reads as a pre-execution veto and ends the rollout on harnesses that cannot gate tools (prime-agent).
        if isinstance(last, vf.ToolMessage) and not last.content:
            return None
        budget, used = self.data.budget, spent(trace)
        parts = [
            f"turn {used['turns'] + 1} of {budget.turns}",
            f"{used['tokens']:,} of {budget.tokens:,} tokens",
            f"{used['minutes']:.1f} of {budget.minutes:g} minutes",
        ]
        if budget.usd:
            parts.append(f"${used['usd']:.2f} of ${budget.usd:.2f}")
        line = "\n\n[budget] " + ", ".join(parts)
        content = (
            last.content + line if isinstance(last.content, str) else [*last.content, vf.TextContentPart(text=line)]
        )
        messages = [*request.messages[:-1], last.model_copy(update={"content": content})]
        return request.model_copy(update={"messages": messages})

    async def finalize(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        trace.info["auto_started"] = await self.auto_start(runtime)
        result = json.loads(await _run(runtime, [*ADMIN, "finish"], "Episode finish", 600))
        trace.info["workshop_result"] = {
            key: result[key]
            for key in ("status", "fault", "verdict", "fingerprint", "timing", "actions", "rehearsals", "progress")
        }
        if result["status"] == "fault":
            # Overruns and contract faults are infrastructure errors, never a native failure of the agent.
            raise RuntimeError("Unscorable episode: " + result["fault"])

    async def auto_start(self, runtime: vf.Runtime) -> bool:
        """Run the solver's last solution.py when its session ended before the scored episode, as the prompt says.
        A rehearsal the solver left running blocks the scored one until its horizon, so the start is retried."""
        if json.loads(await _run(runtime, [*ADMIN, "status"], "Episode status"))["started"]:
            return False
        if (await runtime.run(["test", "-f", f"{WORKDIR}/solution.py"], {})).exit_code:
            return False
        await runtime.run(["pkill", "-u", AGENT_USER], {})
        retry = "for i in $(seq 60); do python run_controller.py solution.py && exit 0; sleep 1; done; exit 1"
        async with asyncio.timeout(240):
            await runtime.run(["runuser", "-u", AGENT_USER, "--", "sh", "-c", f"cd {WORKDIR} && {retry}"], {})
        return json.loads(await _run(runtime, [*ADMIN, "status"], "Episode status"))["started"]

    @vf.reward
    async def solved(self, trace: vf.Trace) -> float:
        result = trace.info["workshop_result"]
        if result["status"] == "complete" and result["verdict"]["success"]:
            return 1.0
        return self.data.partial_credit * (result["progress"] or 0.0)

    @vf.metric
    async def episode(self, trace: vf.Trace) -> dict[str, float]:
        result = trace.info["workshop_result"]
        return {
            "started": float(result["status"] != "not_started"),
            "auto_started": float(trace.info["auto_started"]),
            "rehearsals": float(result["rehearsals"]),
            "ticks": float(result["timing"]["ticks"]),
            "max_lag_s": result["timing"]["max_lag_s"],
            "progress": float(result["progress"] or 0.0),
        }


class WorkshopTaskset(vf.Taskset[WorkshopTask, WorkshopTasksetConfig]):
    def load(self) -> list[WorkshopTask]:
        config = self.config
        if (config.candidate is None) != (config.qualification is None):
            raise ValueError("Set env.taskset.candidate and qualification together")
        if config.seeds_per_level * config.rehearsals > REHEARSAL_SPAN:
            raise ValueError("seeds_per_level * rehearsals exceeds the rehearsal seed range of a level")
        if config.release or not (config.families or config.candidate):
            tasks = self.published(config.release or HubRelease(revision=REVISION))
        else:
            tasks = [
                task
                for candidate, qualification in config.gate_outputs()
                for task in self.family(candidate, qualification)
            ]
        repeated = [key for key, count in Counter(task.data.id for task in tasks).items() if count > 1]
        if repeated:
            raise ValueError(f"Two gate outputs load the same tasks, e.g. {repeated[0]}; keep one per level")
        return tasks

    def published(self, release: HubRelease) -> list[WorkshopTask]:
        root, published = download(release.revision, release.repo)
        first_seed = SEED_SPLITS[self.config.split][0]
        return [
            self.task(family.spec, family.module, family.candidate(root), level, seed, seed - first_seed, family.public)
            for family in published.families
            for level in family.levels
            if not self.config.levels or level in self.config.levels
            for seed in range(first_seed, first_seed + self.config.seeds_per_level)
        ]

    def family(self, candidate: Path, qualification: Path) -> list[WorkshopTask]:
        config = self.config
        report = load_report(qualification)
        if directory_sha256(candidate) != report.candidate_sha256:
            raise ValueError(f"{candidate} differs from the snapshot the gate qualified")
        loadable = report.qualified_levels if config.gated_only else [level.level for level in report.spec.levels]
        if config.unqualified_levels:
            rejected = {level.level for level in report.levels if not level.qualified}
            if config.levels or not set(config.unqualified_levels) <= rejected:
                raise ValueError(f"unqualified_levels must be gate-rejected levels {sorted(rejected)}, without levels")
            levels = config.unqualified_levels
        else:
            levels = config.levels or loadable
            if not levels or set(levels) - set(loadable):
                raise ValueError(f"Requested levels {levels} are not all loadable; loadable levels: {loadable}")
        manifest = FamilyManifest.model_validate_json((candidate / "manifest.json").read_text())
        spec, first_seed = report.spec, SEED_SPLITS[config.split][0]
        return [
            self.task(spec, manifest.module, candidate, level, seed, seed - first_seed)
            for level in sorted(levels)
            for seed in range(first_seed, first_seed + config.seeds_per_level)
        ]

    def task(
        self, spec: FamilySpec, module: str, candidate: Path, level: int, seed: int, index: int, public: str = "public"
    ) -> WorkshopTask:
        config = self.config
        task_id = f"{spec.id}-l{level}-s{seed}"
        budget = config.budget.scaled(random.Random(task_id).uniform(config.budget_min_fraction, 1.0))
        return WorkshopTask(
            WorkshopData(
                id=task_id,
                name=f"{spec.id} level {level} seed {seed}",
                prompt=prompt(spec, level, budget, config.time_scale, config.rehearsals),
                image=config.image,
                workdir=WORKDIR,
                agent_user=AGENT_USER,
                resources=TaskResources(cpu=4, memory=8),
                # The solver talks to the robot over loopback only; no egress keeps it from rebuilding its family
                # from any public copy of the code.
                network=vf.NetworkPolicyConfig(allow=[]),
                family=spec.id,
                level=level,
                seed=seed,
                module=module,
                candidate=str(candidate.resolve()),
                time_scale=config.time_scale,
                rehearsal_seeds=rehearsal_seeds(level, index, config.rehearsals),
                public=public,
                progress=config.progress and str(config.progress.resolve()),
                partial_credit=config.partial_credit,
                budget=budget,
            ),
            config.task,
        )
