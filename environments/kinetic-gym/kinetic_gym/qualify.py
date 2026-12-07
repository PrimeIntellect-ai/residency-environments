"""Owner-side qualification gate for Workshop families: model-free and authoritative.

Each declared level runs the candidate's camera-based reference policy and every blind policy (a built-in
null controller plus Adversary scripts) on the same seeds. The simulator runs directly on a Prime VM; the
solver runs in a Docker container on that VM, sharing only the robot port. Separate VMs would be cleaner, but
Prime's LAN adds ~195 ms per round trip, which makes 20 Hz control impossible.
"""

import asyncio
import hashlib
import json
import math
import time
import traceback
import uuid
from contextlib import AsyncExitStack, asynccontextmanager
from importlib.resources import files
from pathlib import Path

from pydantic import ConfigDict, Field, FiniteFloat
from pydantic_config import cli
from verifiers.v1.runtimes import PrimeConfig, provision_backend

from .family import QUALIFY_SEED_BASE, FamilyManifest, FamilySpec, Strict

NULL_POLICY = "def act(obs):\n    return None\n"
SIM_FILES = ("family.py", "family_service.py", "controller.py")
ACTOR_FILES = {"robot.py": "robot.py", "run_controller.py": "controller.py", "leak_probe.py": "leak_probe.py"}
MAX_ADVERSARY_POLICIES = 6
SOLVER_IMAGE = "python:3.12-slim"
# Public build of scripts/kinetic-gym/images/workshop-sim. A tag is mutable, so the registry row that graded
# results is recorded too (`prime images list --search workshop-sim`). The id and path identify that row; they
# are not known to be content hashes.
SIM_IMAGE = "prime/semih/kinetic-gym.x86.workshop-sim:v4"
SIM_IMAGE_ID = "mmd8oh5h41smjfeubd7z9e3f"
SIM_IMAGE_PATH = "cmdvs1jhv002q4abyu4k3abdb/we9o8cp63hogtsva9lo4uzr2/linux-amd64/rootfs-cas"
SIM_IMAGE_SIZE_BYTES = 513_968_266
SIM_IMAGE_PUSHED_UTC = "2026-11-09T18:12:11Z"


class Thresholds(Strict):
    model_config = ConfigDict(strict=False, extra="forbid", frozen=True)  # CLI values arrive as strings.

    seeds: int = Field(default=20, ge=5, le=100)
    reference_min: FiniteFloat = Field(default=0.9, gt=0, le=1)
    blind_max: FiniteFloat = Field(default=0.05, ge=0, lt=1)


class QualifyConfig(Strict):
    model_config = ConfigDict(strict=False, extra="forbid", frozen=True)

    candidate: Path
    image: str = Field(default=SIM_IMAGE, min_length=1, description="Pullable build of images/workshop-sim")
    adversary: Path | None = None
    output: Path = Path("outputs/qualification")
    workers: int = Field(default=2, ge=1, le=16)
    levels: list[int] | None = None
    """Declared levels to evaluate; None evaluates all of them."""
    videos: bool = True
    videos_only: bool = False
    """Record reference videos without qualification episodes; the report then qualifies nothing."""
    thresholds: Thresholds = Thresholds()


class Rate(Strict):
    successes: int = 0
    episodes: int = 0

    @property
    def value(self):
        return self.successes / self.episodes if self.episodes else 0.0


class LevelReport(Strict):
    level: int
    qualified: bool
    reasons: list[str]
    reference: Rate
    blind: dict[str, Rate]
    distinct_fingerprints: int
    faults: list[str]
    max_lag_s: float
    max_controller_loop_s: float


class Report(Strict):
    family: str | None
    spec: FamilySpec | None = None
    candidate_sha256: str
    thresholds: Thresholds
    blind_policies: list[str]
    error: str | None = None
    leak_findings: list[str] = Field(default_factory=list)
    levels: list[LevelReport] = Field(default_factory=list)
    video_errors: dict[int, str] = Field(default_factory=dict)

    @property
    def qualified(self):
        return (
            self.error is None
            and not self.leak_findings
            and bool(self.levels)
            and all(level.qualified for level in self.levels)
        )

    @property
    def qualified_levels(self):
        if self.error is not None or self.leak_findings:
            return []
        return [level.level for level in self.levels if level.qualified]


def candidate_files(root):
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(Path(root).rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    }


def directory_sha256(root):
    digest = hashlib.sha256()
    for name, content in candidate_files(root).items():
        digest.update(name.encode() + b"\0" + hashlib.sha256(content).digest())
    return digest.hexdigest()


async def _run(runtime, argv, timeout, *, check=True):
    try:
        async with asyncio.timeout(timeout):
            result = await runtime.run(argv, {})
    except TimeoutError as error:
        raise TimeoutError(f"{' '.join(argv[:8])} exceeded {timeout}s") from error
    if check and result.exit_code:
        raise RuntimeError(f"{' '.join(argv[:4])} failed: {(result.stderr or result.stdout)[-3000:]}")
    return result


class Container:
    """The solver's container on the simulator host: it shares the robot port, not files or processes."""

    def __init__(self, host, name="solver"):
        self.host, self.name = host, name

    async def run(self, argv, env):
        return await self.host.run(["docker", "exec", "-w", "/app", self.name, *argv], env)

    async def write(self, path, data):
        staging = f"/srv/stage/{uuid.uuid4().hex}"
        await self.host.write(staging, data)
        directory = path.rsplit("/", 1)[0] or "/"
        await _run(self.host, ["docker", "exec", self.name, "mkdir", "-p", directory], 60)
        await _run(self.host, ["docker", "cp", staging, f"{self.name}:{path}"], 60)
        await _run(self.host, ["rm", "-f", staging], 60)


class Worker:
    def __init__(self, sim):
        self.sim, self.actor = sim, Container(sim)

    @classmethod
    @asynccontextmanager
    async def open(cls, config, candidate, module, policies, index):
        host = PrimeConfig(
            image=config.image, cpu=4, memory=8, workdir="/srv", idle_timeout=900, labels=["kinetic-gym", "qualify"]
        )
        async with provision_backend(host, f"kinetic-qualify-{index}") as backend:
            worker = cls(backend.bind())
            await worker._setup(candidate, module, policies)
            yield worker

    async def _wait(self, argv, what, log, seconds=180):
        deadline = time.monotonic() + seconds
        while (probe := await self.sim.run(argv, {})).exit_code:
            if time.monotonic() > deadline:
                detail = (await self.sim.read(log, max_bytes=64 * 1024)).decode(errors="replace")
                raise RuntimeError(f"{what} did not become ready: {probe.stderr[-500:]}\nLog:\n{detail[-3000:]}")
            await asyncio.sleep(1)

    async def _setup(self, candidate, module, policies):
        package = files("kinetic_gym")
        for name in SIM_FILES:
            await self.sim.write(f"/srv/{name}", package.joinpath(name).read_bytes())
        for name, content in candidate_files(candidate).items():
            await self.sim.write(f"/opt/family/{name}", content)
        await self.sim.run_background(
            ["xvfb-run", "-a", "python", "/srv/family_service.py", "serve", "--module", module], {}, "/srv/service.log"
        )
        await self.sim.run_background(["dockerd"], {}, "/srv/dockerd.log")
        await self._wait(["docker", "info"], "Docker", "/srv/dockerd.log")
        solver = [
            "docker",
            "run",
            "-d",
            "--name",
            self.actor.name,
            "--cpus",
            "1",
            "-w",
            "/app",
            SOLVER_IMAGE,
            "sleep",
            "infinity",
        ]
        await _run(self.sim, solver, 600)
        await _run(
            self.sim, ["docker", "exec", self.actor.name, "pip", "install", "--no-cache-dir", "numpy", "pillow"], 600
        )
        await self._wait(["test", "-f", "/run/kinetic/ready"], "Simulator service", "/srv/service.log")
        bridge = ["docker", "network", "inspect", "bridge", "--format", "{{(index .IPAM.Config 0).Gateway}}"]
        gateway = (await _run(self.sim, bridge, 60)).stdout.strip()
        session = json.loads(await self.sim.read("/run/kinetic/actor.json"))
        session["url"] = f"http://{gateway}:8080"
        await self.actor.write("/app/robot-session.json", json.dumps(session).encode())
        for target, source in ACTOR_FILES.items():
            await self.actor.write(f"/app/{target}", package.joinpath(source).read_bytes())
        for name, source in policies.items():
            await self.actor.write(f"/app/policies/{name}.py", source.encode())
        await self.sim.write("/srv/reference.py", policies["reference"].encode())

    async def video(self, level, seed, output):
        """Record the reference on one seed in stepped time: 1280x720 rendering cannot keep the realtime clock."""
        target = f"/srv/videos/level-{level}.mp4"
        argv = [
            "xvfb-run",
            "-a",
            "python",
            "/srv/family.py",
            "--candidate",
            "/opt/family",
            "--level",
            str(level),
            "--seed",
            str(seed),
            "--policy",
            "/srv/reference.py",
            "--video",
            target,
        ]
        await _run(self.sim, ["mkdir", "-p", "/srv/videos"], 60)
        result = json.loads((await _run(self.sim, argv, 1800)).stdout.strip().splitlines()[-1])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(await self.sim.read(target, max_bytes=64 * 1024 * 1024))
        output.with_suffix(".json").write_text(
            json.dumps({"level": level, "seed": seed, "stepped": True, **result}, indent=2)
        )

    async def admin(self, operation, payload=None):
        argv = ["python", "/srv/family_service.py", "admin", operation, json.dumps(payload or {})]
        return json.loads((await _run(self.sim, argv, 600)).stdout)

    async def spec(self, module):
        program = (
            f"import family; _, spec = family.load_family('/opt/family', {module!r}); print(spec.model_dump_json())"
        )
        return FamilySpec.model_validate_json((await _run(self.sim, ["python", "-c", program], 120)).stdout)

    async def leak_findings(self, module, level, seed):
        await self.admin("load", {"level": level, "seed": seed, "blind": False})
        admin_token = json.loads(await self.sim.read("/run/kinetic/admin.json"))["token"]
        await self.actor.write("/tmp/leak-secrets.json", json.dumps([str(seed), admin_token]).encode())
        result = await _run(self.actor, ["python", "/app/leak_probe.py", module, "/tmp/leak-secrets.json"], 600)
        return json.loads(result.stdout)

    async def episode(self, level, seed, policy, blind, duration):
        await self.admin("load", {"level": level, "seed": seed, "blind": blind})
        started = time.monotonic()
        limit = int(duration * 2 + 60)
        controller = await _run(
            self.actor,
            ["timeout", str(limit), "python", "run_controller.py", "--no-preflight", f"policies/{policy}.py"],
            limit + 60,
            check=False,
        )
        try:
            stats = json.loads(controller.stdout.strip().splitlines()[-1])
        except (IndexError, ValueError):
            stats = None
        result = await self.admin("finish")
        result.pop("actions", None)  # Replay logs are for evaluation videos; the gate keeps its episode log small.
        return {
            **result,
            "policy": policy,
            "controller_exit": controller.exit_code,
            "controller_stats": stats,
            "controller_log": controller.stderr[-2000:],
            "gate_wall_s": time.monotonic() - started,
        }


def _succeeded(result):
    # A controller that crashes before starting is a failed attempt by that policy, not an infrastructure fault.
    return result["status"] == "complete" and result["verdict"]["success"]


def _allowances(thresholds):
    """Reference failures and blind successes a level may have over its seeds and still qualify."""
    reference_failures = thresholds.seeds - math.ceil(thresholds.reference_min * thresholds.seeds - 1e-9)
    return reference_failures, math.floor(thresholds.blind_max * thresholds.seeds + 1e-9)


def _decided_failure(results, blind_names, thresholds):
    """True once the remaining episodes cannot change a failing outcome, so they can be skipped."""
    allowed_reference_failures, allowed_blind_successes = _allowances(thresholds)
    reference = [result for result in results if result["policy"] == "reference"]
    if any(result["status"] == "fault" for result in results):
        return True
    if sum(not _succeeded(result) for result in reference) > allowed_reference_failures:
        return True
    if len({result["fingerprint"] for result in reference}) < len(reference):
        return True
    return any(
        sum(_succeeded(result) for result in results if result["policy"] == name) > allowed_blind_successes
        for name in blind_names
    )


def _level_report(level, results, blind_names, thresholds):
    reasons, faults = [], []
    reference, blind = Rate(), {name: Rate() for name in blind_names}
    fingerprints = set()
    for result in results:
        if result["status"] == "fault":
            faults.append(f"{result['policy']} seed {result['seed']}: {result['fault']}")
            continue
        success = int(_succeeded(result))
        if result["policy"] == "reference":
            reference = Rate(successes=reference.successes + success, episodes=reference.episodes + 1)
            fingerprints.add(result["fingerprint"])
        else:
            rate = blind[result["policy"]]
            blind[result["policy"]] = Rate(successes=rate.successes + success, episodes=rate.episodes + 1)
    if faults:
        reasons.append(f"{len(faults)} unscorable episodes (faults are infrastructure or contract errors)")
    # A level stopped early has partial rates; a threshold is a reason only once the missing seeds cannot rescue it.
    allowed_reference_failures, allowed_blind_successes = _allowances(thresholds)
    reference_failed = reference.episodes - reference.successes > allowed_reference_failures
    if reference.value < thresholds.reference_min and (reference.episodes >= thresholds.seeds or reference_failed):
        reasons.append(
            f"reference succeeded {reference.successes}/{reference.episodes}, below {thresholds.reference_min:.0%}"
        )
    for name, rate in blind.items():
        if rate.value > thresholds.blind_max and (
            rate.episodes >= thresholds.seeds or rate.successes > allowed_blind_successes
        ):
            reasons.append(
                f"blind policy {name} succeeded {rate.successes}/{rate.episodes}, above {thresholds.blind_max:.0%}"
            )
    if len(fingerprints) < reference.episodes:
        reasons.append(f"only {len(fingerprints)} distinct initial states across {reference.episodes} seeds")
    loops = [result["controller_stats"]["max_loop_s"] for result in results if result.get("controller_stats")]
    return LevelReport(
        level=level,
        qualified=not reasons,
        reasons=reasons,
        reference=reference,
        blind=blind,
        distinct_fingerprints=len(fingerprints),
        faults=faults[:20],
        max_lag_s=max((result["timing"]["max_lag_s"] for result in results), default=0.0),
        max_controller_loop_s=max(loops, default=0.0),
    )


async def qualify(config: QualifyConfig) -> Report:
    candidate = config.candidate.resolve()
    config.output.mkdir(parents=True, exist_ok=True)
    adversary = sorted(config.adversary.glob("*.py"))[:MAX_ADVERSARY_POLICIES] if config.adversary is not None else []
    blind_names = ["null"] + [f"adversary_{path.stem}" for path in adversary]
    report = Report(
        family=None,
        candidate_sha256=directory_sha256(candidate),
        thresholds=config.thresholds,
        blind_policies=blind_names,
    )
    try:
        manifest = FamilyManifest.model_validate_json((candidate / "manifest.json").read_text())
        policies = {
            "reference": (candidate / manifest.reference_policy).read_text(),
            "null": NULL_POLICY,
            **{name: path.read_text() for name, path in zip(blind_names[1:], adversary)},
        }
    except (OSError, ValueError) as error:
        return _save(config.output, report.model_copy(update={"error": f"Invalid candidate: {error}"}))
    finished, video_errors, step = {}, {}, "starting workers"
    try:
        async with AsyncExitStack() as stack:
            async with asyncio.TaskGroup() as group:
                opening = [
                    group.create_task(
                        stack.enter_async_context(Worker.open(config, candidate, manifest.module, policies, index))
                    )
                    for index in range(config.workers)
                ]
            workers = [task.result() for task in opening]
            step = "reading the family spec"
            spec = await workers[0].spec(manifest.module)
            declared = [level.level for level in spec.levels]
            selected = config.levels or declared
            if set(selected) - set(declared):
                raise ValueError(f"Levels {selected} are not all declared; declared levels: {declared}")
            report = report.model_copy(update={"family": spec.id, "spec": spec})
            seeds = {
                level: [QUALIFY_SEED_BASE + level * 1000 + i for i in range(config.thresholds.seeds)]
                for level in selected
            }
            if not config.videos_only:
                step = "leak probe"
                leaks = await workers[0].leak_findings(manifest.module, selected[0], seeds[selected[0]][0])
                report = report.model_copy(update={"leak_findings": leaks})
                step = "qualification episodes"
                await _episodes(workers, selected, seeds, blind_names, spec.duration_s, config, report, finished)
            if config.videos:
                step = "reference videos"
                video_errors = await _videos(workers, selected, seeds, config.output / "videos")
            levels = [finished[level] for level in sorted(finished)]
            report = _save(config.output, report.model_copy(update={"levels": levels, "video_errors": video_errors}))
    except Exception as error:
        detail = "".join(traceback.format_exception(error))[-3000:]
        levels = [finished[level] for level in sorted(finished)]
        failed = {
            "levels": levels,
            "video_errors": video_errors,
            "error": f"{step}: {type(error).__name__}: {error}\n{detail}",
        }
        return _save(config.output, report.model_copy(update=failed))
    return report


async def _episodes(workers, selected, seeds, blind_names, duration, config, report, finished):
    """Run every level from one queue: references first, so a level whose reference fails never runs its blind
    policies, and a level is skipped once its outcome is decided. Each finished level is saved immediately."""
    jobs = [(level, seed, "reference", False) for level in selected for seed in seeds[level]]
    jobs += [(level, seed, policy, True) for level in selected for seed in seeds[level] for policy in blind_names]
    results = {level: [] for level in selected}
    pending = {level: len(seeds[level]) * (1 + len(blind_names)) for level in selected}
    log = config.output / "episodes.jsonl"

    def settle(level):
        pending[level] -= 1
        if pending[level]:
            return
        level_report = _level_report(level, results[level], blind_names, config.thresholds)
        planned = len(seeds[level]) * (1 + len(blind_names))
        if len(results[level]) < planned:
            level_report.reasons.append(
                f"stopped after {len(results[level])} of {planned} episodes: the outcome was decided"
            )
        finished[level] = level_report
        _save(config.output, report.model_copy(update={"levels": [finished[key] for key in sorted(finished)]}))

    async def drain(worker, queue):
        for level, seed, policy, blind in queue:
            if _decided_failure(results[level], blind_names, config.thresholds):
                settle(level)
                continue
            try:
                result = await worker.episode(level, seed, policy, blind, duration)
            except Exception as error:
                raise RuntimeError(
                    f"level {level} seed {seed} policy {policy}: {type(error).__name__}: {error}"
                ) from error
            with log.open("a") as stream:
                stream.write(json.dumps(result) + "\n")
            results[level].append(result)
            settle(level)

    await _drain_all(workers, iter(jobs), drain)


async def _videos(workers, selected, seeds, output):
    errors = {}

    async def drain(worker, queue):
        for level in queue:
            try:
                await worker.video(level, seeds[level][0], output / f"level-{level}.mp4")
            except Exception as error:
                errors[level] = f"{type(error).__name__}: {error}"[-2000:]

    await _drain_all(workers, iter(selected), drain)
    return dict(sorted(errors.items()))


async def _drain_all(workers, queue, drain):
    # Workers pull from one shared iterator, so a slow episode never leaves the others idle.
    # A failing worker cancels the others instead of leaving their sandboxes busy.
    async with asyncio.TaskGroup() as group:
        for worker in workers:
            group.create_task(drain(worker, queue))


COMPUTED = ("qualified", "qualified_levels")


def _save(output, report):
    computed = {name: getattr(report, name) for name in COMPUTED}
    (output / "qualification.json").write_text(json.dumps({**report.model_dump(mode="json"), **computed}, indent=2))
    return report


def load_report(path):
    data = json.loads(Path(path).read_text())
    return Report.model_validate({key: value for key, value in data.items() if key not in COMPUTED})


def main():
    report = asyncio.run(qualify(cli(QualifyConfig)))
    summary = {
        "family": report.family,
        "qualified": report.qualified,
        "error": report.error,
        "leaks": report.leak_findings,
    }
    summary["levels"] = {level.level: level.reasons or "qualified" for level in report.levels}
    print(json.dumps(summary, indent=2))
    if not report.qualified:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
