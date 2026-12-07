"""Report independent Kinetic Gym episodes without running agents or simulators."""

import argparse
import json
from collections import Counter
from math import comb
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field
from verifiers.v1.cli.output import CONFIG_DIR, RESOLVED_DIR
from verifiers.v1.configs.cli.run import RunnerConfig
from verifiers.v1.configs.scoring import resolve_scoring
from verifiers.v1.episode import WireEpisode
from verifiers.v1.trace import WireTrace
from verifiers.v1.utils.loaders import load_environment
from verifiers.v1.utils.trace_store import read_episodes, type_adapter

IDENTITY = ("family", "level", "seed", "module")
INFRASTRUCTURE = ("ProviderError", "SandboxError")
COUNTS = (
    "expected_rollouts",
    "recorded_rollouts",
    "valid_rollouts",
    "successes",
    "failures",
    "budget_exhausted",
    "error_rollouts",
    "missing_rollouts",
)


class RolloutSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    expected_rollouts: int = 0
    recorded_rollouts: int = 0
    valid_rollouts: int = 0
    successes: int = 0
    failures: int = 0
    budget_exhausted: int = 0
    error_rollouts: int = 0
    error_types: dict[str, int] = Field(default_factory=dict)
    missing_rollouts: int = 0
    complete: bool = False
    pass_at: dict[int, float | None] = Field(default_factory=dict)


class EvaluationReport(RolloutSummary):
    model: str
    instance_count: int
    rollouts_per_instance: int
    families: dict[str, RolloutSummary]
    levels: dict[str, dict[int, RolloutSummary]]
    """Per family, then per level."""
    instances: dict[str, RolloutSummary]


def native_success(trace) -> bool:
    """The trusted simulator verdict, checked against the recorded reward."""
    result = trace.info.get("workshop_result")
    reward = trace.rewards.get("solved")
    if result is None or reward is None or reward.score not in (0.0, 1.0):
        raise RuntimeError("Missing or non-binary native reward in independent evaluation")
    complete = result.get("status") == "complete"
    success = (result.get("verdict") or {}).get("success")
    if complete and type(success) is not bool:
        raise RuntimeError("Native verdict is not a boolean")
    native = complete and success
    if native != bool(reward.score):
        raise RuntimeError("Reward does not match the trusted native verdict")
    return native


def aggregate(rows: list[RolloutSummary], ks: list[int]) -> RolloutSummary:
    total = RolloutSummary(**{field: sum(getattr(row, field) for row in rows) for field in COUNTS})
    total.error_types = dict(sum((Counter(row.error_types) for row in rows), Counter()))
    total.complete = all(row.complete for row in rows)
    # Instance-weighted; an incomplete group makes the aggregate unavailable instead of a complete-case score.
    total.pass_at = {k: sum(row.pass_at[k] for row in rows) / len(rows) if total.complete else None for k in ks}
    return total


def load_run(directory: Path) -> tuple[RunnerConfig, list[WireEpisode]]:
    """The run config and episodes of a vf-run or a prime-rl `eval` run directory."""
    run = directory / CONFIG_DIR / RESOLVED_DIR / "run.json"
    if run.is_file():
        return RunnerConfig.model_validate_json(run.read_text()), read_episodes(directory, WireTrace)
    # prime-rl: resolved configs per attempt, episodes in the file monitor's chunked trace stream.
    from prime_rl.eval.resume import read_records
    from prime_rl.monitors.file.traces import get_trace_stream

    attempts = list((directory / "configs").glob("attempt_*"))
    if len(attempts) != 1 or any((directory / "monitors").glob("file.attempt_*")):
        raise ValueError("Report a single prime-rl attempt; resumed runs are not supported")
    resolved = attempts[0] / "resolved"
    eval_config = json.loads((resolved / "eval.json").read_text())
    if len(eval_config["source"]) != 1:
        raise ValueError("Report one eval source at a time")
    source = eval_config["source"][0]
    config = RunnerConfig.model_validate(
        {
            "env": json.loads((resolved / "envs" / "eval" / f"{source['name']}.json").read_text())["env"],
            "model": eval_config["model"],
            "num_rollouts": source.get("group_size") or eval_config["group_size"],
            "select": source.get("select") or eval_config["select"],
        }
    )
    trace = type_adapter(WireTrace)
    episodes = []
    for record in read_records(get_trace_stream(directory)):
        episode = WireEpisode.model_validate({**record, "traces": []})
        episode.traces = [trace.validate_python(item) for item in record.get("traces", [])]
        episodes.append(episode)
    return config, episodes


def report_run(directory: Path, *, ks: list[int] | None = None) -> EvaluationReport:
    directory = Path(directory)
    config, episodes = load_run(directory)
    if config.env.taskset.id != "kinetic-gym" or config.env.id not in ("", "kinetic-gym"):
        raise ValueError("Reports require independent kinetic-gym episodes, not other wrappers")
    for retries in (config.env.retries, config.env.agent.retries):
        # Provider and sandbox faults end an episode before it is scored, so rerunning them cannot pick a result.
        if retries.max_retries or any(rule.max_retries and rule.type not in INFRASTRUCTURE for rule in retries.rules):
            raise ValueError("Independent rollout reports allow only provider and sandbox retries")
    n = config.num_rollouts
    ks = [1, n] if ks is None else ks
    if not ks or any(type(k) is not int or not 1 <= k <= n for k in ks):
        raise ValueError("Each k must be an integer between 1 and the configured num_rollouts")
    ks = sorted(set(ks))
    env = load_environment(config.env)
    selected = list(env.taskset.select(config.select))
    tasks = {task.data.id: task for task in selected}
    if not tasks or len(tasks) != len(selected):
        raise ValueError("Select a nonempty set of distinct task instances")
    for task in tasks.values():
        retries = resolve_scoring(task.scoring, config.env.agent.scoring).retries
        if retries.max_retries or any(rule.max_retries for rule in retries.rules):
            raise ValueError("Independent rollout reports require disabled verifier retries")
    instances = {key: RolloutSummary(expected_rollouts=n) for key in tasks}
    episode_ids, trace_ids, run_ids = set(), set(), set()
    hashes = {}
    model = config.env.agent.model or config.model
    for episode in episodes:
        if episode.id in episode_ids:
            raise ValueError(f"Duplicate episode: {episode.id}")
        episode_ids.add(episode.id)
        if episode.run is not None:
            run_ids.add(episode.run.id)
            if len(run_ids) > 1:
                raise ValueError("Cannot combine episodes from different runs")
        if episode.env.id != config.env.env_id:
            raise ValueError("Episode environment does not match the independent evaluation configuration")
        task_id = episode.task.data.id
        if task_id not in tasks:
            raise ValueError(f"Episode task is outside the configured selection: {task_id}")
        task = tasks[task_id]
        for field in IDENTITY:
            if getattr(episode.task.data, field, None) != getattr(task.data, field):
                raise ValueError(f"Episode {task_id} has a different {field}")
        if not episode.task.hash or hashes.setdefault(task_id, episode.task.hash) != episode.task.hash:
            raise ValueError(f"Missing or inconsistent task content hash: {task_id}")
        row = instances[task_id]
        row.recorded_rollouts += 1
        if row.recorded_rollouts > n:
            raise ValueError(f"More recorded rollouts than planned for {task_id}; do not mix resumed attempts")
        errors = list(episode.errors)
        solvers = []
        for trace in episode.traces:
            if trace.id in trace_ids:
                raise ValueError(f"Duplicate trace: {trace.id}")
            trace_ids.add(trace.id)
            if "workshop_purpose" in trace.info:
                raise ValueError("Environment-development traces are not independent solver episodes")
            errors.extend(trace.errors)
            errors.extend(call.error for call in trace.calls if call.error is not None)
            if trace.agent.name in (None, "agent"):
                solvers.append(trace)
        error_types = {error.type + (f":{error.status_code}" if error.status_code else "") for error in errors}
        row.error_types = dict(Counter(row.error_types) + Counter(error_types))
        row.budget_exhausted += int(
            episode.is_timeout
            or any(
                trace.is_timeout or trace.is_truncated or trace.stop_condition == "budget_exhausted"
                for trace in episode.traces
            )
        )
        if len(solvers) != 1:
            if episode.ok:
                raise ValueError("Expected exactly one solver trace per independent episode")
            row.error_rollouts += 1
            continue
        solver = solvers[0]
        if solver.agent.config.model != model or solver.task.hash != episode.task.hash:
            raise ValueError("Solver model or task does not match the recorded evaluation")
        # A budget-limited session is still a native outcome once the simulator has scored the episode.
        if not episode.ok or not solver.ok or errors:
            row.error_rollouts += 1
            continue
        success = native_success(solver)
        row.valid_rollouts += 1
        row.successes += int(success)
        row.failures += int(not success)
    for row in instances.values():
        row.missing_rollouts = n - row.recorded_rollouts
        row.complete = row.valid_rollouts == n
        row.pass_at = {k: 1 - comb(n - row.successes, k) / comb(n, k) if row.complete else None for k in ks}
    groups = {}
    for key, row in instances.items():
        data = tasks[key].data
        groups.setdefault(data.family, {}).setdefault(data.level, []).append(row)
    return EvaluationReport(
        **aggregate(list(instances.values()), ks).model_dump(),
        model=model,
        instance_count=len(instances),
        rollouts_per_instance=n,
        families={family: aggregate(sum(levels.values(), []), ks) for family, levels in sorted(groups.items())},
        levels={
            family: {level: aggregate(rows, ks) for level, rows in sorted(levels.items())}
            for family, levels in sorted(groups.items())
        },
        instances=instances,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="Saved vf-run or prime-rl eval run directory; never starts evaluation"
    )
    parser.add_argument("--k", type=int, nargs="+", help="Report these k values; default: 1 and num_rollouts")
    args = parser.parse_args()
    try:
        result = report_run(args.directory, ks=args.k)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"{type(error).__name__}: {error}\n")
    print(result.model_dump_json(indent=2))
    if not result.complete:
        parser.exit(1, "Incomplete evaluation: errors or missing verdicts/rollouts; aggregate pass@k is unavailable.\n")


if __name__ == "__main__":
    main()
