"""Record 1280x720 videos of chosen realtime evaluation episodes by replaying their logged actions in stepped time.

Usage: python scripts/kinetic-gym/replay.py RUN_DIR TASK_ID [TASK_ID ...] [--attempt N] [--output DIR] [--candidate DIR]
RUN_DIR is a vf-run output directory (traces.jsonl, configs/resolved/run.json). Billable: one Prime CPU sandbox.
--candidate points at a local copy when the run recorded another machine's path (kinetic-remote runs).
A replay is only trustworthy when its verdict matches the realtime one, so the summary reports both.
"""

import argparse
import asyncio
import json
from importlib.resources import files
from pathlib import Path

from kinetic_gym.qualify import candidate_files
from verifiers.v1.runtimes import PrimeConfig, provision_backend


def episodes(run_dir, task_ids, attempt):
    found = {}
    for line in (run_dir / "traces.jsonl").open():
        episode = json.loads(line)
        task = episode["task"]["data"]
        if task["id"] not in task_ids:
            continue
        found.setdefault(task["id"], []).append((task, episode["traces"][0]["info"].get("workshop_result") or {}))
    missing = set(task_ids) - set(found)
    if missing:
        raise SystemExit(f"Tasks not in {run_dir}: {sorted(missing)}")
    chosen = {}
    for task_id, attempts in found.items():
        task, result = attempts[attempt]
        if not result.get("actions"):
            raise SystemExit(f"{task_id} attempt {attempt} has no action log; it ran before actions were recorded")
        chosen[task_id] = (task, result)
    return chosen


async def record(run_dir, chosen, image, output, candidate=None):
    candidate = candidate or Path(next(iter(chosen.values()))[0]["candidate"])
    if not (candidate / "manifest.json").is_file():
        raise SystemExit(f"No candidate at {candidate}; pass --candidate with a local copy of the evaluated family")
    output.mkdir(parents=True, exist_ok=True)
    host = PrimeConfig(image=image, cpu=4, memory=8, workdir="/srv", idle_timeout=900, labels=["kinetic-gym", "replay"])
    summary = {}
    async with provision_backend(host, "kinetic-replay") as backend:
        sim = backend.bind()
        package = files("kinetic_gym")
        for name in ("family.py", "controller.py"):
            await sim.write(f"/srv/{name}", package.joinpath(name).read_bytes())
        for name, content in candidate_files(candidate).items():
            await sim.write(f"/opt/family/{name}", content)
        for task_id, (task, result) in chosen.items():
            await sim.write(f"/srv/{task_id}.json", json.dumps(result["actions"]).encode())
            argv = [
                "xvfb-run",
                "-a",
                "python",
                "/srv/family.py",
                "--candidate",
                "/opt/family",
                "--module",
                task["module"],
                "--level",
                str(task["level"]),
                "--seed",
                str(task["seed"]),
                "--actions",
                f"/srv/{task_id}.json",
                "--video",
                f"/srv/{task_id}.mp4",
            ]
            run = await sim.run(argv, {})
            if run.exit_code:
                summary[task_id] = {"error": (run.stderr or run.stdout)[-2000:]}
                continue
            replay = json.loads(run.stdout.strip().splitlines()[-1])
            (output / f"{task_id}.mp4").write_bytes(await sim.read(f"/srv/{task_id}.mp4", max_bytes=64 * 1024 * 1024))
            realtime = result.get("verdict") or {}
            summary[task_id] = {
                "realtime": {"success": realtime.get("success"), "reason": realtime.get("reason")},
                "replay": {"success": replay["verdict"]["success"], "reason": replay["verdict"]["reason"]},
                "verdicts_match": realtime == replay["verdict"],
                "video": str(output / f"{task_id}.mp4"),
            }
    (output / "replays.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("task_ids", nargs="+")
    parser.add_argument("--attempt", type=int, default=0, help="Which of a task's rollouts to replay (0-based)")
    parser.add_argument("--output", type=Path, help="Defaults to RUN_DIR/videos")
    parser.add_argument(
        "--candidate", type=Path, help="Local candidate directory; defaults to the one the run recorded"
    )
    args = parser.parse_args()
    resolved = json.loads((args.run_dir / "configs" / "resolved" / "run.json").read_text())
    image = resolved["env"]["taskset"]["image"]
    chosen = episodes(args.run_dir, set(args.task_ids), args.attempt)
    summary = asyncio.run(record(args.run_dir, chosen, image, args.output or args.run_dir / "videos", args.candidate))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
