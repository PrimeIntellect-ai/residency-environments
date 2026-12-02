#!/usr/bin/env python3
"""Turns one upgrade commit of a local project into a task.
It builds the start state and the list of targets, and checks the reference with the grader."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from preapply import git, preapply

BUILD_LIMIT = 45 * 60
PROJECT_FILES = ("lakefile.toml", "lakefile.lean", "lake-manifest.json", "lean-toolchain")


class Failed(Exception):
    pass


def sh(cmd, log, cwd=None, env=None, timeout=None):
    t = time.time()
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc, out, err = 124, e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else e.stdout or "", ""
    Path(log).write_text(out + err)
    return rc, out, time.time() - t


def offline(text):
    pattern = ("resolve host", "Network is unreachable", "Temporary failure in name resolution")
    return any(p in text for p in pattern)


def toolchain(work, task, toolchain_name, steps):
    version = toolchain_name.split(":")[-1]
    tc_dir = Path.home() / ".elan/toolchains" / f"leanprover--lean4---{version}"
    if not tc_dir.is_dir():
        for attempt in range(3):
            rc, _, secs = sh(["elan", "toolchain", "install", toolchain_name], task / "elan.log")
            if rc == 0 or not offline((task / "elan.log").read_text()):
                break
            time.sleep(20)
        steps["toolchain"] = {"rc": rc, "seconds": round(secs), "attempts": attempt + 1}
        if rc != 0:
            raise Failed("toolchain_install_failed")
    tc_bin = tc_dir / "bin"
    env = {**os.environ, "PATH": f"{tc_bin}:{os.environ['PATH']}"}
    checker = work / "checkers" / version
    if not (checker / ".lake/build/bin/lean-verify").exists():
        shutil.rmtree(checker, ignore_errors=True)
        shutil.copytree(work / "checker", checker, ignore=shutil.ignore_patterns(".lake"))
        (checker / "lean-toolchain").write_text(toolchain_name + "\n")
        log = work / "checkers" / f"{version}.log"
        rc, _, secs = sh(["lake", "build"], log, cwd=checker, env=env, timeout=1800)
        steps["checker"] = {"exit": rc, "seconds": round(secs)}
        if rc != 0:
            raise Failed("checker_build_failed")
    return tc_bin, checker, env


def checkout(repo, rev, dest):
    dest.mkdir()
    archive = subprocess.run(["git", "-C", str(repo), "archive", rev], capture_output=True)
    if archive.returncode != 0 or not archive.stdout:
        raise Failed("archive_failed")
    subprocess.run(["tar", "-x", "-C", str(dest)], input=archive.stdout, check=True)


def make_states(repo, parent, commit, task, steps):
    checkout(repo, commit, task / "ref")
    start = task / "start"
    checkout(repo, parent, start)
    for name in PROJECT_FILES:
        show = subprocess.run(["git", "-C", str(repo), "show", f"{commit}:{name}"], capture_output=True)
        if show.returncode == 0:
            (start / name).write_bytes(show.stdout)
        else:
            (start / name).unlink(missing_ok=True)
    steps["preapply"] = preapply(repo, parent, commit, start)


def build_task(a, repo, work, task, rec):
    steps = rec["steps"]
    commit, parent = rec["commit"], rec["parent"]
    rec["touched"] = [
        p for p in git(repo, "diff", "--name-only", "-z", parent, commit).split("\0") if p.endswith(".lean")
    ]
    toolchain_name = git(repo, "show", f"{commit}:lean-toolchain").strip()
    tc_bin, checker, env = toolchain(work, task, toolchain_name, steps)
    make_states(repo, parent, commit, task, steps)

    ref, targets = task / "ref", task / "targets.json"
    rc, _, _ = sh(["lake", "exe", "cache", "get"], task / "cache.log", cwd=ref, env=env)
    if rc != 0 and offline((task / "cache.log").read_text()):
        raise Failed("network_unavailable")
    build = ["lake", "build", *a.flags.split()]
    rc, _, secs = sh(build, task / "ref_build.log", cwd=ref, env=env, timeout=BUILD_LIMIT)
    steps["ref"] = {"exit": rc, "seconds": round(secs)}
    if rc != 0:
        raise Failed("reference_build_timeout" if rc == 124 else "reference_build_failed")

    grader = [sys.executable, str(Path(a.grader).resolve())]
    common = ["--ref", str(ref), "--checker", str(checker), "--toolchain", str(tc_bin)]
    files = [p for p in rec["touched"] if (ref / p).is_file()]
    cmd = [*grader, "targets", *common, "--out", str(targets), *files]
    rc, _, secs = sh(cmd, task / "targets.log", env=env, timeout=3600)
    count = len(json.loads(targets.read_text())["targets"]) if rc == 0 and targets.exists() else 0
    steps["targets"] = {"exit": rc, "seconds": round(secs), "count": count}
    if rc != 0 or count == 0:
        raise Failed("no_targets" if rc == 0 else "targets_failed")
    if a.prepare_only:
        return

    (task / "tmp").mkdir(exist_ok=True)
    candidates = (work / "nanoda/target/release/nanoda_bin", Path("/usr/local/bin/nanoda"))
    nanoda = os.environ.get("GRADER_NANODA") or next((str(p) for p in candidates if p.is_file()), None)
    steps["second_kernel"] = nanoda or "skipped (no nanoda binary found)"
    rec["lake_flags"] = a.flags
    rewards = {}
    for who in ("ref", "start"):
        cmd = [*grader, "grade", *common, "--start", str(task / "start"), "--workspace", str(task / who)]
        cmd += ["--targets", str(targets), "--tmpdir", str(task / "tmp"), "--sandbox", f"--lake-flags={a.flags}"]
        cmd += ["--nanoda", nanoda] if nanoda else ["--no-second-kernel"]
        _, out, secs = sh(cmd, task / f"grade_{who}.json", env=env, timeout=7200)
        try:
            result = json.loads(out)
            if result.get("error"):
                raise ValueError(result["error"])
            rewards[who] = result["reward"]
            steps[f"grade_{who}"] = {"reward": rewards[who], "metrics": result.get("metrics"), "seconds": round(secs)}
        except (ValueError, KeyError):
            steps[f"grade_{who}"] = {"error": out[-300:], "seconds": round(secs)}
    if len(rewards) < 2:
        raise Failed("grader_error")
    if rewards["ref"] != 1:
        raise Failed("reference_fails_grader")
    if rewards["start"] != 0:
        raise Failed("start_state_passes_grader")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--work", default="work")
    ap.add_argument("--flags", default="--wfail --iofail", help="`lake build` flags of the project's CI")
    ap.add_argument(
        "--grader",
        default=str(Path(__file__).resolve().parents[1] / "grade_project.py"),
        help="grader bundle file (default: where the image build context puts it)",
    )
    ap.add_argument(
        "--prepare-only",
        action="store_true",
        help="stop after the reference build and targets (image builds: the task is already validated)",
    )
    a = ap.parse_args()

    repo, work = Path(a.repo).resolve(), Path(a.work).resolve()
    commit = git(repo, "rev-parse", "--verify", f"{a.commit}^{{commit}}").strip()
    parent = git(repo, "rev-parse", "--verify", f"{commit}^").strip() if commit else ""
    if not commit or not parent:
        sys.exit(f"commit {a.commit} or its parent not found in {repo}")
    tid = commit[:8]
    task = work / "tasks" / tid
    shutil.rmtree(task, ignore_errors=True)
    task.mkdir(parents=True)
    rec = {"task": tid, "project": repo.name, "commit": commit, "parent": parent, "steps": {}}
    try:
        build_task(a, repo, work, task, rec)
        rec["status"], rec["reason"] = "valid", None
    except Failed as e:
        rec["status"], rec["reason"] = "failed", str(e)
    (task / "task.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in ("task", "status", "reason")}))
    sys.exit(0 if rec["status"] == "valid" else 1)


if __name__ == "__main__":
    main()
