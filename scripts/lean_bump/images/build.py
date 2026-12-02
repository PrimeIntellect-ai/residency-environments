#!/usr/bin/env python3
"""Builds the image of one task on Prime.
It gathers the files the Dockerfile needs and records the build id in builds.json."""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

LB = Path(__file__).resolve().parents[1]
ENV = LB.parents[1] / "environments/lean_bump"
DATASET = ENV / "lean_bump/data/final50.jsonl"
sys.path.insert(0, str(ENV))


def load_rows(path=DATASET):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return {row["task"]: row for row in rows}


def assemble(row, dest):
    from lean_bump.bundle import grader_bundle

    dest = Path(dest)
    ctx = dest / "ctx"
    skip = shutil.ignore_patterns("__pycache__", ".lake")
    shutil.copytree(LB / "tasks", ctx / "tasks", ignore=skip)
    shutil.copytree(LB / "checker", ctx / "work/checker", ignore=skip)
    (ctx / "images").mkdir()
    shutil.copy(LB / "images/grade.sh", ctx / "images/grade.sh")
    (ctx / "grade_project.py").write_bytes(grader_bundle())
    build_args = {
        "PROJECT": row["project"],
        "REPO": row["repo"],
        "COMMIT": row["commit"],
        "FLAGS": row["lake_flags"],
        "TASK": row["task"],
        "MATHLIB_OLD": row["mathlib_old"],
    }
    dockerfile = (LB / "images/Dockerfile").read_text()
    for key, value in build_args.items():
        line = f'ARG {key}="{value}"'
        dockerfile, count = re.subn(rf"^ARG {key}(=.*)?$", lambda _, line=line: line, dockerfile, flags=re.M)
        if count != 1:
            raise ValueError(f"the Dockerfile must declare ARG {key} exactly once")
    (dest / "Dockerfile").write_text(dockerfile)
    return dest


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("task")
    ap.add_argument("--tag", help="image tag (default: the row's `image`)")
    ap.add_argument("--dry-run", action="store_true", help="assemble the context and stop")
    a = ap.parse_args()
    row = load_rows()[a.task]
    tag = a.tag or row["image"]
    ctx = assemble(row, tempfile.mkdtemp(prefix="lb-ctx-"))
    print("context:", ctx, "tag:", tag)
    if not a.dry_run:
        subprocess.run(["prime", "images", "push", tag, "--context", str(ctx)], check=True)


if __name__ == "__main__":
    main()
