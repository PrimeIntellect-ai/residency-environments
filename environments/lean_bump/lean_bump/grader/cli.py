"""The command line of the grader.
The grade command scores a submission. The targets command lists the theorems a task checks."""

import argparse
import json

from .grade import cmd_grade
from .targets import cmd_targets


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("targets", "grade"):
        p = sub.add_parser(name)
        p.add_argument("--ref", required=True)
        p.add_argument("--checker", required=True)
        p.add_argument("--toolchain", required=True)
        if name == "targets":
            p.add_argument("--out", required=True)
            p.add_argument("files", nargs="+")
            continue
        p.add_argument("--start", required=True)
        p.add_argument("--workspace", required=True)
        p.add_argument("--targets", required=True)
        p.add_argument("--lake-flags", default="--wfail --iofail")
        p.add_argument("--time-limit", type=int, default=3600, help="build limit, seconds")
        p.add_argument("--grade-limit", type=int, default=3600, help="total budget for export and replay, seconds")
        p.add_argument("--tmpdir", default=None)
        p.add_argument(
            "--strict-reads",
            action="store_true",
            help="bind only the toolchain, packages, checker and project instead of / read-only",
        )
        p.add_argument("--sandbox", action="store_true", help="accepted for task images; grading is always sandboxed")
        p.add_argument("--nanoda", default=None, help="nanoda binary: second kernel on every accepted module")
        p.add_argument("--no-second-kernel", action="store_true", help="skip the second kernel explicitly")
    a = ap.parse_args()
    if a.cmd == "targets":
        cmd_targets(a)
        return
    try:
        cmd_grade(a)
    except Exception as e:
        print(json.dumps({"reward": 0, "steps": {}, "error": f"{type(e).__name__}: {e}"[:500]}))


if __name__ == "__main__":
    main()
