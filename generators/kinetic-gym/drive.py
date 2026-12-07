"""Run one Workshop build, resuming from its Architect workspace when the per-run deadline (at most 4 h) expires.

Usage: python generators/kinetic-gym/drive.py CONFIG.toml [--stages N]
Spending carries over between stages, so budget_usd caps the whole build. Billable; pairs with kinetic-remote.
"""

import argparse
import json
import subprocess
import tomllib
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("config", type=Path)
parser.add_argument("--stages", type=int, default=2)
args = parser.parse_args()
settings = tomllib.loads(args.config.read_text())
output, budget = Path(settings["output_dir"]), settings["budget_usd"]
spent, resume = 0.0, None
for stage in range(1, args.stages + 1):
    before = set(output.glob("*"))
    argv = ["kinetic-workshop", "@", str(args.config)]
    if resume is not None:
        # Numeric CLI overrides fail strict validation; a TOML layer keeps their types.
        override = output / f"resume-stage-{stage}.toml"
        override.write_text(f'resume_from = "{resume}"\nspent_usd = {spent}\n')
        argv += ["@", str(override)]
    argv.append("--execute")
    print(f"[drive] stage {stage}: {' '.join(argv)}", flush=True)
    code = subprocess.run(argv, check=False).returncode
    runs = [path for path in set(output.glob("*")) - before if path.is_dir()]
    if len(runs) != 1:
        raise SystemExit(f"[drive] stage {stage} exited {code} without exactly one new run directory: {runs}")
    run = runs[0]
    status = json.loads((run / "run.json").read_text())["status"]
    spent = json.loads((run / "usage.json").read_text())["accounted_usd"]
    print(
        f"[drive] stage {stage}: exit {code}, {run}, status {status}, spent ${spent:.2f} of ${budget:.2f}", flush=True
    )
    if status != "timed_out" or spent >= 0.9 * budget or not (run / "architect-workspace.tar").exists():
        break
    resume = run
