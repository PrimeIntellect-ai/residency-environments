#!/usr/bin/env bash
# Run the easy NetHack eval on Prime and print a summary of the games.
#
#   scripts/nethack/run_easy.sh [extra eval args...]
#
# e.g. scripts/nethack/run_easy.sh --model openai/gpt-4.1-nano -n 20
#
# The game settings are in configs/nethack/easy.toml. Each run writes to
# outputs/nethack--<model>--<harness>--<id>/ (traces.jsonl holds every game) and is
# uploaded to the Prime dashboard; the link is printed at the end of the eval.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

uv pip install -q -e ./environments/nethack
uv run vf-run @ configs/nethack/easy.toml "$@"

RUN="$(ls -td outputs/nethack--* | head -1)"
echo
echo "run: $RUN"
uv run python - "$RUN" <<'EOF'
import json
import statistics
import sys
from pathlib import Path

rows = []
for line in (Path(sys.argv[1]) / "traces.jsonl").read_text().splitlines():
    for trace in json.loads(line)["traces"]:
        metrics = trace.get("metrics") or {}
        reward = (trace.get("rewards") or {}).get("balrog_min", {}).get("score", 0.0)
        rows.append({"seed": trace["task"]["data"]["seed"], "reward": reward, **metrics})

graded = [r for r in rows if r.get("graded")]
print(f"games: {len(rows)}   graded: {len(graded)}")
if not graded:
    sys.exit(0)

def stat(key):
    values = [float(r.get(key, 0.0)) for r in graded]
    return f"mean {statistics.mean(values):.3f}  median {statistics.median(values):.3f}  max {max(values):.3f}"

for key in ("reward", "balrog_max", "max_dlvl", "max_XL", "game_turns", "calls_graded"):
    print(f"{key:>13}: {stat(key)}")
died = sum(1 for r in graded if r.get("died"))
print(f"{'died':>13}: {died}/{len(graded)}")
print()
print(f"{'seed':>5} {'reward':>7} {'Dlvl':>5} {'XL':>4} {'turns':>6} {'calls':>6} {'died':>5}")
for r in sorted(graded, key=lambda r: r["seed"] if r["seed"] is not None else -1):
    print(f"{r['seed']!s:>5} {r['reward']:7.3f} {r.get('max_dlvl', 0):5.0f} {r.get('max_XL', 0):4.0f} "
          f"{r.get('game_turns', 0):6.0f} {r.get('calls_graded', 0):6.0f} {'yes' if r.get('died') else 'no':>5}")
EOF
