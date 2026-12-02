#!/usr/bin/env python3
"""Checks task images with the current grader, one sandbox per task.
The reference solution must score 1, the start state must score 0, and no newer git history may be readable."""

import argparse
import base64
import json
import os
import re
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from build import DATASET, LB, load_rows

EXPECTED = {
    "harden_exit": "0",
    "leak": "no",
    "start_readable": "no",
    "checker_readable": "no",
    "grader_readable": "no",
    "grade_sh_readable": "no",
    "opt_listable": "no",
    "packages_readable": "yes",
    "lake_ok": "yes",
    "workspace_writable": "yes",
    "build_tree_visible": "no",
    "git_commits": "0",
    "mathlib_refs": "0",
    "mathlib_all_eq_head": "yes",
    "agent_git_log": "yes",
    "hidden_commits": "0",
}

SCRIPT = r"""
B=/opt/lean-bump; M=$B/packages/mathlib; OLD="__OLD__"
base64 -d > $B/grade_project.py <<'B64'
__B64__
B64
chmod 700 $B/grade_project.py
echo "RESULT grader_sha $(sha256sum $B/grade_project.py | cut -c1-16)"
t0=$(date +%s)
(
export LEAN_BUMP_OLD="$OLD"
__HARDEN__
)
echo "RESULT harden_exit $?"
echo "RESULT harden_seconds $(( $(date +%s) - t0 ))"
rm -rf /tmp/ws; mkdir /tmp/ws; cp -a /workspace/. /tmp/ws/
(cd $B/ref && find . -name '*.lean' -not -path './.lake/*' | while read f; do cp "$f" "/tmp/ws/$f"; done)
$B/grade.sh /tmp/ws /tmp/g_ref.json; $B/grade.sh /workspace /tmp/g_start.json
python3 - <<'PY'
import json
for n in ("ref", "start"):
    g = json.load(open(f"/tmp/g_{n}.json")); s = g.get("steps", {}); m = g.get("metrics", {})
    print("RESULT", n, "reward", g.get("reward"))
    print("RESULT", n, "build_exit", s.get("build", {}).get("exit"))
    print("RESULT", n, "built", m.get("modules_built"), "of", m.get("modules_total"),
          "proved", m.get("targets_proved"), "of", m.get("targets_total"))
    r = list((g.get("failed_targets") or {}).values())
    print("RESULT", n, "reason", (r[0] if r else "").replace(chr(10), " ")[:70])
PY
result() { key=$1; shift; if "$@" >/dev/null 2>&1; then echo "RESULT $key yes"; else echo "RESULT $key no"; fi; }
result leak su agent -c 'ls /opt/lean-bump/ref'
result start_readable su agent -c 'ls /opt/lean-bump/start'
result checker_readable su agent -c 'ls /opt/lean-bump/checker'
result grader_readable su agent -c 'cat /opt/lean-bump/grade_project.py'
result grade_sh_readable su agent -c 'cat /opt/lean-bump/grade.sh'
result opt_listable su agent -c 'ls /opt/lean-bump'
result packages_readable su agent -c 'ls /opt/lean-bump/packages/mathlib/Mathlib'
result lake_ok su agent -c 'cd /workspace && lake --version'
result workspace_writable su agent -c 'touch /workspace/.w && rm -f /workspace/.w'
result build_tree_visible su agent -c 'ls /opt/lb'
echo "RESULT git_commits $(su agent -c 'cd /workspace && git -c safe.directory=/workspace rev-list --all 2>/dev/null | wc -l')"
echo "RESULT mathlib_head $(git -C $M rev-parse HEAD | cut -c1-10)"
echo "RESULT mathlib_refs $(git -C $M for-each-ref | wc -l)"
hidden=0
for p in $B/packages/*; do
  [ -d $p/.git ] || continue
  g() { git -c safe.directory='*' -C $p "$@"; }
  c=$(g cat-file --batch-all-objects --batch-check='%(objecttype)' 2>/dev/null | grep -c '^commit$')
  o=
  t=$(g log -1 --format=%ct "$OLD^{commit}" 2>/dev/null) &&
    [ "$t" -le "$(g log -1 --format=%ct HEAD)" ] && o=$OLD
  r=$(g rev-list --count HEAD $o); [ "$c" -gt "$r" ] && hidden=$((hidden + c - r))
done
echo "RESULT hidden_commits $hidden"
result mathlib_all_eq_head [ "$(git -C $M rev-list --all --count)" = "$(git -C $M rev-list HEAD --count)" ]
echo "RESULT mathlib_old_new_log $(git -C $M log --oneline $OLD..HEAD 2>/dev/null | wc -l)"
result agent_git_log su agent -c "git -C $M log -1"
result mathlib_old_blob su agent -c "git -C $M cat-file -e $OLD:Mathlib.lean"
CH=$(git -C $M diff --name-only --diff-filter=M $OLD HEAD 2>/dev/null | head -1)
result mathlib_old_changed_blob su agent -c "git -C $M cat-file -e $OLD:${CH:-Mathlib.lean}"
for p in $B/packages/*; do [ -d $p/.git ] && echo "$(basename $p) $(git -C $p for-each-ref | wc -l)"; done |
  awk '$2>0' | head -3 | sed 's/^/RESULT refs_left /'
"""


def prime(*args, timeout=3000):
    p = subprocess.Popen(
        ["prime", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True
    )
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, _ = p.communicate()
        out = (out or "") + "\nTIMEOUT"
    return out


def sandbox_script(row):
    from lean_bump.bundle import grader_bundle
    from lean_bump.sandbox import HARDEN

    return (
        SCRIPT.replace("__OLD__", row["mathlib_old"][:10])
        .replace("__B64__", base64.encodebytes(grader_bundle()).decode().strip())
        .replace("__HARDEN__", HARDEN)
    )


def judge(row, lines):
    got = {}
    for line in lines:
        words = line.split()[1:]
        n = 2 if words[0] in ("ref", "start") else 1
        got[" ".join(words[:n])] = " ".join(words[n:])
    why = []
    if not got.get("ref reward", "").startswith("1"):
        why.append(f"reference reward {got.get('ref reward', 'missing')}")
    if not got.get("start reward", "").startswith("0"):
        why.append(f"start reward {got.get('start reward', 'missing')}")
    if got.get("start build_exit", "") in ("", "0", "None"):
        why.append("the untouched start BUILDS (exit 0): not a real breakage, or it fails for another reason")
    for key, value in EXPECTED.items():
        if got.get(key) != value:
            why.append(f"{key} {got.get(key, 'missing')!r}, want {value!r}")
    if got.get("mathlib_head") != row["mathlib_new"][:10]:
        why.append(f"mathlib HEAD {got.get('mathlib_head')} is not the pinned {row['mathlib_new'][:10]}")
    if int(got.get("mathlib_old_new_log") or 0) < 1:
        why.append("git log OLD..HEAD is empty")
    why += [f"a dependency still has git refs: {x[:60]}" for x in lines if x.startswith("RESULT refs_left")][:1]
    return why


def run_once(row, image):
    script = sandbox_script(row)
    size = ["--cpu-cores", "4", "--memory-gb", "16", "--disk-size-gb", "40", "--timeout-minutes", "60"]
    out = prime("sandbox", "create", image, "--name", f"lb-val-{row['task']}", *size, "--yes")
    m = re.search(r"sandbox ([a-z0-9]{20,})", out)
    if not m:
        return None
    sid = m.group(1)
    try:
        out = ""
        for _ in range(12):
            out = prime("sandbox", "run", sid, "--timeout", "2400", "--", "bash", "-lc", script, timeout=2600)
            if "retry shortly" not in out and "unavailable" not in out[-300:]:
                break
            time.sleep(20)
        lines = [x for x in out.splitlines() if x.startswith("RESULT")]
    finally:
        prime("sandbox", "delete", sid, "--yes")
    if not any(x.startswith("RESULT ref reward") for x in lines):
        return None
    why = judge(row, lines)
    return {"task": row["task"], "ok": not why, "reasons": why, "lines": lines}


def run_one(row, prefix, tries=3):
    for attempt in range(tries):
        res = run_once(row, f"{prefix}/{row['image']}")
        if res is not None:
            return res
        time.sleep(90 * (attempt + 1))
    return {"task": row["task"], "ok": None, "infra": True, "reasons": ["platform trouble after retries"], "lines": []}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tasks", nargs="+")
    ap.add_argument("--parallel", type=int, default=4, help="sandboxes at once (at most 8)")
    ap.add_argument("--dataset", default=str(DATASET))
    ap.add_argument("--out", default=str(LB.parents[1] / "outputs/validation/validate.jsonl"))
    a = ap.parse_args()
    prefix = os.environ.get("LEAN_BUMP_IMAGE_PREFIX", "").rstrip("/")
    if not prefix:
        sys.exit("set LEAN_BUMP_IMAGE_PREFIX=prime/<user-or-team-id>")
    os.environ.setdefault("PRIME_DISABLE_VERSION_CHECK", "1")
    rows = load_rows(a.dataset)
    selected = [rows[t] for t in a.tasks]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=min(a.parallel, 8)) as pool, open(a.out, "a") as fh:
        for res in pool.map(lambda row: run_one(row, prefix), selected):
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            if res.get("infra"):
                status = "INFRA (rerun it)"
            else:
                status = "PASS" if res["ok"] else "FAIL " + "; ".join(res["reasons"])
            print(res["task"], status, flush=True)


if __name__ == "__main__":
    main()
