#!/bin/sh
# Entry point of a task image: grade.sh WORKSPACE RESULT_JSON.
# It runs the grader on the workspace and writes the result as JSON.
set -eu
WS="$1"; OUT="$2"; B=/opt/lean-bump
sysctl -w fs.file-max=4194304 >/dev/null 2>&1 || true
TMP=/var/tmp/lean-bump-grade; rm -rf "$TMP"; mkdir -p "$TMP"
TC="$(cat "$B/toolchain")"
PATH="$TC:$PATH" python3 "$B/grade_project.py" grade \
  --ref "$B/ref" --checker "$B/checker" --toolchain "$TC" \
  --start "$B/start" --workspace "$WS" --targets "$B/targets.json" \
  --time-limit 1600 --grade-limit 600 --tmpdir "$TMP" --sandbox --lake-flags="$(cat "$B/flags")" --nanoda "$B/nanoda" > "$OUT"
rm -rf "$TMP"
