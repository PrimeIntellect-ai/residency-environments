"""Shell scripts that the taskset runs as root in a task sandbox.
They hide the grader and newer git history, and stop leftover agent processes."""

WORKDIR = "/workspace"
AGENT_USER = "agent"
REAP = (
    f"for i in 1 2 3; do su {AGENT_USER} -s /bin/sh -c 'kill -9 -1' >/dev/null 2>&1; sleep 1; "
    f'[ -z "$(ps -u {AGENT_USER} -o pid= 2>/dev/null)" ] && exit 0; done; exit 1'
)
HARDEN = r"""
B=/opt/lean-bump
chmod 711 "$B" 2>/dev/null
for f in grade.sh flags targets.json toolchain; do [ -e "$B/$f" ] && chmod 700 "$B/$f"; done
for p in "$B"/packages/*; do
  [ -d "$p/.git" ] || continue
  h=$(git -C "$p" rev-parse HEAD 2>/dev/null) || continue
  git -C "$p" update-ref --no-deref HEAD "$h" || continue
  rm -rf "$p/.git/refs/heads" "$p/.git/refs/remotes" "$p/.git/refs/tags" "$p/.git/packed-refs" \
         "$p/.git/FETCH_HEAD" "$p/.git/ORIG_HEAD" "$p/.git/logs"
  mkdir -p "$p/.git/refs/heads" "$p/.git/refs/tags"
  old=
  if [ -n "$LEAN_BUMP_OLD" ] &&
     t=$(GIT_NO_LAZY_FETCH=1 git -C "$p" log -1 --format=%ct "$LEAN_BUMP_OLD^{commit}" 2>/dev/null) &&
     [ "$t" -le "$(git -C "$p" log -1 --format=%ct "$h")" ]; then old=$LEAN_BUMP_OLD; fi
  new=$(mktemp -d) &&
    git -C "$p" rev-list --objects --missing=print HEAD $old >"$new/all" &&
    sed -n 's/^\([0-9a-f]\{40\}\).*/\1/p' "$new/all" >"$new/keep" &&
    git -C "$p" pack-objects --quiet "$new/pack" <"$new/keep" >/dev/null &&
    rm -rf "$p/.git/objects" && mkdir -p "$p/.git/objects/pack" "$p/.git/objects/info" &&
    mv "$new"/pack-* "$p/.git/objects/pack/" &&
    for k in "$p"/.git/objects/pack/pack-*.pack; do : >"${k%.pack}.promisor"; done &&
    chmod -R a+rX "$p/.git/objects" && rm -rf "$new" || failed=1
done
exit ${failed:-0}
"""
