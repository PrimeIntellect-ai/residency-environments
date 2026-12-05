#!/usr/bin/env bash
# Build the NetHack game image, push it to the Prime registry, and make it
# public so any Prime user can run the environment. Needs prime >= 0.7.6.
#
#   scripts/nethack/push.sh [tag]
#
# PRIVATE=1 keeps the image private to your account or team; SKIP_PUSH=1 only
# builds it locally.
#
# The pins are the ARG defaults in the Dockerfile: `prime images push` builds
# remotely and takes no build arguments, so the Dockerfile is the one place they
# are set. The default tag names both pins and a revision; bump REVISION whenever
# environments/nethack/nethack_toolset changes, since the image carries a copy of
# it and the tool server refuses to start against a different one. Point
# DEFAULT_IMAGE (fixed skills; its game.py) or DEFAULT_EDITABLE_IMAGE (editable
# skills; skillhost and its files) in environments/nethack/nethack/taskset.py at
# the reference this prints.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "${HERE}/../.." && pwd)"
pin() { sed -n "s/^ARG $1=//p" "${HERE}/Dockerfile"; }
ENGINE_REF="$(pin ENGINE_REF)"
HUB_REF="$(pin HUB_REF)"
REVISION="${REVISION:-r15}"
NAME="${NAME:-nethack-play}"
TAG="${1:-engine-${ENGINE_REF}-hub-${HUB_REF}-${REVISION}}"

# Nothing the playing model can receive with editable skills may speak of limits
# on play; the image's own check scans the seed tree and live results.
python3 "${HERE}/scan_model_text.py"

# The build context is this Dockerfile and its editable-skills check, plus the
# tool server package, which lives with the environment because the host imports
# it too.
CONTEXT="$(mktemp -d)"
trap 'rm -rf "${CONTEXT}"' EXIT
cp "${HERE}/Dockerfile" "${HERE}/check_editable.py" "${CONTEXT}/"
rsync -a --exclude __pycache__ "${ROOT}/environments/nethack/nethack_toolset" "${CONTEXT}/"

# The remote build is slow to fail, so a local build runs first as a preflight: a
# bad pin or a failing engine smoke check surfaces here in seconds. Set
# SKIP_LOCAL_BUILD=1 to skip it.
if [ -z "${SKIP_LOCAL_BUILD:-}" ]; then
    docker build --platform linux/amd64 -t "${NAME}:${TAG}" "${CONTEXT}"
fi

if [ -n "${SKIP_PUSH:-}" ]; then
    echo "built ${NAME}:${TAG} (not pushed)"
    exit 0
fi

PUBLIC_FLAG="--public"
if [ -n "${PRIVATE:-}" ]; then PUBLIC_FLAG=""; fi
# shellcheck disable=SC2086  # an empty flag must vanish, not become ""
prime images push "${NAME}:${TAG}" --context "${CONTEXT}" --dockerfile "${CONTEXT}/Dockerfile" ${PUBLIC_FLAG}
echo "pushed ${NAME}:${TAG}${PRIVATE:+ (private)}"
