#!/usr/bin/env bash
# Push the agent's box image to the Prime registry, public. Prime does not start
# boxes from a digest reference, so the digest is pinned here, in the Dockerfile,
# and the environment names this image by a tag that is never reused (as the game
# image is). Point AGENT_IMAGE in environments/nethack/nethack/taskset.py at the
# reference this prints. Needs prime >= 0.7.6.
#
#   scripts/nethack/agent/push.sh [tag]
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
DIGEST="$(sed -n 's/^FROM .*@sha256:\(.......\).*/\1/p' "${HERE}/Dockerfile")"
TAG="${1:-py3.12.14-slim-trixie-${DIGEST}}"
NAME="${NAME:-nethack-agent}"

prime images push "${NAME}:${TAG}" --context "${HERE}" --dockerfile "${HERE}/Dockerfile" --public
echo "pushed ${NAME}:${TAG}"
