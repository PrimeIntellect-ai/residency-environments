# The NetHack game image: the box the live game runs in.
#
# Everything heavy lives here rather than in the environment package — the
# compiled NetHack fork, the skill layer, the wiki pages the game serves. The
# agent never runs in this image; the environment's tool server starts
# `nethack_toolset.game` here (or `nethack_toolset.skillhost`, for editable
# skills) and the agent reaches it only through that server.
#
# Build and push with scripts/nethack/push.sh, which assembles the build
# context: this Dockerfile, check_editable.py, and `nethack_toolset` from
# environments/nethack.

# The Python (3.12.14) and Debian (trixie, whose gcc builds the engine) that r8
# ran, pinned so a rebuild changes nothing the game sees.
FROM python:3.12.14-slim-trixie@sha256:f77ac9e44ae96ef2c90b8053ea08c31f8be030f824196b0ae4db6d462c84e51f

# Pins. Both are fetchable commits; bump them together with the image tag so a
# published tag always names exactly one build.
ARG ENGINE_REPO=https://github.com/liujonathan24/NetHack-engine.git
ARG ENGINE_REF=76d0b89
ARG HUB_REPO=https://github.com/liujonathan24/NetHack-hub.git
ARG HUB_REF=4e103b0

# cmake/bison/flex/libbz2 are the NetHack fork's build toolchain; git fetches the
# pins. They stay in the image because nothing in a sandbox rebuilds the engine,
# but removing them would cost a second stage for ~200 MB, which is not the
# constraint here.
RUN apt-get update -qq \
    && apt-get install --no-install-recommends -y \
        build-essential ca-certificates cmake bison flex libbz2-dev file git \
    && rm -rf /var/lib/apt/lists/*

# --- the engine (layer 1): compile libnethack.so + the game data ---
RUN git clone --filter=blob:none "${ENGINE_REPO}" /opt/nethack-engine \
    && cd /opt/nethack-engine \
    && git checkout --quiet "${ENGINE_REF}" \
    && git submodule update --init --recursive --depth 1 third_party/NetHack \
    && JOBS="$(nproc)" bash nethack_core/build_engine.sh \
    && rm -rf /opt/nethack-engine/.git

ENV NLE_LIB_PATH=/opt/nethack-engine/third_party/NetHack/src/build/libnethack.so

# --- the skill layer (layer 2), from the development repo ---
# Only the game half is taken: the skills, the observation rendering, the
# journal, the wiki index, and the environment module they are dispatched
# through. The Hub's own verifiers env is not used here — the taskset in
# environments/nethack is — so verifiers is not installed: the Hub's
# `nethack_harness.vf_compat` stands in for the little of it the game runs.
# `vendor/` holds the NetPlay skills NetCore is built from; the harness puts it
# on sys.path from next to `nethack_harness`.
RUN git clone --filter=blob:none "${HUB_REPO}" /tmp/hub \
    && cd /tmp/hub \
    && git checkout --quiet "${HUB_REF}" \
    && mkdir -p /opt/nethack-hub \
    && cp -a environments/nethack/nethack_harness environments/nethack/nethack.py environments/nethack/harness_overlay.py /opt/nethack-hub/ \
    && cp -a environments/nethack/wiki /opt/nethack-hub/wiki \
    && cp -a environments/nethack/vendor /opt/nethack-hub/vendor \
    && rm -rf /tmp/hub

# Exactly what r8 resolved (its `pip freeze`), so dropping verifiers and datasets
# moves no version the game runs on. gymnasium is the vendored NetPlay agent's
# import; pillow is only for the IMG_TTY observation variant.
RUN pip install --no-cache-dir \
        "numpy==2.5.3" \
        "gymnasium==1.3.0" \
        "cloudpickle==3.1.2" \
        "farama-notifications==0.0.6" \
        "typing_extensions==4.16.0" \
        "pillow==12.3.0"

# --- CodeHack (r12): the second fixed skill library ---
# The fork the Hub's `nethack_harness.tools.codehack_true` adapts, with its
# dependencies pinned; the game's own numpy/gymnasium/pillow stay as resolved
# above (constraints file).
RUN pip freeze > /tmp/game-constraints.txt \
    && pip install --no-cache-dir -c /tmp/game-constraints.txt \
        "networkx==3.7" "scipy==1.18.1" "inflect==7.5.0" "typeguard==4.6.0" "more-itertools==11.1.0" \
    && pip install --no-cache-dir --no-deps \
        "codehack @ https://github.com/liujonathan24/codehack/archive/350f82d635cdf8f70f88c07a3fe3c85d99f11e5e.tar.gz" \
    && rm /tmp/game-constraints.txt

# --- the sealed worker for editable skills (r10) ---
# `nethack_toolset.skillhost` runs the agent's skill files in a worker process as
# this user, which owns nothing in the image and belongs to no other group. The
# worker runs `python -I -S`, so it does not see site-packages: it gets its own
# copy of numpy, the same version, here, and its runtime is built into
# /opt/skillworker/lib below. Fixed mode never starts it.
RUN groupadd --gid 10001 skillworker \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /nonexistent \
        --shell /usr/sbin/nologin skillworker \
    && pip install --no-cache-dir --target /opt/skillworker/site "numpy==2.5.3" \
    && rm -rf /opt/skillworker/site/bin \
    && chmod -R u=rwX,go=rX /opt/skillworker

# --- the game process, from the same package the environment ships ---
COPY nethack_toolset /opt/nethack-play/nethack_toolset

ENV PYTHONPATH=/opt/nethack-engine:/opt/nethack-hub:/opt/nethack-play \
    PYTHONUNBUFFERED=1

RUN mkdir -p /workspace /var/lib/nethack
WORKDIR /workspace

# The engine, the skill dispatch and the replay scorer must all work in the
# built image, so a broken pin fails the build instead of every rollout. The
# image must not carry verifiers or datasets: the game runs without them.
RUN python -c "\
import importlib.util;\
assert importlib.util.find_spec('verifiers') is None, 'verifiers is installed';\
assert importlib.util.find_spec('datasets') is None, 'datasets is installed';\
import nethack_toolset.game;\
from nethack import load_environment;\
import nethack_harness.tools.netplay_true;\
from nethack_core import NetHackCoreEnv, observations;\
e = NetHackCoreEnv(task_name='NetHackScore-v0', max_episode_steps=100);\
e.seed(core=1, disp=1);\
obs, _ = e.reset();\
assert observations.shape(obs, character={'role': 'unknown'}).status['depth'] == 1;\
print('engine ok')"

# One real game through the tool server's protocol: start, then a skill call.
# The record it writes is removed, since the game expects to write the only one.
RUN D="$(python -c 'import nethack_toolset.game as g; print(g.SOURCE_DIGEST)')" \
    && printf '%s\n' \
        "{\"op\": \"start\", \"digest\": \"${D}\", \"seed\": 0, \"max_calls\": 2, \"env_args\": {\"variant\": \"BBOX_MIN\", \"map_detail\": \"full\", \"auto_dismiss\": false, \"skill_set\": \"np_core,request_map,search\", \"character\": \"Val-hum-neu-fem\", \"tune\": {\"reveal_map\": 1.0}, \"modify\": {}}}" \
        '{"op": "call", "skill": "search", "args": {"times": 1}}' \
    | python -m nethack_toolset.game \
    | python -c "\
import json, sys;\
replies = [json.loads(line) for line in sys.stdin];\
assert len(replies) == 2 and all(r['ok'] for r in replies) and replies[1]['actions'], replies;\
print('game ok')" \
    && rm -rf /var/lib/nethack/*

# The CodeHack set: its 77 skills, the key tool, the map and a search, and one
# skill call; nothing it publishes speaks of limits or of a way down.
RUN D="$(python -c 'import nethack_toolset.game as g; print(g.SOURCE_DIGEST)')" \
    && printf '%s\n' \
        "{\"op\": \"start\", \"digest\": \"${D}\", \"seed\": 0, \"max_calls\": 2, \"env_args\": {\"variant\": \"BBOX_MIN\", \"map_detail\": \"full\", \"auto_dismiss\": false, \"skill_set\": \"codehack,request_map,search\", \"character\": \"Val-hum-neu-fem\", \"tune\": {\"reveal_map\": 1.0}, \"modify\": {}}}" \
        '{"op": "call", "skill": "ch_explore", "args": {}}' \
    | python -m nethack_toolset.game \
    | python -c "\
import json, sys;\
from nethack_toolset import seedpack;\
replies = [json.loads(line) for line in sys.stdin];\
assert len(replies) == 2 and all(r['ok'] for r in replies) and replies[1]['actions'], replies;\
skills = replies[0]['skills'];\
assert len(skills) == 80 and sum(n.startswith('ch_') for n in skills) == 77, sorted(skills);\
assert {'np_press_key', 'request_map', 'search'} <= set(skills);\
texts = [f'{n} {s[\"description\"]}' for n, s in skills.items() if n.startswith('ch_')];\
hits = [t for t in texts if seedpack.LIMIT_WORDS.search(t) or seedpack._DESCEND.search(t)];\
assert not hits, hits;\
print('codehack ok')" \
    && rm -rf /var/lib/nethack/*

# --- editable skills (r10): seal the image from the worker ---
# The game process is root and reads everything; the worker (uid 10001) must not
# read the engine and its .so, the Hub, this package or the record. Its runtime
# (the `skillworker` package and the pure-Python tables NetPlay imports) is copied
# out to /opt/skillworker/lib by the game's own `prepare_sandbox`, so a game
# start finds it built. Where anyone may write (/tmp, /dev/shm and the like), the
# worker gets an empty tmpfs of its own at every run, so what a run writes there
# is gone with it.
RUN chmod 700 /opt/nethack-engine /opt/nethack-hub /opt/nethack-play /var/lib/nethack \
    && python -c "from nethack_toolset import skillhost; print('worker runtime', skillhost.prepare_sandbox())"

# The integrity probes as the worker user, and one seeded skill run end to end
# through `nethack_toolset.skillhost`'s own ops; see check_editable.py. What it
# leaves (the record, the stored skill files, the engine's scratch) is removed.
COPY check_editable.py /opt/check_editable.py
RUN python /opt/check_editable.py \
    && rm -rf /opt/check_editable.py /var/lib/nethack/* /var/lib/nethack-skills /tmp/nethack_hackdir_*

CMD ["/bin/bash"]
