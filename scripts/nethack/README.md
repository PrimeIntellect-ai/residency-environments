# scripts/nethack

Build files for the NetHack game image, the box the live game runs in, and for the agent's box image (`agent/`).

| Layer                                    | Source                                                                              | Role                                                        |
| ---------------------------------------- | ----------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| `libnethack.so` + `dat/`                 | [`NetHack-engine`](https://github.com/liujonathan24/NetHack-engine) at `ENGINE_REF` | the compiled NetHack fork                                   |
| `nethack_harness`, `nethack.py`, `wiki/` | [`NetHack-hub`](https://github.com/liujonathan24/NetHack-hub) at `HUB_REF`          | the skill layer, observation rendering, journal, wiki index |
| `codehack` (pip, `--no-deps`)            | [`liujonathan24/codehack`](https://github.com/liujonathan24/codehack) at `350f82d`  | the CodeHack skills (`skill_library = "codehack"`)          |
| `nethack_toolset/`                       | [`environments/nethack/`](../../environments/nethack)                               | `nethack_toolset.game`, the live game process               |
| `/opt/skillworker/`                      | numpy (pip `--target`) and the worker runtime `nethack_toolset` builds              | the sealed worker that runs editable skills, as uid 10001   |

The environment's tool server, which runs outside this image, starts `python -m nethack_toolset.game` here as a live process and forwards each tool call to it. With editable skills it starts `python -m nethack_toolset.skillhost` instead, which runs the agent's skill files in a worker process as the `skillworker` user (uid 10001), in a network namespace of its own. The image is sealed from that user: the engine, the Hub, `nethack_toolset` and the record directory are root's only (mode 700). Each run's worker has network, IPC and mount namespaces of its own, with an empty tmpfs on `/tmp`, `/var/tmp`, `/run/lock`, `/dev/shm` and `/dev/mqueue`, so nothing it writes outlives the run, and a seccomp filter that refuses new namespaces, mounts and the kernel keyring. The worker imports only its runtime and its own numpy from `/opt/skillworker`. The game process runs as root with CAP_SYS_ADMIN, which the worker's namespaces need; without it, `skillhost` refuses to start. Fixed mode reads everything as root and is unaffected. The game writes an append-only record of every keystroke the engine consumed, and each reply carries the lines it added. verifiers is not installed: the game never runs a verifiers rollout, and the Hub's `nethack_harness.vf_compat` stands in for what its env module needs at import. Scoring is not in the image — it is uploaded from `environments/nethack/` into a separate grader box.

Both upstream pins are fetchable commits and the tag names both plus a revision, so a tag identifies exactly one build. The Dockerfile ends in smoke checks that boot the engine, play one skill call through `nethack_toolset.game` with each skill library (the CodeHack game must publish its 80 skills, none of which may speak of limits or of a way down), and that fail if verifiers or datasets is installed, so a bad pin fails the build rather than every rollout. `check_editable.py` then checks the sealed layout, runs the integrity probes from inside a skill as the worker user, and plays one seeded skill through `nethack_toolset.skillhost`. A build step has no CAP_SYS_ADMIN, so there the check confirms that `skillhost` refuses to start without the namespaces, then runs the rest with only that seal left out; every game start checks the full seal again before it plays. Before building, `push.sh` runs `scan_model_text.py`, which fails if anything the model can receive with editable skills (the prompt, the `run` tool, results and refusals, the worker runtime, the seed files) speaks of limits on play; given a dump of the skills a game publishes (its start reply), it also scans them as the tool server lists them, for limit words and for a way down. `check_editable.py` scans the built seed tree and live results the same way.

## Licenses

The image is built from these sources. Each repository's license covers every revision, including the pinned ones.

| Part of the image                                                                                                                                                 | License                        | Where the terms are                                                                      |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------ | ---------------------------------------------------------------------------------------- |
| `libnethack.so` and the game data, built from the [NetHack fork](https://github.com/liujonathan24/NetHack) (a modified NLE 0.9.0 / NetHack 3.6.6)                 | NetHack General Public License | `LICENSE` in the fork; in the image under `/opt/nethack-engine/third_party/NetHack/src/` |
| `nethack_core`, `nethack_interface` from [NetHack-engine](https://github.com/liujonathan24/NetHack-engine)                                                        | Apache 2.0                     | `LICENSE` and `NOTICE` in NetHack-engine                                                 |
| `nethack_harness`, `nethack.py` from [NetHack-hub](https://github.com/liujonathan24/NetHack-hub)                                                                  | Apache 2.0                     | `LICENSE`, `NOTICE` and `THIRD_PARTY_NOTICES.md` in NetHack-hub                          |
| `vendor/netplay`, the [NetPlay](https://github.com/CommanderCero/NetPlay) skills NetCore is built from                                                            | MIT                            | `vendor/netplay/LICENSE`, also in the image                                              |
| `vendor/nle` and `vendor/nle_shim_data`, an NLE file and tables generated from NetHack                                                                            | NetHack General Public License | `THIRD_PARTY_NOTICES.md` in NetHack-hub                                                  |
| `wiki/snapshot.json`, extracts from 105 [NetHackWiki](https://nethackwiki.com) pages                                                                              | CC BY-SA 3.0                   | `THIRD_PARTY_NOTICES.md` in NetHack-hub                                                  |
| `codehack`, from [liujonathan24/codehack](https://github.com/liujonathan24/codehack), a fork of [BartekCupial/codehack](https://github.com/BartekCupial/codehack) | MIT                            | `LICENSE` in that repository                                                             |
| `nethack_toolset`, from this repository                                                                                                                           | Apache 2.0                     | `LICENSE` at the root of this repository                                                 |

`environments/nethack/nethack/balrog_achievements.json`, which the grader uses, is the progression table of [BALROG](https://github.com/balrog-ai/BALROG) (MIT).

## Build and push

```bash
scripts/nethack/push.sh
```

The script checks the model-facing text (`scan_model_text.py`), assembles the build context from the `Dockerfile`, `check_editable.py` and `environments/nethack/nethack_toolset`, builds for `linux/amd64` locally as a preflight, pushes to the Prime registry and makes the image public, so any Prime user can run the environment (needs `prime` >= 0.7.6). `PRIVATE=1` keeps it private; `SKIP_PUSH=1` only builds it locally, as `nethack-play:<tag>`. The engine and hub pins are the `ARG` defaults in the `Dockerfile`; Prime builds remotely and takes no build arguments, so change them there.

The image carries a copy of `nethack_toolset`, and the game refuses to start when the environment's `game` module differs from it (with editable skills, `skillhost` and the files it runs). After changing it, bump `REVISION`, push, and point `DEFAULT_IMAGE` (or, for editable skills, `DEFAULT_EDITABLE_IMAGE`) in `environments/nethack/nethack/taskset.py` at the reference the script prints.

## Image history

The environment uses r15, `engine-76d0b89-hub-4e103b0-r15`, for every mode.

- **r15** is r14 with the editable game process kept single-threaded, so the fork that seals the worker is safe.
- **r13–r14** pin the Hub at `4e103b0`, NetHack-hub main after the checkpoint pull request #63 merged (r13 pinned that pull request's head `f1ea920`, with the same game code). They add the checkpoint archive and resume that explore mode uses (`checkpoint_archive`, `resume_checkpoint`; a game without them is unchanged), and this package's `game` module reads the checkpoints out and resumes from one. Explore mode needs r13 or later.
- **r12** moves to `NetHack-engine@76d0b89` (NetHack fork `70784fa`), which renders the screen a terminal would show: a closed menu or text window is erased, both status rows are always drawn, and inventory letters start at `a`, as in NLE. With `reveal_map` on, the revealed map is also in the hero's memory, as after magic mapping: secret doors and corridors are open, and travel (`_`), the `<`/`>` cursor jumps, farlook and `#terrain` see the whole level. The Hub at `5aacf6a` drops its workarounds for stale screen text, starts each row of the printed map with its row number y (x is the column after it), and adds the CodeHack skill set (`liujonathan24/codehack` at `350f82d`). The engine also checkpoints and resumes a game exactly, and its `goto_depth` puts the hero on the stairs with his own view, which the environment does not use.
- **r11** is the first image with editable skills (`DEFAULT_EDITABLE_IMAGE`).

Keystroke records do not carry across these builds. A record made on r11 or earlier does not replay to the same game on r12 or later: the item letter an agent typed there names a different item now. A record made on an earlier r12 build can play differently where it travels or jumps the cursor, since the hero now remembers the whole level.

## The agent's image

`agent/` builds the agent's box: plain Python with nothing of the game, the game image's own base pinned by digest. Prime does not start boxes from a digest reference, so the digest is pinned in `agent/Dockerfile` and the environment names the image by a tag that is never reused. `scripts/nethack/agent/push.sh` pushes it public; point `AGENT_IMAGE` in `environments/nethack/nethack/taskset.py` at the reference it prints.
