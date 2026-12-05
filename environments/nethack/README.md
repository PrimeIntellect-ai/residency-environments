# NetHack

The agent plays the full game of NetHack on a compiled NetHack fork. Each task is one engine seed, which fixes the whole dungeon. The game runs in a sandbox of its own, and the agent reaches it only through MCP tools. The reward is BALROG progress, read off a replay of the game's keystroke record in a fresh box.

## Setup

```bash
uv pip install -e ./environments/nethack
prime login            # or set $PRIME_API_KEY
```

Needs verifiers 0.4.1 or later. The taskset passes `$PRIME_API_KEY` to the game's tool server at runtime; it is never written to a config.

## Run

```bash
uv run vf-run @ configs/nethack/eval.toml --model deepseek/deepseek-v4-flash
```

| Config       | What it runs                                                                   |
| ------------ | ------------------------------------------------------------------------------ |
| `smoke.toml` | one seed, two rollouts, a short budget                                         |
| `eval.toml`  | the standard eval: 64 seeds, one rollout each                                  |
| `easy.toml`  | an easier game (30% monster damage, 5x experience) on a cheap model            |
| `local.toml` | the agent's box and the game's box on local Docker, from a locally built image |

Don't set a turn cap. A game ends when the character dies or the call budget is spent.

## Task

The agent gets one game and a budget of `max_calls` skill calls (default 150). It is never told the budget.

By default the tools are the NetCore skills (`np_explore_level`, `np_move_to`, `np_melee_attack`, `np_kick`, `np_press_key`, `np_apply`, `np_rest`, `np_pray`), plus `search` and `observe`. A skill's reply shows the game status but not the map. `observe` shows the full map and takes no game time. Skill names, descriptions and argument schemas come from the running game. The agent gets no skill that goes down stairs. A call with an argument its skill does not take is refused.

A game ends on death, when the budget is spent, or at `agent_timeout`. If the model stops calling tools before that, the env answers "The game is still running. Continue playing." After three such answers in a row with no skill call, the rollout ends.

The prompt names the settings that differ from vanilla NetHack. By default the whole map is revealed.

## Reward

| Signal       | Weight | Meaning                                                                       |
| ------------ | ------ | ----------------------------------------------------------------------------- |
| `balrog_min` | 1.0    | BALROG progress as the min over dungeon depth and experience level, in [0, 1] |

BALROG (Paglieri et al., ICLR 2025) publishes the max over the two axes. The max lets a run that only levels up keep most of its score, so the reward uses the min. `balrog_max` is reported as a metric, for comparison with the BALROG leaderboard.

Scoring replays the keystroke record into a freshly seeded engine in a grader box with no network. Milestones come from the engine's end-of-game code, not from message text, so an engraved message cannot forge a win. The engine uses a fixed clock (daytime, first-quarter moon, never Friday the 13th), so a replay is the same game wherever it runs.

- A replay that fails scores 0, with `graded = 0` and a warning in the log.
- A grader sandbox failure is retried in a new box up to three times. After that the rollout errors and is dropped, not scored 0.

Metrics: `balrog_max`, `max_dlvl`, `max_XL`, `game_turns`, `keystrokes`, `calls_graded`, `game_over`, `ascended`, `died`, `escaped`, `quit`, `continuations`, `graded`, `replay_matches_live`. Each trace keeps the game's keystrokes in `trace.info["keystrokes"]`, so any rollout can be graded again from its trace.

## Sandboxing

| Box         | What runs there                                     | Network                                      |
| ----------- | --------------------------------------------------- | -------------------------------------------- |
| agent's box | the harness; nothing of the game                    | only the model endpoint and the game's tools |
| tool server | the MCP server and the rollout state (host process) | host                                         |
| game box    | the live game and its keystroke record              | none (sealed with `set_network` at start)    |
| grader box  | the replay, at scoring time                         | none                                         |

The agent cannot reach the game process, its source or its record. Only the tool server writes the rollout state, and the record reaches the grader through that state.

## Options

| Field             | Default                           | Description                                                                  |
| ----------------- | --------------------------------- | ---------------------------------------------------------------------------- |
| `num_seeds`       | `64`                              | Number of tasks (one seed each).                                             |
| `seed_base`       | `0`                               | First seed.                                                                  |
| `max_calls`       | `150`                             | Skill-call budget per game.                                                  |
| `agent_timeout`   | `3600`                            | Seconds per game; `None` for no limit.                                       |
| `character`       | `"Val-hum-neu-fem"`               | Role-race-alignment-gender; `None` for random.                               |
| `tune`            | `{"reveal_map": 1.0}`             | Engine settings; the default removes fog of war.                             |
| `modify`          | `{}`                              | Starting-state changes: `hp`, `max_hp`, `gold`, `xp_level`, `hunger`.        |
| `skill_set`       | `"np_core,request_map,search"`    | The skills the game publishes. Keep `request_map`: it is `observe`.          |
| `skill_library`   | `"netcore"`                       | `netcore`, or `codehack` for CodeHack's 77 `ch_*` skills. Fixed skills only. |
| `env_args`        | BBOX_MIN, full map detail         | Other NetHack-Hub `load_environment` arguments.                              |
| `editable_skills` | `false`                           | See [Editable skills](#editable-skills).                                     |
| `mode`            | `"single"`                        | `single`, or `explore` (see [Explore mode](#explore-mode)).                  |
| `task.game.box`   | Prime, pinned image, 2 CPU / 4 GB | The game box config; the grader box uses the same one.                       |

`character`, `tune` and `modify` define the game, and the grader replays with the same values. For example, to play with fog of war and a random character:

```bash
uv run vf-run nethack --env.taskset.tune '{}' --env.taskset.character null ...
```

### Editable skills

With `editable_skills = true`, the model gets `bash`, `edit` and one game tool, `nethack_run`. The agent's box starts with the NetCore skills as Python files in `/workspace/skills`, which the model may read, edit and add to. `nethack_run(file, function="main", args={})` runs that function in the game box, in a worker process with no network and no access to the engine or the record. Each run is one skill call against `max_calls`. The final files are kept in `trace.info["skills"]`.

The model's `bash` and `edit` run as uid 10001 in network, PID and mount namespaces of their own. The agent's box and the game box both need root with `CAP_SYS_ADMIN`. Prime's boxes have it. verifiers' Docker runtime does not add it, so on local Docker use `--cap-add SYS_ADMIN`.

### Explore mode

With `mode = "explore"`, one rollout is one run of up to `attempts` attempts at the same seed. Each attempt is a full game with its own boxes and its own trace.

1. Attempt 0 plays from turn 1.
1. During play the game saves checkpoints: every `checkpoint_every` calls, on each new dungeon level and on each experience level gained.
1. After each attempt, the player's own model reads a leaderboard of the checkpoints and their outcomes. It picks a checkpoint and writes a short strategy note for the next player, or ends the run.
1. The next attempt resumes from that checkpoint, with fresh memory and the note in its prompt.

Each attempt's reward is the `balrog_min` of its own game, which includes the progress made before its checkpoint. `explore_run_score` (the best attempt) is a metric, not a reward. If an attempt errors, the ledger records it as stopped and the run goes on.

| Field              | Default   | Description                                                                                  |
| ------------------ | --------- | -------------------------------------------------------------------------------------------- |
| `attempts`         | `10`      | Most attempts per run. `max_calls` and `agent_timeout` apply to each.                        |
| `parallel`         | `1`       | Attempts played at once. Set `max_concurrent_agents` to at least this.                       |
| `checkpoint_every` | `20`      | Calls between periodic checkpoints.                                                          |
| `chooser`          | `"model"` | `model`, or the control arms `rule` and `blind`.                                             |
| `archive_dir`      | `None`    | Where checkpoints and `ledger.jsonl` go; else `$NETHACK_ARCHIVE_DIR`, else a temp directory. |

Explore mode uses fixed skills only.

## Harness

The default harness, `nethack`, is the `null` tool-calling loop with more retries: model calls retry 10 times, and a dropped tool-call gate request is retried. It works with every model. `codex` also works with gateway models, but Prime-hosted models (`Qwen/Qwen3.5-*`) never see its tools. The configs set `network_notice = false`, so the model sees only the task prompt.

## Game image

The game runs from `prime/jonathanliu/nethack-play`, pinned in `DEFAULT_IMAGE` in `nethack/taskset.py`. The image carries a copy of `nethack_toolset`, and the game refuses to start on a different copy, so a change to `nethack_toolset/game.py` or `skillhost.py` needs a new image. Build instructions and the image's history are in [`scripts/nethack/`](../../scripts/nethack).
