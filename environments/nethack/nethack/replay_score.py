"""Recompute a rollout's milestones by replaying its keystrokes.

Uploaded into the grader box and run there, so the reward is computed from the
recorded keystrokes on a machine the agent never touched. Keeping it in the
package rather than the image means the reward is reviewable in the diff and
cannot change without a change under `environments/`.

Reads `nethack_core` (the compiled engine) from the image; everything that
decides a number is here.

An explore attempt that resumed from a checkpoint is replayed from that
checkpoint: the engine resumes it (without its RNG blob, as the live game did)
and the record's keystrokes follow. The progress the checkpoint's lineage made
before it counts toward the attempt's maxima.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

# NetHack's own end-of-game codes (`enum game_end_types`, include/hack.h). The
# engine reports one in `info["how_done"]` when a game ends, which is the only
# trustworthy endgame signal: message text is written by the player, so
# engraving "ascended to demigod" in the dust and reading it back would
# otherwise forge a win.
PANICKED = 11
QUIT = 13
ESCAPED = 14
ASCENDED = 15

CARRIAGE_RETURN = 13
#: How many keystrokes the replay may spend draining NetHack's end-of-game
#: screens. The engine does not raise `done` until the whole chain has been keyed
#: through — six keystrokes past the confirmation for `#quit`, measured — and a
#: recorded game stops short of that. Draining cannot manufacture progress: a
#: carriage return either advances a screen or is an unknown command.
END_OF_GAME_DRAIN = 16

ACHIEVEMENTS = json.loads(Path(__file__).with_name("balrog_achievements.json").read_text())


def _achievement(prefix: str, level: int) -> float:
    """The table's value for a level, falling back to the nearest lower entry."""
    level = max(1, int(level))
    exact = ACHIEVEMENTS.get(f"{prefix}{level}")
    if exact is not None:
        return float(exact)
    reached = [
        int(match.group(1))
        for key in ACHIEVEMENTS
        if (match := re.fullmatch(re.escape(prefix) + r"(\d+)", key)) and int(match.group(1)) <= level
    ]
    return float(ACHIEVEMENTS[f"{prefix}{max(reached)}"]) if reached else 0.0


def balrog(max_dlvl: int, max_xl: int, ascended: bool) -> tuple[float, float]:
    """BALROG's NetHack progression as (max, min) over the two axes, in [0, 1].

    The published metric (Paglieri et al., ICLR 2025) is the max, which is what
    makes a number here comparable to their leaderboard — but it lets a run that
    only ever levelled up keep most of its score, so the min over the same two
    axes is reported beside it as the discriminator.
    """
    if ascended:
        won = float(ACHIEVEMENTS.get("You ascend t", 1.0))
        return won, won
    axes = (_achievement("Dlvl:", max_dlvl), _achievement("Xp:", max_xl))
    return min(1.0, max(axes)), min(1.0, min(axes))


def replay_keys(record_path: str, max_calls: int) -> tuple[list[int], int]:
    """The keystrokes of the first `max_calls` recorded turns, and how many that was.

    Truncating here is what makes the command budget bind. The game server also
    enforces it, but the agent is root in its own sandbox and can restart that
    server without a budget; the grader counts turns off the record instead.
    """
    keys: list[int] = []
    calls = 0
    for index, line in enumerate(Path(record_path).read_text().splitlines()):
        if not line.strip():
            continue
        actions = (json.loads(line).get("actions") or {}) if line.strip().startswith("{") else {}
        if not actions.get("recorded"):
            continue
        if not actions.get("replayable"):
            raise ValueError(f"{record_path}: turn {index} is recorded but not replayable")
        if calls >= max_calls:
            break
        calls += 1
        keys.extend(int(byte) for byte in actions.get("bytes") or ())
    return keys, calls


def _has_more(obs) -> bool:
    """The game server's test for a pending --More--, character for character.

    The top three rows are joined, because a long first message wraps and splits
    the marker across rows (the Archeologist's welcome line does).
    """
    return b"--More--" in b"".join(bytes(int(c) for c in row) for row in obs.tty_chars[:3])


def drain_intro(env, obs):
    """Acknowledge the start-of-game --More-- screens the game server acknowledged.

    The server presses Enter while a --More-- is showing, up to ten times, before
    the first recorded turn (`setup_state` in NetHack-hub), so those keystrokes are
    not in the record. On a full or new moon, or on Friday the 13th, the welcome
    line pages, and a replay that skipped this would spend the first recorded
    keystrokes on the intro instead. Since engine 953b2cd the game's clock is fixed
    (a first-quarter moon, not Friday the 13th), so this is for older images.
    """
    for _ in range(10):
        if not _has_more(obs):
            break
        obs, _, term, trunc, _ = env.step(CARRIAGE_RETURN)
        if term or trunc:
            break
    return obs


def resume(env, checkpoint_path: str):
    """Resume `env` from an engine checkpoint without its RNG blob: the random stream
    restarts from the game's seed, as it did in the live game (`explore_checkpoints.resume`)."""
    data = json.loads(Path(checkpoint_path).read_text())
    data.pop("rng", None)
    with tempfile.TemporaryDirectory() as tmp:
        stripped = Path(tmp) / "checkpoint.json"
        stripped.write_text(json.dumps(data))
        obs = env.underlying.resume(stripped)
    env._last_observation = obs
    return obs


def score(
    record_path: str,
    seed: int,
    max_calls: int,
    game: dict | None = None,
    checkpoint: str | None = None,
    lineage: dict | None = None,
) -> dict:
    """Replay a record. `game` is the character and knobs the live game started with;
    `checkpoint` the engine checkpoint an explore attempt resumed from, and `lineage`
    the best `max_dlvl` and `max_xl` its lineage reached before it."""
    from nethack_core import NetHackCoreEnv, observations

    game = game or {}
    lineage = lineage or {}
    env = NetHackCoreEnv(
        task_name="NetHackScore-v0",
        max_episode_steps=100_000,
        tune=game.get("tune") or None,
        modify=game.get("modify") or None,
    )
    env.seed(core=seed, disp=seed)
    obs, _ = env.reset(character=game.get("character"))
    obs = resume(env, checkpoint) if checkpoint else drain_intro(env, obs)

    keys, calls = replay_keys(record_path, max_calls)
    # The last frame the hero was still in the game. A game does not end on one
    # frame: NetHack paints several post-mortem screens before the engine raises
    # `done`, and they read back as turn 0, so "the frame before the terminal
    # one" is still blank. A live frame always reports a nonzero turn counter.
    live = observations.shape(obs, character={"role": "unknown"}).status
    max_dlvl = max(1, int(lineage.get("max_dlvl") or 1))
    max_xl = max(1, int(lineage.get("max_xl") or 1))
    how_done, game_over = None, False
    if checkpoint:
        # The resumed frame is a live frame of this attempt's game.
        max_dlvl = max(max_dlvl, int(live.get("depth") or 1))
        max_xl = max(max_xl, int(live.get("experience_level") or 1))

    def observe(frame) -> None:
        nonlocal live, max_dlvl, max_xl
        status = observations.shape(frame, character={"role": "unknown"}).status
        if not int(status.get("time") or 0):
            return
        live = status
        max_dlvl = max(max_dlvl, int(status.get("depth") or 1))
        max_xl = max(max_xl, int(status.get("experience_level") or 1))

    truncated = False
    for key in keys:
        obs, _, term, trunc, info = env.step(int(key))
        if term:
            how_done, game_over = info.get("how_done"), True
            break
        if trunc:
            # The engine's step cap, not an ending: the game did not finish, so
            # no end-of-game code exists and none is invented.
            truncated = True
            break
        observe(obs)

    drained = 0
    while not (game_over or truncated) and drained < END_OF_GAME_DRAIN:
        obs, _, term, trunc, info = env.step(CARRIAGE_RETURN)
        drained += 1
        if term:
            how_done, game_over = info.get("how_done"), True

    ascended = how_done == ASCENDED
    balrog_max, balrog_min = balrog(max_dlvl, max_xl, ascended)
    return {
        "seed": seed,
        "keystrokes": len(keys),
        "calls_graded": calls,
        "max_dlvl": max_dlvl,
        "max_XL": max_xl,
        "game_turns": int(live.get("time") or 0),
        "game_over": game_over,
        "step_cap_reached": truncated,
        "how_done": how_done,
        "ascended": ascended,
        # Leaving the dungeon without the Amulet is a legal way to end a game,
        # not a win, so it is reported apart from `ascended` rather than folded
        # in the way NetHack's own high-score table folds them together.
        "escaped": how_done == ESCAPED,
        "quit": how_done == QUIT,
        "died": how_done is not None and how_done < PANICKED,
        "balrog_max": balrog_max,
        "balrog_min": balrog_min,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--max-calls", required=True, type=int)
    parser.add_argument("--game", default="{}", help="JSON: character, tune and modify of the live game")
    parser.add_argument("--checkpoint", help="the engine checkpoint an explore attempt resumed from")
    parser.add_argument("--lineage", default="{}", help="JSON: max_dlvl and max_xl reached before the checkpoint")
    args = parser.parse_args(argv)
    result = score(
        args.record, args.seed, args.max_calls, json.loads(args.game), args.checkpoint, json.loads(args.lineage)
    )
    json.dump(result, sys.stdout)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
