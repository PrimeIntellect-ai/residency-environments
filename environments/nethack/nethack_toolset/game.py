"""The live game, run in the game's own box: `python -m nethack_toolset.game`.

One process holds one game. It reads one JSON request per line on stdin and
writes one JSON reply per line on stdout; the tool server on the other end is
the only thing connected to it. Anything else the game prints goes to stderr.

Game logic is not reimplemented. `Game` wraps the validated environment from
NetHack-Hub (`nethack.load_environment`), whose `_apply_tool_call` /
`_render_obs_text` pair is the execution path every published NetHack result
was produced on. The Hub is only importable in the game image.

Every executed skill is appended to an NDJSON record carrying the raw keystroke
stream the engine consumed (`actions.bytes`). Each call's reply carries the
`actions` of the record lines it appended; scoring replays those keystrokes.

In explore mode the Hub saves checkpoints into `checkpoint_archive` as it plays
(`nethack_harness.explore_checkpoints`). Each call's reply names the ones that
call wrote, each packed as one tar the tool server reads out of the box; a game
started with `resume_tar` unpacks one and resumes from it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import tarfile
from functools import cached_property
from pathlib import Path

RECORD_DIR = "/var/lib/nethack"
RESUME_DIR = "/workspace/resume"

#: Identifies this file, so the game box can refuse a request from a different copy of it.
SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class Game:
    """One live game: a seeded engine, its published skills, and its command budget."""

    def __init__(self, *, seed: int, max_calls: int, env_args: dict, record_dir: str = RECORD_DIR) -> None:
        self.seed = seed
        self.max_calls = max_calls
        self.env_args = env_args
        self.record_dir = Path(record_dir)
        self.calls = 0
        self.recorded = 0
        self.packed = 0
        self.env = None
        self.state: dict = {}

    async def start(self, resume_tar: str | None = None) -> None:
        from nethack import load_environment

        self.record_dir.mkdir(parents=True, exist_ok=True)
        if resume_tar is not None:
            with tarfile.open(resume_tar) as tar:
                tar.extractall(RESUME_DIR, filter="data")
            self.env_args = {**self.env_args, "resume_checkpoint": RESUME_DIR}
        self.env = load_environment(
            # The game configuration (skill set, observation variant, character,
            # tune/modify knobs, ...) is whatever the taskset passed; the four
            # arguments below are fixed by how one process runs one game.
            **self.env_args,
            n_examples=1,
            seed=self.seed,
            # The tool dispatches the skill and returns its observation, which is
            # what `self_dispatch` means upstream; it also gates off the journal
            # and hint ladder that only the in-process harness loop rendered.
            self_dispatch=True,
            trace_dir=str(self.record_dir),
        )
        self.state = await self.env.setup_state({"task": {"seed": self.seed}, "info": {}})

    @cached_property
    def skills(self) -> dict[str, dict]:
        """The schemas of the skills this game publishes, as the game defines them."""
        from nethack_harness.tools.skills import registry

        published = set(getattr(self.env, "_allowed_skill_names", ()) or ())
        schemas = registry.all_schemas()
        return {name: schemas[name] for name in sorted(published) if name in schemas}

    @property
    def terminated(self) -> bool:
        return bool(self.state.get("terminated"))

    @property
    def calls_remaining(self) -> int | None:
        return max(0, self.max_calls - self.calls) if self.max_calls > 0 else None

    def observation(self) -> str:
        return self.env._render_obs_text(self.state)

    def status(self) -> dict:
        """What the agent can ask without spending a command.

        Deliberately does not include the reward scalars the game tracks: the
        reward comes from replaying the record, and publishing its shape here
        would tell the agent more about scoring than its prompt does.
        """
        return {
            "seed": self.seed,
            "calls_used": self.calls,
            "calls_remaining": self.calls_remaining,
            "terminated": self.terminated,
        }

    async def call(self, skill: str, args: dict) -> dict:
        """Execute one skill, or refuse it without touching the engine."""
        from nethack_harness.prompt.content import content_to_text

        if skill not in self.skills:
            return {"ok": False, "error": f"no such skill {skill!r}", "available": sorted(self.skills)}
        if self.terminated:
            return {"ok": False, "error": "the game is over", "terminated": True}
        if 0 < self.max_calls <= self.calls:
            return {
                "ok": False,
                "error": f"skill budget exhausted ({self.max_calls} calls)",
                "budget_exhausted": True,
            }
        # The turn's composed content is the observation with the skill's own
        # reply folded in — the whole answer for a skill that returns
        # information rather than moving the character.
        content = await self.env._apply_tool_call(self.state, skill, args)
        self.calls += 1
        return {
            "ok": True,
            "observation": content_to_text(content) if content else self.observation(),
            "calls_used": self.calls,
            "calls_remaining": self.calls_remaining,
            "terminated": self.terminated,
        }

    def resumed(self) -> dict | None:
        """The meta of the checkpoint this game resumed from, or None for a game from turn 1."""
        if "resume_checkpoint" not in self.env_args:
            return None
        return json.loads((Path(RESUME_DIR) / "meta.json").read_text())

    def new_checkpoints(self) -> list[dict]:
        """The checkpoints written since the last time this was asked: each one's meta and its tar."""
        auto = self.state.get("_auto_ck")
        if auto is None:
            return []
        fresh = auto.written[self.packed :]
        self.packed = len(auto.written)
        packed = []
        for checkpoint_id in fresh:
            directory = auto.archive / f"c{checkpoint_id}"
            path = auto.archive / f"c{checkpoint_id}.tar"
            with tarfile.open(path, "w") as tar:
                for name in ("checkpoint.json", "meta.json"):
                    tar.add(directory / name, arcname=name)
            packed.append({"meta": json.loads((directory / "meta.json").read_text()), "tar": str(path)})
        return packed

    def checkpoint_errors(self) -> list[str]:
        auto = self.state.get("_auto_ck")
        return list(auto.errors) if auto is not None else []

    def new_actions(self) -> list[dict]:
        """The `actions` of the record lines written since the last time this was asked."""
        records = list(self.record_dir.glob("*.ndjson"))
        if len(records) > 1:
            raise RuntimeError(f"expected one record in {self.record_dir}, found {len(records)}")
        lines = [line for line in records[0].read_text().splitlines() if line.strip()] if records else []
        fresh = lines[self.recorded :]
        self.recorded = len(lines)
        return [json.loads(line).get("actions") or {} for line in fresh]


async def handle(game: Game | None, request: dict) -> tuple[Game | None, dict]:
    op = request["op"]
    if op == "start":
        if request["digest"] != SOURCE_DIGEST:
            raise RuntimeError(
                "the game image carries a different nethack_toolset.game than the environment; "
                "rebuild it with scripts/nethack/push.sh and point DEFAULT_IMAGE at the new tag"
            )
        game = Game(seed=request["seed"], max_calls=request["max_calls"], env_args=request["env_args"])
        await game.start(resume_tar=request.get("resume_tar"))
        return game, {"ok": True, "skills": game.skills, "resumed": game.resumed()}
    if op == "observe":
        return game, {"ok": True, "observation": game.observation()}
    if op == "status":
        return game, {"ok": True, "status": game.status()}
    if op == "call":
        reply = await game.call(request["skill"], request.get("args") or {})
        reply["actions"] = game.new_actions()
        reply["max_dlvl"] = int(game.state.get("max_dlvl_reached") or 1)
        reply["checkpoints"] = game.new_checkpoints()
        reply["checkpoint_errors"] = game.checkpoint_errors()
        return game, reply
    return game, {"ok": False, "error": f"unknown op {op!r}"}


async def serve(replies) -> None:
    loop = asyncio.get_running_loop()
    game = None
    while line := await loop.run_in_executor(None, sys.stdin.readline):
        try:
            game, reply = await handle(game, json.loads(line))
        except Exception as exc:
            # One bad request must not take the game down with it: the tool
            # server gets the error back and the game keeps its state.
            reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        replies.write(json.dumps(reply) + "\n")
        replies.flush()


def main() -> None:
    # Replies get the real stdout; everything else written to it, by Python or
    # by the engine's C code, is sent to stderr instead.
    replies = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    asyncio.run(serve(replies))


if __name__ == "__main__":
    main()
