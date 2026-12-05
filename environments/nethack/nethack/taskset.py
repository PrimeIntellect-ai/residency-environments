"""NetHack as a Verifiers v1 taskset.

The agent plays the full game — real NetHack on a compiled fork, not a gridworld
— through MCP tools. The tool server (`NetHackToolset`) runs outside the agent's
box and drives the game in a sandbox of its own, so the agent reaches the game
only through those tools. `NetHackEnv` resumes an agent that ends its turn while
the game is still running.

`mode = "explore"` runs checkpointed exploration (see `nethack.explore`): up to
`attempts` attempts at each game, each from a checkpoint a chooser picks. Each
attempt keeps its own reward; the run's best is reported as metrics.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import tarfile
import tempfile
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf
from nethack_toolset.toolset import NetHackData, NetHackState, NetHackToolset, NetHackToolsetConfig, seal, sealable
from pydantic import Field
from verifiers.v1.clients.base import build_async_openai
from verifiers.v1.runtimes import DockerConfig, PrimeConfig, provision_runtime
from verifiers.v1.types import Usage

from .explore import (
    BLIND_DIRECTIVE,
    CHOOSER_RETRIES,
    DIRECTIVE_BLOCK,
    RESUME_NOTE,
    Checkpoint,
    Choice,
    Ledger,
    Outcome,
    chooser_prompt,
    outcome_line,
    parse_choices,
)

logger = logging.getLogger(__name__)

#: The game's image (see scripts/nethack); it carries a copy of `nethack_toolset.game`.
DEFAULT_IMAGE = "prime/jonathanliu/nethack-play:engine-76d0b89-hub-4e103b0-r15"
#: The game's image with editable skills: it also carries `nethack_toolset.skillhost` and the
#: sealed worker that runs the agent's skill files. Taken in place of `DEFAULT_IMAGE` when
#: `editable_skills` is on.
DEFAULT_EDITABLE_IMAGE = "prime/jonathanliu/nethack-play:engine-76d0b89-hub-4e103b0-r15"
#: The agent's box: plain Python, pinned by digest in `scripts/nethack/agent/Dockerfile`.
AGENT_IMAGE = "prime/jonathanliu/nethack-agent:py3.12.14-slim-trixie-f77ac9e"
GRADER_RECORD = "/tmp/record.ndjson"
GRADER_CHECKPOINT = "/tmp/checkpoint.json"
GRADER_SCORER = "/tmp/replay_score.py"
GRADER_TABLE = "/tmp/balrog_achievements.json"

SCORER_SOURCE = Path(__file__).with_name("replay_score.py").read_bytes()
TABLE_SOURCE = Path(__file__).with_name("balrog_achievements.json").read_bytes()

#: Grades, keyed by trace id: `Env.slots()` hands the same Task instance to every
#: rollout of a task, so the trace is what distinguishes them.
GRADES: dict[str, "asyncio.Future[dict]"] = {}
GRADE_CACHE_KEEP = 8
#: Fresh grader boxes to try before a sandbox failure fails the rollout, and the
#: seconds to wait before the second (then twice that before the third).
GRADER_ATTEMPTS = 3
GRADER_BACKOFF = 10.0

PROMPT = """\
You are playing NetHack. Each game tool performs one action and returns the game \
state that follows it. Calling observe shows the current state without acting. Your \
goal is to beat NetHack by retrieving the Amulet of Yendor and sacrificing it on the \
Astral Plane.
"""

#: Added to the prompt when the skills are editable (`editable_skills`).
EDITABLE_SKILLS_PROMPT = """\
Your skills are Python files in /workspace/skills, starting with the NetCore library. \
You can read, edit and add skills with the bash and edit tools. The run tool executes \
one: run(file, function, args) calls function(game, **args) from that file next to the \
game and returns its result and the game state that follows.
"""

#: How each engine knob reads to the player. A multiplier knob whose phrase takes
#: `{x}` is shown with its value; one missing here falls back to its own name.
TUNE_PHRASES = {
    "dmg_to_player_scale": "monsters deal {x} their normal damage to you",
    "dmg_by_player_scale": "you deal {x} your normal damage",
    "player_hp_scale": "you gain {x} the normal hit points per level",
    "hp_regen_scale": "you regenerate hit points at {x} the normal rate",
    "hunger_rate_scale": "you get hungry at {x} the normal rate",
    "xp_gain_scale": "you gain experience at {x} the normal rate",
    "ongoing_spawn_scale": "new monsters appear at {x} the normal rate",
    "mob_spawn": "levels start with {x} the normal number of monsters",
    "monster_difficulty_scale": "monsters are {x} as difficult as normal",
    "monster_speed_scale": "monsters move at {x} their normal speed",
    "trap_density": "levels have {x} the normal number of traps",
    "locked_door": "doors are locked {x} as often as normal",
    "room_density": "levels have {x} the normal number of rooms",
    "room_size": "rooms are {x} their normal size",
    "corridor_connectivity": "corridors connect rooms {x} as densely as normal",
}
MODIFY_PHRASES = {
    "hp": "you start with {v} hit points",
    "max_hp": "your maximum hit points start at {v}",
    "gold": "you start with {v} gold",
    "hunger": "your starting nutrition is {v}",
}


def describe_game(game: dict) -> str:
    """The modifications a player should know about, in plain words, or ''."""
    tune = dict(game.get("tune") or {})
    notes = []
    if float(tune.pop("reveal_map", 0.0)) >= 1.0:
        notes.append("the whole map is revealed (there is no fog of war)")
    radius = float(tune.pop("vision_radius", 0.0))
    if radius > 0:
        notes.append(f"you see {radius:g} squares around you regardless of light")
    for knob, value in sorted(tune.items()):
        value = float(value)
        if value == 1.0:
            continue
        times = f"{value:g}x"
        notes.append(TUNE_PHRASES.get(knob, f"{knob} is {{x}} normal").format(x=times))
    for field, value in sorted((game.get("modify") or {}).items()):
        notes.append(MODIFY_PHRASES.get(field, f"your starting {field} is {{v}}").format(v=value))
    if not notes:
        return ""
    return "This game is modified: " + "; ".join(notes) + "."


#: Arguments the game server fixes for itself, or that the replay grader cannot
#: reproduce (a custom level or curriculum changes the game the record is
#: replayed into).
RESERVED_ENV_ARGS = {
    "seed",
    "n_examples",
    "self_dispatch",
    "trace_dir",
    "level_blob",
    "task_spec",
    # Fixed off below: the agent is never told how many calls it has spent.
    "call_id_in_results",
    # A resumed session's first observation says how many calls the earlier one used.
    "resume_from",
}


class NetHackTaskConfig(vf.TaskConfig):
    game: NetHackToolsetConfig = NetHackToolsetConfig(
        box=PrimeConfig(image=DEFAULT_IMAGE, workdir="/workspace", cpu=2, memory=4, disk=10)
    )
    """The tool server (`runtime`, a host process by default) and the game's own box (`box`),
    which the grader box is also made from."""


class NetHackTask(vf.Task[NetHackData, NetHackState, NetHackTaskConfig]):
    # The agent's box holds nothing of the game, but it is still where the
    # harness runs its shell, which must not be the host.
    NEEDS_CONTAINER = True

    @property
    def key(self) -> str:
        return f"seed-{self.data.seed}"

    @classmethod
    def toolsets(cls, config: NetHackTaskConfig) -> list[vf.Toolset]:
        # The tool server provisions the game's Prime box, but verifiers starts it
        # without any `*API_KEY*` variable, so with `$PRIME_API_KEY` as the only
        # credential (no `prime login`) it could not authenticate. Hand it the key
        # on this runtime copy only; the eval's saved config never holds it.
        game = config.game
        key = os.environ.get("PRIME_API_KEY")
        if key and game.prime_api_key is None:
            game = game.model_copy(update={"prime_api_key": key})
        return [NetHackToolset(game)]

    # Both stops take the model request, not only the trace. The result of the
    # call that ended the game reaches the trace only inside the agent's next
    # model request; a trace-only stop refuses that request without recording
    # it, so the trace lost the final call (the death, or the last kill's XP)
    # while the grader scored it. A request stop records the request, then stops.
    @vf.stop
    async def game_over(self, request: vf.Request, trace: vf.Trace) -> bool:
        return trace.state.terminated

    @vf.stop
    async def budget_exhausted(self, request: vf.Request, trace: vf.Trace) -> bool:
        return trace.state.budget_exhausted

    def _grader_config(self):
        """A box from the game's image with no egress, for scoring only."""
        box = self.config.game.box
        if not isinstance(box, (PrimeConfig, DockerConfig)):
            raise RuntimeError("the game box must be a docker or prime runtime")
        return sealable(box)

    async def _grade(self, trace: vf.Trace) -> dict:
        pending = GRADES.get(trace.id)
        if pending is None:
            pending = asyncio.ensure_future(self._grade_once(trace.state))
            GRADES[trace.id] = pending
            for old in [key for key, value in GRADES.items() if value.done()][:-GRADE_CACHE_KEEP]:
                GRADES.pop(old, None)
        return await asyncio.shield(pending)

    async def _grade_once(self, state: NetHackState) -> dict:
        """Replay the recorded keystrokes into a freshly seeded engine (an explore attempt:
        into the checkpoint it resumed from).

        The record reaches this process only through the rollout state, which the
        game's tool server alone can write, and the game's own box is gone by
        scoring time; so the replay runs in a fresh box from the same image.
        """
        record = "".join(json.dumps({"actions": actions}) + "\n" for actions in state.record)
        command = [
            "python3",
            GRADER_SCORER,
            "--record",
            GRADER_RECORD,
            "--seed",
            str(self.data.seed),
            "--max-calls",
            str(self.data.max_calls),
            "--game",
            json.dumps(self.data.game),
        ]
        checkpoint = None
        if self.data.resume_checkpoint is not None:
            with tarfile.open(self.data.resume_checkpoint) as tar:
                checkpoint = tar.extractfile("checkpoint.json").read()
            command += ["--checkpoint", GRADER_CHECKPOINT, "--lineage", json.dumps(self.data.lineage)]
        # A finished game is graded once; a transient sandbox failure (a busy
        # control plane, a box lost mid-write) retries in a fresh box rather than
        # losing the score. The replay itself is deterministic, so only
        # sandbox errors retry. A sandbox failure that outlasts the retries
        # errors the rollout, which is dropped rather than scored 0.0: it is an
        # infrastructure failure the agent cannot cause (it never touches the
        # grader's box), and a 0.0 would train on it as if the game were lost.
        # A replay that runs and fails is the agent's record, and scores 0.0.
        for attempt in range(1, GRADER_ATTEMPTS + 1):
            try:
                async with provision_runtime(self._grader_config()) as grader:
                    await seal(grader)
                    await grader.write(GRADER_RECORD, record.encode())
                    if checkpoint is not None:
                        await grader.write(GRADER_CHECKPOINT, checkpoint)
                    await grader.write(GRADER_SCORER, SCORER_SOURCE)
                    await grader.write(GRADER_TABLE, TABLE_SOURCE)
                    result = await grader.run(command, {})
                break
            except vf.SandboxError:
                if attempt == GRADER_ATTEMPTS:
                    raise
                await asyncio.sleep(GRADER_BACKOFF * attempt)
        if result.exit_code != 0:
            # Rare (none in our runs), but a killed grader box (OOM, exit 137) also lands here and scores 0.0.
            logger.warning("replay exited %s for seed %s: %s", result.exit_code, self.data.seed, result.stderr[-400:])
            return {"graded": False, "note": f"replay exited {result.exit_code}: {result.stderr[-400:]}"}
        return {"graded": True, **json.loads(result.stdout)}

    @vf.reward(weight=1.0)
    async def balrog_min(self, trace: vf.Trace) -> float:
        """BALROG's progression scored as the min over dungeon depth and experience level.

        The published metric is the max, which a run that only levelled up keeps
        most of; it separates two of our validation rollouts not at all where the
        min separates them cleanly. The max is reported as `balrog_max` so a
        number here stays comparable to the leaderboard.
        """
        grade = await self._grade(trace)
        return float(grade["balrog_min"]) if grade["graded"] else 0.0

    @vf.metric
    async def game(self, trace: vf.Trace) -> dict[str, float]:
        grade = await self._grade(trace)
        if not grade["graded"]:
            return {"graded": 0.0}
        state = trace.state
        # The replay must reproduce the live game: same number of skill calls
        # (within the budget) and the same deepest level.
        matches = grade["calls_graded"] == min(state.calls_used, self.data.max_calls) and (
            grade["max_dlvl"] == state.live_max_dlvl
        )
        return {
            "graded": 1.0,
            "balrog_max": float(grade["balrog_max"]),
            "max_dlvl": float(grade["max_dlvl"]),
            "max_XL": float(grade["max_XL"]),
            "game_turns": float(grade["game_turns"]),
            "keystrokes": float(grade["keystrokes"]),
            "calls_graded": float(grade["calls_graded"]),
            "game_over": float(grade["game_over"]),
            "ascended": float(grade["ascended"]),
            "died": float(grade["died"]),
            "escaped": float(grade["escaped"]),
            "quit": float(grade["quit"]),
            "replay_matches_live": float(matches),
        }


class NetHackTasksetConfig(vf.TasksetConfig):
    task: NetHackTaskConfig = NetHackTaskConfig()

    num_seeds: int = Field(default=64, gt=0)
    """How many seeds to yield; each seed is one task."""

    seed_base: int = 0
    """First seed. Seeds run `seed_base .. seed_base + num_seeds - 1`."""

    max_calls: int = Field(default=150, gt=0)
    """Per-episode budget of skill calls (with editable skills, runs), enforced by the game's tool server."""

    agent_timeout: float | None = 3600.0
    """Seconds the agent gets to play, or None to leave it uncapped."""

    character: str | None = "Val-hum-neu-fem"
    """Role-race-alignment-gender, or None for the engine's random roll."""

    tune: dict[str, float] = {"reveal_map": 1.0}
    """Engine knobs (see the engine's knob catalog). The default removes fog of war."""

    modify: dict[str, int] = {}
    """Starting-state edits: hp, max_hp, gold, xp_level, hunger."""

    skill_set: str = "np_core,request_map,search"
    """The skills the game publishes. The default is NetCore plus a map request and a search."""

    skill_library: str = "netcore"
    """The library the fixed skills come from, in place of `np_core` in `skill_set`: `netcore`
    (NetPlay's core, `np_*`) or `codehack` (CodeHack's skills as `ch_*` tools, with `np_press_key`).
    Fixed mode only: editable skills start from NetCore."""

    env_args: dict = {"variant": "BBOX_MIN", "map_detail": "full", "auto_dismiss": False}
    """Any other NetHack-Hub `load_environment` argument, passed through to the game."""

    mode: Literal["single", "explore"] = "single"
    """`single` plays one game per rollout. `explore` plays up to `attempts` attempts at the game per
    rollout, each after the first starting from a checkpoint the `chooser` picks (see `nethack.explore`).
    Each attempt is a trace with its own `balrog_min` reward; the run's best attempt is reported as the
    `explore_run_score` metric (with `explore_best_attempt` and `explore_is_best`) on every trace, and does
    not replace the attempts' rewards. Fixed skills only."""

    attempts: int = Field(default=10, gt=0)
    """Explore mode: the most attempts per run. `max_calls` and `agent_timeout` apply to each attempt."""

    parallel: int = Field(default=1, gt=0)
    """Explore mode: attempts that play at once. Each round's players start together from the checkpoints
    the chooser picks for them; 1 plays one attempt at a time, as the Hub's machine does. Set
    `max_concurrent_agents` to at least this, or the round's players wait for each other."""

    checkpoint_every: int = Field(default=20, gt=0)
    """Explore mode: the game saves a checkpoint every this many calls, besides each new Dlvl and XL gain."""

    chooser: Literal["model", "rule", "blind"] = "model"
    """Explore mode: `model` asks the player's own model to pick the checkpoint and write a directive;
    `rule` takes the previous attempt's last checkpoint, with no directive; `blind` lets the model pick
    and replaces its directive with "Continue playing." (the two control arms)."""

    archive_dir: str | None = None
    """Explore mode: the host directory for the runs' checkpoints and ledgers; None uses
    `$NETHACK_ARCHIVE_DIR`, else a `nethack-explore` directory in the system's temp directory."""

    editable_skills: bool = False
    """Off: the skills run in the game's box and the model can only call them. On: they are
    Python files in the agent's box (`/workspace/skills`, starting as NetCore) that the model
    may read, edit and extend with a shell and an editor, and its one game tool, `run`, runs
    one next to the game; the prompt tells it so. Each run is one skill call. Needs the
    `nethack` harness and the editable game image (`DEFAULT_EDITABLE_IMAGE`)."""


#: The Hub's preset for each skill library, taking `np_core`'s place in `skill_set`.
SKILL_LIBRARIES = {"netcore": "np_core", "codehack": "codehack"}


def library_skill_set(skill_set: str, library: str) -> str:
    """`skill_set` with the library's preset in place of `np_core`; unchanged for `netcore`."""
    preset = SKILL_LIBRARIES.get(library)
    if preset is None:
        raise ValueError(f"skill_library must be one of {sorted(SKILL_LIBRARIES)}, not {library!r}")
    if library != "netcore" and "np_core" not in skill_set.split(","):
        raise ValueError(f"skill_library={library!r} needs 'np_core' in skill_set to replace, got {skill_set!r}")
    return ",".join(preset if token == "np_core" else token for token in skill_set.split(","))


#: Continuations in a row with no skill call between them after which the agent
#: is taken to have stopped playing. Only a model that answers every "continue"
#: without touching the game hits this; without it such a model would hold the
#: rollout open until `agent_timeout`, or forever when that is None.
IDLE_CONTINUATIONS = 3


def continuation(state: NetHackState, max_calls: int) -> str | None:
    """The user turn that resumes an agent which stopped early, or None when the game is done."""
    # The agent is never told the budget; it only ends the game.
    if state.terminated or state.budget_exhausted or state.calls_used >= max_calls:
        return None
    return "The game is still running. Continue playing."


def keystrokes(record: list[dict]) -> list[dict]:
    """The replayable part of a game's record, one entry per recorded turn.

    Each entry is the `actions` the scorer reads (`recorded`, `replayable`,
    `bytes`), so `{"actions": entry}` per line is a record `replay_score.py`
    grades as it grades the live one. The full record also carries every
    observation, about 10 KB a turn; this is a few bytes a turn.
    """
    return [
        {"recorded": True, "replayable": bool(a.get("replayable")), "bytes": list(a.get("bytes") or ())}
        for a in record
        if a.get("recorded")
    ]


class NetHackEnv(vf.SingleAgentEnv):
    """The single-agent env: the game, not the agent, ends the rollout.

    A harness ends its program when the model answers without a tool call; the
    game is then neither over nor out of budget, so the rollout would end on
    `agent_completed` with play left. Instead the env answers as the user, on the
    same session, until a `@vf.stop` (`game_over`, `budget_exhausted`, the agent
    timeout) ends the rollout. Each game's keystrokes are kept in
    `trace.info["keystrokes"]`, so any rollout can be replayed and graded again.

    In explore mode one rollout is a run of attempts (`nethack.explore`): each
    attempt is one such game, the attempts after the first resumed from the
    checkpoint the chooser picks, and `finalize` marks the best attempt.
    """

    async def run(self, task: vf.Task, agents: vf.Agents) -> None:
        if task.data.attempts:
            await self._explore(task, agents)
        else:
            await self._play(task, agents)

    async def _play(self, task: vf.Task, agents: vf.Agents, opened: list[vf.Trace] | None = None) -> vf.Trace:
        async with agents.agent.interaction(task) as interaction:
            trace = interaction.trace
            if opened is not None:
                opened.append(trace)
            try:
                segment = await interaction.turn()
                idle = 0
                while not segment.terminated and trace.stop_condition is None and idle < IDLE_CONTINUATIONS:
                    message = continuation(trace.state, task.data.max_calls)
                    if message is None:
                        break
                    calls_used = trace.state.calls_used
                    trace.info.setdefault("continuations", []).append(
                        {"turn": trace.num_turns, "calls_used": calls_used}
                    )
                    segment = await interaction.turn(message)
                    idle = idle + 1 if trace.state.calls_used == calls_used else 0
            finally:
                trace.info["keystrokes"] = keystrokes(trace.state.record)
                trace.record_metric("continuations", len(trace.info.get("continuations", [])))
            # Leaving the interaction would stamp `user_closed`; the agent ended the run.
            trace.stop("agent_completed")
        return trace

    async def _explore(self, task: vf.Task, agents: vf.Agents) -> None:
        data = task.data
        run_dir = Path(data.archive_dir) / f"seed-{data.seed}" / uuid.uuid4().hex[:12]
        ledger = Ledger(run_dir / "ledger.jsonl")
        chooser: list[dict] = []
        attempt = 0
        last_round: list[Outcome] = []
        while attempt < data.attempts:
            n = min(data.parallel, data.attempts - attempt)
            if attempt:
                # The chooser always picks a full round, so a short last round does not say how many are left.
                choices = await self._choose(agents.agent, ledger, chooser, data.chooser, data.parallel, last_round)
                choices = choices[:n]
                if choices[0].stop is not None:
                    ledger.append("selection", {"attempt": attempt, **_choice_record(choices[0])})
                    break
            else:
                choices = [Choice(checkpoint=None, directive="", how="start") for _ in range(n)]
            for index, choice in enumerate(choices):
                ledger.append("selection", {"attempt": attempt + index, **_choice_record(choice)})
            # The round's players start together; each attempt is its own rollout, with its own boxes.
            traces = await asyncio.gather(
                *(
                    self._attempt(_attempt_task(task, attempt + index, run_dir, choice), agents)
                    for index, choice in enumerate(choices)
                )
            )
            last_round = [
                self._record_attempt(ledger, run_dir, attempt + index, choice, trace, first=index == 0)
                for index, (choice, trace) in enumerate(zip(choices, traces))
            ]
            attempt += n

    async def _attempt(self, task: vf.Task, agents: vf.Agents) -> vf.Trace | None:
        """One attempt's trace, or None if it failed before its rollout opened. A failed attempt
        (its rollout errors, as verifiers reports it) ends as a stop, and the run goes on."""
        opened: list[vf.Trace] = []
        try:
            return await self._play(task, agents, opened)
        except Exception:  # noqa: BLE001 - one lost attempt must not end the run
            logger.warning("explore attempt %s failed; the run goes on", task.data.attempt, exc_info=True)
            return opened[0] if opened else None

    def _record_attempt(
        self, ledger: Ledger, run_dir: Path, attempt: int, choice: Choice, trace: vf.Trace | None, first: bool
    ) -> Outcome:
        """An attempt's checkpoints and outcome into the ledger, and its part of the run into its trace."""
        parent = choice.checkpoint.id if choice.checkpoint else None
        if trace is None:
            outcome = Outcome(attempt, "censored", parent, "error", 0, 0, 0, 0.0)
            ledger.add_outcome(outcome)
            return outcome
        for saved in trace.state.checkpoints:
            meta = saved["meta"]
            ledger.add_checkpoint(
                Checkpoint(
                    id=f"c{len(ledger.checkpoints)}",
                    attempt=attempt,
                    call=int(meta["call"]),
                    parent=parent,
                    tar=saved["tar"],
                    score={
                        k: meta[k]
                        for k in ("dlvl", "xl", "hp", "max_hp", "hunger_state", "score", "gameturn")
                        if meta.get(k) is not None
                    },
                    lineage={"max_dlvl": int(meta["max_dlvl_reached"]), "max_xl": int(meta["max_xp_level"])},
                    label=_label(str(meta.get("name") or "")),
                )
            )
        outcome = _outcome(trace, attempt, parent)
        ledger.add_outcome(outcome)
        trace.info["explore"] = {
            "run": str(run_dir),
            "attempt": attempt,
            "checkpoint_from": parent,
            "choice": _choice_record(choice),
            "checkpoints": [c.id for c in ledger.checkpoints if c.attempt == attempt],
            "checkpoint_errors": list(trace.state.checkpoint_errors),
            "outcome": outcome.result,
        }
        # One chooser call picks a whole round; its cost joins the round's first attempt.
        if first and choice.calls:
            trace.info["chooser_calls"] = choice.calls
            trace.extra_usage.extend(choice.usage)
        trace.record_metric("explore_attempt", attempt)
        return outcome

    async def _choose(
        self, agent, ledger: Ledger, messages: list[dict], mode: str, n: int, last_round: list[Outcome]
    ) -> list[Choice]:
        """The next round's `n` starts, each a checkpoint and a directive, or one stop; `last_round`
        holds the outcomes of the attempts that just ended."""
        if not ledger.checkpoints:
            return [Choice(checkpoint=None, directive="", how="start") for _ in range(n)]
        if mode == "rule":
            return _rule_choices(ledger, last_round, n, "rule")
        outcomes = "\n".join(outcome_line(outcome) for outcome in last_round)
        messages.append({"role": "user", "content": chooser_prompt(n, outcomes, ledger.leaderboard())})
        ctx = agent.ctx
        sampling = ctx.sampling.model_dump(exclude_none=True)
        calls, usage, problems = [], [], []
        for _ in range(CHOOSER_RETRIES + 1):
            try:
                async with build_async_openai(ctx.client) as client:
                    completion = await client.chat.completions.create(
                        model=ctx.model,
                        messages=messages,
                        **{k: v for k, v in sampling.items() if k in CHAT_FIELDS},
                        extra_body={k: v for k, v in sampling.items() if k not in CHAT_FIELDS},
                    )
            # A provider failure is one failed reply, as a malformed one is: the rule decides after the retries.
            except Exception as error:  # noqa: BLE001
                problems = [f"{type(error).__name__}: {error}"]
                calls.append({"error": problems[0]})
                continue
            text = completion.choices[0].message.content or ""
            if used := Usage.from_openai(completion.usage):
                usage.append(used)
            calls.append({"reply": text})
            messages.append({"role": "assistant", "content": text})
            choices, problems = parse_choices(text, ledger, n)
            if choices is not None:
                for choice in choices:
                    if mode == "blind" and choice.stop is None:
                        choice.directive, choice.how = BLIND_DIRECTIVE, "blind"
                choices[0].calls, choices[0].usage = calls, usage
                return choices
            messages.append(
                {"role": "user", "content": "That answer cannot be used: " + "; ".join(problems) + ". Answer again."}
            )
        choices = _rule_choices(ledger, last_round, n, "fallback")
        choices[0].problems, choices[0].calls, choices[0].usage = problems, calls, usage
        return choices

    def complete(self, episode) -> bool:
        # An explore run goes on past a failed attempt, so it is a result if any attempt finished.
        return episode.ok or (len(episode.traces) > 1 and any(trace.ok for trace in episode.traces))

    async def finalize(self, task: vf.Task, episode) -> None:
        if not task.data.attempts:
            return
        scores = [_balrog_min(trace) for trace in episode.traces]
        best = max(range(len(scores)), key=lambda i: scores[i])
        for index, trace in enumerate(episode.traces):
            trace.record_metric("explore_run_score", scores[best])
            trace.record_metric("explore_best_attempt", best)
            trace.record_metric("explore_attempts", len(episode.traces))
            trace.record_metric("explore_is_best", float(index == best))


#: The chat-completions arguments a sampling knob may be; any other knob rides `extra_body`.
CHAT_FIELDS = {"temperature", "top_p", "max_tokens", "max_completion_tokens", "reasoning_effort", "seed", "stop"}


def _balrog_min(trace: vf.Trace) -> float:
    reward = trace.rewards.get("balrog_min")
    return float(reward.score) if reward is not None else 0.0


def _rule_choices(ledger: Ledger, last_round: list[Outcome], n: int, how: str) -> list[Choice]:
    """The A2 rule for each of `n` players: the last checkpoint of one of the last round's attempts, in turn."""
    return [
        Choice(checkpoint=ledger.latest_of(last_round[index % len(last_round)].attempt), directive="", how=how)
        for index in range(n)
    ]


def _choice_record(choice: Choice) -> dict:
    return {
        "checkpoint": choice.checkpoint.id if choice.checkpoint else None,
        "directive": choice.directive,
        "how": choice.how,
        "stop": choice.stop,
        "problems": choice.problems,
    }


def _attempt_task(task: vf.Task, attempt: int, run_dir: Path, choice: Choice) -> vf.Task:
    """The task one attempt plays: from turn 1, or from the chosen checkpoint with the directive."""
    update: dict = {"attempt": attempt, "archive_dir": str(run_dir)}
    checkpoint = choice.checkpoint
    if checkpoint is not None:
        directive = DIRECTIVE_BLOCK.format(directive=choice.directive) + "\n" if choice.directive else ""
        update.update(
            resume_checkpoint=checkpoint.tar,
            lineage=checkpoint.lineage,
            prompt=f"{task.data.prompt}\n{directive}{RESUME_NOTE}\n",
        )
    return type(task)(task.data.model_copy(update=update), task.config)


def _label(name: str) -> str:
    """A checkpoint's name for the chooser: the Hub's `call_N` (a periodic save) would show the call count."""
    return re.sub(r"\bcall_\d+", "periodic", name)


def _outcome(trace: vf.Trace, attempt: int, checkpoint_from: str | None) -> Outcome:
    """How an attempt ended, from the grader's replay and the rollout's stop."""
    metrics, state = trace.metrics, trace.state
    if metrics.get("ascended"):
        result, reason = "alive", "ascended"
    elif metrics.get("died"):
        result, reason = "died", ""
    elif trace.has_error:
        result, reason = "censored", "error"
    elif state.budget_exhausted:
        result, reason = "budget", ""
    else:
        result, reason = "censored", str(trace.stop_condition or "")
    return Outcome(
        attempt=attempt,
        result=result,
        checkpoint_from=checkpoint_from,
        reason=reason,
        max_dlvl=int(metrics.get("max_dlvl") or state.live_max_dlvl),
        max_xl=int(metrics.get("max_XL") or 0),
        calls=state.calls_used,
        balrog_min=_balrog_min(trace),
    )


def editable_task_config(task: NetHackTaskConfig) -> NetHackTaskConfig:
    """The task config with editable skills: the game's box (and so the grader's) from
    `DEFAULT_EDITABLE_IMAGE`, unless the config names an image of its own."""
    box = task.game.box
    if getattr(box, "image", None) != DEFAULT_IMAGE:
        return task
    game = task.game.model_copy(update={"box": box.model_copy(update={"image": DEFAULT_EDITABLE_IMAGE})})
    return task.model_copy(update={"game": game})


class NetHackTaskset(vf.Taskset[NetHackTask, NetHackTasksetConfig]):
    def load(self) -> Iterator[NetHackTask]:
        config = self.config
        reserved = RESERVED_ENV_ARGS & set(config.env_args)
        if reserved:
            raise ValueError(
                f"env_args cannot set {sorted(reserved)}: the game server fixes them or the grader cannot replay them"
            )
        if config.editable_skills and config.skill_library != "netcore":
            raise ValueError("editable skills start from NetCore: skill_library applies to fixed skills only")
        explore = config.mode == "explore"
        if explore and config.editable_skills:
            raise ValueError("explore mode runs fixed skills only")
        archive = (
            config.archive_dir
            or os.environ.get("NETHACK_ARCHIVE_DIR")
            or str(Path(tempfile.gettempdir()) / "nethack-explore")
        )
        game = {"character": config.character, "tune": config.tune, "modify": config.modify}
        task_config = editable_task_config(config.task) if config.editable_skills else config.task
        prompt = PROMPT + (f"\n{describe_game(game)}\n" if describe_game(game) else "")
        if config.editable_skills:
            prompt += f"\n{EDITABLE_SKILLS_PROMPT}"
        # The Hub numbers each skill result `[call#N]` by default, N being the calls spent
        # so far; the id stays on the game's own record. A JSON false, never the string
        # "false": the Hub reads the knob with bool().
        skill_set = library_skill_set(config.skill_set, config.skill_library)
        env_args = {**config.env_args, "skill_set": skill_set, "call_id_in_results": False}
        for idx in range(config.num_seeds):
            seed = config.seed_base + idx
            yield NetHackTask(
                NetHackData(
                    idx=idx,
                    name=f"nethack-seed-{seed}",
                    prompt=prompt,
                    # The agent's box needs only what its harness installs.
                    image=AGENT_IMAGE,
                    workdir="/workspace",
                    # Nothing past the model endpoint and the game's tools: a
                    # spoiler wiki, a published solver or another model would all
                    # substitute for play. The harness installs itself during
                    # setup, before this applies.
                    network=vf.NetworkPolicyConfig(allow=[], block=["*"]),
                    timeout=vf.TaskTimeout(setup=600, agent=config.agent_timeout, scoring=1800),
                    resources=vf.TaskResources(cpu=1, memory=2, disk=5),
                    seed=seed,
                    max_calls=config.max_calls,
                    game=game,
                    env_args=env_args,
                    editable_skills=config.editable_skills,
                    attempts=config.attempts if explore else 0,
                    parallel=config.parallel,
                    checkpoint_every=config.checkpoint_every if explore else 0,
                    chooser=config.chooser,
                    archive_dir=archive if explore else None,
                ),
                task_config,
            )


__all__ = [
    "NetHackData",
    "NetHackEnv",
    "NetHackTask",
    "NetHackTaskConfig",
    "NetHackTaskset",
    "NetHackTasksetConfig",
]
