"""The per-rollout NetHack tool server: `python -m nethack_toolset.toolset`.

Verifiers launches this MCP server in its own runtime (by default a host
process), never in the agent's box. It provisions the game's own box from the
game image, starts `nethack_toolset.game` there as a live process, and forwards
each tool call to it. The agent reaches the game only through these tools, so
there is no game process in its box to kill and no record there to rewrite.

The server does not run in the game's box itself: Prime VM sandboxes cannot
expose a port, which an MCP server there would need.

With editable skills the game is `nethack_toolset.skillhost` and the server
publishes one tool, `run`, which runs a skill file next to the game. The skill
files come from the agent's box with each run (see `nethack.harness`).

After each skill call the server appends the record lines the call wrote to the
rollout state, which only it can write; scoring replays those keystrokes.

In explore mode (`checkpoint_every`) the server also copies each checkpoint the
game saved out of the game's box into `archive_dir` on the host, and lists it in
the rollout state; a task with `resume_checkpoint` starts its game from one.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import os
import re
import signal
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import verifiers.v1 as vf
from pydantic import Field
from verifiers.v1.runtimes import RuntimeConfig, SubprocessConfig, provision_runtime

from .game import SOURCE_DIGEST

if TYPE_CHECKING:
    from mcp.server.mcpserver import Context, MCPServer
    from mcp.types import CallToolResult, Tool
    from verifiers.v1.runtimes import RuntimeProcess

STDERR_TAIL = 4000


#: No egress at all: the runtime's own channel (exec, file copy) is all a sealed box needs.
SEALED = vf.NetworkPolicyConfig(allow=[], block=["*"])


def sealable(config: RuntimeConfig) -> RuntimeConfig:
    """`config` started with a restricted policy, so `seal` can enforce one (a box that starts
    open can only stay open). A subprocess runtime, for local development, has no policy."""
    if isinstance(config, vf.NetworkPolicyConfig):
        return config.model_copy(update={"allow": SEALED.allow, "block": SEALED.block})
    return config


async def seal(box: vf.Runtime) -> None:
    """Enforce `SEALED` on a box from `sealable`, returning once the provider enforces it. A
    provisioned box keeps its config's policy unenforced until this: nothing else applies it."""
    if isinstance(box.config, vf.NetworkPolicyConfig):
        await box.set_network(SEALED)


class NetHackData(vf.TaskData):
    seed: int
    """Engine seed; fixes the dungeon, so it is the task's identity."""
    max_calls: int = 150
    game: dict = {}
    """Character, `tune` and `modify`: what the game starts as. The grader replays into the same game."""
    env_args: dict = {}
    """The harness surface the game publishes: skill set, observation variant, prompt handling."""
    editable_skills: bool = False
    """The skills are Python files in the agent's box, which it may edit, and `run` runs one next to
    the game (see the taskset's flag)."""
    checkpoint_every: int = 0
    """Explore mode: the game saves a checkpoint every this many calls (and on each new Dlvl and XL
    gain), which the tool server copies to `archive_dir`. 0 saves none."""
    archive_dir: str | None = None
    """The host directory that receives this attempt's checkpoints."""
    attempt: int = 0
    """Which attempt of an explore run this is; 0 plays from the start."""
    resume_checkpoint: str | None = None
    """A checkpoint tar on the host: the game starts from it instead of turn 1."""
    lineage: dict[str, int] = {}
    """The best `max_dlvl` and `max_xl` reached before `resume_checkpoint`; the grader counts them."""
    attempts: int = 0
    """Explore mode: the run's attempts at this game. 0 is single mode (one game)."""
    parallel: int = 1
    """Explore mode: attempts that play at once, in rounds."""
    chooser: str = "model"
    """Explore mode: who picks the next attempt's checkpoint (`model`, `rule` or `blind`)."""


class NetHackState(vf.State):
    """What crosses from the tool server to the task: written by the tool server only."""

    calls_used: int = 0
    terminated: bool = False
    """The game ended (death, ascension, escape, quit)."""
    budget_exhausted: bool = False
    """Every skill call of the budget has been spent."""
    live_max_dlvl: int = 1
    """The deepest level the live game reached, to compare against the replay."""
    record: list[dict[str, Any]] = Field(default_factory=list)
    """The `actions` of every record line, in order: the keystrokes scoring replays."""
    resumed: dict[str, Any] | None = None
    """The meta of the checkpoint the game resumed from, or None for a game from turn 1."""
    checkpoints: list[dict[str, Any]] = Field(default_factory=list)
    """Explore mode: the checkpoints this attempt saved, each its meta and its tar on the host."""
    checkpoint_errors: list[str] = Field(default_factory=list)


class NetHackToolsetConfig(vf.ToolsetConfig):
    box: RuntimeConfig = SubprocessConfig()
    """The game's own box: a docker or prime runtime from the game image (see scripts/nethack)."""
    prime_api_key: str | None = Field(default=None, repr=False)
    """Set at runtime by `NetHackTask.toolsets`, never in a config file: verifiers starts a tool
    server without any `*API_KEY*` variable, but this one provisions the game's Prime box."""


class GameProcess:
    """The live game in its box, one JSON request and reply per line."""

    def __init__(self, process: RuntimeProcess) -> None:
        self.process = process
        self.stdout = aiter(process.stdout)
        self.buffer = b""
        self.stderr = b""
        self.drain = asyncio.create_task(self._drain_stderr())

    async def _drain_stderr(self) -> None:
        # An undrained pipe would block the game once its buffer fills.
        async for chunk in self.process.stderr:
            self.stderr = (self.stderr + chunk)[-STDERR_TAIL:]

    async def request(self, payload: dict) -> dict:
        await self.process.write(json.dumps(payload).encode() + b"\n")
        while b"\n" not in self.buffer:
            chunk = await anext(self.stdout, None)
            if chunk is None:
                # The error reaches the model as a tool result, so the game's stderr goes to
                # this server's log only.
                print(f"the game process exited: {self.stderr.decode(errors='replace')}", file=sys.stderr)
                raise RuntimeError("the game process exited")
            self.buffer += chunk
        line, self.buffer = self.buffer.split(b"\n", 1)
        return json.loads(line)

    async def close(self) -> None:
        self.drain.cancel()
        with contextlib.suppress(Exception):
            await self.process.kill()


GAME_OVER = "[the game is over]"
#: Where the game box keeps its checkpoints, and where a checkpoint to resume is put.
CHECKPOINT_DIR = "/workspace/checkpoints"
RESUME_TAR = "/workspace/resume.tar"
#: The Hub's per-result call number; the taskset turns it off, and this drops any that remains.
STATUS_LINE = re.compile(r"HP: *(-?\d+)/(\d+).*?Dlvl: *(\d+).*?Turn: *(\d+).*?XP: *(\d+)")
CALL_MARKER = re.compile(r"\n*\[call#\d+\]\s*$")
#: The game's skills the agent knows by another name. The map is withheld (`BBOX_MIN`) and
#: `request_map` shows it, so the agent sees the game through `observe`, and only through it.
PUBLISHED = {"request_map": "observe"}
#: Skill descriptions the agent reads in place of the game's own, which mention the budget.
DESCRIPTIONS = {
    "request_map": (
        "Show the current game state: the full map, what is next to you, the features and "
        "monsters you can see, and the latest messages. It takes no game time."
    ),
}
#: (text, replacement) in a game skill's own description, as the editable seed words it: the
#: agent is never handed a way down, and nothing it reads speaks of limits on play.
DESCRIPTION_EDITS = {
    "np_press_key": (
        (", '>' (descend on a > staircase)", ""),
        (
            "Each key costs whatever game time the game itself charges for it.",
            "Each key takes whatever game time the game itself spends on it.",
        ),
        ("the remaining keys are not sent", "the keys after it are not sent"),
    ),
}
#: The same for the game's own result text.
RESULT_EDITS = (
    (re.compile(r"; at most \d+ per call\. No key was sent\."), ". No key was sent."),
    (re.compile(r"the remaining (\d+) keys were not sent"), r"the last \1 keys were not sent"),
)
#: The game's hints name `request_map`; the agent reads the name it can call (fixed mode),
#: or the seeded file that shows the map (editable mode).
MAP_HINTS = {
    False: (("call request_map", "call observe"), ("call `request_map`", "call `observe`")),
    True: (("call request_map", "run observe.py"), ("call `request_map`", "run `observe.py`")),
}


def skill_text(reply: dict, editable: bool = False) -> str:
    """A skill call's reply as the agent reads it: the state that follows. The budget is
    enforced but never shown: no count of calls, and a spent budget reads as the game's end."""
    text = CALL_MARKER.sub("", reply["observation"])
    for old, new in MAP_HINTS[editable]:
        text = text.replace(old, new)
    for pattern, new in RESULT_EDITS:
        text = pattern.sub(new, text)
    if reply.get("terminated"):
        text += f"\n{GAME_OVER}"
    return text


def refusal_text(reply: dict) -> str:
    """A refused call as the agent reads it. Only the error and the skill names cross."""
    if reply.get("budget_exhausted") or reply.get("terminated"):
        return GAME_OVER
    shown = {key: reply[key] for key in ("error", "available") if key in reply}
    if isinstance(shown.get("available"), list):
        shown["available"] = sorted(PUBLISHED.get(name, name) for name in shown["available"])
    return json.dumps(shown)


def input_schema(parameters: dict[str, dict]) -> dict:
    """A game skill's parameters as a JSON Schema; a parameter with a default is optional."""
    properties = {
        name: {key: value for key, value in spec.items() if not (key == "default" and value is None)}
        for name, spec in parameters.items()
    }
    required = [name for name, spec in parameters.items() if "default" not in spec]
    return {"type": "object", "properties": properties, "required": required}


#: Editable skills: the one tool the agent sees, which runs a skill file next to the game.
RUN = "run"
RUN_DESCRIPTION = (
    "Run function(game, **args) from a skill file in /workspace/skills, next to the game. Returns what "
    "the function returned, anything it printed, and the game state that follows."
)
RUN_SCHEMA = {
    "type": "object",
    "properties": {
        "file": {
            "type": "string",
            "description": "The skill file, relative to /workspace/skills, e.g. explore_level.py.",
        },
        "function": {"type": "string", "description": "The function to run.", "default": "main"},
        "args": {"type": "object", "description": 'Its named arguments, e.g. {"x": 40, "y": 10}.', "default": {}},
    },
    "required": ["file"],
}
#: Hidden tools, for the harness rather than the agent: `seed` is the NetCore tree the agent
#: starts with, and `put_skills` stores skill files. A run also takes the files under `SKILLS_ARG`
#: and an id under `CALL_ARG`: a retried call (a dropped connection) gets the first one's result.
SEED, PUT_SKILLS = "seed", "put_skills"
SKILLS_ARG, CALL_ARG = "_skills", "_call"
SKILLS_DIR = "/workspace/skills"
#: A run's structured content when the game lacks the files it names; the harness sends them all.
UNKNOWN_SKILLS = {"skills": "unknown"}


class NetHackToolset(vf.Toolset[NetHackToolsetConfig, NetHackState]):
    """One live game per rollout, published as one tool per skill (`request_map` as `observe`),
    or with editable skills as `run` alone."""

    TOOL_PREFIX = "nethack"

    def __init__(self, config: NetHackToolsetConfig) -> None:
        super().__init__(config)
        self.game: GameProcess | None = None
        self.skills: dict[str, dict] = {}
        self.max_calls = 0
        self.record: list[dict] = []
        self.editable = False
        self.box = None
        self.resumed: dict | None = None
        self.attempt = 0
        self.archive: Path | None = None
        self.checkpoints: list[dict] = []
        self.game_errors: list[str] = []
        self.copy_errors: list[str] = []
        #: Skill trees the game holds: the digest a run names -> the game's digest for it.
        self.trees: dict[str, str] = {}
        #: The latest runs' results, by the harness's id for the call.
        self.runs: dict[str, CallToolResult] = {}
        # NetHack is turn-based and the engine is not reentrant. The lock also
        # spans the state pull and push around each call, which are
        # last-write-wins, so two concurrent calls cannot lose a record line.
        self._turn = asyncio.Lock()

    async def setup(self) -> None:
        # The runtime stops this server with SIGTERM, which uvicorn re-raises once
        # it has shut down. Exiting on it instead unwinds the exit stack, so the
        # game's box is torn down with the server rather than left running.
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        if self.config.prime_api_key and not os.environ.get("PRIME_API_KEY"):
            os.environ["PRIME_API_KEY"] = self.config.prime_api_key

    async def setup_task(self, task: NetHackData) -> None:
        self.editable = task.editable_skills
        if self.editable:
            from .skillhost import SOURCE_DIGEST as digest

            module = "nethack_toolset.skillhost"
        else:
            module, digest = "nethack_toolset.game", SOURCE_DIGEST
        # The game box needs no network: the server reaches the game through the runtime,
        # and the wiki the lookup skills serve is in the image. Sealed like the grader's box.
        box = await self._exit_stack.enter_async_context(provision_runtime(sealable(self.config.box)))
        await seal(box)
        self.box = box
        env_args = {**task.env_args, **task.game}
        start: dict[str, Any] = {}
        if task.checkpoint_every:
            if task.archive_dir is None:
                raise ValueError("checkpoint_every needs archive_dir, the host directory for the checkpoints")
            env_args.update(checkpoint_archive=CHECKPOINT_DIR, auto_checkpoint_every_n_calls=task.checkpoint_every)
            self.archive = Path(task.archive_dir)
            self.archive.mkdir(parents=True, exist_ok=True)
            self.attempt = task.attempt
        if task.resume_checkpoint is not None:
            await box.write(RESUME_TAR, Path(task.resume_checkpoint).read_bytes())
            start["resume_tar"] = RESUME_TAR
        process = await box.exec(["python", "-m", module], {})
        self.game = GameProcess(process)
        self._exit_stack.push_async_callback(self.game.close)
        reply = await self.game.request(
            {
                "op": "start",
                "digest": digest,
                "seed": task.seed,
                "max_calls": task.max_calls,
                "env_args": env_args,
                **start,
            }
        )
        if not reply["ok"]:
            raise RuntimeError(f"the game did not start: {reply['error']}")
        self.skills = reply["skills"]
        self.max_calls = task.max_calls
        self.seed = task.seed
        self.resumed = reply.get("resumed")

    def _serialized(self, fn: Callable) -> Callable:
        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            async with self._turn:
                return await fn(*args, **kwargs)

        return wrapper

    def register(self, mcp: MCPServer) -> None:
        # The skills are the game's own, read from the running game, so they are
        # served by replacing the server's own listing and dispatch (its request
        # handlers call these two methods) rather than declared as tools.
        mcp.list_tools = self.list_tools  # type: ignore[method-assign]
        mcp.call_tool = self._serialized(self._with_state(self.call_tool))  # type: ignore[method-assign]

    async def list_tools(self) -> list[Tool]:
        from mcp.types import Tool

        if self.editable:
            return [Tool(name=RUN, description=RUN_DESCRIPTION, inputSchema=RUN_SCHEMA)]
        tools = []
        for name, schema in self.skills.items():
            description = DESCRIPTIONS.get(name, schema.get("description", ""))
            for old, new in DESCRIPTION_EDITS.get(name, ()):
                description = description.replace(old, new)
            tools.append(
                Tool(
                    name=PUBLISHED.get(name, name),
                    description=description.strip(),
                    inputSchema=input_schema(schema.get("parameters") or {}),
                )
            )
        return tools

    async def call_tool(self, name: str, arguments: dict[str, Any], context: Context | None = None) -> CallToolResult:
        from mcp.types import CallToolResult, TextContent

        if self.editable:
            return await self._call_editable(name, dict(arguments or {}))
        skills = {PUBLISHED.get(skill, skill): skill for skill in self.skills}
        arguments = arguments or {}
        if name not in skills:
            # As the game refuses a skill it does not have, by the names the agent knows.
            reply = {"ok": False, "error": f"no such skill {name!r}", "available": sorted(skills)}
        elif extra := sorted(set(arguments) - set(self.skills[skills[name]].get("parameters") or {})):
            # Only the skill's own parameters reach the Hub, whose dispatch also takes internal ones (`env`, `obs`).
            reply = {"ok": False, "error": f"unexpected arguments {extra} for {name!r}"}
        else:
            reply = await self.game.request({"op": "call", "skill": skills[name], "args": arguments})
            # Publish first: the game has already played the call, so its keys belong in the record
            # even if copying a checkpoint out of the box fails.
            self._publish(reply)
            await self._pull_checkpoints(reply)
        text = skill_text(reply) if reply["ok"] else refusal_text(reply)
        return CallToolResult(content=[TextContent(type="text", text=text)], isError=not reply["ok"])

    async def _call_editable(self, name: str, arguments: dict[str, Any]) -> CallToolResult:
        from mcp.types import CallToolResult, TextContent

        def result(text: str, error: bool, structured: dict | None = None) -> CallToolResult:
            return CallToolResult(
                content=[TextContent(type="text", text=text)], isError=error, structuredContent=structured
            )

        if name == SEED:
            reply = await self.game.request({"op": "seed"})
            if not reply["ok"]:
                return result(refusal_text(reply), True)
            self.trees[reply["digest"]] = reply["digest"]
            return result(json.dumps({"digest": reply["digest"], "files": reply["files"]}), False)
        if name == PUT_SKILLS:
            digest, refused = await self._store(arguments)
            if refused is not None or digest is None:
                return result(refusal_text(refused or {"error": "unknown skill files"}), True)
            return result(json.dumps({"digest": digest}), False)
        if name != RUN:
            return result(json.dumps({"error": f"no such tool {name!r}", "available": [RUN]}), True)
        sent, call = arguments.pop(SKILLS_ARG, None), arguments.pop(CALL_ARG, None)
        if isinstance(call, str) and call in self.runs:
            return self.runs[call]
        if extra := sorted(set(arguments) - set(RUN_SCHEMA["properties"])):
            return result(json.dumps({"error": f"unexpected {extra}: the function's arguments go in args"}), True)
        digest, refused = await self._store(sent)
        if refused is not None:
            return result(refusal_text(refused), True)
        if digest is None:
            return result(json.dumps({"error": "the skill files did not arrive"}), True, UNKNOWN_SKILLS)
        file, args = arguments.get("file"), arguments.get("args")
        # Forms models often send: the file's full path, and the arguments as a JSON string.
        if isinstance(file, str) and file.startswith(SKILLS_DIR + "/"):
            file = file[len(SKILLS_DIR) + 1 :]
        if isinstance(args, str):
            with contextlib.suppress(ValueError):
                args = json.loads(args or "{}")
        reply = await self.game.request(
            {"op": "run", "digest": digest, "file": file, "function": arguments.get("function") or "main", "args": args}
        )
        self._publish(reply)
        done = result(skill_text(reply, editable=True) if reply["ok"] else refusal_text(reply), not reply["ok"])
        if isinstance(call, str):
            self.runs = {**dict(list(self.runs.items())[-15:]), call: done}
        return done

    async def _store(self, sent: Any) -> tuple[str | None, dict | None]:
        """The game's digest for the skill files a run names, storing any it carries:
        (digest, None), (None, None) when the game does not have them, or (None, refusal)."""
        if not isinstance(sent, dict):
            return None, None
        named = sent.get("digest")
        if sent.get("files") is None:
            return self.trees.get(named) if isinstance(named, str) else None, None
        base = sent.get("base")
        if base is not None and (base := self.trees.get(base) if isinstance(base, str) else None) is None:
            return None, None
        reply = await self.game.request({"op": "put_skills", "files": sent["files"], "base": base})
        if not reply["ok"]:
            return None, reply
        self.trees[reply["digest"]] = reply["digest"]
        if isinstance(named, str):
            self.trees[named] = reply["digest"]
        return reply["digest"], None

    async def _pull_checkpoints(self, reply: dict) -> None:
        """Copy the checkpoints this call saved out of the game's box, to `archive/a<attempt>-c<id>.tar`."""
        for saved in reply.get("checkpoints") or ():
            meta = saved["meta"]
            path = self.archive / f"a{self.attempt}-c{meta['id']}.tar"
            try:
                path.write_bytes(await self.box.read(saved["tar"]))
            except (OSError, vf.SandboxError) as error:
                # A lost checkpoint only narrows what later attempts can start from.
                self.copy_errors.append(f"c{meta['id']}: {error!r}")
                self.state.checkpoint_errors = [*self.game_errors, *self.copy_errors]
                continue
            self.checkpoints.append({"meta": meta, "tar": str(path)})
        self.state.checkpoints = list(self.checkpoints)

    def _publish(self, reply: dict) -> None:
        self.record.extend(reply.get("actions") or [])
        state = self.state
        state.record = list(self.record)
        state.resumed = self.resumed
        state.checkpoints = list(self.checkpoints)
        if "checkpoint_errors" in reply:
            self.game_errors = reply["checkpoint_errors"]
            state.checkpoint_errors = [*self.game_errors, *self.copy_errors]
        if reply["ok"]:
            state.calls_used = reply["calls_used"]
            state.terminated = reply["terminated"]
            state.budget_exhausted = 0 < self.max_calls <= reply["calls_used"]
        elif reply.get("budget_exhausted"):
            # Normally already set by the call that spent the budget; set again here in case
            # that call's state never arrived (a failed push, or an error after the call ran),
            # so the stop still fires on the next model request.
            state.budget_exhausted = True
        if "max_dlvl" in reply:
            state.live_max_dlvl = reply["max_dlvl"]
        self._log_progress(reply)

    def _log_progress(self, reply: dict) -> None:
        """One line per call to `$NETHACK_PROGRESS_DIR/<pid>.ndjson`, for watching games live.
        Host-side only: nothing here reaches the model."""
        directory = os.environ.get("NETHACK_PROGRESS_DIR")
        if not directory:
            return
        line = {
            "t": time.time(),
            "pid": os.getpid(),
            "seed": self.seed,
            "attempt": self.attempt,
            "ok": reply["ok"],
            "calls": reply.get("calls_used"),
            "terminated": reply.get("terminated"),
            "max_dlvl": reply.get("max_dlvl"),
            "codehack": any(s.startswith("ch_") for s in self.skills),
        }
        if match := STATUS_LINE.search(reply.get("observation") or ""):
            line.update(zip(("hp", "max_hp", "dlvl", "turn", "xl"), map(int, match.groups())))
        with open(os.path.join(directory, f"{os.getpid()}.ndjson"), "a") as f:
            f.write(json.dumps(line) + "\n")


__all__ = ["NetHackData", "NetHackState", "NetHackToolset", "NetHackToolsetConfig"]


if __name__ == "__main__":
    NetHackToolset.run()
