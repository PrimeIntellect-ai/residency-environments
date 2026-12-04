"""The sealed worker: one skill run, spawned by the game process (`skillhost`).

    python3 -I -S -c <boot> <frames-in fd> <frames-out fd> <skills dir>

The game process sends `start` (file, function, args). The worker imports the
function and checks the arguments bind, then answers `ready` (or `refused`,
with the error). Only then does it receive the game as it stands and NetPlay's
memory, run `function(game, **args)`, and answer `done` with the result, the
error if it raised, and NetPlay's memory to keep for the next run. Anything the
skill prints goes to stdout/stderr, which the game process collects.

The game process may end a run early: it answers a key with `end`, or signals
the worker (SIGTERM, or SIGXCPU from the kernel). Either raises `RunEnded` in
the skill, and the worker still answers `done`, quietly, with NetPlay's memory.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import io
import os
import signal
import sys
import traceback
import warnings

from . import wire
from .game import Game, RunEnded

#: Characters of a result or traceback sent back; the game process shows fewer.
TEXT_KEEP = 1 << 16


#: The signals that end a run, held while a frame is on its way so none is cut in half.
ENDING = {signal.SIGTERM, signal.SIGXCPU}
_running = False


def _end_run(signum, frame) -> None:
    if _running:
        raise RunEnded


class Channel:
    def __init__(self, rfd: int, wfd: int) -> None:
        self.rfd, self.wfd = rfd, wfd
        self.frames = wire.FrameBuffer()

    def request(self, header: dict) -> tuple[dict, bytes]:
        held = signal.pthread_sigmask(signal.SIG_BLOCK, ENDING)
        try:
            self.send(header)
            return self.recv()
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, held)

    def send(self, header: dict, blob: bytes = b"") -> None:
        data = memoryview(wire.encode(header, blob=blob))
        while data:
            data = data[os.write(self.wfd, data) :]

    def recv(self) -> tuple[dict, bytes]:
        while (frame := self.frames.pop()) is None:
            chunk = os.read(self.rfd, 1 << 16)
            if not chunk:
                # The game process ended this run.
                os._exit(0)
            self.frames.feed(chunk)
        return frame


def _load(root: str, file: str, function: str):
    path = os.path.realpath(os.path.join(root, file))
    if not (path.startswith(root + os.sep) and path.endswith(".py") and os.path.isfile(path)):
        raise FileNotFoundError(f"no file {file!r}")
    dotted = os.path.relpath(path, root)[:-3].replace(os.sep, ".")
    if all(part.isidentifier() for part in dotted.split(".")):
        module = importlib.import_module(dotted)
    else:
        spec = importlib.util.spec_from_file_location("skill", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    fn = getattr(module, function, None)
    if not callable(fn):
        raise AttributeError(f"{file} has no function {function!r}")
    return fn


def _error_text(exc: BaseException, root: str) -> str:
    """The traceback, through the skill's own files only."""
    report = traceback.TracebackException.from_exception(exc)
    pending, seen = [report], set()
    while pending:
        part = pending.pop()
        if id(part) in seen:
            continue
        seen.add(id(part))
        part.stack = traceback.StackSummary.from_list([f for f in part.stack if f.filename.startswith(root + os.sep)])
        pending += [p for p in (part.__cause__, part.__context__) if p is not None]
    return "".join(report.format()).replace(root + os.sep, "")


def _run(fn, game: Game, args: dict, root: str) -> tuple[str | None, str | None, bool]:
    """(result, error, whether it returned) of `fn(game, **args)`."""
    global _running
    _running = True
    try:
        value = fn(game, **args)
        return ("" if value is None else str(value)[:TEXT_KEEP]), None, True
    except RunEnded:
        return None, None, False
    except BaseException as exc:
        return None, _error_text(exc, root)[-TEXT_KEEP:], False
    finally:
        _running = False


def _probe(start: dict) -> dict:
    """What the sandbox lets this process do; checked once when a game starts."""
    import socket

    checks = {"uid": os.getuid(), "gid": os.getgid(), "groups": os.getgroups()}
    with open("/proc/self/status") as status:
        checks["no_new_privs"] = any(line.split() == ["NoNewPrivs:", "1"] for line in status)
    try:
        socket.create_connection(("1.1.1.1", 53), timeout=2).close()
        checks["network"] = True
    except OSError:
        checks["network"] = False
    readable = []
    for path in sys.argv[4:]:
        try:
            os.listdir(path) if os.path.isdir(path) else open(path, "rb").close()
            readable.append(path)
        except OSError:
            pass
    checks["readable"] = readable
    wrote = []
    for directory in start.get("write") or ():
        try:
            with open(os.path.join(directory, start["marker"]), "w"):
                wrote.append(directory)
        except OSError:
            pass
    checks["wrote"] = wrote
    try:
        os.unshare(os.CLONE_NEWUSER)
        checks["namespaces"] = True
    except OSError:
        checks["namespaces"] = False
    import numpy

    # Room for a skill's own arrays, as well as numpy itself.
    checks["memory"] = int(numpy.ones(32 << 20).nbytes)
    return checks


def main() -> None:
    sys.stdout = io.TextIOWrapper(
        io.FileIO(1, "w", closefd=False), encoding="utf-8", errors="replace", write_through=True
    )
    sys.stderr = io.TextIOWrapper(
        io.FileIO(2, "w", closefd=False), encoding="utf-8", errors="replace", write_through=True
    )
    channel = Channel(int(sys.argv[1]), int(sys.argv[2]))
    root = os.path.realpath(sys.argv[3])
    start, _ = channel.recv()
    if start.get("op") == "probe":
        channel.send({"op": "probe", "checks": _probe(start)})
        return
    args = start.get("args") or {}
    # Python's own warnings (NetPlay has a few) are not the skill's output; a skill may turn them back on.
    warnings.simplefilter("ignore")
    sys.path.insert(0, root)
    try:
        fn = _load(root, start["file"], start["function"])
        inspect.signature(fn).bind(None, **args)
    except BaseException as exc:
        channel.send({"op": "refused", "error": _error_text(exc, root)[-TEXT_KEEP:]})
        return
    channel.send({"op": "ready"})
    game = Game(channel, *channel.recv())
    for signum in ENDING:
        signal.signal(signum, _end_run)
    try:
        result, error, returned = _run(fn, game, args, root)
    except RunEnded:
        result, error, returned = None, None, False
    signal.pthread_sigmask(signal.SIG_BLOCK, ENDING)
    memory = game.memory_out()
    # NetPlay's memory is behind the game if keys went past it, or if a run that sent keys was cut short.
    behind = game._behind or (not returned and game._sent > 0)
    channel.send(
        {"op": "done", "result": result, "error": error, "memory": memory is not None, "resync": behind},
        blob=memory or b"",
    )
