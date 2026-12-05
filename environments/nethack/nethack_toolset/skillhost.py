"""The game with editable skills, run in the game's own box: `python -m nethack_toolset.skillhost`.

The same game process as `nethack_toolset.game` (one game, one JSON request and
reply per line, every engine key recorded, `start`/`status`/`call` unchanged),
plus three ops for editable mode:

- `seed`: the NetCore tree the agent starts with, as {path: text} (`seedpack`).
- `put_skills`: store a tree of skill files, given whole or as changes to a
  stored one (`base`); replies with its digest.
- `run`: run `function(game, **args)` from `file` of a stored tree. One run is
  one command: one record line, written by the Hub's `_apply_tool_call` exactly
  as for a fixed skill, with a relay adapter standing in for the skill.

The skill code runs in a sealed worker (`skillworker`): its own process, as an
unprivileged user, in network, IPC and mount namespaces of its own (with its own
empty /tmp, /dev/shm and the like), with rlimits, no new privileges, a seccomp
filter against new namespaces, and no way to read the engine, the Hub, the
record or this process. It reaches the game only through frames on a private
pipe: a key out, what the player sees back. This process never unpickles
anything the worker sends.
"""

from __future__ import annotations

import os

# numpy, which the engine's tables pull in, starts a pool of BLAS threads at import. The
# game needs none, and `Worker` forks this process to run `_seal` before exec, which is
# only safe while the process is single-threaded.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import asyncio
import contextlib
import ctypes
import errno
import functools
import hashlib
import importlib.util
import inspect
import json
import re
import resource
import select
import shutil
import signal
import struct
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import seedpack
from .game import RECORD_DIR, Game
from .skillworker import wire

HERE = Path(__file__).parent
#: Identifies this copy of the editable game (this file, the game it extends, the worker
#: runtime and the seed), so the tool server can refuse to drive a different one.
SOURCE_DIGEST = hashlib.sha256(
    b"".join(
        path.relative_to(HERE).as_posix().encode() + b"\0" + path.read_bytes()
        for path in [
            HERE / "skillhost.py",
            HERE / "game.py",
            HERE / "seedpack.py",
            *sorted((HERE / "skillworker").glob("*.py")),
            *sorted(p for p in (HERE / "netcore_seed").iterdir() if p.suffix in (".py", ".md")),
        ]
    )
).hexdigest()

WORKER_UID = WORKER_GID = 10001
#: Stored skill trees (`blobs/`, `trees/`) and the worker's per-run directory (`run/`).
SKILLS_DIR = Path("/var/lib/nethack-skills")
#: numpy for the worker (`site/`, installed with pip --target) and its runtime (`lib/`, built here).
WORKER_DIR = Path("/opt/skillworker")
#: What the worker must not read: the engine and its data, the Hub, this package, the record.
SEALED = ("/opt/nethack-engine", "/opt/nethack-hub", "/opt/nethack-play", RECORD_DIR)
WORKER_ENV = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "OPENBLAS_NUM_THREADS": "1"}

# Bounds on one run. They are never reported to the agent: a run that reaches one
# simply ends, and the result is the game as it then stands. MAX_KEYS bounds the
# agent's own code; a seeded skill run as seeded is bounded as fixed mode bounds it,
# by NetPlay itself, so that it presses the same keys in both modes (a `STANDALONE`
# one, which presses none, by no key at all).
MAX_KEYS = 200
CPU_SECONDS = 60
WALL_SECONDS = 90
START_SECONDS = 30
#: Once a run is told to end, the time its worker has to hand back NetPlay's memory.
END_SECONDS = 5


def _rosetta() -> bool:
    """Apple's x86 emulator (Docker on an Apple-silicon Mac, for local tests). It keeps
    about half a gigabyte of address space for itself in every process, and it cannot
    install a seccomp filter."""
    try:
        with open("/proc/cpuinfo") as cpuinfo:
            return "VirtualApple" in cpuinfo.read(4096)
    except OSError:
        return False


ROSETTA = _rosetta()
RLIMITS = (
    (resource.RLIMIT_AS, (4 if ROSETTA else 1) << 30),
    (resource.RLIMIT_CPU, CPU_SECONDS),
    (resource.RLIMIT_NPROC, 16),
    (resource.RLIMIT_NOFILE, 64),
    (resource.RLIMIT_FSIZE, 16 << 20),
    (resource.RLIMIT_CORE, 0),
)
#: Where anyone may write. The worker gets its own empty tmpfs on each (in its mount
#: namespace), gone with it, so nothing a run leaves there reaches the next run.
PRIVATE_DIRS = ("/tmp", "/var/tmp", "/run/lock", "/dev/shm", "/dev/mqueue")
PRIVATE_DIR_OPTIONS = b"size=16m,nr_inodes=4096,mode=1777"
#: What the agent's printed output keeps: bytes read from the worker, characters shown.
OUTPUT_KEEP = 1 << 16
OUTPUT_SHOWN = 8000
#: NetPlay's memory larger than this is not kept (the next run starts it afresh).
MEMORY_KEEP = 16 << 20
# What a tree of skill files may hold.
TREE_FILES = 2000
FILE_BYTES = 1 << 20
TREE_BYTES = 8 << 20
FILE_SUFFIXES = (".py", ".md", ".txt", ".json")
_PATH = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)*")

#: The record name of a run that is not one of the seeded skills.
RUN = "run"
#: A seeded skill's `main`, run as seeded (`SkillGame._dispatch`), is recorded under its
#: fixed-mode name, so the record line and the Hub's per-skill handling after the call
#: are fixed mode's.
SEEDED = {
    "explore_level.py": "np_explore_level",
    "move_to.py": "np_move_to",
    "melee_attack.py": "np_melee_attack",
    "kick.py": "np_kick",
    "press_key.py": "np_press_key",
    "apply.py": "np_apply",
    "rest.py": "np_rest",
    "pray.py": "np_pray",
    "search.py": "search",
    "observe.py": "request_map",
}
#: Seeded files that import nothing and press no key (fixed mode's `request_map`): one runs as
#: seeded while it is itself unedited, whatever the agent changed under netplay/, and can press
#: no key. The seed is refused if one imports anything (`seedpack.import_hits`).
STANDALONE = seedpack.STANDALONE
RUN_SCHEMA = {
    "description": "Run function(game, **args) from a skill file.",
    "parameters": {
        "file": {"type": "string", "description": "file"},
        "function": {"type": "string", "description": "function"},
        "args": {"type": "object", "description": "args"},
    },
}
GAME_OVER = {"ok": False, "error": "the game is over"}
NOT_STARTED = "the skill did not start"


class SkillFilesError(ValueError):
    pass


class SkillStore:
    """Trees of skill files, content-addressed, readable by the worker and written only here."""

    def __init__(self, root: Path = SKILLS_DIR) -> None:
        self.blobs, self.trees = root / "blobs", root / "trees"
        for directory in (root, self.blobs, self.trees):
            directory.mkdir(mode=0o755, parents=True, exist_ok=True)
            directory.chmod(0o755)
        self.manifests: dict[str, dict[str, str]] = {}
        self.sizes: dict[str, int] = {}
        self._seed: tuple[str, dict[str, str]] | None = None

    def tree(self, digest) -> Path | None:
        return self.trees / digest if isinstance(digest, str) and digest in self.manifests else None

    def seed(self) -> tuple[str, dict[str, str]]:
        """The NetCore tree the agent starts with: (digest, {path: text})."""
        if self._seed is None:
            files = seedpack.build_seed()
            self._seed = self.put(files), files
        return self._seed

    def as_seeded(self, digest: str, file: str, shadowed: Callable[[str], bool]) -> bool:
        """Whether `file` runs in tree `digest` exactly as in the seed: it and everything under
        netplay/ (unless `file` is `STANDALONE`) are the seed's, and nothing added at the top
        is imported in place of a seeded file or a module (`shadowed`): a package folder wins
        over a module file of the same name, so `explore_level/` stands in for `explore_level.py`."""
        seed, tree = self.manifests[self.seed()[0]], self.manifests.get(digest, {})
        if file not in seed or tree.get(file) != seed[file]:
            return False
        if file not in STANDALONE and {p: s for p, s in tree.items() if p.startswith("netplay/")} != {
            p: s for p, s in seed.items() if p.startswith("netplay/")
        }:
            return False

        def tops(manifest: dict[str, str]) -> set[tuple[str, bool]]:
            return {(p.split("/")[0].removesuffix(".py"), "/" in p) for p in manifest}

        seeded = {name for name, _ in tops(seed)}
        return not any(name in seeded or shadowed(name) for name, _ in tops(tree) - tops(seed))

    def put(self, files: dict, base: str | None = None) -> str:
        if base is not None and base not in self.manifests:
            raise SkillFilesError("unknown base skill files")
        if not isinstance(files, dict):
            raise SkillFilesError("files must map paths to text")
        manifest = dict(self.manifests.get(base, {}))
        for path, text in files.items():
            if text is None:
                manifest.pop(path, None)
                continue
            if not (isinstance(path, str) and _PATH.fullmatch(path)):
                raise SkillFilesError(f"cannot load {path!r}: not a file name under the skills directory")
            if not path.endswith(FILE_SUFFIXES):
                raise SkillFilesError(f"cannot load {path!r}: only .py, .md, .txt and .json files are loaded")
            if not isinstance(text, str):
                raise SkillFilesError(f"cannot load {path!r}: not text")
            data = text.encode("utf-8", errors="strict")
            if len(data) > FILE_BYTES:
                raise SkillFilesError(f"cannot load {path!r}: too big")
            manifest[path] = self._blob(data)
        if len(manifest) > TREE_FILES or sum(self.sizes[sha] for sha in manifest.values()) > TREE_BYTES:
            raise SkillFilesError("cannot load the skill files: too big")
        folders = {"/".join(parts[:i]) for parts in (p.split("/") for p in manifest) for i in range(1, len(parts))}
        if clash := sorted(folders & set(manifest)):
            raise SkillFilesError(f"cannot load {clash[0]!r}: it is both a file and a folder")
        digest = hashlib.sha256(json.dumps(sorted(manifest.items())).encode()).hexdigest()
        if digest not in self.manifests:
            self._materialize(digest, manifest)
            self.manifests[digest] = manifest
        return digest

    def _blob(self, data: bytes) -> str:
        sha = hashlib.sha256(data).hexdigest()
        path = self.blobs / sha
        if not path.exists():
            partial = path.with_suffix(".partial")
            partial.write_bytes(data)
            partial.chmod(0o644)
            partial.rename(path)
        self.sizes[sha] = len(data)
        return sha

    def _materialize(self, digest: str, manifest: dict[str, str]) -> None:
        final, partial = self.trees / digest, self.trees / f"{digest}.partial"
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(mode=0o755)
        for path, sha in manifest.items():
            target = partial / path
            for folder in reversed(target.relative_to(partial).parents[:-1]):
                (partial / folder).mkdir(mode=0o755, exist_ok=True)
            os.link(self.blobs / sha, target)
        shutil.rmtree(final, ignore_errors=True)
        partial.rename(final)


_STORE: SkillStore | None = None


def store() -> SkillStore:
    global _STORE
    if _STORE is None:
        _STORE = SkillStore()
    return _STORE


# --- the sealed worker -------------------------------------------------------------------

_libc = ctypes.CDLL(None, use_errno=True)
_libc.mount.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_ulong, ctypes.c_char_p)
_PR_SET_SECCOMP, _PR_SET_NO_NEW_PRIVS, _PR_SET_CHILD_SUBREAPER = 22, 38, 36
_MS_NOSUID, _MS_NODEV, _MS_REC, _MS_PRIVATE = 2, 4, 1 << 14, 1 << 18


def _check(result: int, what: str) -> None:
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, f"{what}: {os.strerror(error)}")


def _isolate() -> None:
    """As root: the worker's own network, IPC and mount namespaces (only root may make
    them), and in the last an empty tmpfs on every directory anyone may write."""
    os.unshare(os.CLONE_NEWNET | os.CLONE_NEWIPC | os.CLONE_NEWNS)
    _check(_libc.mount(None, b"/", None, _MS_REC | _MS_PRIVATE, None), "mount --make-rprivate /")
    for path in PRIVATE_DIRS:
        if os.path.isdir(path):
            _check(_libc.mount(b"tmpfs", path.encode(), b"tmpfs", _MS_NOSUID | _MS_NODEV, PRIVATE_DIR_OPTIONS), path)


# The worker's seccomp filter: per architecture (x86_64, and aarch64 for arm64 boxes), the
# syscalls it may not make. It never needs a namespace (unshare, setns, or clone with a
# namespace flag; clone3, whose flags a filter cannot read, reads as missing, and the C
# library falls back to clone), a mount, the kernel keyring (which outlives a process),
# bpf, userfaultfd, perf events or io_uring. Any other architecture or ABI is killed.
_X86_64, _AARCH64 = 0xC000003E, 0xC00000B7
_SYSCALLS = {
    _X86_64: (56, 435, (272, 308, 165, 166, 155, 248, 249, 250, 321, 323, 298, 425, 426, 427)),
    _AARCH64: (220, 435, (97, 268, 40, 39, 41, 217, 218, 219, 280, 282, 241, 425, 426, 427)),
}
_CLONE_NAMESPACES = 0x7E020000  # CLONE_NEWNS, NEWCGROUP, NEWUTS, NEWIPC, NEWUSER, NEWPID, NEWNET
_LD, _JEQ, _JGE, _JSET, _RET = 0x20, 0x15, 0x35, 0x45, 0x06
_ALLOW, _KILL = 0x7FFF0000, 0x80000000
_EPERM, _ENOSYS = 0x50000 | errno.EPERM, 0x50000 | errno.ENOSYS


def _seccomp_program() -> list[tuple[int, int, int, int]]:
    """The filter as classic BPF: (code, jump if true, jump if false, k) per instruction."""
    blocks = []
    for arch, (clone, clone3, denied) in _SYSCALLS.items():
        block = [(_LD, 0, 0, 0)]  # the syscall number
        if arch == _X86_64:
            block += [(_JGE, 0, 1, 0x40000000), (_RET, 0, 0, _EPERM)]  # the x32 ABI
        for number in denied:
            block += [(_JEQ, 0, 1, number), (_RET, 0, 0, _EPERM)]
        block += [(_JEQ, 0, 1, clone3), (_RET, 0, 0, _ENOSYS)]
        block += [(_JEQ, 0, 3, clone), (_LD, 0, 0, 16), (_JSET, 0, 1, _CLONE_NAMESPACES), (_RET, 0, 0, _EPERM)]
        blocks.append((arch, [*block, (_RET, 0, 0, _ALLOW)]))
    program = [(_LD, 0, 0, 4)]  # the architecture
    for i, (arch, _) in enumerate(blocks):
        program.append((_JEQ, len(blocks) - i + sum(len(b) for _, b in blocks[:i]), 0, arch))
    program.append((_RET, 0, 0, _KILL))
    return program + [instruction for _, block in blocks for instruction in block]


class _SockFprog(ctypes.Structure):
    _fields_ = (("len", ctypes.c_ushort), ("filter", ctypes.c_void_p))


_FILTER = ctypes.create_string_buffer(b"".join(struct.pack("=HBBI", *i) for i in _seccomp_program()))
_FPROG = _SockFprog(len(_seccomp_program()), ctypes.addressof(_FILTER))


def _seal() -> None:
    """In the forked child, before exec. Root drops to the worker: the namespaces first
    (only root may make them), then no new privileges, the user, the rlimits and the
    seccomp filter."""
    _isolate()
    with open("/proc/self/oom_score_adj", "w") as oom:
        oom.write("1000")
    _check(_libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), "prctl(PR_SET_NO_NEW_PRIVS)")
    os.setgroups([])
    os.setresgid(WORKER_GID, WORKER_GID, WORKER_GID)
    os.setresuid(WORKER_UID, WORKER_UID, WORKER_UID)
    for limit, value in RLIMITS:
        resource.setrlimit(limit, (value, value + 1 if limit == resource.RLIMIT_CPU else value))
    if _libc.prctl(_PR_SET_SECCOMP, 2, ctypes.byref(_FPROG), 0, 0) != 0 and not ROSETTA:
        _check(-1, "prctl(PR_SET_SECCOMP)")


def _kill_worker_processes() -> None:
    """SIGKILL every process the worker user owns, until none is left."""
    for _ in range(500):
        alive = []
        for entry in os.scandir("/proc"):
            if not entry.name.isdigit():
                continue
            try:
                with open(f"/proc/{entry.name}/status") as status:
                    fields = dict(line.split(":", 1) for line in status if ":" in line)
            except OSError:
                continue
            if int(fields.get("Uid", "-1").split()[0]) == WORKER_UID and not fields.get("State", "").strip().startswith(
                "Z"
            ):
                alive.append(int(entry.name))
        if not alive:
            return
        for pid in alive:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        time.sleep(0.01)
    print("skillhost: worker processes outlived SIGKILL", file=sys.stderr)


class RunOver(Exception):
    """The worker hung up, sent something that is not a frame, or ran out of time."""


class Worker:
    """One worker process and its three pipes: frames in, frames out, and its output."""

    def __init__(self, lib: Path, tree: Path, *extra: str) -> None:
        run_dir = SKILLS_DIR / "run"
        # Whatever the worker leaves running is reparented here, not to the box's first
        # process (which may never reap it), so `close` can reap it.
        _check(_libc.prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0), "prctl(PR_SET_CHILD_SUBREAPER)")
        _kill_worker_processes()
        shutil.rmtree(run_dir, ignore_errors=True)
        run_dir.mkdir(mode=0o700)
        os.chown(run_dir, WORKER_UID, WORKER_GID)
        boot = f"import sys; sys.path[:0] = {[str(lib), str(WORKER_DIR / 'site')]!r}; import skillworker.worker as w; w.main()"
        to_worker, from_game = os.pipe()
        from_worker, to_game = os.pipe()
        out_read, out_write = os.pipe()
        try:
            self.proc = subprocess.Popen(
                [sys.executable, "-I", "-S", "-c", boot, str(to_worker), str(to_game), str(tree), *extra],
                stdin=subprocess.DEVNULL,
                stdout=out_write,
                stderr=out_write,
                pass_fds=(to_worker, to_game),
                cwd=run_dir,
                env=WORKER_ENV,
                start_new_session=True,
                preexec_fn=_seal,
            )
        except BaseException:
            for fd in (from_game, from_worker, out_read):
                os.close(fd)
            raise
        finally:
            for fd in (to_worker, to_game, out_write):
                os.close(fd)
        self.wfd, self.rfd, self.ofd = from_game, from_worker, out_read
        for fd in (self.wfd, self.rfd, self.ofd):
            os.set_blocking(fd, False)
        self.frames = wire.FrameBuffer()
        self.pending = b""
        self.output = bytearray()
        self.closed = False

    def send(self, header: dict, arrays: dict | None = None, *, deadline: float, blob: bytes = b"") -> None:
        self.pending += wire.encode(header, arrays, blob)
        self._pump(deadline, want_frame=False)

    def recv(self, deadline: float) -> tuple[dict, bytes]:
        return self._pump(deadline, want_frame=True)

    def _pump(self, deadline: float, want_frame: bool):
        while True:
            if want_frame:
                try:
                    frame = self.frames.pop()
                except ValueError as exc:
                    raise RunOver("bad frame") from exc
                if frame is not None:
                    return frame
            elif not self.pending:
                return None
            left = deadline - time.monotonic()
            if left <= 0:
                raise RunOver("out of time")
            poller = select.poll()
            poller.register(self.rfd, select.POLLIN)
            if self.ofd is not None:
                poller.register(self.ofd, select.POLLIN)
            if self.pending:
                poller.register(self.wfd, select.POLLOUT)
            for fd, event in poller.poll(left * 1000):
                if fd == self.ofd:
                    self._read_output()
                elif fd == self.rfd:
                    chunk = self._read(self.rfd)
                    if chunk == b"":
                        raise RunOver("hung up")
                    self.frames.feed(chunk or b"")
                    if len(self.frames.data) > 4 + wire.HEADER_MAX + wire.SIZE_MAX:
                        raise RunOver("flooded")
                elif fd == self.wfd:
                    if event & (select.POLLERR | select.POLLHUP):
                        raise RunOver("hung up")
                    try:
                        self.pending = self.pending[os.write(self.wfd, self.pending) :]
                    except BlockingIOError:
                        pass
                    except OSError as exc:
                        raise RunOver("hung up") from exc

    @staticmethod
    def _read(fd: int) -> bytes | None:
        try:
            return os.read(fd, 1 << 16)
        except BlockingIOError:
            return None

    def _read_output(self) -> bool:
        """Keep what the worker printed (the start of it); False once nothing more is waiting."""
        chunk = self._read(self.ofd)
        if not chunk:
            if chunk == b"":
                os.close(self.ofd)
                self.ofd = None
            return False
        self.output += chunk[: max(0, OUTPUT_KEEP - len(self.output))]
        return True

    def interrupt(self) -> None:
        """Tell the worker to end the run (it raises in the skill, then hands back its memory)."""
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(self.proc.pid, signal.SIGTERM)

    def close(self) -> None:
        """End the worker and everything it started, and keep the rest of its output."""
        if self.closed:
            return
        self.closed = True
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.proc.pid, signal.SIGKILL)
        _kill_worker_processes()
        self.proc.wait()
        # Reap what the worker left behind (see __init__); a zombie would hold one of the
        # worker user's processes (RLIMIT_NPROC) for good.
        with contextlib.suppress(ChildProcessError):
            while os.waitpid(-1, os.WNOHANG)[0]:
                pass
        while self.ofd is not None and self._read_output():
            pass
        for fd in (self.wfd, self.rfd, self.ofd):
            if fd is not None:
                os.close(fd)
        self.ofd = None
        shutil.rmtree(SKILLS_DIR / "run", ignore_errors=True)

    def printed(self) -> str:
        text = self.output.decode("utf-8", errors="replace")
        return text if len(text) <= OUTPUT_SHOWN else text[:OUTPUT_SHOWN] + "\n..."


def prepare_sandbox() -> Path:
    """Seal what the worker must not read, and build the runtime it imports.

    The runtime is the worker package plus the pure-Python tables NetPlay imports
    from outside its own tree (the Hub's `nle`/`gradio`/`nle_language_wrapper`
    stand-ins and object table, the engine's action and glyph tables), copied
    where the worker may read them. The engine itself is not among them."""
    for path in SEALED:
        if os.path.exists(path):
            os.chmod(path, 0o700)
    WORKER_DIR.mkdir(mode=0o755, parents=True, exist_ok=True)
    lib = WORKER_DIR / "lib" / SOURCE_DIGEST[:16]
    if lib.is_dir():
        return lib
    import compileall

    from nethack_harness.tools import netplay_true

    engine_tables = Path(importlib.util.find_spec("nethack_core").submodule_search_locations[0])
    partial = lib.with_name(lib.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    skip = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(HERE / "skillworker", partial / "skillworker", ignore=skip)
    for name in ("nle", "nle_shim_data", "nle_language_wrapper", "gradio"):
        shutil.copytree(netplay_true._VENDOR / name, partial / name, ignore=skip)
    (partial / "nethack_core").mkdir()
    (partial / "nethack_core" / "__init__.py").write_text('"""The engine\'s action and glyph tables only."""\n')
    for name in ("actions.py", "glyphs.py"):
        shutil.copyfile(engine_tables / name, partial / "nethack_core" / name)
    (partial / "gymnasium").mkdir()
    (partial / "gymnasium" / "__init__.py").write_text(
        '"""NetPlay names gymnasium.Env in an annotation only."""\n\n\nclass Env:\n    pass\n'
    )
    compileall.compile_dir(partial, ddir=str(lib), quiet=1)
    for directory, _, names in os.walk(partial):
        os.chmod(directory, 0o755)
        for name in names:
            os.chmod(os.path.join(directory, name), 0o644)
    partial.rename(lib)
    return lib


#: What `check_sandbox` finds when the worker has no namespaces of its own (`_isolate`).
NAMESPACE_PROBLEMS = ("has a network", "shares ")


def check_sandbox(lib: Path) -> None:
    """Start one worker and refuse to play unless it is sealed."""
    empty = store().trees / "empty"
    empty.mkdir(mode=0o755, exist_ok=True)
    probes = [*SEALED, os.environ.get("NLE_LIB_PATH", ""), f"/proc/{os.getpid()}/mem"]
    marker = f".skillworker-probe-{os.getpid()}"
    try:
        worker = Worker(lib, empty, *[p for p in probes if p])
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            "the skill sandbox could not be set up: the game process must be root with CAP_SYS_ADMIN, "
            f"for the worker's namespaces ({type(exc).__name__}: {exc})"
        ) from exc
    try:
        deadline = time.monotonic() + START_SECONDS
        worker.send({"op": "probe", "write": list(PRIVATE_DIRS), "marker": marker}, deadline=deadline)
        header, _ = worker.recv(deadline)
    except RunOver:
        header = None
    finally:
        worker.close()
    if header is None:
        raise RuntimeError(f"the skill sandbox did not start: {worker.printed()}")
    checks = header.get("checks", {})
    # What the worker wrote in its own /tmp and the like must not be here.
    shared = [path for path in PRIVATE_DIRS if os.path.lexists(os.path.join(path, marker))]
    for path in shared:
        os.unlink(os.path.join(path, marker))
    problems = [
        problem
        for problem, bad in (
            ("not the worker user", (checks.get("uid"), checks.get("gid")) != (WORKER_UID, WORKER_GID)),
            ("has supplementary groups", checks.get("groups") != []),
            ("may gain privileges", not checks.get("no_new_privs")),
            ("may make namespaces", checks.get("namespaces") is not False and not ROSETTA),
            ("has a network", checks.get("network") is not False),
            (f"shares {' '.join(shared)}", bool(shared)),
            (f"can read {checks.get('readable')}", checks.get("readable") != []),
        )
        if bad
    ]
    if problems:
        raise RuntimeError(f"the skill sandbox is not sealed: {', '.join(problems)}")


# --- what the worker sees ----------------------------------------------------------------

_FRAME_FIELDS = (
    "glyphs",
    "chars",
    "colors",
    "blstats",
    "message",
    "inv_strs",
    "inv_letters",
    "tty_chars",
    "tty_colors",
    "tty_cursor",
    "misc",
)


def _object_class_glyphs():
    """glyph -> the glyph the worker sees: an object shows as its class's first object,
    so an unidentified item's glyph does not name it; rocks (boulders, statues) stay."""
    import nle.nethack as nh
    import numpy as np
    from nle_shim_data.objects_table import OBJECT_TABLE

    table = np.arange(nh.MAX_GLYPH + 1, dtype=np.int16)
    first: dict[int, int] = {}
    for index, (_, _, cls) in enumerate(OBJECT_TABLE):
        first.setdefault(cls, index)
        if cls != nh.ROCK_CLASS:
            table[nh.GLYPH_OBJ_OFF + index] = nh.GLYPH_OBJ_OFF + first[cls]
    return table


@dataclass
class _Run:
    worker: Worker
    deadline: float
    name: str
    max_keys: int | None
    result: str | None = None
    error: str | None = None
    #: A `STANDALONE` file run as seeded: it neither loads nor keeps NetPlay's memory.
    alone: bool = False


class SkillGame(Game):
    """`Game`, plus skill files run in the sealed worker."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        #: NetPlay's agent between runs, as the worker pickled it; never unpickled here. The
        #: latest, which the agent's own code (`run`) loads.
        self.memory: bytes | None = None
        #: Keys reached the game that `memory` has not seen (the next run catches it up).
        self.resync = False
        #: The same for seeded runs: the memory the last seeded run wrote, so nothing the agent's
        #: code puts in NetPlay's memory runs under a seeded name, and whether keys reached the
        #: game that it has not seen, as seeded runs report it and keys show, never as that code does.
        self.seeded_memory: bytes | None = None
        self.seeded_resync = False
        self.lib: Path | None = None
        self._run: _Run | None = None
        self._glyph_view = None

    async def start(self) -> None:
        await super().start()
        from nethack_harness.tools import netplay_true
        from nethack_harness.tools.skills import registry

        # `call` keeps exactly fixed mode's skills (cached here, before `run` is allowed);
        # `run` is reachable only through the `run` op.
        _ = self.skills
        registry.register(RUN, schema=RUN_SCHEMA)(self._relay_for(["file", "function", "args"]))
        self.env._allowed_skill_names.add(RUN)
        # Fixed mode drops NetPlay's agent whenever the Hub clears a prompt after a skill;
        # so does this game, by dropping the memory the next run would restore.
        reset_agent_cache = netplay_true.reset_agent_cache

        def reset_agent_and_memory() -> None:
            reset_agent_cache()
            self.memory, self.resync = None, False
            self.seeded_memory, self.seeded_resync = None, False

        netplay_true.reset_agent_cache = reset_agent_and_memory
        self._glyph_view = _object_class_glyphs()
        self.lib = prepare_sandbox()
        check_sandbox(self.lib)

    def _refusal(self) -> dict | None:
        if self.terminated:
            return {**GAME_OVER, "terminated": True}
        if 0 < self.max_calls <= self.calls:
            return {**GAME_OVER, "budget_exhausted": True}
        return None

    async def run(self, digest, file, function="main", args=None) -> dict:
        """Run one skill: one command, unless it is refused before it starts."""
        from nethack_harness.prompt.content import content_to_text

        if refusal := self._refusal():
            return refusal
        tree = store().tree(digest)
        if tree is None:
            return {"ok": False, "error": "unknown skill files"}
        if not (isinstance(file, str) and _PATH.fullmatch(file) and file.endswith(".py") and (tree / file).is_file()):
            return {"ok": False, "error": f"no skill file {file!r}"}
        if not (isinstance(function, str) and function.isidentifier()):
            return {"ok": False, "error": f"{function!r} is not a function name"}
        args = {} if args is None else args
        if not isinstance(args, dict):
            return {"ok": False, "error": "args must be an object of named arguments"}
        try:
            worker = Worker(self.lib, tree)
        except Exception:
            traceback.print_exc()
            return {"ok": False, "error": NOT_STARTED}
        try:
            deadline = time.monotonic() + START_SECONDS
            try:
                worker.send({"op": "start", "file": file, "function": function, "args": args}, deadline=deadline)
                header, _ = worker.recv(deadline)
            except RunOver:
                header = {}
            if header.get("op") != "ready":
                worker.close()
                error = header.get("error") if header.get("op") == "refused" else NOT_STARTED
                return {"ok": False, "error": _joined(worker.printed(), str(error)[-OUTPUT_SHOWN:])}
            name, record_args = self._dispatch(digest, file, function, args)
            alone = name != RUN and file in STANDALONE
            max_keys = MAX_KEYS if name == RUN else 0 if alone else None
            self._run = _Run(worker, time.monotonic() + WALL_SECONDS, name, max_keys, alone=alone)
            with self._relaying(name, record_args), self._rendering() as rendered:
                content = await self.env._apply_tool_call(self.state, name, record_args)
            self.calls += 1
        finally:
            run, self._run = self._run, None
            worker.close()
        output = _joined(worker.printed(), run.error[-OUTPUT_SHOWN:] if run.error else "")
        text = content_to_text(content) if content else self.observation()
        observation = _with_output(text, rendered[-1] if rendered else None, output)
        return {
            "ok": True,
            "observation": observation,
            "calls_used": self.calls,
            "calls_remaining": self.calls_remaining,
            "terminated": self.terminated,
        }

    def _dispatch(self, digest: str, file: str, function: str, args: dict) -> tuple[str, dict]:
        """The record name and arguments of a run: a seeded skill's own when its file runs as
        seeded (`as_seeded`; an edited copy, or one that would import edited or added files,
        is the agent's code: `run`)."""
        name = SEEDED.get(file) if function == "main" else None
        reserved = {"env", "obs", "name", "_skill_name", "_env", "_obs"}
        if (
            name in self.env._allowed_skill_names
            and all(k.isidentifier() and k not in reserved for k in args)
            and store().as_seeded(digest, file, self._shadows)
        ):
            return name, dict(args)
        return RUN, {"file": file, "function": function, "args": args}

    @functools.cached_property
    def _modules(self) -> frozenset[str]:
        """Top-level modules the worker can import from outside the skill files."""
        names = set(sys.stdlib_module_names)
        for directory in (self.lib, WORKER_DIR / "site"):
            names |= {entry.split(".")[0] for entry in os.listdir(directory)}
        return frozenset(names)

    def _shadows(self, name: str) -> bool:
        return name in self._modules

    def _relay_for(self, arg_names) -> Callable:
        """The registry entry a run goes through: the Hub passes it what it filters by
        this signature, and it takes the real arguments from the run itself."""

        def relay(env, obs, **_):
            return self._relay(env)

        relay.__signature__ = inspect.Signature(
            [
                inspect.Parameter("env", inspect.Parameter.POSITIONAL_OR_KEYWORD),
                inspect.Parameter("obs", inspect.Parameter.POSITIONAL_OR_KEYWORD),
                *(inspect.Parameter(n, inspect.Parameter.KEYWORD_ONLY, default=None) for n in arg_names),
            ]
        )
        return relay

    @contextlib.contextmanager
    def _relaying(self, name: str, record_args: dict):
        from nethack_harness.tools.skills import registry

        if name == RUN:
            yield
            return
        original = registry._skills[name]
        registry._skills[name] = self._relay_for(list(record_args))
        try:
            yield
        finally:
            registry._skills[name] = original

    @contextlib.contextmanager
    def _rendering(self):
        """Note the rendered game state, so the skill's output can go just before it."""
        render = self.env._render_obs_text
        rendered: list[str] = []

        def noting(*args, **kwargs):
            text = render(*args, **kwargs)
            rendered.append(text)
            return text

        self.env._render_obs_text = noting
        try:
            yield rendered
        finally:
            del self.env._render_obs_text

    def _relay(self, core_env):
        """Step the engine for the worker until its run ends. Never raises: whatever
        happens, the Hub gets the game as it now stands."""
        import numpy as np
        from nethack_harness.tools import netplay_true
        from nethack_harness.tools.skills import SkillResult

        run = self._run
        engine = netplay_true.NetPlayEngineEnv(core_env)
        engine.reset()
        baseline, seen = engine.last_raw, []
        describe = netplay_true._tile_describer(core_env)
        keys, done = 0, None
        try:
            header, arrays = self._frame(engine, describe)
            if run.alone:
                memory, header["resync"] = None, False
            elif run.name == RUN:
                memory, header["resync"] = self.memory, self.resync
            else:
                memory, header["resync"] = self.seeded_memory, self.seeded_resync
            run.worker.send(header, arrays, deadline=run.deadline, blob=memory or b"")
            # Once a run reaches a bound it is ending: the worker is told, every key it still
            # sends is answered `end` and not pressed, and it has END_SECONDS to say `done`.
            ending, deadline = False, run.deadline
            while True:
                try:
                    header, tail = run.worker.recv(deadline)
                except RunOver as exc:
                    if ending or str(exc) != "out of time":
                        raise
                    ending, deadline = True, time.monotonic() + END_SECONDS
                    run.worker.interrupt()
                    continue
                if header.get("op") == "done":
                    done = header, tail
                    break
                key = header.get("key")
                if header.get("op") != "key" or type(key) is not int or not 0 <= key <= 255:
                    break
                spent = run.max_keys is not None and keys >= run.max_keys
                if not ending and (spent or engine.terminated or engine.truncated):
                    ending, deadline = True, time.monotonic() + END_SECONDS
                if ending:
                    run.worker.send({"op": "end"}, deadline=deadline)
                    continue
                keys += 1
                stepped = engine.steps
                engine.step(key)
                if engine.steps > stepped:
                    seen.append(engine.last_raw)
                run.worker.send(*self._frame(engine, describe), deadline=run.deadline)
        except RunOver:
            pass
        except Exception:
            traceback.print_exc()
        finally:
            run.worker.close()
        self._keep_memory(run, done, keys)
        if run.name != "search":
            # As fixed mode does after a NetPlay skill: log the kills printed along the way.
            try:
                from nethack_harness.prompt.corpse_age import note_kills
                from nethack_harness.prompt.tty_screen import new_messages_per_step

                for obs, new in new_messages_per_step(seen, baseline):
                    if new:
                        note_kills({"env": core_env}, new, int(np.asarray(obs.blstats)[20]))
            except Exception as exc:
                netplay_true._swallowed("skillhost.kill_log", exc)
        return SkillResult(
            actions=[],
            feedback=run.result or "",
            pre_executed=True,
            pre_reward=engine.reward_acc,
            final_obs=engine.last_raw,
            pre_terminated=engine.terminated,
            pre_truncated=engine.truncated,
            pre_visible_obs=seen,
        )

    def _keep_memory(self, run: _Run, done: tuple[dict, bytes] | None, keys: int) -> None:
        """Take the run's result, and NetPlay's memory for the next run: a seeded run's for
        every run, the agent's code's only for its own next run. Fixed mode's Hub `search`
        steps the game without NetPlay and NetPlay does not catch up with it, so a seeded
        search run leaves the seeded runs' memory as it was."""
        if done is None:
            # No `done`: the memory, if any, is the one from before this run.
            if keys:
                self.resync = self.memory is not None
                if run.name != "search":
                    self.seeded_resync = self.seeded_memory is not None
            return
        header, tail = done
        result, error = header.get("result"), header.get("error")
        run.result = result if isinstance(result, str) else None
        run.error = error if isinstance(error, str) else None
        if run.alone:
            return
        wrote = header.get("memory") is True
        if wrote:
            memory = wire.blob_of(header, tail)
            memory = memory if 0 < len(memory) <= MEMORY_KEEP else None
        if run.name == RUN:
            if wrote:
                self.memory = memory
            self.resync = bool(header.get("resync")) and self.memory is not None
            if keys:
                self.seeded_resync = self.seeded_memory is not None
            return
        if wrote:
            self.memory = self.seeded_memory = memory
        if run.name != "search":
            self.seeded_resync = bool(header.get("resync")) and self.seeded_memory is not None
        if wrote:
            self.resync = bool(header.get("resync")) and self.memory is not None
        elif keys:
            self.resync = self.memory is not None

    def _frame(self, engine, describe) -> tuple[dict, dict]:
        """What the player sees now, as a frame for the worker."""
        import nle.nethack as nh
        import numpy as np
        from nethack_core.glyphs import glyph_is_monster, glyph_is_pet
        from nethack_harness.tools import netplay_true

        obs = engine.last_raw
        arrays = {name: np.ascontiguousarray(getattr(obs, name)) for name in _FRAME_FIELDS}
        arrays["glyphs"] = np.take(self._glyph_view, arrays["glyphs"], mode="clip")
        arrays["blstats"] = arrays["blstats"].copy()
        arrays["blstats"][9] = 0  # the score
        hero = (int(arrays["blstats"][0]), int(arrays["blstats"][1]))
        monsters = []
        for y, x in zip(*np.nonzero(glyph_is_monster(arrays["glyphs"]))):
            x, y = int(x), int(y)
            if (x, y) == hero:
                continue
            text = (describe(x, y) if describe else None) or ""
            low = text.lower()
            said = low.startswith(("peaceful ", "tame "))
            # What `;` shows, as fixed mode hands it to NetPlay (`_visible_hostiles`), when it is about
            # this monster: peaceful or tame, naming its species, or a proper name. Text about the
            # square reads to NetPlay as no text at all, so it falls back on the always-peaceful species.
            species = (nh.permonst(nh.glyph_to_mon(int(arrays["glyphs"][y, x]))).mname or "monster").lower()
            about = said or species in low or text[:1].isupper()
            monsters.append(
                {
                    "x": x,
                    "y": y,
                    "char": chr(int(arrays["chars"][y, x])),
                    "peaceful": said or bool(glyph_is_pet(int(arrays["glyphs"][y, x]))),
                    "text": text if about else None,
                }
            )
        header = {
            "op": "obs",
            "terminated": bool(engine.terminated),
            "truncated": bool(engine.truncated),
            "monsters": monsters,
            "spoiling": netplay_true._spoiling_now(engine._env),
        }
        return header, arrays


def _joined(*parts: str) -> str:
    return "\n".join(part.rstrip("\n") for part in parts if part)


def _with_output(text: str, rendered: str | None, output: str) -> str:
    """The skill's output between its result and the game state."""
    if not output:
        return text
    if rendered and text.endswith(rendered):
        head = text[: len(text) - len(rendered)].rstrip("\n")
        return f"{head}\n{output}\n\n{rendered}" if head else f"{output}\n\n{rendered}"
    return f"{output}\n\n{text}"


async def handle(game: SkillGame | None, request: dict) -> tuple[SkillGame | None, dict]:
    op = request["op"]
    if op == "start":
        if request["digest"] != SOURCE_DIGEST:
            raise RuntimeError(
                "the game image carries a different nethack_toolset.skillhost than the environment; "
                "rebuild it with scripts/nethack/push.sh and point DEFAULT_EDITABLE_IMAGE at the new tag"
            )
        game = SkillGame(seed=request["seed"], max_calls=request["max_calls"], env_args=request["env_args"])
        await game.start()
        return game, {"ok": True, "skills": game.skills}
    if op == "seed":
        digest, files = store().seed()
        return game, {"ok": True, "digest": digest, "files": files}
    if op == "put_skills":
        try:
            return game, {"ok": True, "digest": store().put(request.get("files"), request.get("base"))}
        except (SkillFilesError, UnicodeError) as exc:
            return game, {"ok": False, "error": str(exc)}
    if game is None:
        return game, {"ok": False, "error": "no game has started"}
    if op == "observe":
        return game, {"ok": True, "observation": game.observation()}
    if op == "status":
        return game, {"ok": True, "status": game.status()}
    if op in ("call", "run"):
        if op == "call":
            reply = await game.call(request["skill"], request.get("args") or {})
        else:
            reply = await game.run(
                request.get("digest"), request.get("file"), request.get("function", "main"), request.get("args")
            )
        reply["actions"] = game.new_actions()
        reply["max_dlvl"] = int(game.state.get("max_dlvl_reached") or 1)
        return game, reply
    return game, {"ok": False, "error": f"unknown op {op!r}"}


async def serve(replies) -> None:
    # Requests are served one at a time and nothing else runs on the loop, so
    # stdin is read on this thread: the process stays single-threaded, as
    # `Worker` needs for the fork that runs `_seal` before exec.
    game = None
    while line := sys.stdin.readline():
        try:
            game, reply = await handle(game, json.loads(line))
        except Exception as exc:
            traceback.print_exc()
            reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        replies.write(json.dumps(reply) + "\n")
        replies.flush()


def main() -> None:
    replies = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    asyncio.run(serve(replies))


if __name__ == "__main__":
    main()
