"""Runs programs for the grader with a limited environment, limited output and a time limit.
Code from the submission runs inside a bubblewrap sandbox."""

import os
import signal
import subprocess
import threading
import time
from pathlib import Path

ALLOWED_ENV = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TERM", "TMPDIR", "SHELL", "ELAN_HOME")
SYSTEM_DIRS = ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc")
MAX_CAPTURE = 8 << 20
MAX_LINE = 400
MAX_LISTED = 100
MIN_FILE_MAX = 1 << 20


def lean_env(ref: Path, toolchain: str) -> dict:
    env = {k: v for k, v in os.environ.items() if k in ALLOWED_ENV}
    env["PATH"] = f"{toolchain}:{env.get('PATH', '/usr/local/bin:/usr/bin:/bin')}"
    lp = [str(ref / ".lake/build/lib/lean")]
    lp += [str(d / ".lake/build/lib/lean") for d in sorted((ref / ".lake/packages").iterdir())]
    env["LEAN_PATH"] = ":".join(lp)
    return env


def clip(text: str, n: int = MAX_LINE) -> str:
    return text if len(text) <= n else text[:n] + f"...[{len(text) - n} more chars]"


def reference_secrets(ref: Path) -> list:
    out = [p for p in ref.iterdir() if p.name != ".lake"]
    out += [p for p in (ref / ".lake").iterdir() if p.name != "packages"] if (ref / ".lake").is_dir() else []
    return out


def sandboxed(cmd, writable: list, deny_read: list = (), readable: list | None = None) -> list:
    argv = ["bwrap", "--die-with-parent", "--new-session", "--unshare-all", "--cap-drop", "ALL"]
    if readable is None:
        argv += ["--ro-bind", "/", "/"]
    argv += ["--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"]
    if readable is not None:
        for d in SYSTEM_DIRS:
            argv += ["--ro-bind-try", d, d]
        for r in readable:
            r = os.path.realpath(r)
            argv += ["--ro-bind", r, r]
    for w in writable:
        r = os.path.realpath(w)
        argv += ["--bind", r, r]
    for d in deny_read:
        r = os.path.realpath(d)
        argv += ["--tmpfs", r] if os.path.isdir(r) else ["--ro-bind", "/dev/null", r]
    return argv + ["--", *cmd]


def check_file_limit(path: str = "/proc/sys/fs/file-max", minimum: int = MIN_FILE_MAX) -> None:
    try:
        value = int(Path(path).read_text().strip())
    except (OSError, ValueError):
        return
    if value < minimum:
        raise RuntimeError(
            f"fs.file-max is {value}, below {minimum}: raise it before grading (sysctl -w fs.file-max={minimum * 4})"
        )


def _drain(stream, keep: list, limit: int) -> None:
    size = 0
    while True:
        chunk = stream.read(1 << 16)
        if not chunk:
            return
        keep.append(chunk)
        size += len(chunk)
        while size - len(keep[0]) >= limit:
            size -= len(keep.pop(0))


def run(cmd, env, cwd=None, timeout=None) -> tuple[int, str, str, float]:
    t = time.time()
    p = subprocess.Popen(
        cmd,
        env=env,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    bufs = ([], [])
    threads = [
        threading.Thread(target=_drain, args=(s, b, MAX_CAPTURE), daemon=True)
        for s, b in zip((p.stdout, p.stderr), bufs)
    ]
    for th in threads:
        th.start()
    timed_out = False
    try:
        p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait()
    for th in threads:
        th.join(timeout=5)
    out, err = (b"".join(list(b)).decode("utf-8", "replace") for b in bufs)
    if timed_out:
        return 124, out, "timeout", time.time() - t
    return p.returncode, out, err, time.time() - t


def step_budget(deadline: float, cap: int, now: float | None = None) -> float | None:
    left = deadline - (time.time() if now is None else now)
    return None if left <= 1 else min(cap, left)
