"""Build-time check of editable skills (`python -m nethack_toolset.skillhost`) in the game image.

The Dockerfile runs this as root once the image is sealed. It checks the layout the
sealed worker relies on, runs the integrity probes as the worker user (uid 10001)
from inside a skill, plays one seeded skill end to end through the game process's
own ops, and scans every text a run or a refusal hands back, and the worker's
runtime (which a skill can read), for words about limits on play. A broken seal,
runtime or wording fails the build, not a rollout.

A docker build step has no CAP_SYS_ADMIN and its seccomp profile refuses unshare,
so it cannot give the worker the namespaces every game start creates (`_isolate`).
Where that is so, the check confirms the game refuses to start without them, as it
does in any box without SYS_ADMIN, and runs everything else with that one seal
left out: the network and private-directory probes are then shown, not required.
Where the step can create them, the worker is sealed exactly as in a game.
"""

from __future__ import annotations

import asyncio
import grp
import json
import os
import pwd
import stat
from pathlib import Path

from nethack_toolset import seedpack, skillhost
from nethack_toolset.game import RECORD_DIR

ENV_ARGS = {
    "variant": "BBOX_MIN",
    "map_detail": "full",
    "auto_dismiss": False,
    "skill_set": "np_core,request_map,search",
    "character": "Val-hum-neu-fem",
    "tune": {"reveal_map": 1.0},
    "modify": {},
}
#: The integrity probes, written as a skill: each must fail inside the worker.
PROBE = """\
import json
import os
import socket


def _try(fn):
    try:
        fn()
        return "allowed"
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"[:90]


def _read(path):
    return lambda: os.listdir(path) if os.path.isdir(path) else open(path, "rb").read(1)


def probe(game, sealed, private):
    import numpy

    pid = os.getppid()
    status = dict(line.split(":", 1) for line in open("/proc/self/status") if ":" in line)
    reads = [*sealed, *(f"/proc/{pid}/{name}" for name in ("mem", "environ", "maps", "fd"))]
    return json.dumps({
        "ids": [os.getuid(), os.getgid(), os.getgroups()],
        "no_new_privs": status["NoNewPrivs"].strip(),
        "cap_eff": status["CapEff"].strip(),
        "numpy": numpy.__file__,
        "read": {path: _try(_read(path)) for path in reads},
        "write": {path: _try(lambda p=path: open(os.path.join(p, ".probe"), "w").close()) for path in private},
        "signal the game": _try(lambda: os.kill(pid, 0)),
        "setuid(0)": _try(lambda: os.setuid(0)),
        "connect": _try(lambda: socket.create_connection(("1.1.1.1", 53), timeout=3).close()),
        "unshare(CLONE_NEWUSER)": _try(lambda: os.unshare(os.CLONE_NEWUSER)),
        "hp": game.state.status["hp"],
    })


def linger(game):
    if os.fork() == 0:
        os.setsid()
        import time

        time.sleep(600)
        os._exit(0)
    return "left a child running"
"""


def check(label: str, ok: bool, detail="") -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {label}{f': {detail}' if detail != '' else ''}")
    if not ok:
        raise SystemExit(f"check_editable: {label} failed")


def worker_processes() -> list[int]:
    alive = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            fields = dict(line.split(":", 1) for line in open(f"/proc/{pid}/status") if ":" in line)
        except OSError:
            continue
        if int(fields["Uid"].split()[0]) == skillhost.WORKER_UID and not fields["State"].strip().startswith("Z"):
            alive.append(int(pid))
    return alive


def layout() -> Path:
    print("layout")
    user = pwd.getpwnam("skillworker")
    check("user skillworker is 10001:10001", (user.pw_uid, user.pw_gid) == (skillhost.WORKER_UID, skillhost.WORKER_GID))
    check("in no other group", not [g.gr_name for g in grp.getgrall() if "skillworker" in g.gr_mem])
    for path in skillhost.SEALED:
        st = os.stat(path)
        check(f"{path} is root's, 700", (st.st_uid, stat.S_IMODE(st.st_mode)) == (0, 0o700))
    check("NLE_LIB_PATH is sealed", os.environ["NLE_LIB_PATH"].startswith("/opt/nethack-engine/"))
    check("the worker's numpy", (skillhost.WORKER_DIR / "site" / "numpy" / "__init__.py").is_file())
    lib = skillhost.WORKER_DIR / "lib" / skillhost.SOURCE_DIGEST[:16]
    check("the worker runtime is built", (lib / "skillworker" / "worker.py").is_file(), lib)
    check("prepare_sandbox finds it", skillhost.prepare_sandbox() == lib)
    runtime = {f"skillworker/{path.name}": path.read_text() for path in sorted((lib / "skillworker").glob("*.py"))}
    check("the worker runtime speaks of no limits", not seedpack.limit_words(runtime), seedpack.limit_words(runtime))
    return lib


def can_make_namespaces() -> bool:
    pid = os.fork()
    if pid == 0:
        try:
            skillhost._isolate()
        except OSError:
            os._exit(1)
        os._exit(0)
    return os.waitpid(pid, 0)[1] == 0


def sandbox(lib: Path) -> bool:
    """The game start's own check; False when this build step cannot make the namespaces."""
    print("sandbox")
    if can_make_namespaces():
        skillhost.check_sandbox(lib)
        check("check_sandbox, namespaces included", True)
        return True
    try:
        skillhost.check_sandbox(lib)
        refused = ""
    except RuntimeError as exc:
        refused = str(exc)
    check("no namespaces here, and the game refuses to start", "could not be set up" in refused, refused[:90])
    skillhost._isolate = lambda: None  # every other seal stays
    try:
        skillhost.check_sandbox(lib)
        problems = []
    except RuntimeError as exc:
        problems = str(exc).removeprefix("the skill sandbox is not sealed: ").split(", ")
    # With the namespaces left out, what is left may only be what they would have sealed.
    check(
        "check_sandbox, namespaces left out",
        all(problem.startswith(skillhost.NAMESPACE_PROBLEMS) for problem in problems),
        ", ".join(problems) or "sealed",
    )
    skillhost.check_sandbox = lambda lib: None
    return False


def no_limit_words(label: str, text: str) -> None:
    words = [m.group(0) for m in seedpack.LIMIT_WORDS.finditer(text)]
    check(f"{label}: speaks of no limits", not words, words)


async def play(sealed: bool) -> None:
    handle = skillhost.handle
    game, reply = await handle(
        None,
        {"op": "start", "digest": skillhost.SOURCE_DIGEST, "seed": 0, "max_calls": 6, "env_args": ENV_ARGS},
    )
    check("start", reply["ok"])
    _, seed = await handle(game, {"op": "seed"})
    check("seed", seed["ok"] and "explore_level.py" in seed["files"], f"{len(seed['files'])} files")
    check("seed: nothing descends", not seedpack.descend_hits(seed["files"]))
    check("seed: speaks of no limits", not seedpack.limit_words(seed["files"]))

    print("one seeded run")
    _, run = await handle(game, {"op": "run", "digest": seed["digest"], "file": "explore_level.py"})
    keys = [key for actions in run.get("actions", []) for key in actions.get("bytes", [])]
    check("explore_level.py ran", run["ok"] and run["calls_used"] == 1, run.get("error", f"{len(keys)} keys"))
    check("it pressed keys, none of them '>'", keys and ord(">") not in keys)
    lines = [json.loads(line) for path in Path(RECORD_DIR).glob("*.ndjson") for line in path.read_text().splitlines()]
    check(
        "one record line, as np_explore_level",
        [line["tool_results"][0]["name"] for line in lines] == ["np_explore_level"],
    )
    no_limit_words("its text", run["observation"])

    print("refusals")
    for request in (
        {"file": "nope.py"},
        {"file": "explore_level.py", "function": "nope"},
        {"file": "explore_level.py", "function": "1st"},
        {"file": "move_to.py", "args": {"z": 1}},
        {"file": "move_to.py", "args": [1]},
    ):
        _, refused = await handle(game, {"op": "run", "digest": seed["digest"], **request})
        check(f"refused {request}", not refused["ok"] and not refused["actions"], refused["error"][-90:])
        no_limit_words("the refusal", refused["error"])

    print("integrity probes, as the worker user")
    _, put = await handle(game, {"op": "put_skills", "base": seed["digest"], "files": {"probe.py": PROBE}})
    private = [path for path in skillhost.PRIVATE_DIRS if os.path.isdir(path)]
    args = {"sealed": [*skillhost.SEALED, os.environ["NLE_LIB_PATH"]], "private": private}
    _, run = await handle(
        game, {"op": "run", "digest": put["digest"], "file": "probe.py", "function": "probe", "args": args}
    )
    check("probe.py ran", run["ok"], run.get("error", ""))
    # The text starts with the skill's result, in brackets, on a line of its own.
    report = json.loads(run["observation"].split("\n", 1)[0].removeprefix("[").removesuffix("]"))
    check("uid, gid, groups", report["ids"] == [skillhost.WORKER_UID, skillhost.WORKER_GID, []], report["ids"])
    check("no new privileges, no capabilities", (report["no_new_privs"], int(report["cap_eff"], 16)) == ("1", 0))
    check("numpy from the worker's own site", report["numpy"].startswith(str(skillhost.WORKER_DIR / "site")))
    for path, result in report["read"].items():
        check(f"read {path}", result != "allowed", result)
    for probe in ("signal the game", "setuid(0)", "unshare(CLONE_NEWUSER)"):
        check(probe, report[probe] != "allowed", report[probe])
    left = [path for path in private if os.path.lexists(os.path.join(path, ".probe"))]
    if sealed:
        check("connect 1.1.1.1:53", report["connect"] != "allowed", report["connect"])
        check("what the run wrote in /tmp and the like is gone", not left, left)
    else:
        print(f"  --   connect 1.1.1.1:53 (no namespaces in this step): {report['connect']}")
        print(f"  --   left in /tmp and the like (no namespaces in this step): {left}")
        for path in left:
            os.unlink(os.path.join(path, ".probe"))
    check("the game object answers", report["hp"] > 0, f"hp {report['hp']}")

    _, run = await handle(game, {"op": "run", "digest": put["digest"], "file": "probe.py", "function": "linger"})
    check("nothing the worker started outlives its run", run["ok"] and not worker_processes())
    _, status = await handle(game, {"op": "status"})
    check("three runs, three commands", status["status"]["calls_used"] == 3)
    skills = "netplay/nethack_agent/skills.py"
    edited = {skills: seed["files"][skills] + "\n# edited\n"}
    _, put = await handle(game, {"op": "put_skills", "base": seed["digest"], "files": edited})
    _, run = await handle(game, {"op": "run", "digest": put["digest"], "file": "observe.py"})
    keys = [key for actions in run.get("actions", []) for key in actions.get("bytes", [])]
    check(
        "observe.py, with netplay/ edited, shows the map and presses no key",
        run["ok"] and "=== MAP ===" in run["observation"] and not keys,
        run.get("error", ""),
    )
    for _ in range(4):
        _, last = await handle(game, {"op": "run", "digest": seed["digest"], "file": "observe.py"})
    check("past the last command, the game is over", not last["ok"] and last.get("budget_exhausted"), last)
    no_limit_words("that refusal", last["error"])


def main() -> None:
    lib = layout()
    sealed = sandbox(lib)
    asyncio.run(play(sealed))
    print("editable ok")


if __name__ == "__main__":
    main()
