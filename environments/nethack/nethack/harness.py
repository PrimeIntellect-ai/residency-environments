"""The `null` harness with retries that outlast a busy provider and a dropped request.

verifiers' `null` program fails a whole game on two transient faults:

- A model call gets the OpenAI SDK's default of 2 retries, about 1.5 s of backoff, so a
  short run of 429s from the provider ends the rollout with ProviderError.
- Before each tool call it asks the rollout's gate (`POST /tool`, through the same
  tunnel as the model) whether to run it, once and without a retry, so a single 502 or
  reset there ends the rollout with HarnessError. The gate is on because the game's
  stops are request stops.

This harness runs the same program with the model retries raised and the gate request
retried, and is otherwise `null`: only the game's tools, the same prompt and the same
multi-turn resume. Asking the gate again is safe: for a call the model proposed, it
returns the verdict already recorded for that call.

With editable skills it also offers `bash` and `edit`, puts the NetCore skill files the
game hands out in `/workspace/skills`, and sends them along with every `nethack_run`.
"""

from __future__ import annotations

import json

from pydantic import Field
from verifiers.v1.errors import HarnessError
from verifiers.v1.harness import Harness
from verifiers.v1.harnesses.null.harness import NullHarness, NullHarnessConfig
from verifiers.v1.harnesses.utils.launch import CHAT_PROGRAM_SOURCE, launch_chat_program
from verifiers.v1.runtimes import Runtime

MODEL_MAX_RETRIES = 10
"""The SDK backs off 0.5 s doubling to 8 s per retry, so 10 retries wait about a minute."""

GATE_ATTEMPTS = 6

#: Where the editable skills live in the agent's box (see `editable_skills`).
SKILLS_DIR = "/workspace/skills"
#: Writes the skill files the game starts the agent with (the tool server's hidden `seed`
#: tool) into the skills directory, all at once. Runs in the agent's box: argv is the tool
#: server's address and the directory. MCP's stateless protocol, standard library only.
SEED = """
import json, os, pathlib, shutil, sys, time, urllib.error, urllib.request
url, root = sys.argv[1], pathlib.Path(sys.argv[2])
version = "2026-07-28"
meta = {
    "io.modelcontextprotocol/protocolVersion": version,
    "io.modelcontextprotocol/clientInfo": {"name": "nethack-skills", "version": "1"},
    "io.modelcontextprotocol/clientCapabilities": {},
}
body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "seed", "arguments": {}, "_meta": meta}}
headers = {
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream",
    "MCP-Protocol-Version": version,
    "MCP-Method": "tools/call",
    "MCP-Name": "seed",
}
request = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
for attempt in range(1, 7):
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            reply = json.loads(response.read())
        break
    except urllib.error.URLError as error:
        code = getattr(error, "code", 500)
        if attempt == 6 or not (code == 429 or code >= 500):
            raise
    time.sleep(min(30.0, 0.5 * 2**attempt))
result = reply.get("result") or sys.exit(f"seed: {reply.get('error')}")
text = "".join(block.get("text", "") for block in result.get("content", []))
if result.get("isError"):
    sys.exit(f"seed: {text}")
partial = root.with_name(root.name + ".partial")
shutil.rmtree(partial, ignore_errors=True)
for name, data in json.loads(text)["files"].items():
    path = partial / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data)
os.rename(partial, root)
"""
#: Prints the skills directory as {path: text}; files over 64 KB, and past 1 MB in
#: all, are noted by size only.
SNAPSHOT = f"""
import json, pathlib
root, out, total = pathlib.Path({SKILLS_DIR!r}), {{}}, 0
# The sandboxed bash owns this tree: never follow a link it planted out of it.
for path in sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink()
                   and p.resolve().is_relative_to(root.resolve()) and "__pycache__" not in p.parts):
    data = path.read_bytes()
    total += len(data)
    name = str(path.relative_to(root))
    out[name] = data.decode("utf-8", "replace") if len(data) <= 65536 and total <= 1 << 20 else f"<{{len(data)}} bytes>"
print(json.dumps(out))
"""


def _patch(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError(
            "the installed verifiers chat program changed; update nethack/harness.py "
            f"(expected exactly one {old.splitlines()[0].strip()!r})"
        )
    return source.replace(old, new)


#: Inserted into the chat program: `nethack_run` carries the agent's skill files. Content
#: addressed, as the game stores them (`nethack_toolset.skillhost.SkillStore`): a run sends
#: the files that changed since the last one, or only the digest when none did, and all of
#: them when the game does not know the tree (a resumed turn starts with no memory of it).
RUN_SKILL = (
    f"\nSKILLS_DIR = {SKILLS_DIR!r}\n"
    + r'''
import hashlib
import os
import re
import uuid

SKILLS_TOOL = "nethack_run"
SKILLS_ARG, CALL_ARG = "_skills", "_call"
SKILL_SUFFIXES = (".py", ".md", ".txt", ".json")
SKILL_PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
skills_sent = {"digest": None, "manifest": {}}


def skill_tree():
    """The files the game loads from the skills directory as {path: text}, their
    sha256 and the tree's digest, computed as the game computes it."""
    files = {}
    for directory, folders, names in os.walk(SKILLS_DIR):
        folders[:] = sorted(f for f in folders if f != "__pycache__" and SKILL_PART.fullmatch(f))
        for name in sorted(names):
            if not SKILL_PART.fullmatch(name) or not name.endswith(SKILL_SUFFIXES):
                continue
            path = os.path.join(directory, name)
            # The sandboxed bash owns this tree: never follow a link it planted out of it.
            if os.path.islink(path) or not os.path.realpath(path).startswith(os.path.realpath(SKILLS_DIR) + os.sep):
                continue
            try:
                with open(path, "rb") as handle:
                    files[os.path.relpath(path, SKILLS_DIR)] = handle.read().decode("utf-8")
            except (OSError, UnicodeDecodeError):
                continue
    manifest = {path: hashlib.sha256(text.encode()).hexdigest() for path, text in files.items()}
    return files, manifest, hashlib.sha256(json.dumps(sorted(manifest.items())).encode()).hexdigest()


async def run_skill(servers, dispatch, name, arguments):
    files, manifest, digest = await asyncio.to_thread(skill_tree)
    if skills_sent["digest"] in (None, digest):
        skills = {"digest": digest}
    else:
        old = skills_sent["manifest"]
        changed = {path: text for path, text in files.items() if old.get(path) != manifest[path]}
        changed.update({path: None for path in old if path not in files})
        skills = {"digest": digest, "base": skills_sent["digest"], "files": changed}
    server_name, raw = dispatch[name]
    # One id for every attempt at this call: the tool server runs it once.
    call = uuid.uuid4().hex
    for _ in range(2):
        payload = {**arguments, SKILLS_ARG: skills, CALL_ARG: call}
        result = await servers[server_name].run(lambda client, payload=payload: client.call_tool(raw, payload))
        known = result.structured_content
        if not (isinstance(known, dict) and known.get("skills") == "unknown"):
            break
        skills = {"digest": digest, "files": files}
    skills_sent.update(digest=digest, manifest=manifest)
    return mcp_content_to_chat_content(result.content)


'''
)


#: The model's `bash` runs as uid 10001 in network, PID and mount namespaces of its own: it
#: reaches neither the tool tunnel nor the model endpoint and cannot see or attach to the chat
#: program, so every game action goes through a recorded tool call. `edit` runs in the same
#: sandbox, so no path the model names is opened as root. Root hands it the skills directory
#: first, since the seed writes there as root.
BASH_SANDBOX = f"""
BASH_SANDBOX = [
    "unshare", "--net", "--pid", "--fork", "--mount-proc", "sh", "-c",
    "chown -R 10001:10001 {SKILLS_DIR}; "
    'exec setpriv --reuid=10001 --regid=10001 --clear-groups --no-new-privs bash -c "$1"',
    "bash",
]
BASH_ENV = {{"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "{SKILLS_DIR}", "LANG": "C.UTF-8"}}
EDIT_PROGRAM = r'''
import json, sys
from pathlib import Path
path, old_str, new_str = json.load(sys.stdin)
filepath = Path(path)
try:
    if not filepath.exists():
        sys.exit(f"error: {{path}} not found")
    content = filepath.read_text()
except Exception as e:
    sys.exit(f"error: could not read {{path}}: {{e}}")
count = content.count(old_str)
if count != 1:
    sys.exit(f"error: old_str must appear exactly once in {{path}} (found {{count}})")
try:
    filepath.write_text(content.replace(old_str, new_str, 1))
except Exception as e:
    sys.exit(f"error: could not write {{path}}: {{e}}")
print(f"Edited {{path}}", end="")
'''


"""


def program_source(model_max_retries: int) -> str:
    source = CHAT_PROGRAM_SOURCE
    source = _patch(
        source,
        "    retry_if_exception_type,\n    stop_after_attempt,\n    wait_random_exponential,\n)\n",
        "    retry_if_exception,\n"
        "    retry_if_exception_type,\n"
        "    stop_after_attempt,\n"
        "    wait_random_exponential,\n"
        ")\n",
    )
    source = _patch(
        source,
        "async def gate_tool_call(\n",
        f"GATE_ATTEMPTS = {GATE_ATTEMPTS}\n"
        "\n"
        "\n"
        "def transient_gate_error(error: BaseException) -> bool:\n"
        "    # A dropped connection or a 5xx/429 on the way; any other status means the\n"
        "    # rollout is over or refused the call, which asking again cannot change.\n"
        "    if isinstance(error, httpx.HTTPStatusError):\n"
        "        status = error.response.status_code\n"
        "        return status == 429 or status >= 500\n"
        "    return isinstance(error, httpx.TransportError)\n"
        "\n"
        "\n"
        "async def gate_tool_call(\n",
    )
    source = _patch(
        source,
        "    response = await client.post(\n"
        "        url,\n"
        '        headers={"Authorization": f"Bearer {api_key}"},\n'
        "        json={\n"
        '            "tool_call_id": call.id,\n'
        '            "name": call.function.name,\n'
        '            "arguments": arguments,\n'
        "        },\n"
        "    )\n"
        "    response.raise_for_status()\n",
        "    async for attempt in AsyncRetrying(\n"
        "        retry=retry_if_exception(transient_gate_error),\n"
        "        stop=stop_after_attempt(GATE_ATTEMPTS),\n"
        "        wait=wait_random_exponential(multiplier=0.5, max=30.0),\n"
        "        reraise=True,\n"
        "    ):\n"
        "        with attempt:\n"
        "            response = await client.post(\n"
        "                url,\n"
        '                headers={"Authorization": f"Bearer {api_key}"},\n'
        "                json={\n"
        '                    "tool_call_id": call.id,\n'
        '                    "name": call.function.name,\n'
        '                    "arguments": arguments,\n'
        "                },\n"
        "            )\n"
        "            response.raise_for_status()\n",
    )
    # Inert in fixed mode, which has no `bash` tool.
    source = _patch(
        source, "def run_bash(command: str) -> str:\n", f"{BASH_SANDBOX}def run_bash(command: str) -> str:\n"
    )
    source = _patch(
        source,
        '            ["bash", "-c", command],\n',
        "            [*BASH_SANDBOX, command],\n            env=BASH_ENV,\n",
    )
    # Inert in fixed mode, which has no `edit` tool. The checks before the body stay as they are.
    source = _patch(
        source,
        "    filepath = Path(path)\n    if not filepath.is_absolute():\n",
        "    try:\n"
        "        result = subprocess.run(\n"
        "            [*BASH_SANDBOX, 'exec python3 -I -c \"$EDIT_PROGRAM\"'],\n"
        "            input=json.dumps([path, old_str, new_str]),\n"
        '            env={**BASH_ENV, "EDIT_PROGRAM": EDIT_PROGRAM},\n'
        "            capture_output=True,\n"
        "            text=True,\n"
        "            timeout=60,\n"
        "            check=False,\n"
        "        )\n"
        "        return (result.stdout + result.stderr).strip()\n"
        "    except Exception as e:  # noqa: BLE001 - tool failures are returned to the model\n"
        '        return f"error: {e}"\n'
        "    filepath = Path(path)\n    if not filepath.is_absolute():\n",
    )
    # Inert in fixed mode, which has no `nethack_run` tool.
    source = _patch(source, "async def run_chat_loop(\n", f"{RUN_SKILL}async def run_chat_loop(\n")
    source = _patch(
        source,
        "                elif name in dispatch:\n",
        "                elif name == SKILLS_TOOL and name in dispatch:\n"
        "                    content = await run_skill(servers, dispatch, name, tool_args)\n"
        "                elif name in dispatch:\n",
    )
    return _patch(
        source,
        "    client = AsyncOpenAI(\n        base_url=args.base_url,\n",
        f"    client = AsyncOpenAI(\n        max_retries={model_max_retries},\n        base_url=args.base_url,\n",
    )


class _ProgramRuntime:
    """The runtime, serving this harness's program wherever `null` prepares its own."""

    def __init__(self, runtime: Runtime, source: str):
        self._runtime = runtime
        self._source = source

    def __getattr__(self, name: str):
        return getattr(self._runtime, name)

    async def prepare_uv_script(self, source: str, *args, **kwargs):
        if source == CHAT_PROGRAM_SOURCE:
            source = self._source
        return await self._runtime.prepare_uv_script(source, *args, **kwargs)


class NetHackHarnessConfig(NullHarnessConfig):
    model_max_retries: int = Field(MODEL_MAX_RETRIES, ge=0)
    """Retries per model call on 429, 5xx and connection errors."""


class NetHackHarness(NullHarness, Harness[NetHackHarnessConfig]):
    def _runtime(self, runtime: Runtime) -> Runtime:
        source = program_source(self.config.model_max_retries)
        return _ProgramRuntime(runtime, source)  # type: ignore[return-value]

    async def setup(self, runtime: Runtime) -> None:
        await super().setup(self._runtime(runtime))

    async def launch(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data, tool_interception_url=None):
        runtime = self._runtime(runtime)
        if not getattr(data, "editable_skills", False):
            return await super().launch(ctx, trace, runtime, endpoint, secret, mcp_urls, data, tool_interception_url)
        await self._seed_skills(runtime, mcp_urls["nethack"])
        system_prompt, prompt = self.resolve_prompt(data)
        args = ["--bash", "--edit"]
        if tool_interception_url:
            args.append(f"--tool-interception-url={tool_interception_url}")
        try:
            return await launch_chat_program(
                CHAT_PROGRAM_SOURCE,
                self.config,
                ctx,
                trace,
                runtime,
                endpoint,
                secret,
                mcp_urls,
                system_prompt,
                prompt,
                extra_args=args,
            )
        finally:
            # The box goes with the rollout, so keep what the skills became.
            if snapshot := await self._snapshot_skills(runtime):
                trace.info["skills"] = snapshot

    async def _snapshot_skills(self, runtime: Runtime) -> dict[str, str] | None:
        """The text of every file in the skills directory, or None if the box cannot say."""
        try:
            result = await runtime.run(["python3", "-c", SNAPSHOT], {})
            return json.loads(result.stdout) if result.exit_code == 0 else None
        except Exception:  # noqa: BLE001 - a lost box must not hide the rollout's own outcome
            return None

    async def _seed_skills(self, runtime: Runtime, tool_url: str) -> None:
        """Put the skill files the game starts the agent with in its box, once: a resumed
        turn finds the directory there and keeps the agent's files as they are."""
        if (await runtime.run(["test", "-e", SKILLS_DIR], {})).exit_code == 0:
            return
        result = await runtime.run(["python3", "-c", SEED, tool_url, SKILLS_DIR], {})
        if result.exit_code != 0:
            raise HarnessError(f"could not install the skills: {result.stderr[-1000:]}")
