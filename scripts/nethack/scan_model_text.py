"""Scan what the playing model can receive in editable mode for words about limits on play.

    python3 scripts/nethack/scan_model_text.py [skills.json ...]

Reads the sources (it imports nothing but `seedpack`, standard library only) and checks,
with `seedpack.LIMIT_WORDS`: the prompt and the continuation, the `run` tool's definition,
every text the tool server and the game process put in a run's result or a refusal, the
worker runtime and the seed files (whole: a skill can read them). Keys of the JSON the
game process and the tool server exchange (`calls_used`, `budget_exhausted`) are not
model-facing and are left out. push.sh runs it before every build; `check_editable.py`
scans the built seed tree and live results inside the image.

Each `skills.json` is the skills a game publishes (the `skills` of its start reply, or
that reply whole), e.g. the CodeHack set from the game image; they are scanned as the
tool server lists them (`PUBLISHED`, `DESCRIPTIONS` and `DESCRIPTION_EDITS` applied),
names, descriptions and argument schemas, for limit words and for a way down.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "environments" / "nethack"
sys.path.insert(0, str(ROOT / "nethack_toolset"))
import seedpack  # noqa: E402

#: file -> (module constants, functions and methods) whose texts the model can receive.
SOURCES = {
    "nethack/taskset.py": (("PROMPT", "EDITABLE_SKILLS_PROMPT"), ("continuation",)),
    "nethack_toolset/toolset.py": (
        ("GAME_OVER", "RUN_DESCRIPTION", "RUN_SCHEMA", "DESCRIPTIONS", "MAP_HINTS"),
        ("skill_text", "refusal_text", "call_tool", "_call_editable", "_store"),
    ),
    "nethack_toolset/skillhost.py": (
        ("GAME_OVER", "NOT_STARTED"),
        ("put", "_refusal", "run", "_keep_memory", "_joined", "_with_output", "handle"),
    ),
}
#: Read whole.
WHOLE = ("nethack_toolset/skillworker", "nethack_toolset/netcore_seed")


def texts(node: ast.AST) -> list[tuple[int, str]]:
    """The string constants under `node`, but not JSON keys: a dict's keys, a subscript,
    the key of .get()/.pop()/.setdefault(), or a string an `==`/`in` compares."""
    keys = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Dict):
            keys.update(id(k) for k in sub.keys if k is not None)
        elif isinstance(sub, ast.Subscript):
            keys.add(id(sub.slice))
        elif isinstance(sub, ast.Call) and getattr(sub.func, "attr", None) in ("get", "pop", "setdefault") and sub.args:
            keys.add(id(sub.args[0]))
        elif isinstance(sub, ast.Compare):
            keys.update(id(c) for c in (sub.left, *sub.comparators))
            keys.update(id(e) for c in sub.comparators if isinstance(c, (ast.Tuple, ast.Set)) for e in c.elts)
    return [
        (sub.lineno, sub.value)
        for sub in ast.walk(node)
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and id(sub) not in keys
    ]


def tables() -> dict[str, dict]:
    """`PUBLISHED`, `DESCRIPTIONS` and `DESCRIPTION_EDITS` from the tool server's source."""
    tree = ast.parse((ROOT / "nethack_toolset/toolset.py").read_text())
    return {
        t.id: ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        for t in node.targets
        if getattr(t, "id", None) in ("PUBLISHED", "DESCRIPTIONS", "DESCRIPTION_EDITS")
    }


def published(skills: dict[str, dict]) -> list[str]:
    """Hits in a game's skills as the tool server publishes them."""
    found = tables()
    hits = []
    for name, schema in sorted(skills.items()):
        description = found["DESCRIPTIONS"].get(name, schema.get("description", ""))
        for old, new in found["DESCRIPTION_EDITS"].get(name, ()):
            description = description.replace(old, new)
        tool = found["PUBLISHED"].get(name, name)
        texts = [tool, description, json.dumps(schema.get("parameters") or {})]
        for text in texts:
            words = [m.group(0) for m in seedpack.LIMIT_WORDS.finditer(text)]
            words += [m.group(0) for m in seedpack._DESCEND.finditer(text)]
            if words:
                hits.append(f"{tool}: {words} in {text[:100]!r}")
    return hits


def scan() -> list[str]:
    hits = []
    for file, (constants, functions) in SOURCES.items():
        tree = ast.parse((ROOT / file).read_text())
        found = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) in constants for t in node.targets):
                found.update(t.id for t in node.targets)
                # A constant is model-facing whole: a tool schema's keys are the model's too.
                parts = [
                    (sub.lineno, sub.value)
                    for sub in ast.walk(node.value)
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str)
                ]
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in functions:
                found.add(node.name)
                body = node.body[1:] if ast.get_docstring(node) else node.body
                parts = [part for statement in body for part in texts(statement)]
            else:
                continue
            for line, text in parts:
                if words := [m.group(0) for m in seedpack.LIMIT_WORDS.finditer(text)]:
                    hits.append(f"{file}:{line}: {words} in {text[:100]!r}")
        if missing := (set(constants) | set(functions)) - found:
            hits.append(f"{file}: not found, so not scanned: {sorted(missing)}")
    for folder in WHOLE:
        files = {f"{folder}/{p.name}": p.read_text() for p in sorted((ROOT / folder).iterdir()) if p.is_file()}
        hits += seedpack.limit_words(files)
    return hits


if __name__ == "__main__":
    hits = scan()
    for path in sys.argv[1:]:
        dump = json.loads(Path(path).read_text())
        skills = dump["skills"] if "skills" in dump and "ok" in dump else dump
        hits += [f"{path}: {hit}" for hit in published(skills)]
        print(f"{path}: {len(skills)} skills scanned as published")
    print("\n".join(hits) or "no words about limits in what the model can receive")
    sys.exit(1 if hits else 0)
