"""NetCore, the skill files editable mode starts the agent with. Built in the game box.

The library is the game image's own NetPlay (NetHack-Hub's `vendor/netplay`, the
code fixed mode runs) with the edits in `EDITS` applied at exact anchors and the
names in `RENAMES` changed, plus the files in `netcore_seed/`: a `main(game, ...)`
per NetCore skill, `observe.py` (the full map, as fixed mode's `observe`),
`catalog.py` and `README.md`. The tree is refused if anything in it descends
(`descend_hits`) or speaks of limits on play (`limit_words`).
"""

from __future__ import annotations

import ast
import re
import warnings
from pathlib import Path

VENDOR_NETPLAY = Path("/opt/nethack-hub/vendor/netplay")
SEED_FILES = Path(__file__).with_name("netcore_seed")
#: Seed files that import nothing (`skillhost` runs one as seeded whatever netplay/ holds).
STANDALONE = ("observe.py",)

#: (file under netplay/, text, replacement); each text must occur exactly once.
EDITS = (
    # No descend routine: NetPlay's `down` command, its entry in ALL_COMMAND_SKILLS,
    # and the '>' example in press_key's description.
    (
        "nethack_agent/skills.py",
        'down = create_position_command(actions.MiscDirection.DOWN, "down", "Go down a staircase at your location '
        'or specify the position of the staircase you want to use.")\n',
        "",
    ),
    ("nethack_agent/skills.py", "    down,\n", ""),
    (
        "nethack_agent/skills.py",
        "\"item f), '#loot<ENTER>', '>' (descend on a > staircase). Every printable \"",
        "\"item f) or '#loot<ENTER>'. Every printable \"",
    ),
    # Wording: the agent reads these files, and nothing it reads speaks of limits on play.
    (
        "nethack_agent/skills.py",
        '"not close it; SPACE or ESC does. Each key costs whatever game time the "',
        '"not close it; SPACE or ESC does. Each key takes whatever game time the "',
    ),
    ("nethack_agent/skills.py", '"game itself charges for it. The result', '"game itself spends on it. The result'),
    (
        "nethack_agent/skills.py",
        '"dies partway, the remaining keys are not sent',
        '"dies partway, the keys after it are not sent',
    ),
    (
        "nethack_agent/skills.py",
        'f"Too many keys ({len(keys)}); at most {PRESS_KEY_MAX_KEYS} per call. No key was sent."',
        'f"Too many keys ({len(keys)}). No key was sent."',
    ),
    (
        "nethack_agent/skills.py",
        "        remaining = total - i - 1\n        ended = bool(step.step_data.done)\n        if remaining and",
        "        unsent = total - i - 1\n        ended = bool(step.step_data.done)\n        if unsent and",
    ),
    (
        "nethack_agent/skills.py",
        'f"the remaining {remaining} keys were not sent.")',
        'f"the last {unsent} keys were not sent.")',
    ),
    ("nethack_agent/agent.py", "a `_solve_task` loop that calls an LLM", "a `_solve_task` loop that asks an LLM"),
    ("nethack_agent/agent.py", "and calls skills one at a time", "and runs skills one at a time"),
    ("nethack_agent/agent.py", "\ncap it would not be the same action", "\nrule it would not be the same action"),
    (
        "nethack_agent/agent.py",
        "`_execute_skill` stops a skill after `max_skill_gamesteps` (100) in-game turns\nand interrupts it on",
        "`_execute_skill` interrupts a skill on",
    ),
    ("nethack_agent/pathfinding.py", "with uniform costs", "with uniform weights"),
    ("logging/__init__.py", "``NethackBaseAgent`` calls", "``NethackBaseAgent`` uses"),
)

#: (file under netplay/, name, new name): NetPlay's own identifiers that speak of limits,
#: renamed wherever they occur in that file.
RENAMES = (
    ("nethack_agent/agent.py", "MORE_PRESS_LIMIT", "MORE_PRESSES"),
    ("nethack_agent/skills.py", "PEACEFUL_WAIT_LIMIT", "PEACEFUL_WAITS"),
    ("nethack_agent/skills.py", "PEACEFUL_PROMPT_LIMIT", "PEACEFUL_PROMPTS"),
    ("nethack_agent/skills.py", "MOVE_REFUSED_LIMIT", "MOVE_REFUSALS"),
    ("nethack_agent/skills.py", "search_prio_limit", "search_prio_floor"),
    ("nethack_agent/skills.py", "prio_limit", "prio_floor"),
    ("nethack_agent/skills.py", "remaining_attempts", "attempts_left"),
    ("nethack_agent/skills.py", "PRESS_KEY_MAX_KEYS", "PRESS_KEY_LENGTH"),
    ("nethack_agent/agent.py", "MAX_IDLE_KEYS", "IDLE_KEYS"),
    ("nethack_agent/agent.py", "MAX_IDLE_STEPS", "IDLE_STEPS"),
    ("nethack_agent/agent.py", "max_skill_gamesteps", "skill_gamesteps"),
)

#: Words about limits on play (a budget of commands, a cap on a run, what is left). Letters, not
#: \b, bound a word, so the words are found inside identifiers too (MOVE_REFUSED_LIMIT, calls_used).
LIMIT_WORDS = re.compile(
    r"(?<![A-Za-z])(?:budgets?|caps?|capped|capping|limits?|limited|limiting|limitations?|unlimited|steps?[ _]used|"
    # A count of calls, not the word itself: "calls function(...)" describes what run does.
    r"\d+\s*calls|calls?\s+(?:used|left|remaining|spent|made)|"
    # The most a call may do, named as such: PRESS_KEY_MAX_KEYS, max_skill_gamesteps.
    r"max[ _]?(?:keys?|steps?|idle\w*|skill\w*|gamesteps|calls?|runs?|turns?|commands?)|"
    r"costs?|costly|free|charged?|charges|charging|remaining|per[- _](?:run|command|call))(?![A-Za-z])",
    re.IGNORECASE,
)
_DESCEND = re.compile(
    r"descend|downstair|down_stair|go_down|dnstair|dnladder|MiscDirection\.DOWN|KEYPRESS_GREATER", re.I
)
#: (file, text on the line) that `descend_hits` accepts: key and symbol tables, not routines.
DESCEND_ALLOWED = (
    ("netplay/nethack_utils/nle_wrapper.py", '"gt": ord(">")'),
    ("netplay/nethack_utils/nle_wrapper.py", 'KEYPRESS_GREATER = ord(">")'),
    ("netplay/nethack_utils/glyphs.py", "STAIRCASES = [SS.S_upstair, SS.S_dnstair]"),
    ("netplay/nethack_utils/glyphs.py", "LADDERS = [SS.S_upladder, SS.S_dnladder]"),
    ("netplay/nethack_utils/screen_symbols.py", "=nh.GLYPH_CMAP_OFF+"),
    # The new-glyph event for a down staircase coming into view (it never interrupts).
    ("netplay/nethack_agent/tracking.py", "get_features(filter=[G.SS.S_dnstair"),
    # The closing ">" of a key label, "<C-d>".
    ("netplay/nethack_agent/skills.py", 'return f"<C-{chr(key + 96)}>"'),
    # press_key's key syntax, where ">" is a key the agent may type, and its parser.
    ("netplay/nethack_agent/skills.py", '"Types keys at the NetHack prompt, exactly as if typed on the keyboard. "'),
    ("netplay/nethack_utils/nle_wrapper.py", '"""Parse a press_key argument into the keys to send, in order.'),
    ("netplay/nethack_utils/nle_wrapper.py", 'm = re.match(r"<([A-Za-z][A-Za-z0-9_-]*|[Cc]-.)>", key[i:])'),
    (
        "netplay/nethack_utils/nle_wrapper.py",
        'raise ValueError(f"Unknown special key <{name}>: Ctrl works with letters',
    ),
    ("netplay/nethack_utils/nle_wrapper.py", 'f"Unknown special key <{name}>. Known: <ESC> <ENTER> <SPACE> "'),
    ("press_key.py", '"""press_key(key): type keys at the NetHack prompt'),
)
#: Special keys whose closing ">" is not the '>' key.
_KEY_TAGS = re.compile(r"<(?:esc|enter|space|tab|backspace|lt|c-.)>", re.IGNORECASE)


class SeedError(RuntimeError):
    pass


def descend_hits(files: dict[str, str]) -> list[str]:
    """Lines that could descend: '>' (62) as a value or anywhere in a string of keys, MiscDirection.DOWN,
    or anything naming the stairs down."""
    hits = []
    for path, text in sorted(files.items()):
        lines = text.splitlines()
        flagged = set()
        if path.endswith(".py"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)  # NetPlay's tracking.py has a "\\d" in a plain string
                tree = ast.parse(text)
            for node in ast.walk(tree):
                value = node.value if isinstance(node, ast.Constant) else None
                if isinstance(value, bytes):
                    value = value.decode("latin-1")
                if value == 62 or (isinstance(value, str) and ">" in _KEY_TAGS.sub("", value)):
                    flagged.add(node.lineno)
                if isinstance(node, ast.Attribute) and node.attr in ("DOWN", "KEYPRESS_GREATER"):
                    flagged.add(node.lineno)
        for number, line in enumerate(lines, 1):
            if _DESCEND.search(line) and not (path.endswith(".py") and line.lstrip().startswith("#")):
                flagged.add(number)
        for number in sorted(flagged):
            line = lines[number - 1]
            if not any(path == file and allowed in line for file, allowed in DESCEND_ALLOWED):
                hits.append(f"{path}:{number}: {line.strip()}")
    return hits


def import_hits(files: dict[str, str]) -> list[str]:
    """Imports in the seed's skill files that would let other files run as a seeded skill: a skill
    imports only netplay (whose files `skillhost` compares with the seed's), a `STANDALONE` one nothing."""
    hits = []
    for path in sorted(p for p in files if "/" not in p and p.endswith(".py") and p != "catalog.py"):
        for node in ast.walk(ast.parse(files[path])):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = ["." * node.level + (node.module or "")]
            else:
                continue
            hits += [
                f"{path}:{node.lineno}: imports {name}"
                for name in names
                if path in STANDALONE or name.split(".")[0] != "netplay"
            ]
    return hits


def limit_words(files: dict[str, str]) -> list[str]:
    """Lines that speak of limits on play."""
    return [
        f"{path}:{number}: {line.strip()}"
        for path, text in sorted(files.items())
        for number, line in enumerate(text.splitlines(), 1)
        if LIMIT_WORDS.search(line)
    ]


def build_seed(vendor: Path = VENDOR_NETPLAY, edits=EDITS) -> dict[str, str]:
    """The NetCore tree as {path: text}, or SeedError if it fails a check."""
    # The code only: NetPlay's LICENSE stays with it in the image and the Hub.
    files = {
        f"netplay/{path.relative_to(vendor).as_posix()}": path.read_text()
        for path in sorted(vendor.rglob("*.py"))
        if "__pycache__" not in path.parts
    }
    for file, old, new in edits:
        key = f"netplay/{file}"
        found = files[key].count(old)
        if found != 1:
            raise SeedError(f"{key}: expected {old[:60]!r} once, found it {found} times")
        files[key] = files[key].replace(old, new)
    for file, name, new in RENAMES:
        key, pattern = f"netplay/{file}", re.compile(rf"\b{name}\b")
        if not pattern.search(files[key]) or re.search(rf"\b{new}\b", files[key]):
            raise SeedError(f"{key}: cannot rename {name} to {new}")
        files[key] = pattern.sub(new, files[key])
    for path in sorted(SEED_FILES.iterdir()):
        if path.is_file() and path.suffix in (".py", ".md"):
            files[path.name] = path.read_text()
    problems = descend_hits(files) + import_hits(files) + [f"{hit}  <- limit wording" for hit in limit_words(files)]
    if problems:
        raise SeedError("the NetCore tree failed its checks:\n" + "\n".join(problems))
    return files
