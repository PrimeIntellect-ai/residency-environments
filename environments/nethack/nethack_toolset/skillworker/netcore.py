"""Running a NetPlay skill the way fixed mode runs it.

A port of `run_netplay_skill` (NetHack-Hub 0dde3af, nethack_harness/tools/
netplay_true.py:546-780) onto the `game` object: the same pet/peaceful refusal
for melee_attack, the same NetPlay pipeline (`_execute_skill`, then
`_skip_more_messages`, then `_update_objects`), the same spoiling-food and
HP-drop interrupts, and the same level-change and no-progress notes. The two
things fixed mode reads from the engine arrive from the game process instead:
which monsters are peaceful, and which carried corpses are about to spoil. The
kill log those corpses are timed from is kept by the game process.
"""

from __future__ import annotations

import re

_NEVER_ATTACK_NAMES = (
    "shopkeeper",
    "watchman",
    "watch captain",
    "guard",
    "priest",
    "priestess",
    "aligned priest",
    "nurse",
    "oracle",
    "vault guard",
    "quest",
)
_MOVEMENT_SKILLS = ("move_to", "explore_level", "go_to", "explore")
_BEARINGS = (
    ("N", 0, -1),
    ("NE", 1, -1),
    ("E", 1, 0),
    ("SE", 1, 1),
    ("S", 0, 1),
    ("SW", -1, 1),
    ("W", -1, 0),
    ("NW", -1, -1),
)
_ADJACENT_LABELS = {
    ">": ">(stairs DOWN)",
    "<": "<(stairs UP)",
    "_": "_(altar)",
    "{": "{(fountain)",
    "}": "}(moat)",
    "\\": "\\(throne)",
    "$": "$(gold)",
}
_CLASS_HINTS = {
    "a": "ant/insect", "b": "blob", "c": "cockatrice/canary", "d": "dog/canine", "e": "floating eye/sphere",
    "f": "cat/small feline", "g": "gnome/gremlin", "h": "dwarf/hobbit", "i": "imp", "j": "jelly", "k": "kobold",
    "l": "leprechaun", "m": "mimic", "n": "nymph", "o": "orc", "p": "piercer", "q": "quadruped", "r": "rat",
    "s": "spider/scorpion", "t": "trapper", "u": "unicorn", "v": "vortex", "w": "worm", "x": "grid bug",
    "y": "light", "z": "zruty", "B": "bat", "D": "dragon", "G": "gnome lord", "H": "giant", "K": "kobold lord",
    "S": "snake", "Z": "zombie",
}  # fmt: skip


def _hp(state):
    blstats = state.obs["blstats"]
    return int(blstats[10]), int(blstats[11])


def _where(state):
    blstats = state.obs["blstats"]
    return int(blstats[0]), int(blstats[1]), int(blstats[12]), int(blstats[23])


def _bearing(dx: int, dy: int) -> str:
    import math

    if dx == 0 and dy == 0:
        return "here"
    norm = math.hypot(dx, dy) or 1.0
    best, best_dot = "?", -1e9
    for name, bx, by in _BEARINGS:
        dot = (dx * bx + dy * by) / (norm * math.hypot(bx, by))
        if dot > best_dot:
            best, best_dot = name, dot
    return best


def _visible_monsters(state) -> list[dict]:
    """Monsters on the map, nearest first, named by species (`features.visible_monsters`)."""
    from nethack_core.glyphs import glyph_is_monster, glyph_is_pet, glyph_to_mon, monster_name

    chars, glyphs = state.obs["chars"], state.obs["glyphs"]
    px, py = state.status["pos"]
    out = []
    for y in range(chars.shape[0]):
        for x in range(chars.shape[1]):
            c = chr(int(chars[y, x]))
            g = int(glyphs[y, x])
            if (x, y) == (px, py) or not (c.isalpha() or c in "@&';:") or not glyph_is_monster(g):
                continue
            steps = max(abs(x - px), abs(y - py))
            name = monster_name(glyph_to_mon(g)) or c
            out.append({"name": name, "x": x, "y": y, "steps": steps, "pet": bool(glyph_is_pet(g))})
    out.sort(key=lambda m: (m["steps"], m["y"], m["x"]))
    for m in out:
        m["bearing"] = _bearing(m["x"] - px, m["y"] - py)
    return out


def _refuse_attack(state, kwargs) -> str | None:
    try:
        tx, ty = int(kwargs.get("x")), int(kwargs.get("y"))
    except (TypeError, ValueError):
        return None
    for m in _visible_monsters(state):
        if (m["x"], m["y"]) != (tx, ty):
            continue
        if m["pet"]:
            return (
                f"REFUSED: ({tx},{ty}) is your pet {m['name']}. Attacking it "
                f"would kill it and anger your god. Walk around it instead."
            )
        if any(n in m["name"].lower() for n in _NEVER_ATTACK_NAMES):
            return (
                f"REFUSED: {m['name']} at ({tx},{ty}) is peaceful. Attacking it "
                f"makes it and its allies hostile and is usually fatal. Leave it alone."
            )
    return None


def _adjacent(state) -> dict[str, str]:
    """The hero's 8 neighbours as `observations.extract_adjacent` labels them."""
    from nethack_core.glyphs import GLYPH_MON_OFF, GLYPH_PET_OFF, NUMMONS

    tty, glyphs = state.obs["tty_chars"], state.obs["glyphs"]
    hero = next(((x, y) for y in range(1, 22) for x in range(tty.shape[1]) if tty[y, x] == ord("@")), None)
    if hero is None:
        return {}
    out = {}
    for d, dx, dy in _BEARINGS:
        x, y = hero[0] + dx, hero[1] + dy
        if not (0 <= y < tty.shape[0] and 0 <= x < tty.shape[1]):
            continue
        ch = int(tty[y, x])
        glyph = chr(ch) if 32 <= ch < 127 else "?"
        kind = None
        if 1 <= y <= 21:
            g = int(glyphs[y - 1, x])
            if GLYPH_PET_OFF <= g < GLYPH_PET_OFF + NUMMONS:
                kind = "pet"
            elif GLYPH_MON_OFF <= g < GLYPH_MON_OFF + NUMMONS:
                kind = "hostile"
        if glyph in _ADJACENT_LABELS:
            out[d] = _ADJACENT_LABELS[glyph]
        elif glyph in _CLASS_HINTS:
            base = f"{glyph}({_CLASS_HINTS[glyph]})"
            out[d] = {"pet": f"{base}[PET — don't attack]", "hostile": f"{base}[hostile]"}.get(kind, base)
        else:
            out[d] = glyph
    return out


def _threat(state) -> str:
    text = ""
    adjacent = _adjacent(state)
    if adjacent:
        text += " ADJACENT: " + " ".join(f"{d}={adjacent.get(d, '?')}" for d, _, _ in _BEARINGS) + "."
    shown = []
    for m in _visible_monsters(state)[:4]:
        step = "step" if m["steps"] == 1 else "steps"
        tag = " [PET - don't attack]" if m["pet"] else ""
        shown.append(f"{m['name']} at ({m['x']},{m['y']}), {m['steps']} {step} {m['bearing']}{tag}")
    if shown:
        text += " VISIBLE MONSTERS: " + "; ".join(shown) + "."
    return text


def run_netplay_skill(game, skill, kwargs: dict) -> str:
    """Drive one NetPlay skill to its end; returns what fixed mode's feedback says."""
    if getattr(skill, "skill", None) is not None:
        skill = skill.skill
    agent = game.agent
    if skill.name == "melee_attack":
        refusal = _refuse_attack(game.state, kwargs)
        if refusal is not None:
            return refusal

    thoughts: list[str] = []
    hp_start, _ = _hp(game.state)
    where_start = _where(game.state)
    interrupted = False
    try:
        steps = agent._update_objects(agent._skip_more_messages(agent._execute_skill(skill, kwargs)))
        for step in steps:
            if step.has_thoughts() and step.thoughts:
                thoughts.append(str(step.thoughts))
            if step.executed_action() and step.step_data.done:
                break
            # Break a long skill while carried food is still safe to eat.
            if game.state.spoiling:
                thoughts.append(
                    "[INTERRUPTED: "
                    + "; ".join(game.state.spoiling)
                    + ". Stopped early so you can eat before it spoils.]"
                )
                interrupted = True
                break
            # Break it the moment HP falls below half, or by a quarter of max, during the skill.
            hp, hp_max = _hp(game.state)
            if hp_max:
                crossed_half = hp * 2 < hp_max and hp_start * 2 >= hp_max
                big_drop = (hp_start - hp) * 4 >= hp_max
                if hp > 0 and (crossed_half or big_drop):
                    thoughts.append(
                        f"[INTERRUPTED: HP {hp}/{hp_max} -- "
                        f"{'below half' if crossed_half else 'dropped fast'} "
                        f"during this skill. Something is hitting you.{_threat(game.state)} "
                        f"Decide now: fight back, retreat, pray, or engrave Elbereth.]"
                    )
                    interrupted = True
                    break
    except Exception as exc:
        thoughts.append(f"Skill raised {type(exc).__name__}: {exc}")

    feedback = " ".join(t for t in thoughts if t).strip() or "No effect."
    feedback = re.sub(r"np\.(?:int|uint|float)\d+\(([-\d.]+)\)", r"\1", feedback)

    where_end = _where(game.state)
    if where_end[2] > 0 and where_start[2:] != where_end[2:]:
        from netplay.nethack_agent.agent import describe_level_change

        note = describe_level_change(where_start[2], where_start[3], where_end[2], where_end[3])
        if note not in feedback:
            feedback = f"{feedback} [{note}.]".strip()
    if (
        (interrupted or getattr(agent, "last_interrupt", None))
        and skill.name in _MOVEMENT_SKILLS
        and where_start == where_end
    ):
        feedback = (
            f"{feedback} [No progress: interrupted before moving; you are still at ({where_end[0]},{where_end[1]}).]"
        )
    return feedback
