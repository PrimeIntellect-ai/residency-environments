#!/usr/bin/env python3
"""List the AerialSim suite and print the commands that fly any part of it.

The suite is suite/catalog.json: every mission and the ways each can be flown. This
script reads it and nothing else, so it runs anywhere with Python 3.9 or later.

  python scripts/suite.py list [--group G] [--mode M]
  python scripts/suite.py commands --mode M [--missions a,b | --group G] [--model ID]
      [--count N] [--start S] [--split development|evaluation] [--length short|full]

`commands` prints commands and runs nothing. Each command is copied from the script that
last flew that mode on a pod, named in the output, so the flags are ones that have worked.
A setting the chosen mode cannot honour is refused with an error, never silently dropped.
"""

import argparse
import json
import sys
from pathlib import Path

CATALOG = Path(__file__).resolve().parents[1] / "suite" / "catalog.json"
if not CATALOG.exists():
    # Shipped beside this script, as in the residency repo.
    CATALOG = Path(__file__).resolve().parent / "suite" / "catalog.json"


def load():
    return json.loads(CATALOG.read_text())


def flown_as(m):
    """The flyable family a decision mission is flown as, if that family flies it today:
    ready, or proxy, a stand-in whose score is not a score on the named mission."""
    f = m.get("flown_as")
    return f if f and f["status"] in ("ready", "proxy") else None


def modes_of(m):
    """Every mode a mission can be flown in: its own, and its flyable family's if ready."""
    f = flown_as(m)
    return m["modes"] + [x for x in (f["modes"] if f else []) if x not in m["modes"]]


def guess_text(m, mode=None):
    """A mission's guess rate as a few words: what a pilot that ignores what its frames show passes.

    The rate was counted for flights flown turn by turn. For the program modes it has not
    been worked out, so a list of one of those modes says that and shows no number."""
    rate = (m.get("guess_rate") or {}).get("rate")
    if rate is None:
        return "nothing hidden"
    if mode in ("program_api", "program_raw"):
        return "guess unknown"
    return f"guess {round(rate * 100)}%"


def pick(cat, group=None, mode=None, names=None):
    out = []
    for m in cat["missions"]:
        if group and m["group"] != group:
            continue
        if mode and mode not in modes_of(m):
            continue
        if names and m["id"] not in names:
            continue
        out.append(m)
    return out


def cmd_list(cat, args):
    rows = pick(cat, args.group, args.mode)
    for group, about in cat["groups"].items():
        mine = [m for m in rows if m["group"] == group]
        if not mine:
            continue
        print(f"\n{group}: {about}")
        for m in mine:
            line = f"  {m['id']:26s} {m['role']:12s} {guess_text(m, args.mode):15s} {', '.join(modes_of(m))}"
            f = m.get("flown_as")
            if f:
                variant = f" variant {spoken(f['variant'])}" if f["variant"] is not None else ""
                line += f"   [flown as {f['family']}{variant}: {f['status']}]"
            print(line)
    pairs = sum(len(modes_of(m)) for m in rows)
    borrowed = sum(len(modes_of(m)) - len(m["modes"]) for m in rows)
    print(f"\n{len(rows)} missions, {pairs} mission and mode pairs, {borrowed} of them flown as another family")
    roles = [sum(m["role"] == role for m in rows) for role in ("seeing", "control", "flight_goal")]
    print(f"{roles[0]} that test seeing, {roles[1]} controls, {roles[2]} flight goals")
    if args.mode in ("program_api", "program_raw"):
        print("guess unknown: the guess rate has not been worked out for the program modes")
    elif not args.mode:
        print("The guess rates are for flights flown turn by turn. None is worked out for the program modes.")
    planned = [m["id"] for m in rows if (m.get("flown_as") or {}).get("status") == "planned"]
    if planned:
        waits = "mission waits for its" if len(planned) == 1 else "missions wait for their"
        print(f"{len(planned)} decision {waits} flyable version: {', '.join(planned)}")
    print("\nModes:")
    for key, mode in cat["modes"].items():
        if mode.get("retired"):
            print(f"  {key:13s} {mode['env']:18s} RETIRED, not for training or testing")
            continue
        print(f"  {key:13s} {mode['env']:18s} {mode['what']}")


def spoken(variant: str) -> str:
    """Several variants are joined with "|" in the catalog; say them as a list."""
    return variant.replace("|", " or ")


def setting_flag(m):
    """The family setting and variant a decision mission is flown with, if any."""
    setting = m.get("setting", "standard")
    out = "" if setting == "standard" else f" --env.taskset.setting {setting}"
    if m.get("variant") is not None:
        out += f" --env.taskset.variant '{m['variant']}'"
    return out


LONG_TURN_FAMILIES = ("alternate_pad", "patrol_inspection", "go_around", "compound", "approach_check", "patrol_route")
"""Families whose flights run to 28 or 48 turns. A flight sends a frame a turn and the model
server takes 16 images a request, so without a frame budget the environment refuses to
start them. Kept equal to advanced.ADVANCED_FAMILIES by a test."""
FRAME_BUDGET = 12
"""The budget the flight scripts and the simulator check use for those families."""


def visual_command(m, a):
    length = f" --env.taskset.length {a.length}" if a.length else ""
    budget = f" --env.frame-budget {FRAME_BUDGET}" if m["family"] in LONG_TURN_FAMILIES else ""
    return (
        f"uv run vf-run aerialsim-visual -n {a.count} -r 1 -c 4 "
        f"--env.runtime docker --env.image aerialsim-city-park:local --env.gpu device=0 --env.cpu 4 "
        f"--env.timeout.episode 4000{budget} "
        f"--env.taskset.family {m['family']} --env.taskset.count {a.count} --env.taskset.start-seed {a.start} "
        f"--env.taskset.split {a.split}{length}{setting_flag(m)} -m {a.model}"
    )


# Seconds a flight may take, per family, as fly_coding_families.sh sets them.
FLIGHT_TIMEOUT_S = {
    "land_or_hold": 300,
    "find_pad": 300,
    "obstacle_bypass": 300,
    "alternate_pad": 420,
    "patrol_inspection": 420,
    "go_around": 600,
    "compound": 600,
    # The compound route without its waiting: a bypass at most, then land or hold.
    "approach_check": 420,
    # Three checkpoints and two stretches, about 40 m.
    "patrol_route": 600,
    # The long missions have not been flown as programs yet: room for a
    # full layout, to be set from the first flights.
    "inspection_triage": 1200,
    "search_recovery": 1200,
    "multi_stop_delivery": 1200,
    "changed_orders": 1200,
    "two_trip": 1200,
}


def length_flag(a):
    return f" --env.taskset.length {a.length}" if a.length else ""


def coding_command(m, a, raw):
    controls = " --env.taskset.controls raw" if raw else ""
    timeout = FLIGHT_TIMEOUT_S[m["family"]]
    return (
        f"uv run vf-run aerialsim-coding -n {a.count} -r 1 -c 2 "
        f"--env.runtime docker --env.image aerialsim-city-park:local "
        f"--env.gpu 1 --env.cpu 4 --env.strict-port false "
        f"--env.coder.harness.id bash --env.coder.runtime.type docker "
        f"--env.coder.runtime.image python:3.11-slim --env.coder.runtime.cpu 1 "
        f"--env.coder.max-turns 60 --env.segments 2 --env.flight-timeout {timeout} "
        f"--env.taskset.family {m['family']} --env.taskset.count {a.count} --env.taskset.start-seed {a.start} "
        f"--env.taskset.split {a.split}{length_flag(a)}{setting_flag(m)}{controls} -m {a.model}"
    )


GOAL_KIND = {"hover_at_height": "hover", "reach_position": "reach", "reach_and_land": "land"}
"""The kind of goal each flight goal mission is. Kept equal to taskset.GOAL_NAMES by a test."""


def goal_command(m, a):
    # One mission's kind of goal, with a target drawn for each seed. The three fixed
    # goals can be passed by three memorised programs, so they are not what is flown.
    count, start = a.count, a.start
    return (
        f"uv run vf-run aerialsim-flight -n {count} -r 1 -c 1 "
        f"--env.taskset.kind {GOAL_KIND[m['id']]} "
        f"--env.taskset.variants {count} --env.taskset.start-seed {start} "
        "--env.taskset.image aerialsim-city-park:local --env.agent.runtime.type docker "
        f"-m {a.model}"
    )


SOURCES = {
    "commands": "runs/warmstart_2026-11-17/fly_short.sh",
    "program_api": "scripts/fly_coding_families.sh",
    "program_raw": "scripts/fly_coding_families.sh, plus --env.taskset.controls raw as in runs/raw_signs_check_2026-11-11",
    "goal_program": "scripts/fly_residency_smoke.sh",
}

# What each mode can honour. A setting a mode cannot honour is refused, never dropped:
# a dropped --split would turn a held-out run into a development run without a word.
ACCEPTS = {
    "commands": {"count", "start", "split", "length"},
    "program_api": {"count", "start", "split", "length"},
    "program_raw": {"count", "start", "split", "length"},
    "goal_program": {"count", "start"},
}
DEFAULTS = {
    "commands": {"count": 8, "start": 0, "split": "evaluation"},
    "program_api": {"count": 8, "start": 0, "split": "evaluation"},
    "program_raw": {"count": 8, "start": 0, "split": "evaluation"},
    "goal_program": {"count": 8, "start": 0},
}
LONG_MISSIONS = ("inspection_triage", "search_recovery", "multi_stop_delivery", "changed_orders", "two_trip")
SHORT_EVAL_FLIGHTS = 12
"""A long mission's held-out short scenes are three layouts of four variants, taken in
order. Eight flights reach only the first two layouts, so the third went untested. The
layout follows a flight's place in the run, not its seed, so --start does not change which
layouts a count reaches."""


def cmd_commands(cat, args):
    retired = cat["modes"][args.mode].get("retired")
    if retired:
        # No command is printed for a retired mode: a run in it would be a number that
        # measures nothing, and it would sit in a results table beside ones that do.
        sys.exit(f"mode {args.mode} is retired: {retired}")
    given = {k for k in ("count", "start", "split", "length") if getattr(args, k) is not None}
    refused = given - ACCEPTS[args.mode]
    if refused:
        sys.exit(f"mode {args.mode} cannot take: {', '.join('--' + k for k in sorted(refused))}")
    count_given = args.count is not None
    for k, v in DEFAULTS[args.mode].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    names = set(args.missions.split(",")) if args.missions else None
    rows = pick(cat, args.group, args.mode, names)
    if names and len(rows) != len(names):
        known = {m["id"] for m in pick(cat, mode=args.mode)}
        sys.exit(f"not flown in mode {args.mode}: {', '.join(sorted(names - known))}")
    if not rows:
        sys.exit("no missions match")
    print(f"# mode {args.mode}: {cat['modes'][args.mode]['what']}")
    print(f"# flags copied from {SOURCES[args.mode]}")
    if args.mode == "goal_program":
        print("# One command a mission. Each flight has a target drawn for its seed.")
        for m in rows:
            print(goal_command(m, args))
    else:
        for m in rows:
            a = argparse.Namespace(**vars(args))
            if m["family"] in LONG_MISSIONS and a.length == "short" and a.split == "evaluation":
                # All three held-out layouts, unless a count was asked for.
                if not count_given:
                    a.count = SHORT_EVAL_FLIGHTS
                elif a.count < SHORT_EVAL_FLIGHTS:
                    print(
                        f"# NOTE: {a.count} flights reach {-(-a.count // 4)} of the 3 held-out short layouts "
                        f"of {m['id']}. {SHORT_EVAL_FLIGHTS} reach all three."
                    )
            f = flown_as(m) if args.mode not in m["modes"] else None
            if f:
                # A decision mission flown as a flyable family, with its setting, and only
                # its variant when it has one, so the run's score is the mission's.
                which = f"variant {spoken(f['variant'])} only" if f["variant"] is not None else "every variant"
                setting = f.get("setting", "standard")
                print(f"# {m['id']}: flown as {f['family']}, setting {setting}, {which}")
                if f["status"] == "proxy":
                    print(f"# STAND-IN: {f['note']}")
            if m["role"] == "control":
                print(
                    f"# CONTROL: {m['id']} has one fixed answer. The grader still asks for the looks, "
                    "but a pilot that ignores what its frames show passes. It tests flying, not seeing."
                )
            if f:
                m = dict(m, family=f["family"], setting=setting, variant=f["variant"])
            print(
                visual_command(m, a)
                if args.mode == "commands"
                else coding_command(m, a, raw=args.mode == "program_raw")
            )


def main():
    cat = load()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("list")
    pl.add_argument("--group", choices=list(cat["groups"]))
    pl.add_argument("--mode", choices=list(cat["modes"]))
    pc = sub.add_parser("commands")
    pc.add_argument("--mode", required=True, choices=list(cat["modes"]))
    pc.add_argument("--missions", help="comma separated mission ids")
    pc.add_argument("--group", choices=list(cat["groups"]))
    pc.add_argument("--model", default="MODEL")
    pc.add_argument("--count", type=int)
    pc.add_argument("--start", type=int)
    pc.add_argument("--split", choices=["development", "evaluation"])
    pc.add_argument("--length", choices=["short", "full"])
    args = p.parse_args()
    {"list": cmd_list, "commands": cmd_commands}[args.cmd](cat, args)


if __name__ == "__main__":
    main()
