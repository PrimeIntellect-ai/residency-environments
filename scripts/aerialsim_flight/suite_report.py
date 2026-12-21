#!/usr/bin/env python3
"""One results page for the suite: pass counts by group, mission and mode.

It reads saved results and flies nothing. Two kinds of input:

  --run "LABEL=PATH"   eval traces. PATH is a traces.jsonl or a folder searched for them.
                       LABEL names the pilot, for example "Opus cold". The mode comes from
                       the environment each trace names. Add @MODE to set it by hand:
                       "Qwen raw=runs/x@program_raw".
  --check DIR          the output folder of flight_env/scripts/suite_sim_check.py. Its
                       pilot is the scripted one. The camera job is left out: it tests
                       the camera, not a mission.

A flight passes when its mission score is 1.0. A flight that never got a score is counted
on its own and never as a fail. The blind floor beside a mission is the text the catalog
holds for it, and "not measured" where the catalog holds none.

  python scripts/suite_report.py --run "Opus=runs/warmstart_2026-11-17/opus_d" -o report.md

Runs anywhere with Python 3.9 or later and needs nothing installed.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

CATALOG = Path(__file__).resolve().parents[1] / "suite" / "catalog.json"
if not CATALOG.exists():
    # Shipped beside this script, as in the residency repo.
    CATALOG = Path(__file__).resolve().parent / "suite" / "catalog.json"
ENV_MODE = {"aerialsim-visual": "commands", "aerialsim-coding": "program_api", "aerialsim-flight": "goal_program"}
GOAL_FAMILY = {"hover": "hover_at_height", "reach": "reach_position", "land": "reach_and_land"}
"""A flight goal's task carries its kind and no family: this is the catalog mission of each kind."""
CHECK_MODE = {
    "turns": "commands",
    "program_api": "program_api",
    "program_raw": "program_raw",
    "goal_program": "goal_program",
}
FLOWN_MODES = ("commands", "program_api", "program_raw", "goal_program")


def flight(pilot, mode, data, score, why=None):
    family = data.get("family") or (GOAL_FAMILY.get(data.get("kind")) if mode == "goal_program" else None)
    return {
        "pilot": pilot,
        "mode": mode,
        "family": family or "unknown",
        "variant": data.get("variant"),
        "setting": data.get("setting"),
        "blocked": data.get("blocked"),
        "reported_blocked": data.get("reported_blocked"),
        "score": score,
        "why": why,
    }


def read_traces(label, path, mode=None, keep=False):
    """Flights from eval traces. A record with no trace is a flight that never flew.
    keep leaves each flight's whole trace on it, for a page that shows the frames."""
    path = Path(path)
    files = [path] if path.is_file() else sorted(path.rglob("traces.jsonl"))
    if not files:
        raise SystemExit(f"no traces.jsonl under {path}")
    out = []
    read_traces.files = len(files)
    for file in files:
        for line in file.read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            env = record.get("env")
            env_id = env.get("id") if isinstance(env, dict) else env
            traces = record.get("traces") or []
            if not traces:
                data = (record.get("task") or {}).get("data") or {}
                out.append(flight(label, mode or mode_of(env_id, data), data, None, "never flew"))
                continue
            for t in traces:
                data = (t.get("task") or {}).get("data") or {}
                rewards = t.get("rewards") or {}
                # A flight goal's reward is called mission_complete.
                score = (rewards.get("mission") or rewards.get("mission_complete") or {}).get("score")
                why = None
                if not t.get("ok", False):
                    score, why = None, "the flight errored"
                elif score is None:
                    why = "no mission score"
                out.append(flight(label, mode or mode_of(env_id, data), data, score, why))
                if keep:
                    out[-1]["trace"] = t
    return out


RAW_IMPORT = "aerialsim_flight.raw"
"""A raw-motor task's prompt tells the model to import this. The task data carries no field
for the controls, so the prompt is what tells a raw flight from a drone API one. Without
this every raw run was filed as a drone API run."""


def mode_of(env_id, data):
    if env_id == "aerialsim-coding" and (
        data.get("controls") == "raw" or RAW_IMPORT in (data.get("system_prompt") or "")
    ):
        return "program_raw"
    return ENV_MODE.get(env_id, "unknown")


def read_check(folder, label="Scripted pilot"):
    """Flights from a suite simulator check: one result.json a flight."""
    folder = Path(folder)
    out = []
    for file in sorted(folder.glob("*/*/result.json")):
        if file.parts[-3] in ("camera", "goal_wrong"):
            # Neither is a mission flown to pass: one tests the camera, the other flies
            # programs the grader has to refuse.
            continue
        r = json.loads(file.read_text())
        if "setting" not in r:
            # A result saved before the check kept the setting: say so, do not guess.
            r["setting"] = "unknown"
        score = (r.get("rewards") or {}).get("mission")
        why = None
        if r.get("error"):
            score, why = None, "the flight errored"
        elif score is None:
            why = "no mission score"
        out.append(flight(label, CHECK_MODE.get(r.get("mode"), "unknown"), r, score, why))
    if not out:
        raise SystemExit(f"no result.json under {folder}")
    return out


def flies(mission, f):
    """Whether flight f is a flight of this catalog mission."""
    setting = f["setting"] or "standard"
    if mission["group"] != "decision":
        # A family's own missions are its standard scenes. Other settings are the flyable
        # form of decision missions and are counted there.
        return f["family"] == mission["family"] and setting == "standard"
    how = mission.get("flown_as") or {}
    if how.get("status") != "ready" or f["family"] != how.get("family"):
        return False
    if setting != (how.get("setting") or "standard"):
        return False
    want = how.get("variant")
    if want is None:
        return True
    if want in ("clear", "blocked"):
        return f["blocked"] is (want == "blocked")
    if "reported" in want:
        truth, said = (part.strip() for part in want.split(","))
        return f["blocked"] is (truth == "blocked") and f["reported_blocked"] is (said == "reported blocked")
    return str(f["variant"]) in want.split("|")


def tally(flights):
    scored = [f for f in flights if f["score"] is not None]
    return sum(f["score"] == 1.0 for f in scored), len(scored), len(flights) - len(scored)


def cell(flights):
    if not flights:
        return ""
    passed, scored, lost = tally(flights)
    text = f"{passed} of {scored}" if scored else "none scored"
    return text + (f", {lost} no score" if lost else "")


def floor_text(mission):
    floor = mission.get("blind_floor")
    if not floor:
        return "not measured"
    return "; ".join(str(v) for v in floor.values())


def guess_text(mission, mode):
    """The share of a mission's scenes that a pilot passes when it takes the graded looks and ignores what they show, as
    the catalog holds it. It was counted for flights flown turn by turn. For the program
    modes nothing has been worked out, and the page says so in place of a borrowed number."""
    guess = mission.get("guess_rate") or {}
    if guess.get("rate") is None:
        return "nothing hidden"
    if mode.startswith("program"):
        return "not worked out"
    return f"{round(guess['rate'] * 100)}%"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def build(catalog, flights, sources):
    pilots = list(dict.fromkeys(f["pilot"] for f in flights))
    out = [
        "# Suite results",
        "",
        'A flight passes when its mission score is 1.0. "No score" flights never got one '
        "and are not counted as fails. The guess rate is the share of a mission's scenes that "
        "a pilot passes when it takes the graded looks and ignores what they show: a result "
        "means something only beside it. "
        "A control has one fixed answer, so its guess rate is 100% and it tests flying, not "
        "seeing. The blind floor is a floor that was flown, where the catalog holds one.",
        "",
        "## What was read",
        "",
    ]
    rows = []
    for pilot in pilots:
        mine = [f for f in flights if f["pilot"] == pilot]
        passed, scored, lost = tally(mine)
        modes = ", ".join(sorted({f["mode"] for f in mine}))
        rows.append([pilot, sources[pilot], modes, len(mine), scored, passed, lost])
    out += [table(["Pilot", "From", "Modes", "Flights", "Scored", "Passed", "No score"], rows), ""]

    used = set()
    not_flown = defaultdict(list)
    for group, about in catalog["groups"].items():
        rows = []
        for mission in (m for m in catalog["missions"] if m["group"] == group):
            for mode in FLOWN_MODES:
                mine = [f for f in flights if f["mode"] == mode and flies(mission, f)]
                if not mine:
                    how = mission.get("flown_as") or {}
                    if mode in mission["modes"] or mode in (how.get("modes") or []):
                        not_flown[mission["id"]].append(mode)
                    continue
                used.update(id(f) for f in mine)
                rows.append(
                    [mission["id"], mission.get("role", ""), mode]
                    + [cell([f for f in mine if f["pilot"] == p]) for p in pilots]
                    + [guess_text(mission, mode), floor_text(mission)]
                )
        if rows:
            out += [
                f"## {group}",
                "",
                about,
                "",
                table(["Mission", "Role", "Mode"] + pilots + ["Guess rate", "Blind floor"], rows),
                "",
            ]

    by_variant = defaultdict(list)
    for f in flights:
        by_variant[(f["family"], f["setting"] or "standard", f["mode"], str(f["variant"]))].append(f)
    rows = [
        [family, setting, mode, variant] + [cell([f for f in mine if f["pilot"] == p]) for p in pilots]
        for (family, setting, mode, variant), mine in sorted(by_variant.items())
    ]
    out += [
        "## By variant",
        "",
        "An overall pass count can hide one weak variant, so each is shown on its own.",
        "",
        table(["Family", "Setting", "Mode", "Variant"] + pilots, rows),
        "",
    ]

    lost = defaultdict(int)
    for f in flights:
        if f["score"] is None:
            lost[(f["pilot"], f["family"], f["mode"], f["why"])] += 1
    if lost:
        out += [
            "## Flights with no score",
            "",
            table(["Pilot", "Family", "Mode", "Why", "Flights"], [list(k) + [n] for k, n in sorted(lost.items())]),
            "",
        ]

    stray = [f for f in flights if id(f) not in used]
    if stray:
        kinds = sorted(
            {f"{f['family']}, setting {f['setting'] or 'standard'}, variant {f['variant']}, {f['mode']}" for f in stray}
        )
        out += [
            "## Flights that match no mission",
            "",
            f"{len(stray)} flights are in the variant table only, because no catalog mission claims them:",
            "",
        ]
        out += [f"- {k}" for k in kinds] + [""]

    pairs = sum(len(v) for v in not_flown.values())
    out += ["## Not in these results", "", f"{pairs} mission and mode pairs have no flight here."]
    by_modes = defaultdict(list)
    for mission, modes in not_flown.items():
        by_modes[", ".join(modes)].append(mission)
    if by_modes:
        out += [
            "",
            table(
                ["Modes with no flight", "Missions"], [[modes, ", ".join(names)] for modes, names in by_modes.items()]
            ),
        ]
    out += ["", "The goal_program mode is not read by this report. The choose mode is retired."]
    return "\n".join(out) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", default=[], help='"LABEL=PATH" or "LABEL=PATH@MODE"')
    parser.add_argument("--check", action="append", default=[], help="a suite_sim_check output folder")
    parser.add_argument("-o", "--out", help="write the page here, otherwise print it")
    args = parser.parse_args(argv)
    if not args.run and not args.check:
        parser.error("give at least one --run or --check")
    flights, sources = [], {}
    for spec in args.run:
        label, _, rest = spec.partition("=")
        path, _, mode = rest.partition("@")
        if not label or not path:
            parser.error(f'--run wants "LABEL=PATH", got {spec!r}')
        if mode and mode not in FLOWN_MODES:
            parser.error(f"mode must be one of {FLOWN_MODES}, got {mode!r}")
        if label in sources:
            parser.error(f"two inputs are both called {label!r}")
        flights += read_traces(label, path, mode or None)
        # The file count is shown so that a folder holding several runs is not read as one.
        sources[label] = f"{path}, {read_traces.files} trace file{'s' if read_traces.files != 1 else ''}"
    for folder in args.check:
        label = "Scripted pilot" if "Scripted pilot" not in sources else f"Scripted pilot, {folder}"
        sources[label] = folder
        flights += read_check(folder, label)
    page = build(json.loads(CATALOG.read_text()), flights, sources)
    if args.out:
        Path(args.out).write_text(page)
        print(f"wrote {args.out}: {len(flights)} flights")
    else:
        sys.stdout.write(page)
    return 0


if __name__ == "__main__":
    sys.exit(main())
