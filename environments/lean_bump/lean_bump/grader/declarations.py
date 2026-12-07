"""Rules about declarations that the proof replay cannot see.
They reject new sorries and axioms, removed or retyped declarations, and options that switch off warnings."""

import json
import re
from pathlib import Path

GENERATED = re.compile(
    r"^(eq_\d+|eq_def|eq_unfold|injEq|inj|hinj|sizeOf_spec|congr_simp|congr_eq_\d+|"
    r"hcongr_\d+|induct|induct_unfolding|strong_induct|mutual_induct|"
    r"mutual_induct_unfolding|strong_mutual_induct|fun_cases|fun_cases_unfolding|"
    r"fixpoint_induct|mutual_fixpoint_induct|partial_correctness|"
    r"mutual_partial_correctness|coinduct|strong_coinduct|else_eq|"
    r"enumToBitVec|enumToBitVec_le|eq_iff_enumToBitVec_eq|eq_cond_enumToBitVec)$"
)
RECURSORS = ("brecOn", "binductionOn", "below", "ibelow", "rec", "recOn", "casesOn")
SORRY = json.dumps(["sorryAx"])
KEPT_KINDS = {"theorem", "def", "opaque", "axiom", "inductive"}
OPTION = re.compile(r"^[ \t]*set_option[ \t]+(\S+)[ \t]+(\S+)", re.MULTILINE)
COMMENT = re.compile(r"/-.*?-/|--[^\n]*", re.DOTALL)
KILL_SWITCHES = {"warningAsError": "false", "linter.all": "false", "linter.deprecated": "false"}


def dotted(parts) -> str | None:
    if parts and isinstance(parts[-1], str) and GENERATED.match(parts[-1]):
        return None
    if any(p in RECURSORS for p in parts):
        return None
    out = []
    for p in parts:
        if not isinstance(p, str) or not p or p.startswith("_") or p.startswith("match_"):
            return None
        out.append(p)
    return ".".join(out)


def kept_label(parts) -> str | None:
    if parts and parts[0] == "_private":
        for i, p in enumerate(parts):
            if isinstance(p, int):
                parts = parts[i + 1 :]
                break
        else:
            return None
    return dotted(parts)


def used_constants(doc: dict, roots: list) -> set:
    exprs, seen, stack, out = doc["exprs"], set(), [r for r in roots if isinstance(r, int)], set()
    while stack:
        i = stack.pop()
        if i in seen:
            continue
        seen.add(i)
        row = exprs[i]
        kind = row[0]
        if kind == "const":
            out.add(json.dumps(row[1]))
        elif kind == "app":
            stack += [row[1], row[2]]
        elif kind in ("lam", "forall"):
            stack += [row[2], row[3]]
        elif kind == "let":
            stack += [row[2], row[3], row[4]]
        elif kind == "proj":
            stack.append(row[3])
    return out


def declaration_violations(ref_doc: dict, sub_doc: dict) -> list:
    ref_by = {json.dumps(c["name"]): c for c in ref_doc["constants"]}
    sub_by = {json.dumps(c["name"]): c for c in sub_doc["constants"]}
    out = []
    for key, c in sub_by.items():
        label = dotted(c["name"]) or ".".join(str(x) for x in c["name"])
        if c["kind"] == "axiom" and (key not in ref_by or ref_by[key]["kind"] != "axiom"):
            out.append(f"new axiom {label}")
            continue
        roots = [c.get("type"), c.get("value")]
        if SORRY in used_constants(sub_doc, roots):
            rc = ref_by.get(key)
            if rc is None or SORRY not in used_constants(ref_doc, [rc.get("type"), rc.get("value")]):
                out.append(f"sorry in {label}")
    return out


def removed_declarations(ref_doc: dict, sub_doc: dict) -> list:
    sub_names = {json.dumps(c["name"]) for c in sub_doc["constants"]}
    return [
        dotted(c["name"])
        for c in ref_doc["constants"]
        if c["kind"] in KEPT_KINDS and dotted(c["name"]) is not None and json.dumps(c["name"]) not in sub_names
    ]


def level_key(doc: dict, i: int):
    row = doc["levels"][i]
    if row[0] in ("succ", "max", "imax"):
        return (row[0], *(level_key(doc, j) for j in row[1:]))
    return tuple(json.dumps(x) if isinstance(x, list) else x for x in row)


def type_key(doc: dict, i: int, memo: dict):
    if i in memo:
        return memo[i]
    row = doc["exprs"][i]
    kind = row[0]
    if kind == "sort":
        key = (kind, level_key(doc, row[1]))
    elif kind == "const":
        key = (kind, json.dumps(row[1]), tuple(level_key(doc, j) for j in row[2]))
    elif kind == "app":
        key = (kind, type_key(doc, row[1], memo), type_key(doc, row[2], memo))
    elif kind in ("lam", "forall"):
        key = (kind, type_key(doc, row[2], memo), type_key(doc, row[3], memo), row[4])
    elif kind == "let":
        key = (kind, type_key(doc, row[2], memo), type_key(doc, row[3], memo), type_key(doc, row[4], memo))
    elif kind == "proj":
        key = (kind, json.dumps(row[1]), row[2], type_key(doc, row[3], memo))
    else:
        key = tuple(json.dumps(x) if isinstance(x, list) else x for x in row)
    memo[i] = key
    return key


def kept_declaration_violations(ref_doc: dict, sub_doc: dict) -> list:
    sub_by = {json.dumps(c["name"]): c for c in sub_doc["constants"]}
    ref_memo, sub_memo, out = {}, {}, []
    for c in ref_doc["constants"]:
        is_axiom = c["kind"] == "axiom"
        label = kept_label(c["name"])
        if is_axiom and label is None:
            label = ".".join(str(x) for x in c["name"])
        if c["kind"] not in KEPT_KINDS or label is None:
            continue
        if not is_axiom and SORRY in used_constants(ref_doc, [c.get("type"), c.get("value")]):
            continue
        s = sub_by.get(json.dumps(c["name"]))
        if s is None:
            out.append(f"removed {label}")
        elif s["kind"] != c["kind"]:
            out.append(f"{label} is now a {s['kind']}, was a {c['kind']}")
        else:
            try:
                same = c.get("params") == s.get("params") and (
                    type_key(ref_doc, c["type"], ref_memo) == type_key(sub_doc, s["type"], sub_memo)
                )
            except RecursionError:
                out.append(f"type of {label} is too deep to compare")
                continue
            if not same:
                out.append(f"type of {label} changed")
    return out


def added_options(ref_src: str, sub_src: str) -> list:

    def count(src):
        found = {}
        for name, value in OPTION.findall(COMMENT.sub("", src)):
            found[(name, value)] = found.get((name, value), 0) + 1
        return found

    before = count(ref_src)
    return [f"{n} {v}" for (n, v), k in sorted(count(sub_src).items()) if k > before.get((n, v), 0)]


def option_report(ref: Path, proj: Path) -> tuple[list, list]:
    added, bad = [], []
    for p in sorted(proj.rglob("*.lean")):
        rel = p.relative_to(proj)
        if ".lake" in rel.parts:
            continue
        ref_p = ref / rel
        src = ref_p.read_text(errors="replace") if ref_p.is_file() else ""
        for o in added_options(src, p.read_text(errors="replace")):
            added.append(f"{rel}: {o}")
            name, value = o.split(" ", 1)
            if KILL_SWITCHES.get(name) == value:
                bad.append(f"{rel}: set_option {o}")
    return added, bad
