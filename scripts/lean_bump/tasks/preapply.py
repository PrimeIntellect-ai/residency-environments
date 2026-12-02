"""Builds the start state of a task.
It applies the upgrade commit's changes to statements and definitions, but not to proofs."""

import re
import subprocess
from pathlib import Path

MODIFIERS = r"(?:(?:private|protected|noncomputable|partial|unsafe|nonrec|public|meta)\s+)*"
DECL = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)?" + MODIFIERS + "(?:"
    r"theorem|lemma|def|abbrev|instance|structure|class|inductive|axiom|opaque"
    r"|notation|macro|syntax|elab"
    r"|variable|universe|namespace|section|open|attribute|local|scoped|set_option|alias|export"
    r")\b"
)
DECL_START = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)?"
    + MODIFIERS
    + r"(theorem|lemma|def|abbrev|instance|structure|class|inductive|axiom|opaque"
    r"|example)\b"
)
PROOF_KINDS = {"theorem", "lemma", "example"}
CTX_LINE = re.compile(r"^\s*(?:omit|include)\b")
ATTR_ONLY = re.compile(r"^\s*@\[[^\]]*\]\s*$")
BODY_CONT = re.compile(r"^\s*(?:\||termination_by\b|decreasing_by\b|deriving\b|where\b)")
APPLY_TAGS = {"header", "headerend", "defbody"}
HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def git(repo, *args):
    cmd = ["git", "-C", str(repo), "-c", "core.quotepath=off", *args]
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def file_at(repo, rev, path):
    r = subprocess.run(["git", "-C", str(repo), "show", f"{rev}:{path}"], capture_output=True)
    return r.stdout.decode("utf-8", "surrogateescape") if r.returncode == 0 else None


def _header_cut(line, depth):
    for k, c in enumerate(line):
        if line.startswith("--", k):
            break
        if c in "([{⟨":
            depth += 1
        elif c in ")]}⟩":
            depth -= 1
        elif depth <= 0 and (line.startswith(":=", k) or re.match(r"\swhere\b", line[k:])):
            return k, depth
    return None, depth


def _tactic_body(lines, end, cut):
    if cut is None or not lines[end].startswith(":=", cut):
        return False
    rest = lines[end][cut + 2 :].strip()
    if not rest:
        rest = next((x.strip() for x in lines[end + 1 :] if x.strip()), "")
    return re.match(r"by\b", rest) is not None


def region_tags(lines):
    n = len(lines)
    tags = ["other"] * n
    cuts = {}
    i = 0
    while i < n:
        line = lines[i]
        m = DECL_START.match(line)
        if not m:
            if ATTR_ONLY.match(line) or CTX_LINE.match(line):
                tags[i] = "header"
            i += 1
            continue
        kind = m.group(1)
        indent = len(line) - len(line.lstrip())
        depth, end, cut = 0, i, None
        for j in range(i, min(n, i + 80)):
            if j > i and depth <= 0 and re.match(r"^\s*\|", lines[j]):
                end, cut = j - 1, None
                break
            cut, depth = _header_cut(lines[j], depth)
            end = j
            if cut is not None:
                break
        tags[i:end] = ["header"] * (end - i)
        is_proof = kind in PROOF_KINDS or (kind == "instance" and _tactic_body(lines, end, cut))
        if is_proof:
            tags[end] = "headerend"
            cuts[end] = cut if cut is not None else len(lines[end])
        else:
            tags[end] = "header"
        last = end
        for j in range(end + 1, n):
            text = lines[j]
            if text.strip():
                if len(text) - len(text.lstrip()) <= indent and not BODY_CONT.match(text):
                    break
                last = j
        tags[end + 1 : last + 1] = ["proof" if is_proof else "defbody"] * (last - end)
        i = last + 1
    return tags, cuts


def _hunks(diff):
    hunk = None
    for line in diff:
        m = HUNK.match(line)
        if m:
            if hunk:
                yield hunk
            a, b, na, nb = (int(g) if g is not None else 1 for g in m.groups())
            hunk = (a, b, na, nb, [], [])
        elif hunk and line.startswith("-"):
            hunk[4].append(line[1:])
        elif hunk and line.startswith("+"):
            hunk[5].append(line[1:])
    if hunk:
        yield hunk


def _lead(tags):
    return next((k for k, tag in enumerate(tags) if tag not in APPLY_TAGS), len(tags))


def preapply(repo, parent, commit, start):
    stats = {
        "files_added": [],
        "files_deleted": [],
        "files_modified": 0,
        "hunks_applied": 0,
        "hunks_total": 0,
        "body_lines_applied": 0,
        "hunks_extended": 0,
    }
    for line in git(repo, "diff", "--no-renames", "--name-status", parent, commit, "--", "*.lean").splitlines():
        status, path = line.split("\t", 1)
        dest = Path(start) / path
        if status == "A":
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(file_at(repo, commit, path), errors="surrogateescape")
            stats["files_added"].append(path)
        elif status == "D":
            dest.unlink(missing_ok=True)
            stats["files_deleted"].append(path)
        elif status == "M":
            old = file_at(repo, parent, path).split("\n")
            new = file_at(repo, commit, path).split("\n")
            old_tags, old_cuts = region_tags(old)
            new_tags, new_cuts = region_tags(new)
            diff = git(repo, "diff", "--no-renames", "-U0", parent, commit, "--", path).splitlines()
            out, pos, changed = [], 0, False
            for a, b, na, nb, minus, plus in _hunks(diff):
                stats["hunks_total"] += 1
                at, new_at = a if b == 0 else a - 1, na if nb == 0 else na - 1
                out.extend(old[pos:at])
                pos = at
                if any(DECL.match(x) for x in minus + plus):
                    out.extend(plus)
                    pos += b
                    stats["body_lines_applied"] += sum(1 for x in minus + plus if not DECL.match(x))
                else:
                    km = _lead(old_tags[at : at + b])
                    kp = _lead(new_tags[new_at : new_at + nb])
                    old_end, new_end = at + km - 1, new_at + kp - 1
                    both_end = km and kp and old_tags[old_end] == "headerend" and new_tags[new_end] == "headerend"
                    if km and old_tags[old_end] == "headerend" and not both_end:
                        km -= 1
                    if not (km or kp):
                        continue
                    repl = new[new_at : new_at + kp]
                    if both_end:
                        repl[-1] = new[new_end][: new_cuts[new_end]] + old[old_end][old_cuts[old_end] :]
                    out.extend(repl)
                    pos += km
                    stats["hunks_extended"] += 1
                stats["hunks_applied"] += 1
                changed = True
            out.extend(old[pos:])
            if changed:
                dest.write_text("\n".join(out), errors="surrogateescape")
                stats["files_modified"] += 1
    return stats
