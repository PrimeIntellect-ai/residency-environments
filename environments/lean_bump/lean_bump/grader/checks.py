"""Checks on the whole project that run after the proofs are replayed.
They look for new modules and changes to files that must stay the same."""

import json
import subprocess
from pathlib import Path

from .declarations import declaration_violations, kept_declaration_violations, removed_declarations
from .replay import Grading
from .sandbox import clip, run, step_budget


def check_declarations(g: Grading, mods: list, extras: list) -> tuple[list, list, int]:
    violations, removed, checked = [], [], 0
    refexp = g.tmp / "refexp"
    refexp.mkdir(exist_ok=True)
    for i, m in enumerate(mods):
        sub_o, ref_o = g.build_lib / m, g.ref_lib / m
        budget = step_budget(g.deadline, 900)
        if budget is None:
            violations.append("grading time limit reached before every module was checked")
            break
        if not sub_o.exists():
            continue
        js_sub, js_ref = g.outdir / f"decl{i}.json", refexp / f"decl{i}.json"
        rc1, _, e1, _ = run([str(g.exporter), str(ref_o), str(js_ref)], g.env, timeout=budget)
        rc2, e2 = g.export_submission(sub_o, js_sub, budget)
        if rc1 != 0 or rc2 != 0:
            violations.append(f"export failed for {m}: {clip((e1 if rc1 else e2).strip(), 100)}")
            continue
        doc_ref, doc_sub = json.loads(js_ref.read_bytes()), json.loads(js_sub.read_bytes())
        label = m[: -len(".olean")]
        violations += [f"{label}: {v}" for v in declaration_violations(doc_ref, doc_sub)]
        removed += [f"{label}: {r}" for r in removed_declarations(doc_ref, doc_sub)]
        violations += [f"{label}: {v}" for v in kept_declaration_violations(doc_ref, doc_sub)]
        checked += 1
    for name, js in extras:
        doc = json.loads(js.read_bytes())
        violations += [f"{name}: {v}" for v in declaration_violations({"constants": []}, doc)]
    return violations, removed, checked


def modified_since(ref: Path, marker: Path) -> list:
    scan = subprocess.run(
        ["find", str(ref), "-cnewer", str(marker), "-not", "-path", "*/.git/*"], capture_output=True, text=True
    )
    newer = scan.stdout.split()
    if scan.returncode != 0:
        newer.append(f"<integrity scan failed rc={scan.returncode}: {clip(scan.stderr.strip())}>")
    return newer
