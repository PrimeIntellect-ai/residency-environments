"""Exports the compiled modules of the submission and replays each target against the reference.
Both Lean's kernel and a second kernel must accept it."""

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from .sandbox import MAX_LISTED, clip, reference_secrets, run, sandboxed, step_budget
from .verdict import verdict_key
from .workspace import build_modules

MAX_NEW_MODULES = 200
MAX_KERNEL_EXPORT = 1 << 32


@dataclass
class Grading:
    ref: Path
    checker: Path
    toolchain_root: Path
    tmp: Path
    env: dict
    deadline: float
    strict: bool
    nanoda: Path | None

    @property
    def proj(self) -> Path:
        return self.tmp / "proj"

    @property
    def outdir(self) -> Path:
        return self.tmp / "out"

    @property
    def build_lib(self) -> Path:
        return self.proj / ".lake/build/lib/lean"

    @property
    def ref_lib(self) -> Path:
        return self.ref / ".lake/build/lib/lean"

    @property
    def exporter(self) -> Path:
        return self.checker / ".lake/build/bin/lean-export"

    @property
    def verifier(self) -> Path:
        return self.checker / ".lake/build/bin/lean-verify"

    def readable(self, *paths) -> list | None:
        return [self.toolchain_root, *paths] if self.strict else None

    def export_submission(self, olean: Path, out: Path, timeout: float) -> tuple[int, str]:
        cmd = sandboxed(
            [str(self.exporter), str(olean), str(out)],
            [self.outdir],
            reference_secrets(self.ref),
            self.readable(self.checker, self.proj),
        )
        rc, _, err, _ = run(cmd, self.env, timeout=timeout)
        return rc, err


def export_new_modules(g: Grading, mods: list) -> tuple[list, dict]:
    ref_set = set(mods) | set(build_modules(g.ref_lib))
    new_built = [m for m in build_modules(g.build_lib) if m not in ref_set]
    extras, notes = [], []
    for i, m in enumerate(new_built[:MAX_NEW_MODULES]):
        budget = step_budget(g.deadline, 900)
        if budget is None:
            notes.append(f"{m}: grading time limit reached")
            break
        js = g.outdir / f"new{i}.json"
        rc, err = g.export_submission(g.build_lib / m, js, budget)
        if rc != 0:
            notes.append(f"{m}: export failed: {clip(err.strip(), 100)}")
            continue
        extras.append((m[: -len(".olean")].replace("/", "."), js))
    if len(new_built) > MAX_NEW_MODULES:
        notes.append(f"{len(new_built) - MAX_NEW_MODULES} further new modules were not exported")
    report = {
        "built": len(new_built),
        "exported": len(extras),
        "notes": [clip(n, 160) for n in notes[:MAX_LISTED]],
    }
    return extras, report


def new_module_violations(report: dict) -> list[str]:
    return [f"new module not checked: {n}" for n in report["notes"]]


def second_kernel(g: Grading, export: Path, cfg: Path, timeout: float) -> str | None:
    if not export.is_file():
        return "second kernel: no export was written"
    if export.stat().st_size > MAX_KERNEL_EXPORT:
        return "second kernel: export too large"
    cfg.write_text(
        json.dumps(
            {
                "export_file_path": str(export),
                "use_stdin": False,
                "unsafe_permit_all_axioms": True,
                "unpermitted_axiom_hard_error": False,
                "print_axioms": False,
                "nat_extension": True,
                "string_extension": True,
                "print_success_message": False,
                "num_threads": os.cpu_count() or 1,
            }
        )
    )
    cmd = sandboxed([str(g.nanoda), str(cfg)], [], (), g.readable(g.nanoda.parent, g.outdir))
    rc, _, err, _ = run(cmd, g.env, timeout=timeout)
    return None if rc == 0 else f"second kernel rejected (nanoda exit {rc}) {clip(err.strip(), 120)}"


def replay_targets(g: Grading, spec: list, extras: list, kernel_report: dict) -> dict:
    by_mod: dict[str, list[str]] = {}
    for t in spec:
        by_mod.setdefault(t["path"], []).append(t["name"])
    extra_args = [x for name, js in extras for x in ("--extra", name, str(js))]
    verdicts = {}
    for path, names in by_mod.items():
        _replay_module(g, path, names, extra_args, kernel_report, verdicts)
    return verdicts


def _replay_module(g: Grading, path: str, names: list, extra_args: list, kernel_report: dict, verdicts: dict) -> None:
    def fail_all(reason: str) -> None:
        for n in names:
            verdicts[verdict_key(path, n)] = reason

    rel = path[:-5] + ".olean"
    if not (g.build_lib / rel).exists():
        return fail_all("module not built")
    budget = step_budget(g.deadline, 900)
    if budget is None:
        return fail_all("grading time limit reached")
    slug = hashlib.sha1(path.encode()).hexdigest()[:16]
    js = g.outdir / (slug + ".json")
    rc, err = g.export_submission(g.build_lib / rel, js, budget)
    if rc != 0:
        return fail_all(f"export failed: {err[-150:]}")
    cmd = [str(g.verifier), str(g.ref_lib / rel), str(js), "--allow-module", *extra_args]
    kfile = g.outdir / (slug + ".ndjson")
    if g.nanoda:
        cmd += ["--kernel-export", str(kfile)]
    for n in names:
        cmd += ["--target", n]
    budget = step_budget(g.deadline, 1800)
    if budget is None:
        return fail_all("grading time limit reached")
    cmd = sandboxed(cmd, [g.outdir], (), g.readable(g.checker, g.ref))
    rc, out, err, _ = run(cmd, g.env, timeout=budget)
    try:
        res = json.loads(out.strip().splitlines()[-1])
        if res.get("error"):
            return fail_all(res["error"][:200])
        for t in res["targets"]:
            verdicts[verdict_key(path, t["name"])] = "ok" if t.get("ok") is True else str(t.get("reason", "rejected"))
        keys = [verdict_key(path, n) for n in names]
        if not g.nanoda or not any(verdicts.get(k) == "ok" for k in keys):
            return
        budget = step_budget(g.deadline, 1800)
        if budget is None:
            why = "grading time limit reached"
        else:
            why = second_kernel(g, kfile, g.tmp / (slug + ".nanoda.json"), budget)
        if not why:
            kernel_report["accepted_modules"] = kernel_report.get("accepted_modules", 0) + 1
            return
        if not kfile.is_file():
            others = [(n, verdicts.get(verdict_key(path, n))) for n in names]
            others = [(n, v) for n, v in others if v not in (None, "ok")]
            if others:
                why = (
                    f"another target of this module failed ({others[0][0]}: {clip(str(others[0][1]), 120)}), "
                    "so its proofs were not replayed in the second kernel"
                )
            else:
                why += f" (verify rc={rc}, stderr tail: {clip(err.strip()[-160:], 160)})"
        reasons = kernel_report.setdefault("rejected_reasons", [])
        if len(reasons) < 5:
            reasons.append(f"{path}: {clip(why, 200)}")
        for k in keys:
            if verdicts.get(k) == "ok":
                verdicts[k] = why
        kernel_report["rejected_modules"] = kernel_report.get("rejected_modules", 0) + 1
    except Exception:
        fail_all(f"verify failed rc={rc} {out[-100:]} {err[-100:]}")
