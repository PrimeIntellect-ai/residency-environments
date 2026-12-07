"""The grade command.
It copies the submitted Lean files onto a clean start state, builds the project, and then runs every check.
The reward is 1 only if all checks pass."""

import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

from .checks import check_declarations, modified_since
from .declarations import option_report
from .replay import Grading, export_new_modules, new_module_violations, replay_targets
from .sandbox import MAX_LISTED, check_file_limit, clip, lean_env, reference_secrets, run, sandboxed
from .verdict import count_diagnostics, count_proved, decide_reward
from .workspace import (
    added_files,
    build_modules,
    copy_start,
    lean_lib_prefixes,
    module_in_libs,
    overlay_workspace,
    restore_ungraded,
)


def cmd_grade(a) -> None:
    start, ref, ws = Path(a.start).resolve(), Path(a.ref).resolve(), Path(a.workspace).resolve()
    env = lean_env(ref, a.toolchain)
    spec = json.loads(Path(a.targets).read_bytes())["targets"]
    tmp = Path(tempfile.mkdtemp(prefix="grade-", dir=a.tmpdir))
    result = {"reward": 0, "steps": {}, "sandbox": True}
    if sys.platform.startswith("linux"):
        try:
            check_file_limit()
        except RuntimeError as e:
            print(json.dumps({"reward": 0, "steps": {}, "sandbox": True, "error": f"infrastructure: {e}"}))
            return
    nanoda = None if a.no_second_kernel else a.nanoda
    result["steps"]["second_kernel"] = {"enabled": bool(nanoda)}
    try:
        if not nanoda and not a.no_second_kernel:
            raise RuntimeError(
                "second kernel not configured: pass --nanoda PATH, or --no-second-kernel to skip it explicitly"
            )
        g = Grading(
            ref=ref,
            checker=Path(a.checker),
            toolchain_root=Path(a.toolchain).resolve().parent,
            tmp=tmp,
            env=env,
            deadline=0.0,
            strict=a.strict_reads,
            nanoda=Path(nanoda) if nanoda else None,
        )
        _grade(g, start, ws, spec, a, result)
    except Exception as e:
        result["reward"] = 0
        result["error"] = f"{type(e).__name__}: {e}"[:500]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps(result, indent=1))


def _grade(g: Grading, start: Path, ws: Path, spec: list, a, result: dict) -> None:
    steps, proj = result["steps"], g.proj
    copy_start(start, proj, g.ref)
    steps["copy"] = overlay_workspace(ws, proj)
    steps["new_modules"] = added_files(proj, g.ref)
    options_added, option_violations = option_report(g.ref, proj)
    steps["options"] = {
        "added_total": len(options_added),
        "added": [clip(o, 160) for o in options_added[:MAX_LISTED]],
    }
    marker = g.tmp / "marker"
    marker.write_text("x")
    g.outdir.mkdir()
    time.sleep(1.1)
    t0 = time.time()
    g.deadline = t0 + a.time_limit + a.grade_limit
    prefixes = lean_lib_prefixes(start)
    mods = [m for m in build_modules(g.ref_lib) if not prefixes or module_in_libs(m, prefixes)]
    restored = restore_ungraded(start, proj, mods)
    steps["ungraded_restored"] = {"total": len(restored), "files": [clip(r) for r in restored[:MAX_LISTED]]}

    log = _build(g, mods, a, steps)
    built = [m for m in mods if (g.build_lib / m).exists()]
    result["metrics"] = {"modules_total": len(mods), "modules_built": len(built), **count_diagnostics(log)}

    extras, steps["new_modules_exported"] = export_new_modules(g, mods)
    verdicts = replay_targets(g, spec, extras, steps["second_kernel"])
    violations, removed, checked = check_declarations(g, mods, extras)
    violations = (
        [f"option: {o}" for o in option_violations] + new_module_violations(steps["new_modules_exported"]) + violations
    )
    steps["declarations"] = {
        "modules_checked": checked,
        "violations_total": len(violations),
        "violations": [clip(v, 160) for v in violations[:MAX_LISTED]],
        "removed_total": len(removed),
        "removed": [clip(v, 160) for v in removed[:MAX_LISTED]],
    }
    newer = modified_since(g.ref, marker)
    steps["trusted_tree_modified"] = newer[:20]

    proved = count_proved(spec, verdicts)
    result["metrics"].update(targets_total=len(spec), targets_proved=proved, grade_seconds=round(time.time() - t0, 1))
    failed = {k: v for k, v in verdicts.items() if v != "ok"}
    ordered = sorted(
        failed.items(),
        key=lambda kv: (kv[1] == "module not built", kv[1].startswith("another target of this module failed")),
    )
    result["failed_targets"] = {k: clip(v) for k, v in ordered[:MAX_LISTED]}
    result["failed_targets_total"] = len(failed)
    result["reward"] = decide_reward(
        steps["build"]["exit"],
        result["metrics"]["modules_built"],
        result["metrics"]["modules_total"],
        newer,
        proved,
        len(spec),
        violations,
    )


def _build(g: Grading, mods: list, a, steps: dict) -> list[str]:
    explicit = ["+" + m[: -len(".olean")].replace("/", ".") for m in mods]
    env = {k: v for k, v in g.env.items() if k != "LEAN_PATH"}
    (g.proj / ".scratch").mkdir(exist_ok=True)
    env["TMPDIR"] = str(g.proj / ".scratch")
    cmd = sandboxed(
        ["lake", "build", *explicit, *a.lake_flags.split()],
        [g.proj],
        reference_secrets(g.ref),
        g.readable(g.ref / ".lake/packages"),
    )
    rc, out, err, seconds = run(cmd, env, cwd=g.proj, timeout=a.time_limit)
    log = (out + err).splitlines()
    first_errors = [clip(line, 300) for line in log if line.lstrip().startswith(("error:", "✖"))][:12]
    steps["build"] = {
        "exit": rc,
        "seconds": round(seconds, 1),
        "tail": [clip(line) for line in log[-8:]],
        "first_errors": first_errors,
    }
    return log
