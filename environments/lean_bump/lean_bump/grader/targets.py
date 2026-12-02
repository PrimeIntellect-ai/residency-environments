"""The targets command, used only when a task is built.
It lists the theorems in the given files that are fully proved in the reference."""

import json
import tempfile
from pathlib import Path

from .declarations import dotted
from .sandbox import lean_env, run
from .workspace import module_name


def cmd_targets(a) -> None:
    ref = Path(a.ref).resolve()
    env = lean_env(ref, a.toolchain)
    export = Path(a.checker) / ".lake/build/bin/lean-export"
    verify = Path(a.checker) / ".lake/build/bin/lean-verify"
    targets, dropped = [], {}
    tmp = Path(tempfile.mkdtemp(prefix="targets-"))
    for f in a.files:
        olean = ref / ".lake/build/lib/lean" / (f[:-5] + ".olean")
        js = tmp / (f.replace("/", "_") + ".json")
        rc, _, err, _ = run([str(export), str(olean), str(js)], env, timeout=600)
        if rc != 0:
            dropped[f] = f"export failed: {err[-200:]}"
            continue
        names = []
        for c in json.loads(js.read_bytes())["constants"]:
            if c["kind"] != "theorem":
                continue
            n = dotted(c["name"])
            if n is None or "private" in n:
                continue
            names.append(n)
        keep = []
        if names:
            args = [str(verify), str(olean), str(js), "--allow-module"]
            for n in names:
                args += ["--target", n]
            rc, out, err, _ = run(args, env, timeout=1800)
            try:
                res = json.loads(out.strip().splitlines()[-1])
                for t in res["targets"]:
                    if t["ok"]:
                        keep.append(t["name"])
                    else:
                        dropped.setdefault(f, []).append(f"{t['name']}: {t['reason']}")
            except Exception:
                dropped[f] = f"verify output unreadable (rc {rc}): {out[-200:]} {err[-200:]}"
        for n in keep:
            targets.append({"module": module_name(f), "path": f, "name": n})
    Path(a.out).write_text(json.dumps({"targets": targets, "dropped": dropped}, indent=1))
    print(json.dumps({"n_targets": len(targets), "modules": len(a.files)}))
