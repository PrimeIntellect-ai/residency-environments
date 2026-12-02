"""Prepares the project that gets built.
It starts from the start state, copies the submitted Lean files over it, and lists the modules to build."""

import os
import re
import shutil
from pathlib import Path

from .sandbox import MAX_LISTED, clip

MAX_FILE = 8 << 20
MAX_FILES = 20000
MAX_TOTAL = 256 << 20
MAX_VISITED = 1_000_000
SKIP_DIRS = {".git", ".lake", "lake-packages", "build"}
SKIP_NAMES = {"lakefile.lean", "lean-toolchain"}


def module_name(rel: str) -> str:
    return rel[:-5].replace("/", ".")


def copy_start(start: Path, dst: Path, ref: Path) -> None:
    def ignore(d, names):
        return [n for n in names if n in (".git", ".lake")]

    shutil.copytree(start, dst, ignore=ignore, symlinks=True)
    (dst / ".lake").mkdir()
    os.symlink(ref / ".lake/packages", dst / ".lake/packages")


def overlay_workspace(ws: Path, dst: Path) -> dict:
    used, total, seen, ignored = 0, 0, 0, []
    for root, dirs, files in os.walk(ws, followlinks=False):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in files:
            seen += 1
            if seen > MAX_VISITED:
                raise ValueError("workspace too large: too many files")
            p = Path(root) / fn
            rel = p.relative_to(ws)
            if not fn.endswith(".lean") or fn.lower() in SKIP_NAMES or p.is_symlink() or not p.is_file():
                if fn.endswith(".lean"):
                    ignored.append(str(rel))
                continue
            if p.stat().st_size > MAX_FILE:
                ignored.append(str(rel) + " (too large)")
                continue
            used += 1
            total += p.stat().st_size
            if used > MAX_FILES or total > MAX_TOTAL:
                raise ValueError(f"workspace too large: more than {MAX_FILES} files or {MAX_TOTAL >> 20} MiB of .lean")
            out = dst / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, out)
    return {"copied": used, "ignored": [clip(i) for i in ignored[:MAX_LISTED]], "ignored_total": len(ignored)}


def added_files(proj: Path, ref: Path) -> list[str]:
    return sorted(
        clip(str(p.relative_to(proj)))
        for p in proj.rglob("*.lean")
        if ".lake" not in p.relative_to(proj).parts and not (ref / p.relative_to(proj)).exists()
    )[:50]


def restore_ungraded(start: Path, proj: Path, mods: list) -> list[str]:
    graded = {m[: -len(".olean")] for m in mods}
    restored = []
    for p in sorted(start.rglob("*.lean")):
        rel = p.relative_to(start)
        if ".lake" in rel.parts or p.name.lower() in SKIP_NAMES or p.is_symlink():
            continue
        if module_name(str(rel)).replace(".", "/") in graded:
            continue
        if not (proj / rel).is_file() or (proj / rel).read_bytes() != p.read_bytes():
            (proj / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, proj / rel)
            restored.append(str(rel))
    return restored


def build_modules(base: Path) -> list[str]:
    return sorted(
        str(p.relative_to(base))
        for p in base.rglob("*.olean")
        if p.name == p.stem + ".olean" and not p.name.endswith(".server.olean")
    )


def module_in_libs(olean: str, prefixes) -> bool:
    for p in prefixes:
        q = p.replace(".", "/")
        if olean == q + ".olean" or olean.startswith(q + "/"):
            return True
    return False


def lean_lib_prefixes(project: Path) -> list[str]:
    toml = project / "lakefile.toml"
    if toml.is_file():
        try:
            import tomllib

            names = []
            for lib in tomllib.loads(toml.read_text()).get("lean_lib", []):
                if isinstance(lib, dict):
                    roots = lib.get("roots")
                    names += (
                        [r for r in roots if isinstance(r, str)]
                        if isinstance(roots, list)
                        else ([lib["name"]] if isinstance(lib.get("name"), str) else [])
                    )
            if names:
                return names
        except Exception:
            pass
    lean = project / "lakefile.lean"
    if lean.is_file():
        text = lean.read_text(errors="replace")
        names = []
        for m in re.finditer(
            r"lean_lib\s+[«]?([A-Za-z0-9_.]+)[»]?([^\n]*(?:\n(?!\s*(?:@\[|lean_lib|lean_exe|require|package|meta|def|target|script)).*)*)",
            text,
        ):
            body = m.group(2)
            roots = re.search(r"roots\s*:=\s*#\[([^\]]*)\]", body)
            if roots:
                names += re.findall(r"`([A-Za-z0-9_.]+)", roots.group(1))
            else:
                names.append(m.group(1))
        if names:
            return names
    return []
