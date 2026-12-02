"""Moves the agent's Lean files from its sandbox to the grading sandbox.
Only regular .lean files are moved. It uses only the Python standard library."""

import json
import os
import stat
import sys
import tarfile

MAX_FILES = 20000
MAX_FILE_BYTES = 8 << 20
MAX_TOTAL_BYTES = 256 << 20
SKIP_DIRS = frozenset({".lake", ".git"})
REJECT_LISTED = 10


def pack(workspace, out):
    chosen, skipped, total = [], {"symlink": 0, "not_regular": 0, "too_big": 0, "limit": 0}, 0
    for dirpath, dirnames, filenames in os.walk(workspace, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not os.path.islink(os.path.join(dirpath, d)))
        for name in sorted(filenames):
            if not name.endswith(".lean"):
                continue
            path = os.path.join(dirpath, name)
            st = os.lstat(path)
            if stat.S_ISLNK(st.st_mode):
                skipped["symlink"] += 1
            elif not stat.S_ISREG(st.st_mode):
                skipped["not_regular"] += 1
            elif st.st_size > MAX_FILE_BYTES:
                skipped["too_big"] += 1
            elif len(chosen) >= MAX_FILES or total + st.st_size > MAX_TOTAL_BYTES:
                skipped["limit"] += 1
            else:
                chosen.append((path, os.path.relpath(path, workspace), st.st_size))
                total += st.st_size
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with tarfile.open(out, "w") as tar:
        for path, rel, size in chosen:
            info = tarfile.TarInfo(rel)
            info.size, info.mode, info.mtime = size, 0o644, 0
            with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as fh:
                tar.addfile(info, fh)
    return {"files": len(chosen), "bytes": total, "skipped": skipped}


def unpack(archive, dest):
    os.makedirs(dest, exist_ok=False)
    files, total, rejected = 0, 0, []

    def reject(name, why):
        rejected.append(f"{why}: {name[:100]!r}")

    with tarfile.open(archive, "r:") as tar:
        for member in tar:
            name = member.name
            parts = name.split("/")
            if not member.isreg():
                reject(name, "not a regular file")
            elif os.path.isabs(name) or ".." in parts or "" in parts or "\x00" in name or "." in parts:
                reject(name, "unsafe path")
            elif not name.endswith(".lean") or any(p in SKIP_DIRS for p in parts):
                reject(name, "not a source file")
            elif member.size > MAX_FILE_BYTES or files >= MAX_FILES or total + member.size > MAX_TOTAL_BYTES:
                reject(name, "over the limits")
            else:
                target = os.path.join(dest, name)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                data = tar.extractfile(member).read()
                try:
                    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
                except FileExistsError:
                    reject(name, "duplicate")
                    continue
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
                files, total = files + 1, total + len(data)
    return {"files": files, "bytes": total, "rejected_total": len(rejected), "rejected": rejected[:REJECT_LISTED]}


def main(argv):
    try:
        if argv[0] == "pack":
            summary = pack(argv[1], argv[2])
        elif argv[0] == "unpack":
            summary = unpack(argv[1], argv[2])
        else:
            raise ValueError(f"unknown mode {argv[0]!r}")
    except (OSError, tarfile.TarError, ValueError, IndexError) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"[:300]}))
        return 2
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
