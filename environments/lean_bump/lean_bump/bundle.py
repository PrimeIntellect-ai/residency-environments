"""Packs the grader into a single file that python3 can run.
The file is always built the same way, so its hash identifies the grader."""

import io
import sys
import zipfile
from pathlib import Path

GRADER_DIR = Path(__file__).resolve().parent / "grader"
ENTRY = b"import sys\n\nfrom grader.cli import main\n\nsys.exit(main())\n"


def grader_bundle() -> bytes:
    files = {"__main__.py": ENTRY}
    files.update({f"grader/{p.name}": p.read_bytes() for p in GRADER_DIR.glob("*.py")})
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system, info.external_attr = 3, 0o644 << 16
            archive.writestr(info, files[name])
    return buffer.getvalue()


if __name__ == "__main__":
    Path(sys.argv[1]).write_bytes(grader_bundle())
