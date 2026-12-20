"""Pack replay4d/ into web/replay4d.zip, which the website runs. Do this after changing anything in replay4d/.

    python tools/pack_web.py

selfcheck.py fails if the zip and the source differ.
"""
import io
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZIP = ROOT / "web/replay4d.zip"
DESKTOP_ONLY = {"build.py", "click.py", "dives.py", "drawn.py", "get_models.py", "synthetic.py"}


def sources():
    return {f"replay4d/{p.name}": p.read_bytes() for p in sorted((ROOT / "replay4d").glob("*.py")) if p.name not in DESKTOP_ONLY}


if __name__ == "__main__":
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in sources().items():
            z.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)      # a fixed date keeps the file the same
    ZIP.write_bytes(out.getvalue())
    print(f"{ZIP.relative_to(ROOT)}: {len(out.getvalue()) / 1e3:.0f} kB")
