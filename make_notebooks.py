"""
Build the .ipynb notebooks from their percent-format sources.

The source of truth is ``notebooks/<name>.py`` — real Python you can read,
grep, lint and diff. This script only wraps those cells in .ipynb JSON so
Jupyter and GitHub have something to render.

    python make_notebooks.py            # notebooks/*.py -> notebooks/*.ipynb

Edit the .py files, not the .ipynb. Rebuild, then `python run_notebooks.py`
to execute them headlessly and `python verify_layouts.py` to prove they still
work in every payload layout.

`python make_notebooks.py --check` exits non-zero if a committed .ipynb no
longer matches the .py it is supposed to come from, so the two cannot drift.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

from nbcells import read_percent

HERE = Path(__file__).resolve().parent
NOTEBOOKS = [
    ("01_telemetry_data.py", "01_telemetry_data.ipynb"),
    ("02_spacextelemetry_api.py", "02_spacextelemetry_api.ipynb"),
    ("03_spacextract_pipeline.py", "03_spacextract_pipeline.ipynb"),
]

# Declared in the .py source, but nbformat wants them explicit.
KERNEL = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}


def build(ipynb_path: Path, cells) -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
        for kind, src in cells
    ]
    nb.metadata["kernelspec"] = KERNEL
    nb.metadata["language_info"] = {"name": "python", "version": "3.12"}
    ipynb_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(ipynb_path))
    return ipynb_path


def is_stale(ipynb_path: Path, cells) -> bool:
    """True if the committed .ipynb no longer matches what the .py would produce."""
    if not ipynb_path.exists():
        return True
    nb = nbf.read(str(ipynb_path), as_version=4)
    have = [(c.cell_type, c.source.strip()) for c in nb.cells]
    want = [("markdown" if k == "md" else "code", s.strip()) for k, s in cells]
    return have != want


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    check_only = "--check" in argv

    out_dir = HERE / "notebooks"
    missing = [src for src, _ in NOTEBOOKS if not (out_dir / src).exists()]
    if missing:
        print("Missing notebook sources: " + ", ".join(missing), file=sys.stderr)
        return 1

    stale = []
    for src, dst in NOTEBOOKS:
        path = out_dir / src
        cells = read_percent(path)
        n_code = sum(1 for k, _ in cells if k == "code")
        if check_only:
            if is_stale(out_dir / dst, cells):
                stale.append(dst)
            print(f"  {'STALE ' if dst in stale else 'current'}  {src}  ->  {dst}")
            continue
        build(out_dir / dst, cells)
        print(f"  {src}  ->  notebooks/{dst}   ({len(cells)} cells, {n_code} code)")

    if check_only and stale:
        print("\nNotebooks are out of date with their .py sources: "
              + ", ".join(stale)
              + "\nRun:  python make_notebooks.py", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
