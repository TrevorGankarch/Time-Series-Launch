"""
Read and write notebooks in jupytext's percent format.

Why: the notebooks are generated, and until now their cell sources lived as
string literals inside make_notebooks.py. That made the actual code of this
project invisible in review — you could not read it, grep it, lint it, or diff
it as Python, only as escaped text inside a generator.

So each notebook's source of truth is now ``notebooks/<name>.py`` in percent
format: markdown cells are commented, code cells are plain Python delimited by
``# %%``. GitHub renders it, editors run cells interactively, and ``jupytext``
round-trips it if you want the pairing automated. This module is a dependency-
free subset of that format, which is all the build needs.

    cells = read_percent("notebooks/01_telemetry_data.py")
    write_percent("notebooks/01_telemetry_data.py", cells)

A cell is ``(kind, source)`` where kind is ``"md"`` or ``"code"``.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

Cell = Tuple[str, str]

HEADER = """# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---
"""

MD_MARKER = "# %% [markdown]"
CODE_MARKER = "# %%"


def write_percent(path, cells: List[Cell]) -> Path:
    """Write cells to `path` in percent format."""
    path = Path(path)
    out = [HEADER]
    for kind, src in cells:
        src = src.rstrip("\n")
        if kind == "md":
            out.append("\n" + MD_MARKER + "\n")
            out.extend(("# " + line if line.strip() else "#").rstrip() + "\n"
                       for line in src.split("\n"))
        else:
            out.append("\n" + CODE_MARKER + "\n")
            for line in src.split("\n"):
                # A code line that looks like a cell marker would be read back
                # as a boundary. Fail loudly rather than silently corrupt.
                if line.lstrip().startswith("# %%"):
                    raise ValueError(
                        f"{path}: code cell contains a cell marker: {line!r}")
                out.append(line + "\n")
    path.write_text("".join(out), encoding="utf-8")
    return path


def read_percent(path) -> List[Cell]:
    """Parse a percent-format file back into cells."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8").split("\n")

    i = 0
    while i < len(lines) and not lines[i].startswith("# %%"):
        i += 1                                # skip the YAML header and any preamble

    cells: List[Cell] = []
    kind, buf = None, []

    def flush():
        if kind is None:
            return
        src = "\n".join(buf).strip("\n")
        if src.strip():
            cells.append((kind, src))

    while i < len(lines):
        line = lines[i]
        if line.startswith("# %%"):
            flush()
            kind = "md" if "[markdown]" in line else "code"
            buf = []
        elif kind == "md":
            buf.append(line[2:] if line.startswith("# ") else
                       ("" if line.strip() == "#" else line))
        else:
            buf.append(line)
        i += 1
    flush()
    return cells


def check_roundtrip(path) -> None:
    """Assert that reading and writing the file reproduces its cells."""
    cells = read_percent(path)
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
        tmp = Path(fh.name)
    try:
        write_percent(tmp, cells)
        again = read_percent(tmp)
        if again != cells:
            for n, (a, b) in enumerate(zip(cells, again)):
                if a != b:
                    raise AssertionError(f"{path}: cell {n} differs after round-trip\n"
                                         f" wrote: {a!r}\n read:  {b!r}")
            raise AssertionError(f"{path}: cell count differs")
    finally:
        tmp.unlink(missing_ok=True)
