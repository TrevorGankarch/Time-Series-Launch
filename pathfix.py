"""
Locate the Time Series Launch Telemetry dataset and make it importable.

The dataset ships in two layouts and this module hides the difference:

* **repository layout** — nested: ``data/``, ``qc/``, ``index/``, ``source/``,
  ``code/ltdata/``
* **Kaggle layout** — flat, because the Kaggle upload API cannot preserve
  folders. The trees that need depth ship as archives (``ltdata.zip``,
  ``telemetry_data_raw_json.zip``, ``SpaceXtract.zip``) and are extracted on
  first use into a writable cache.

Usage in a notebook::

    import pathfix
    ctx = pathfix.install()
    DATA, QC, SRC = ctx.DATA, ctx.QC, ctx.SRC      # use as Path objects
    an = pd.read_csv(DATA / "telemetry_analysed.csv")
"""

from __future__ import annotations

import os
import sys
import zipfile
from pathlib import Path

# a file that only exists at a dataset root, in either layout
_MARKERS = ("quality_flags.csv", "launches.csv", "README.md")

# LT_KAGGLE_INPUT mirrors Kaggle's /kaggle/input so the Kaggle code path can be
# exercised off-platform. It defaults to the real thing.
_KAGGLE_INPUT = Path(os.environ.get("LT_KAGGLE_INPUT", "/kaggle/input"))

_CANDIDATES = [
    os.environ.get("LT_ROOT"),
    str(_KAGGLE_INPUT / "time-series-launch-telemetry"),
    str(_KAGGLE_INPUT / "telemetry"),
    str(Path(__file__).resolve().parent.parent),        # repo: <repo>/pathfix.py
    str(Path(__file__).resolve().parent.parent.parent),  # repo: <repo>/code/pathfix.py
    str(Path.cwd()),
    str(Path.cwd() / "payload"),    # where fetch_data.py puts it
    str(Path.cwd() / "dataset"),    # builder output, nested layout
    str(Path.cwd() / "kaggle_upload"),
    str(Path.cwd() / ".."),
]


class Context:
    """Resolved locations. Attributes are Path objects; use them directly."""

    def __init__(self, root: Path, nested: bool):
        self.root = root
        self.nested = nested
        self.DATA = root / "data" if nested else root
        self.QC = root / "qc" if nested else root
        self.INDEX = root / "index" if nested else root

    # -- archives ------------------------------------------------------------
    def _cache(self) -> Path:
        cache = Path(os.environ.get("LT_CACHE", str(Path.cwd() / "_lt_cache")))
        cache.mkdir(parents=True, exist_ok=True)
        return cache

    def _extract(self, zipname: str) -> Path:
        """Return the directory for ``<zipname>``, unpacking it if needed.

        Kaggle unpacks an uploaded archive into a folder named after the archive,
        so on Kaggle the folder is already there and this is a no-op. Downloaded
        or locally-staged copies still hold the .zip, which is extracted into a
        writable cache (the Kaggle input directory is read-only).
        """
        target = self.root / zipname
        if target.is_dir():
            return target
        archive = self.root / (zipname + ".zip")
        if not archive.exists():
            if target.exists():
                return target
            raise FileNotFoundError(f"neither {archive} nor {target}/ exists")
        # writable cache: the Kaggle input dir is read-only
        cache = self._cache()
        out = cache / zipname
        if not out.exists():
            tmp = cache / (zipname + ".part")
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(tmp)
            # archives are written with a top-level directory matching their
            # name; unwrap it so callers get the tree, not tree/tree
            inner = tmp / zipname
            if inner.is_dir() and len(list(tmp.iterdir())) == 1:
                inner.rename(out)
                tmp.rmdir()
            else:
                tmp.rename(out)      # atomic: a half-extracted tree never appears
        return out

    @property
    def SRC(self) -> Path:
        """Raw upstream JSON tree. Lazy: a notebook that never reads raw sources
        should not need the archive to be present."""
        if self.nested:
            return self.root / "source"
        # telemetry_data_raw_json/telemetry_data/<Launch>/JSON/...
        return self._extract("telemetry_data_raw_json")

    # -- helpers -------------------------------------------------------------
    def find(self, name: str) -> Path:
        """Resolve a bare filename against every place it could live."""
        for base in (self.root, self.DATA, self.QC, self.INDEX):
            p = base / name
            if p.exists():
                return p
        raise FileNotFoundError(f"{name} not found under {self.root}")

    def code(self) -> Path:
        """Directory that must be on sys.path so that ``import ltdata`` works —
        i.e. the directory CONTAINING the ltdata package, not the package.

        May extract an archive; call it only when you actually import ltdata,
        and insert its result into sys.path yourself."""
        if self.nested:
            return self.root / "code"
        if (self.root / "ltdata").is_dir():      # server-extracted on Kaggle
            return self.root
        self._extract("ltdata")
        return self._cache()

    def spacextract(self) -> Path:
        return (self._extract("SpaceXtract") if not self.nested
                else self.root / "code" / "SpaceXtract")

    def __repr__(self):
        return f"Context(root={self.root}, nested={self.nested})"


def find_root(required=True):
    for cand in _CANDIDATES:
        if not cand:
            continue
        p = Path(cand).resolve()
        nested = (p / "data" / "telemetry_analysed.csv").exists()
        flat = (p / "telemetry_analysed.csv").exists()
        if nested or flat:
            return Context(p, nested)
    if required:
        raise FileNotFoundError(
            "Could not locate the Time Series Launch Telemetry dataset. Tried:\n  " +
            "\n  ".join(str(c) for c in _CANDIDATES if c) +
            "\nSet LT_ROOT to the dataset directory.")
    return None


def install():
    """Find the dataset, prepare sys.path, and return the Context.

    Deliberately non-destructive: nothing is extracted and nothing is required
    beyond the tables, so a notebook that never touches the archived trees never
    pays for them. Callers that need the Python package call ``ctx.code()``.
    """
    ctx = find_root()
    paths = [str(ctx.root)]
    if ctx.nested:
        paths.append(str(ctx.root / "code"))
    elif (ctx.root / "ltdata").is_dir():
        pass                      # server-extracted; the root already suffices
    for p in paths:
        if p not in sys.path:
            sys.path.insert(0, p)
    return ctx
