#!/usr/bin/env python3
"""
Fetch the dataset payload from Kaggle.

The repository ships code only — the 27 MB payload lives on Kaggle, both to
keep this repo small and because one upstream source publishes no licence, so
redistributing its derived values here is not something to do by accident.

    python fetch_data.py                 # -> ./payload
    python fetch_data.py --dest /some/dir
    LT_ROOT=/some/dir python fetch_data.py --print-root

Afterwards the notebooks find the payload automatically, or point them at it
with LT_ROOT.
"""

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

DATASET = "trevoragankarch/time-series-launch-telemetry"

# Files a notebook needs before it can do anything useful. Used to verify the
# download rather than trusting an exit code.
REQUIRED = [
    "launches.csv",
    "telemetry_analysed.csv",
    "telemetry_raw.parquet",
    "quality_flags.csv",
    "pathfix.py",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default=os.environ.get("LT_ROOT", "payload"),
                    help="where to unpack the payload (default: ./payload)")
    ap.add_argument("--keep-zip", action="store_true",
                    help="keep the downloaded .zip alongside the unpacked tree")
    ap.add_argument("--print-root", action="store_true",
                    help="print the resolved root and exit")
    args = ap.parse_args()

    dest = Path(args.dest).resolve()

    if args.print_root:
        print(dest)
        return 0

    if shutil.which("kaggle") is None:
        print("The `kaggle` CLI is not on PATH.  pip install kaggle", file=sys.stderr)
        return 1

    # Kaggle expects KAGGLE_API_TOKEN for KGAT_-prefixed keys. KAGGLE_KEY is
    # accepted for authentication but blob transfers 401 with it set alone.
    if os.environ.get("KAGGLE_API_TOKEN"):
        os.environ.setdefault("KAGGLE_KEY", os.environ["KAGGLE_API_TOKEN"])
    elif os.environ.get("KAGGLE_KEY", "").startswith("KGAT_"):
        os.environ["KAGGLE_API_TOKEN"] = os.environ["KAGGLE_KEY"]

    dest.mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", "datasets", "download", DATASET, "-p", str(dest), "--unzip"]
    print("running:", " ".join(cmd))
    rc = subprocess.call(cmd)
    if rc != 0:
        print(
            "\nDownload failed. Two common causes:\n"
            "  1. No credentials. Put kaggle.json in ~/.kaggle/, or export\n"
            "     KAGGLE_USERNAME and KAGGLE_API_TOKEN (a KGAT_ key goes in\n"
            "     KAGGLE_API_TOKEN, NOT KAGGLE_KEY — blob transfers 401 otherwise).\n"
            "  2. The dataset was only just versioned; the whole-dataset download\n"
            "     endpoint can lag the file listing by minutes. Retry shortly.\n",
            file=sys.stderr,
        )
        return rc

    # Kaggle's --unzip may leave a single top-level folder; flatten if so.
    inner = [p for p in dest.iterdir() if p.is_dir() and not p.name.startswith(".")]
    if len(inner) == 1 and not (inner[0] / "launches.csv").exists():
        candidate = inner[0]
        if (candidate / "launches.csv").exists():
            for item in candidate.iterdir():
                shutil.move(str(item), dest / item.name)
            candidate.rmdir()

    if not args.keep_zip:
        for z in dest.glob("*.zip"):
            # Kaggle normally unpacks for us; a leftover zip with no matching
            # folder means --unzip did not happen, so keep it rather than lose it.
            if not (dest / z.stem).exists():
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(dest / z.stem)
            else:
                z.unlink()

    missing = [f for f in REQUIRED if not (dest / f).exists()]
    if missing:
        print("Payload looks incomplete, missing: " + ", ".join(missing), file=sys.stderr)
        return 1

    n = sum(1 for _ in dest.rglob("*") if _.is_file())
    size = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
    print(f"\nOK: {n} files, {size/1e6:.1f} MB in {dest}")
    print(f"Point the notebooks at it with:  LT_ROOT={dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
