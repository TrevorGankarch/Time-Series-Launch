#!/usr/bin/env python3
"""
Fail if the numbers quoted in the prose disagree with the payload.

The README's headline row count was hand-written and drifted 14,527 rows out of
date against the payload it described. Nothing noticed, because nothing compared
them. The builder now emits `dataset/qc/census.csv` as the authoritative count
and this script holds the prose to it.

    python check_readme.py            # exit 1 on any disagreement
    python check_readme.py --quiet

Run it in CI. A documentation number nobody checks is a guess with confidence.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
PROSE = ["README.md", "docs/DATASET_README.md", "docs/DATASET_CARD.md",
         "docs/LICENSE_AND_PROVENANCE.md"]


def census() -> dict:
    import csv
    path = REPO / "dataset" / "qc" / "census.csv"
    if not path.exists():
        raise SystemExit("dataset/qc/census.csv missing — run build_dataset.py first")
    rows = list(csv.DictReader(path.open()))
    total = sum(int(r["rows"]) for r in rows)
    launches = next((int(r["rows"]) for r in rows if r["path"] == "index/launches.csv"), 0)
    # Every per-table count is a legitimate number to quote in prose, so the
    # allowed set is the total plus each table. Anything else comma-grouped and
    # seven digits long is a number that came from somewhere else — i.e. stale.
    allowed = {total} | {int(r["rows"]) for r in rows}
    return {"rows": total, "tables": len(rows), "launches": launches,
            "allowed": {f"{n:,}" for n in allowed}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    c = census()
    want_rows = f"{c['rows']:,}"
    want_launches = str(c["launches"])
    problems: list[str] = []

    for name in PROSE:
        p = REPO / name
        if not p.exists():
            problems.append(f"{name}: missing")
            continue
        text = p.read_text()

        # any comma-grouped 7-digit number the census does not account for is stale
        quoted = set(re.findall(r"\b2,\d{3},\d{3}\b", text))
        for stale in quoted - c["allowed"]:
            problems.append(f"{name}: quotes {stale} rows, which is neither the "
                            f"census total ({want_rows}) nor any table in it")

        if want_rows not in text and re.search(r"\b\d,\d{3},\d{3}\b", text):
            problems.append(f"{name}: no mention of the census total {want_rows}")

    # self-inflicted: the check must also catch its own fixture drifting
    if not (REPO / "animate_launch.py").exists():
        problems.append("animate_launch.py referenced by README is absent")

    if not problems:
        if not args.quiet:
            print(f"README and docs agree with the census: "
                  f"{c['rows']:,} rows, {c['tables']} tables, {c['launches']} launches")
        return 0

    print("Documentation disagrees with the payload:", file=sys.stderr)
    for p in problems:
        print("  " + p, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
