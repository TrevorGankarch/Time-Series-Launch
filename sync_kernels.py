#!/usr/bin/env python3
"""
Copy the built notebooks into the Kaggle Kernel directories.

The kernels and the dataset both ship the same notebook code, and they drift the
moment you forget. This copies notebooks/<code_file> into every kernel directory
named in kernels/*/kernel-metadata.json, and checks the two Kaggle constraints
that produce bare, unhelpful 400s:

  - the title must slugify to the kernel id
  - the title must be short enough for Kaggle to accept

    python make_notebooks.py && python sync_kernels.py
    python sync_kernels.py --check     # verify without writing
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
MAX_TITLE = 50          # 57 was rejected with a bare 400; 43 was accepted


def slugify(title: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", title.lower())
    return re.sub(r"-{2,}", "-", s).strip("-")


def validate(meta: dict, path: Path) -> list[str]:
    errs = []
    title, kid = meta.get("title", ""), meta.get("id", "")
    slug = kid.split("/")[-1] if "/" in kid else kid
    if not title:
        errs.append("no title")
    else:
        if len(title) > MAX_TITLE:
            errs.append(f"title is {len(title)} chars (Kaggle rejects this without "
                        f"saying so; keep it under {MAX_TITLE})")
        if slugify(title) != slug:
            errs.append(f"title slugifies to '{slugify(title)}' but id is '{slug}'")
    if not (REPO / "notebooks" / meta.get("code_file", "")).exists():
        errs.append(f"source notebook missing: notebooks/{meta.get('code_file')}")
    if not meta.get("dataset_sources"):
        errs.append("no dataset_sources — the kernel will not see the payload")
    return [f"{path}: {e}" for e in errs]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="validate without copying")
    args = ap.parse_args()

    metas = sorted(REPO.glob("kernels/*/kernel-metadata.json"))
    if not metas:
        print("No kernels/*/kernel-metadata.json found.", file=sys.stderr)
        return 1

    errs = []
    for mp in metas:
        meta = json.loads(mp.read_text())
        errs += validate(meta, mp)
        if args.check:
            continue
        dst = mp.parent / meta["code_file"]
        shutil.copy2(REPO / "notebooks" / meta["code_file"], dst)
        print(f"  {meta['id']}: notebooks/{meta['code_file']} -> {dst.relative_to(REPO)}")

    if errs:
        print("\nKernel metadata problems:", file=sys.stderr)
        for e in errs:
            print("  " + e, file=sys.stderr)
        return 1

    print(f"\n{len(metas)} kernels OK. Push with:  kaggle kernels push -p kernels/<slug>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
