#!/usr/bin/env python3
"""
Animated view of the dataset, built to show the critical finding moving.

A generic telemetry animation would be pleasant and say nothing. This one plots
every launch's ground track -- downrange against altitude -- and paints the six
launches flagged Q-TD-06 in red. Those are the launches whose published
`downrange_km` *decreases*, which the shipped analysis code cannot produce: the
flight-path angle is bounded to +/-90 deg by asin, so cos(angle) >= 0, so the
integral of horizontal velocity is monotone non-decreasing. Watch the red tracks
fold back on themselves while the blue ones never do and the finding is obvious
without reading a word of the quality report.

    python animate_launch.py                        # -> docs/figures/ground_track.gif
    python animate_launch.py --fps 20 --seconds 12  # longer, smoother
    python animate_launch.py --out /tmp/x.mp4       # needs ffmpeg

The GIF is deterministic: no RNG, no network, fixed style. Re-running on the
same payload produces the same frames.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # headless: works in CI and containers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
import pathfix                               # noqa: E402

Q_FLAG = "Q-TD-06"
BLUE, RED, GREY = "#3b6ea5", "#c0392b", "#8a8a8a"
# Tracks pass under the annotation; without an opaque backing the text becomes
# unreadable in the second half of the animation.
_TEXTBG = dict(facecolor="white", edgecolor="none", alpha=0.82, pad=2.5)


def load(ctx) -> tuple[pd.DataFrame, set]:
    """Return (series, flagged_launch_names). ctx.DATA/ctx.QC handle nested vs flat."""
    tel = pd.read_csv(ctx.DATA / "telemetry_analysed.csv")
    qf_path = ctx.QC / "quality_flags.csv"
    flagged = set()
    if qf_path.exists():
        qf = pd.read_csv(qf_path)
        col = next((c for c in qf.columns if "launch" in c.lower()), None)
        idcol = next((c for c in qf.columns if "flag" in c.lower() and "id" in c.lower()), None)
        if col and idcol:
            row = qf[qf[idcol].astype(str).str.startswith(Q_FLAG)]
            for blob in row[col].dropna():
                flagged |= {t.strip() for t in str(blob).replace(";", ",").split(",") if t.strip()}
    return tel, flagged


def tracks(tel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """One (downrange, altitude, t) frame per launch, resampled to 1 Hz."""
    out = {}
    for name, g in tel.groupby("launch", sort=True):
        g = g.sort_values("t_s")
        if len(g) < 30:
            continue
        out[str(name)] = g[["t_s", "downrange_km", "altitude_km", "velocity_ms"]].dropna()
    return out


def build(tracks_: dict, flagged: set, seconds: float, fps: int) -> FuncAnimation:
    names = sorted(tracks_)
    n_frames = int(seconds * fps)
    # every track is rescaled to its own length so short and long flights finish together
    clean = [n for n in names if n not in flagged]
    bad = [n for n in names if n in flagged]

    fig, (ax, axr) = plt.subplots(
        1, 2, figsize=(11, 5.2), dpi=90,
        gridspec_kw={"width_ratios": [1.55, 1]}, facecolor="white")
    fig.suptitle("Time Series Launch Telemetry — 46 launches, published derived data",
                 fontsize=11.5, y=0.965, x=0.045, ha="left", fontweight="bold")
    ax.set_xlabel("downrange (km)")
    ax.set_ylabel("altitude (km)")
    axr.set_xlabel("elapsed fraction of flight")
    axr.set_ylabel("velocity (km/s)")
    for a in (ax, axr):
        a.grid(alpha=.22, lw=.6)
        a.set_facecolor("#fbfbfb")

    xmax = max(t.downrange_km.max() for t in tracks_.values()) * 1.04
    ymax = max(t.altitude_km.max() for t in tracks_.values()) * 1.10
    ax.set_xlim(0, xmax); ax.set_ylim(0, ymax)
    axr.set_xlim(0, 1.02); axr.set_ylim(0, max(t.velocity_ms.max() for t in tracks_.values()) / 1000 * 1.08)

    lines, rlines = {}, {}
    for n in names:
        is_bad = n in flagged
        col = RED if is_bad else BLUE
        lw, alpha = (2.0, 1.0) if is_bad else (0.9, 0.55)
        lines[n], = ax.plot([], [], color=col, lw=lw, alpha=alpha,
                            solid_capstyle="round")
        rlines[n], = axr.plot([], [], color=col, lw=lw * 0.85, alpha=alpha)
    heads_bad, = ax.plot([], [], "o", color=RED, ms=5, zorder=6)
    heads_ok, = ax.plot([], [], "o", color=BLUE, ms=3, zorder=5)
    heads_bad_r, = axr.plot([], [], "o", color=RED, ms=5, zorder=6)
    heads_ok_r, = axr.plot([], [], "o", color=BLUE, ms=3, zorder=5)

    ax.text(.02, .97, f"{len(bad)} launches in red are flagged {Q_FLAG} (critical):",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.6,
            color=RED, fontweight="bold", zorder=8,
            bbox=_TEXTBG)
    ax.text(.02, .925, "their published downrange DECREASES, which the shipped\n"
                       "analysis code cannot produce — asin bounds the flight-path\n"
                       "angle to ±90°, so cos ≥ 0 and the downrange integral is\n"
                       "monotone. Those files were not made by that code.",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.8, color="#444",
            zorder=8, bbox=_TEXTBG)
    counter = ax.text(.98, .03, "", transform=ax.transAxes, va="bottom", ha="right",
                      fontsize=8, color=GREY, family="monospace", zorder=8,
                      bbox=_TEXTBG)

    def update(i: int):
        frac = i / (n_frames - 1)
        hb, ho, hbr, hor = [], [], [], []
        for n, t in tracks_.items():
            k = max(2, int(len(t) * frac))
            seg = t.iloc[:k]
            lines[n].set_data(seg.downrange_km, seg.altitude_km)
            rlines[n].set_data(np.linspace(0, frac, len(seg)), seg.velocity_ms / 1000)
            if len(seg):
                pt = (seg.downrange_km.iloc[-1], seg.altitude_km.iloc[-1])
                (hb if n in flagged else ho).append(pt)
                (hbr if n in flagged else hor).append((frac, seg.velocity_ms.iloc[-1] / 1000))
        heads_bad.set_data([p[0] for p in hb], [p[1] for p in hb])
        heads_ok.set_data([p[0] for p in ho], [p[1] for p in ho])
        heads_bad_r.set_data([p[0] for p in hbr], [p[1] for p in hbr])
        heads_ok_r.set_data([p[0] for p in hor], [p[1] for p in hor])
        counter.set_text(f"{frac*100:3.0f}%")
        return [*lines.values(), *rlines.values(), heads_bad, heads_ok, heads_bad_r, heads_ok_r, counter]

    return FuncAnimation(fig, update, frames=n_frames, blit=True)


def _ctx_from(root: Path):
    """Wrap a user-supplied directory in the same Context the notebooks get."""
    nested = (root / "data" / "telemetry_analysed.csv").exists()
    return pathfix.Context(root.resolve(), nested)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="payload directory (default: auto-discover)")
    ap.add_argument("--out", default="docs/figures/ground_track.gif")
    ap.add_argument("--seconds", type=float, default=9.0)
    ap.add_argument("--fps", type=int, default=15)
    args = ap.parse_args()

    ctx = pathfix.install() if not args.root else _ctx_from(Path(args.root))
    tel, flagged = load(ctx)
    tr = tracks(tel)
    if not tr:
        print("no launch series found in payload", file=sys.stderr)
        return 1
    print(f"{len(tr)} launches, {len(flagged)} flagged {Q_FLAG}: "
          f"{', '.join(sorted(n for n in tr if n in flagged)) or 'none'}")

    anim = build(tr, flagged, args.seconds, args.fps)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".gif":
        anim.save(str(out), writer=PillowWriter(fps=args.fps))
    else:
        anim.save(str(out), writer=FFMpegWriter(fps=args.fps, bitrate=1800))
    print(f"wrote {out} ({out.stat().st_size/1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
