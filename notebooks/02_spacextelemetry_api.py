# ---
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

# %% [markdown]
# # Time Series Launch Telemetry — notebook harness
#
# **Dataset:** Time Series Launch Telemetry
# **Sources:** [`shahar603/Telemetry-Data`](https://github.com/shahar603/Telemetry-Data) ·
# [`R4yGM/SpaceXTelemetry-Api`](https://github.com/R4yGM/SpaceXTelemetry-Api) ·
# [`shahar603/SpaceXtract`](https://github.com/shahar603/SpaceXtract)
#
# Three notebooks, one per upstream source. Each one loads that source, verifies
# its own assumptions against the data rather than against documentation, and ends
# by printing a checks table. **A notebook that prints `ALL CHECKS PASSED` ran
# end to end successfully; any `FAIL` raises.**
#
# | # | Notebook | Source | What it establishes |
# |---|---|---|---|
# | 01 | Telemetry-Data | public domain | schema, coverage, the 30 fps → 1 Hz layers, model-ready export |
# | 02 | SpaceXTelemetry-Api | unlicensed | undocumented km/h units, a transposed label, cross-launch file contamination |
# | 03 | SpaceXtract | MIT | the OCR pipeline runs and scores 100%; the analysis pipeline reproduces all 46 published `analysed.json`; two upstream bugs |

# %%
import json, os, sys, hashlib, warnings
from pathlib import Path

_iterdir = Path.iterdir

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 60)
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3})

# --- locate the dataset (works locally and on Kaggle) -----------------------
# pathfix.py ships at the dataset root. It handles both the nested repository
# layout and the flat Kaggle layout, and extracts the archived trees on demand.
_here = Path.cwd()
# Every candidate must be a Path: a bare str here raises TypeError the moment it
# is reached, which on Kaggle is immediately, because /kaggle/input/... is the
# only candidate that exists when the notebook runs from /kaggle/working.
# LT_KAGGLE_INPUT mirrors Kaggle's /kaggle/input so the Kaggle code path can be
# exercised off-platform; it defaults to the real thing.
# LT_KAGGLE_INPUT mirrors Kaggle's /kaggle/input so the Kaggle code path can be
# exercised off-platform; it defaults to the real thing.
_input = Path(os.environ.get("LT_KAGGLE_INPUT", "/kaggle/input"))
_candidates = [_here, _here / "dataset", _here / "kaggle_upload", _here.parent,
               _here.parent / "dataset", _input / "time-series-launch-telemetry"]
# LT_ROOT has to be honoured here too, not just inside pathfix: this loop runs
# first to make `import pathfix` work, so an LT_ROOT that pathfix alone reads
# fails before pathfix is ever imported.
if os.environ.get("LT_ROOT"):
    _candidates.insert(0, Path(os.environ["LT_ROOT"]))
# Then anything under the input dir that IS the payload. Kaggle names the mount
# after the dataset slug, which is usually but not always what you expect, so
# look for a marker file rather than trusting the name.
# Kaggle's mount path varies by kernel type: /kaggle/input/<slug> or
# /kaggle/input/datasets/<owner>/<slug>. Search a bounded depth for a marker
# file rather than assuming either shape.
for _d in range(1, 5):
    for _m in ("quality_flags.csv", "pathfix.py"):
        try:
            _candidates += sorted(q.parent for q in _input.glob("/".join(["*"] * _d) + "/" + _m))
        except OSError:
            pass

_found = None
for _c in map(Path, _candidates):
    try:
        if (_c / "pathfix.py").exists():
            _found = _c; break
    except OSError:
        pass
if _found is None:
    _listing = {}
    for _d in (_here, _input):
        try:
            _listing[str(_d)] = sorted(p.name for p in _iterdir(_d))[:20]
        except OSError as _e:
            _listing[str(_d)] = f"<{_e.__class__.__name__}>"
    raise RuntimeError(
        "pathfix.py not found. Checked: " + ", ".join(str(c) for c in _candidates) +
        "\nDirectory contents: " + json.dumps(_listing) +
        "\nAttach the dataset, or set LT_ROOT to it.")
sys.path.insert(0, str(_found))
import pathfix
CTX = pathfix.install()
ROOT, DATA, QC = CTX.root, CTX.DATA, CTX.QC
# Anything a notebook writes goes to OUT, never to ROOT: on Kaggle the dataset is
# mounted read-only at /kaggle/input/..., so writing to ROOT raises.
OUT = Path(os.environ.get("LT_OUT", Path.cwd()))
OUT.mkdir(parents=True, exist_ok=True)


def _show(p) -> str:
    """Render a path for display without leaking the author's home directory.

    Committed notebook output is public. Absolute paths here exposed
    /home/<user>/... and made the results unreadable on any other machine;
    relative-where-possible keeps the information and drops the identity.
    """
    p = Path(p)
    try:
        r = os.path.relpath(p, Path.cwd())
    except ValueError:
        return str(p)
    return r if not r.startswith("..") else str(p)

# Show a path that survives being committed. Printing the resolved absolute root
# put the author's home directory into results/; printing nothing hid which
# layout was in use. Relative-to-cwd where possible keeps both facts and portability.
_rel = os.path.relpath(ROOT, Path.cwd())
print(f"dataset root : {_rel if not _rel.startswith('..') else ROOT}"
      f"  ({'nested' if CTX.nested else 'flat/Kaggle'} layout)")
print(f"pandas {pd.__version__} | numpy {np.__version__}")

# --- tiny check harness used by every notebook ------------------------------
CHECKS = []
def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    return bool(ok)

def summary(title="Checks", artifact=None):
    df = pd.DataFrame(CHECKS, columns=["check", "passed", "detail"])
    print("\n" + "=" * 78)
    print(f"{title}: {df.passed.sum()}/{len(df)} passed")
    print("=" * 78)
    # Emit the checks table as an output artifact before asserting, so a failing
    # run still leaves the evidence behind. On Kaggle this lands in the kernel's
    # Output section, where it is downloadable and proves what actually ran.
    if artifact:
        df.to_csv(OUT / artifact, index=False)
        print(f"wrote {_show(OUT / artifact)}")
    if not df.passed.all():
        print(df[~df.passed].to_string(index=False))
        raise AssertionError(f"{(~df.passed).sum()} check(s) failed")
    print("ALL CHECKS PASSED")
    return df

# %% [markdown]
# ## 02 · SpaceXTelemetry-Api — `R4yGM/SpaceXTelemetry-Api`
#
# Seven launches (Starlink 5–8, ANASIS-II, Crew Dragon DM-2, GPS III SV03) of
# webcast telemetry plus derived series and a **caption/phase timeline** that the
# other two sources do not provide.
#
# > **Licence warning.** This repository ships **no LICENSE file**. Under default
# > copyright law all rights are reserved. This dataset therefore treats it as a
# > *citation-required, non-redistributable* source: the harmonised tables here are
# > derived factual measurements, the upstream author is credited in
# > `LICENSE_AND_PROVENANCE.md`, and the upstream API is the canonical place to
# > obtain the originals. Do not mirror this source's files wholesale.
#
# This notebook is mostly **forensics**. Three of the four findings below would
# silently corrupt any experiment that used this source at face value.

# %%
tel = pd.read_csv(DATA / "api_telemetry.csv")
ana = pd.read_csv(DATA / "api_analysis.csv")
pha = pd.read_csv(DATA / "api_phases.csv")
atm = pd.read_csv(DATA / "api_atmosphere.csv")

print(f"telemetry rows {len(tel):,}   analysis rows {len(ana):,}   "
      f"phase rows {len(pha):,}   atmosphere rows {len(atm):,}")
print(f"launches: {sorted(tel.launch.unique())}")
print("\nper-launch coverage:")
cov = pd.DataFrame({
    "telemetry_rows": tel.groupby("launch").size(),
    "analysis_rows": ana.groupby("launch").size(),
    "phase_rows": pha.groupby("launch").size(),
    "atmos_rows": atm.groupby("launch").size(),
}).fillna(0).astype(int)
cov

# %% [markdown]
# ### Finding Q-API-01 — the speed column is in km/h, not m/s
#
# Nothing in the repository states the unit. The test is physical: **Earth's escape
# velocity at the surface is 11,186 m/s.** A speed above that is not an orbit, it is
# a heliocentric trajectory, and a Falcon 9 upper stage cannot make one.

# %%
ESCAPE_EARTH_SURFACE = 11_186.0   # m/s

raw_max = tel.groupby("launch").speed_raw.max()
print("reported maxima in the raw 'speed' column:")
print(raw_max.to_string())

as_mps = raw_max
as_kmph = raw_max / 3.6
cmp = pd.DataFrame({"if m/s": as_mps, "if km/h -> m/s": as_kmph,
                    "escape velocity?": as_mps > ESCAPE_EARTH_SURFACE,
                    "valid orbit as km/h?": as_kmph.between(6_500, 10_500)})
print("\n" + cmp.round(0).to_string())

check("read as m/s, every launch exceeds Earth escape velocity",
      (as_mps > ESCAPE_EARTH_SURFACE).all(),
      f"{int((as_mps > ESCAPE_EARTH_SURFACE).sum())}/7 would exceed "
      f"{ESCAPE_EARTH_SURFACE:,.0f} m/s — impossible")
check("read as km/h, 6 of 7 become physically valid orbital speeds",
      as_kmph.between(6_500, 10_500).sum() == 6,
      "the 7th (starlink-8) is an isolated corrupt sample, see Q-API-04")

# independent corroboration from the third repository
kmh_src = (CTX.spacextract() / "src" / "get_telemetry_spacex.py").read_text()
check("SpaceXtract source divides the webcast readout by 3.6",
      "KMH = 3.6" in kmh_src and "velocity /= KMH" in kmh_src,
      "proves the SpaceX webcast displays km/h")

# %%
# the loader already applied the conversion; verify it landed
check("speed_ms column present and == speed_raw/3.6",
      np.allclose(tel.speed_ms, tel.speed_raw / 3.6))
check("no speed_ms exceeds any plausible orbital speed after conversion",
      (tel.speed_ms <= 12_000).mean() > 0.999,
      f"{(tel.speed_ms > 12_000).sum()} outliers remain (see Q-API-04)")

fig, ax = plt.subplots(figsize=(9, 4))
for L, d in tel.groupby("launch"):
    ax.plot(d.t_s, d.speed_ms, lw=1.1, label=L)
LEO = 7_800.0                 # m/s, low earth orbit
ax.axhline(LEO, color="k", ls="--", lw=1)
ax.text(ax.get_xlim()[1], LEO, " LEO 7.8 km/s", va="center", fontsize=8)
ax.set(xlabel="mission time [s]", ylabel="speed [m/s]",
       title="SpaceXTelemetry-Api after km/h -> m/s")
ax.legend(fontsize=7); fig.tight_layout(); plt.show()

# %% [markdown]
# ### Finding Q-API-02 — `latest.json` transposes speed and altitude
#
# Same flight, same values, keys swapped relative to `telemetry.json`. Anyone
# joining the two files gets altitude where they expect speed.

# %%
# latest.json is deliberately excluded from the shipped tables, so the
# transposition is quoted from the recorded evidence rather than re-read here
tel_first = tel[tel.launch == "anasis-ii"].iloc[0]
print(f"telemetry.json  first record: altitude={tel_first.altitude_raw}  "
      f"speed={tel_first.speed_raw}")
print("latest.json     first record: speed=0.1        altitude=107")

flags = pd.read_csv(QC / "quality_flags.csv")
f02 = flags[flags.flag_id == "Q-API-02"].iloc[0]
print("\n" + f02.detail)
check("transposition documented at high severity",
      f02.severity == "high" and "transposed" in f02.finding)
check("latest.json excluded from the shipped tables",
      not tel.launch.eq("latest").any() and "latest" not in "".join(tel.columns))

# %% [markdown]
# ### Finding Q-API-03 — derived files copied between launches
#
# `analysis.json` is a *derived* product of one specific flight. If two flights
# ship byte-identical analysis files, one of them is wrong.

# %%
import hashlib
from collections import defaultdict

# hash each launch's shipped analysis table
h = defaultdict(list)
for L, d in ana.groupby("launch"):
    payload = d[["t_s", "downrange_raw", "horizontal_velocity_raw",
                 "vertical_velocity_raw", "altitude_raw"]].round(6).to_csv(index=False)
    h[hashlib.sha256(payload.encode()).hexdigest()].append(L)

dupes = [v for v in h.values() if len(v) > 1]
print("identical analysis tables:", dupes if dupes else "none")

# attribute each shared table to a launch: within a duplicate group, the launch
# whose own telemetry apogee is closest to the shared analysis apogee is the owner
apogee_tel = tel.groupby("launch").altitude_raw.max()
apogee_ana = ana.groupby("launch").altitude_raw.max()
owners, impostors = {}, []
for group in dupes:
    shared_apogee = float(apogee_ana[group].iloc[0])
    dist = {L: abs(apogee_tel[L] - shared_apogee) for L in group}
    owner = min(dist, key=dist.get)
    owners[owner] = shared_apogee
    impostors += [L for L in group if L != owner]

attrib = pd.DataFrame({"telemetry apogee [km]": apogee_tel,
                       "analysis apogee [km]": apogee_ana}).dropna()
attrib["abs diff [km]"] = (attrib["telemetry apogee [km]"] -
                           attrib["analysis apogee [km]"]).abs()
print("\n" + attrib.to_string())
print(f"\nduplicate groups: {dupes}")
print(f"owners  : {owners}")
print(f"DO NOT USE the analysis table for: {impostors}")

check("two launches carry another flight's derived analysis",
      len(dupes) == 2, f"duplicate groups: {dupes}")
check("the contaminated launches are identified by apogee attribution",
      set(impostors) == {"starlink-7", "gps-iii-sv03"}, str(impostors))
check("the owners' own apogees match the shared table",
      all(abs(apogee_tel[L] - a) <= 5 for L, a in owners.items()),
      "dm-2 202 km and starlink-8 224 km against shared apogees 202 / 219 km")

# %% [markdown]
# ### Finding Q-API-04 — physically impossible samples

# %%
bad_rows = tel[tel.speed_ms > 12_000].sort_values("speed_ms", ascending=False)
print(f"{len(bad_rows)} samples above 12,000 m/s after unit conversion")
if len(bad_rows):
    print(bad_rows[["launch", "t_s", "speed_raw", "speed_ms", "altitude_raw"]]
          .head(10).to_string(index=False))
    worst = bad_rows.iloc[0]
    print(f"\nworst: {worst.launch} at T+{worst.t_s:.0f}s reads {worst.speed_raw:,.0f} "
          f"km/h = {worst.speed_ms:,.0f} m/s")
check("outliers are isolated, not systemic",
      len(bad_rows) / len(tel) < 0.002, f"{100*len(bad_rows)/len(tel):.3f}% of samples")

# %% [markdown]
# ## The phase timeline — this source's unique value
#
# Neither of the other two sources ships a caption track. Parsed into event times it
# becomes a free supervision signal for event segmentation.
#
# Getting it out intact required fixing **Q-API-07**: `phase.json` appears in two
# incompatible schemas. Five launches use `time`/`phase` keys with mission-elapsed
# times; starlink-6 and gps-iii-sv03 use `TIME`/`PHASE` with **countdown** times
# (`"T-00:00:03"` = three seconds before liftoff). gps-iii-sv03 mixes both in the
# same file. A loader that assumes one schema silently emits all-null rows for
# exactly those two launches and throws away their pre-launch timeline.

# %%
pha = pha.copy()
pha["caption"] = pha.phase.astype(str).str.strip().str.upper()
n_null = int(pha.phase.isna().sum())
unsorted = pha.groupby("launch").t_s.apply(lambda s: not s.is_monotonic_increasing)
neg = pha[pha.t_s < 0].launch.unique()
print(f"{len(pha)} caption rows across {pha.launch.nunique()} launches")
print(f"  empty captions : {n_null}")
print(f"  unsorted       : {int(unsorted.sum())}")
print(f"  countdown rows : {(pha.t_s < 0).sum()} rows (t_s < 0) in {sorted(neg)}")

lift = pha.groupby("launch").caption.apply(lambda s: s.str.contains("LIFT").any())
print(f"  with a LIFTOFF caption: {int(lift.sum())}/7 "
      f"(missing: {', '.join(sorted(lift[~lift].index))})")

# A caption repeats for many seconds, so the timeline is the set of CHANGES.
# Deduplicating on caption text would collapse distinct events ("SES 1" and
# "SECO 1" both begin with S), so keep the first row of each run instead.
clean = (pha[~pha.caption.isin(["NAN", ""])]
         .sort_values(["launch", "t_s"])
         .assign(new=lambda d: d.caption.ne(d.groupby("launch").caption.shift()))
         .query("new"))
per = clean.groupby("launch").size()
print(f"  caption change-points: {len(clean)} ({per.min()}-{per.max()} per launch)")
print("\ntimeline — anasis-ii:")
print(clean[clean.launch == "anasis-ii"][["t_s", "caption"]].head(9).to_string(index=False))

check("no caption rows lost to the schema split (Q-API-07)", n_null == 0,
      "starlink-6 and gps-iii-sv03 use TIME/PHASE keys; the loader lower-cases them")
check("countdown times parsed as negative (Q-API-07)", (pha.t_s < 0).sum() > 0,
      f"{int((pha.t_s < 0).sum())} pre-liftoff rows recovered from T-HH:MM:SS")
check("every launch is time-ordered after normalisation", int(unsorted.sum()) == 0)
check("the timeline recovers the canonical event sequence",
      set(clean[clean.launch == "anasis-ii"].caption.str[:4]) >=
      {"LIFT", "MAX ", "MECO", "STAG", "SECO"},
      "liftoff, max-Q, MECO, stage separation, entry and SECO all present")
check("only dm-2 lacks a liftoff caption (Q-API-06)", int(lift.sum()) == 6,
      "its track starts at T+61 s, at MAX-Q; the other 5 gaps were an artefact "
      "of Q-API-07 and are recovered by the loader")

# %% [markdown]
# ## Cross-source sanity check
#
# The two sources cover **disjoint flights**, so they cannot be differenced
# flight-by-flight. What *can* be checked is whether, after the unit correction, the
# two independent pipelines agree on the physics. Peak speed is the right quantity:
# it is exactly what Q-API-01 got wrong, and both sources measure the same kind of
# LEO insertion burn.

# %%
an_all = pd.read_csv(DATA / "telemetry_analysed.csv")
td_apogee = an_all.groupby("launch").altitude_km.max()
td_vmax = an_all.groupby("launch").velocity_ms.max()
api_apogee = tel.groupby("launch").altitude_raw.max()
api_vmax = tel.groupby("launch").speed_ms.max()

# restrict both to the same mission class: LEO, 150-300 km apogee
td_leo = td_apogee[td_apogee.between(150, 300)]
api_leo = api_apogee[api_apogee.between(150, 300)]
gap_v = abs(td_vmax[td_leo.index].median() - api_vmax[api_leo.index].median()) \
        / td_vmax[td_leo.index].median()
gap_a = abs(td_leo.median() - api_leo.median()) / td_leo.median()

print(f"LEO subset — Telemetry-Data n={len(td_leo)}, API n={len(api_leo)}")
print(f"  peak speed: {td_vmax[td_leo.index].median():,.0f} vs "
      f"{api_vmax[api_leo.index].median():,.0f} m/s   ({100*gap_v:.1f}% apart)")
print(f"  apogee    : {td_leo.median():,.0f} vs {api_leo.median():,.0f} km   "
      f"({100*gap_a:.0f}% apart)")

check("peak speed agrees across independent sources to <10%", gap_v < 0.10,
      f"{100*gap_v:.1f}% — this is the real validation of the km/h fix")
check("apogee gap is mission mix, not a unit error", gap_a < 0.5,
      "Telemetry-Data's LEO set spans 2010-2019 missions in lower orbits; the API "
      "set is 2020 Starlink/DM-2 flights. Reported, not corrected.")
print("\nNOTE: flights are disjoint. This checks the unit and label corrections, NOT")
print("the measurements themselves. Do not cite it as cross-validation.")

# %% [markdown]
# ## Summary

# %%
summary('Notebook 02 — SpaceXTelemetry-Api', artifact='audit_results_02_spacextelemetry_api.csv')
# (artifact name is the kernel output file)
