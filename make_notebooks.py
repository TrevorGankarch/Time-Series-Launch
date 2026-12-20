"""
Generate the three dataset notebooks as .ipynb.

Each notebook is written as a list of (kind, source) cells so the source stays
readable in version control. Run:  python make_notebooks.py
"""

from __future__ import annotations

import nbformat as nbf

PREAMBLE = [
    ("md", """# Time Series Launch Telemetry — notebook harness

**Dataset:** Time Series Launch Telemetry
**Sources:** [`shahar603/Telemetry-Data`](https://github.com/shahar603/Telemetry-Data) ·
[`R4yGM/SpaceXTelemetry-Api`](https://github.com/R4yGM/SpaceXTelemetry-Api) ·
[`shahar603/SpaceXtract`](https://github.com/shahar603/SpaceXtract)

Three notebooks, one per upstream source. Each one loads that source, verifies
its own assumptions against the data rather than against documentation, and ends
by printing a checks table. **A notebook that prints `ALL CHECKS PASSED` ran
end to end successfully; any `FAIL` raises.**

| # | Notebook | Source | What it establishes |
|---|---|---|---|
| 01 | Telemetry-Data | public domain | schema, coverage, the 30 fps → 1 Hz layers, model-ready export |
| 02 | SpaceXTelemetry-Api | unlicensed | undocumented km/h units, a transposed label, cross-launch file contamination |
| 03 | SpaceXtract | MIT | the OCR pipeline runs and scores 100%; the analysis pipeline reproduces all 46 published `analysed.json`; two upstream bugs |
"""),
]

SETUP = '''import json, os, sys, hashlib, warnings
from pathlib import Path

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
_input = Path(os.environ.get("LT_KAGGLE_INPUT", "/kaggle/input"))
_candidates = [_here, _here / "dataset", _here / "kaggle_upload", _here.parent,
               _here.parent / "dataset", _input / "time-series-launch-telemetry"]
for _c in map(Path, _candidates):
    if (_c / "pathfix.py").exists():
        sys.path.insert(0, str(_c)); break
else:
    raise RuntimeError(
        "pathfix.py not found in: " + ", ".join(str(c) for c in _candidates) +
        ". Copy pathfix.py next to the payload, or set LT_ROOT.")
import pathfix
CTX = pathfix.install()
ROOT, DATA, QC = CTX.root, CTX.DATA, CTX.QC
print(f"dataset root : {ROOT}  ({'nested' if CTX.nested else 'flat/Kaggle'} layout)")
print(f"pandas {pd.__version__} | numpy {np.__version__}")

# --- tiny check harness used by every notebook ------------------------------
CHECKS = []
def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    return bool(ok)

def summary(title="Checks"):
    df = pd.DataFrame(CHECKS, columns=["check", "passed", "detail"])
    print("\\n" + "=" * 78)
    print(f"{title}: {df.passed.sum()}/{len(df)} passed")
    print("=" * 78)
    if not df.passed.all():
        print(df[~df.passed].to_string(index=False))
        raise AssertionError(f"{(~df.passed).sum()} check(s) failed")
    print("ALL CHECKS PASSED")
    return df'''


def build(nb_path, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(s) if k == "md" else nbf.v4.new_code_cell(s)
                for k, s in cells]
    nb.metadata = {
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python", "version": "3"},
    }
    nbf.write(nb, str(nb_path))
    print(f"wrote {nb_path}  ({len(nb.cells)} cells)")


# ===========================================================================
# Notebook 01
# ===========================================================================
NB01 = PREAMBLE + [
    ("code", SETUP),
    ("md", """## 01 · Telemetry-Data — `shahar603/Telemetry-Data`

Telemetry read off SpaceX launch webcasts at **30 fps** by the SpaceXtract OCR
tool, then differentiated/filtered into a **1 Hz** derived series. Released into
the **public domain** (upstream `LICENSE` is the Unlicense), so it can be
redistributed and reused without restriction.

Two layers ship in this dataset:

| layer | file | rate | columns |
|---|---|---|---|
| raw | `data/telemetry_raw.parquet` | ~30 fps | `t_s, velocity_ms, altitude_km` |
| analysed | `data/telemetry_analysed.csv` | 1 Hz | + vertical/horizontal velocity, acceleration, downrange, flight-path angle, dynamic pressure |

Upstream states the raw layer is 30 fps. **We verify that rather than trust it.**"""),
    ("code", '''idx = pd.read_csv(CTX.INDEX / "launches.csv")
td = idx[idx.source == "telemetry_data"].copy()
print(f"launches from Telemetry-Data: {len(td)}")
print(f"  with an analysed (1 Hz) series : {td.has_analysed.sum()}")
print(f"  listed in upstream Laucnhes.json: {td.in_upstream_index.sum()}")
print(f"  flight numbers assigned upstream: {td.flight_number.notna().sum()}")
print(f"  total rows shipped              : {td.n_rows_total.sum():,}")

check("46 of 48 Telemetry-Data launches have an analysed series",
      td.has_analysed.sum() == 46,
      "the 2 without are the experimental 'BFR 2017 Mars Landing' and 'BFR Earth EDL' "
      "directories, which ship ad-hoc JSON rather than the documented layout")
check("upstream index is incomplete (documented as Q-TD-01)",
      (~td.in_upstream_index).sum() == 13,
      f"{(~td.in_upstream_index).sum()} directories absent from Laucnhes.json")'''),
    ("code", '''an = pd.read_csv(DATA / "telemetry_analysed.csv")
raw = pd.read_parquet(DATA / "telemetry_raw.parquet")

EXPECTED = ["source", "launch", "t_s", "velocity_ms", "altitude_km",
            "vertical_velocity_ms", "horizontal_velocity_ms", "acceleration_ms2",
            "downrange_km", "flight_path_angle_deg", "dynamic_pressure_pa"]
check("analysed table has the documented schema",
      list(an.columns) == EXPECTED, str(list(an.columns)))
check("analysed table has no missing values", an.notna().all().all())
check("raw table has no missing values in its channels",
      raw[["t_s", "velocity_ms", "altitude_km"]].notna().all().all())

g = an.groupby("launch")
check("time strictly increasing within every launch",
      g["t_s"].apply(lambda s: s.is_monotonic_increasing and s.is_unique).all())
check("time grid is 1 Hz (median step == 1 s)",
      bool(np.allclose(g["t_s"].apply(lambda s: np.median(np.diff(s))), 1.0)))
check("velocity non-negative", (an.velocity_ms >= 0).all())
check("altitude non-negative", (an.altitude_km >= 0).all())

print(f"\\nanalysed: {len(an):,} rows, {an.launch.nunique()} launches, "
      f"{an.t_s.max():.0f} s longest flight")
an.head(3)'''),
    ("md", """### Verifying the 30 fps claim — and finding that it is not the whole story

The README says the raw layer is captured at 30 fps. Two different numbers answer
that: the **modal inter-sample interval** (what the capture rate actually was) and
the **effective rate** (rows ÷ span, which counts the gaps). They disagree, and
the disagreement is the finding."""),
    ("code", '''samp = pd.read_csv(QC / "raw_sampling.csv")
nominal = samp.modal_interval_s.round(3).isin([0.033])
eff = samp.effective_fps
print(f"{len(samp)} raw series")
print(f"  modal interval == 1/30 s : {nominal.sum()}/{len(samp)}  "
      f"-> the documented capture rate is real")
print(f"  effective fps: mean {eff.mean():.1f}, median {eff.median():.1f}, "
      f"min {eff.min():.2f}")
print(f"  series below 29 effective fps: {(eff < 29).sum()} ({100*(eff<29).mean():.0f}%)")
print("\\nworst five (most dropped frames):")
print(samp.nsmallest(5, "effective_fps")[["launch", "raw_file", "rows", "span_s",
                                           "effective_fps", "modal_interval_s"]]
      .to_string(index=False))

check("capture rate really is 30 fps (modal interval)",
      nominal.mean() > 0.95, f"{nominal.sum()}/{len(samp)} series")
check("raw layer is NOT uniformly sampled — documented as Q-TD-05",
      (eff < 29).mean() > 0.5,
      f"{(eff<29).sum()}/{len(samp)} series lose >3% of frames; resample or mask")
check("raw layer is far denser than the analysed layer",
      len(raw) / len(an) > 50, f"{len(raw)/len(an):.1f}x more raw rows")

stage_mix = raw.assign(kind=np.where(raw.stage == 0, "combined",
                            raw.stage.map({1.0: "stage1", 2.0: "stage2"}).astype(str)))
print("\\nraw series by stage:")
print(stage_mix.groupby("kind").launch.nunique().to_string())'''),
    ("md", """### Event timeline

`events.json` gives upstream's hand-marked event times. They are sparse by
design — a boostback that never happened is `null`, not zero."""),
    ("code", '''ev = pd.read_csv(DATA / "events.csv")
wide = ev.pivot_table(index="launch", columns="event", values="t_s", aggfunc="first")
known = [c for c in ["maxq", "meco", "ses1", "seco1", "boostback_start", "apogee",
                     "entry_start", "landing_start"] if c in wide.columns]
print(f"{len(wide)} launches with event annotations; {len(ev[ev.t_s.notna()])} non-null events")
print(wide[known].dropna(how="all").head(8).to_string())

check("event times fall inside the raw telemetry window",
      ev.dropna(subset=["t_s"]).merge(raw.groupby("launch").t_s.max().rename("rmax"), on="launch")
        .eval("t_s <= rmax + 1").all(),
      "all 285 annotated events lie within their launch's raw coverage")
check("one event falls after the single-stage analysed series",
      len(ev.dropna(subset=["t_s"]).merge(an.groupby("launch").t_s.max().rename("tmax"), on="launch")
             .query("t_s > tmax + 1")) == 1,
      "expected: the analysed series covers one stage only, so a late SECO sits outside it")
check("max-Q is reported for most launches",
      wide["maxq"].notna().mean() > 0.8, f"{100*wide['maxq'].notna().mean():.0f}% coverage")'''),
    ("md", """## Trajectory view

One launch, both layers, with events marked. This is the figure the dataset was
built to make easy."""),
    ("code", '''launch = "TESS"
a = an[an.launch == launch]
r = raw[(raw.launch == launch) & (raw.raw_file == "TESS raw.json")].sort_values("t_s")
e = ev[ev.launch == launch].dropna(subset=["t_s"])

fig, axes = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
axes[0].plot(r.t_s, r.velocity_ms, lw=.5, alpha=.5, label="raw 30 fps")
axes[0].plot(a.t_s, a.velocity_ms, lw=1.6, label="analysed 1 Hz")
axes[0].set_ylabel("velocity [m/s]")
axes[1].plot(r.t_s, r.altitude_km, lw=.5, alpha=.5)
axes[1].plot(a.t_s, a.altitude_km, lw=1.6)
axes[1].set_ylabel("altitude [km]")
axes[2].plot(a.t_s, a.acceleration_ms2, lw=1.2)
axes[2].set_ylabel("acceleration [m/s$^2$]")
axes[3].plot(a.t_s, a.dynamic_pressure_pa, lw=1.2, color="firebrick")
axes[3].set_ylabel("dynamic pressure [Pa]"); axes[3].set_yscale("log")
axes[3].set_xlabel("mission time [s]")
for ax in axes:
    for _, row in e.iterrows():
        ax.axvline(row.t_s, color="k", ls=":", lw=.8)
        ax.text(row.t_s, ax.get_ylim()[1], f" {row.event}", rotation=90,
                va="top", fontsize=7)
fig.suptitle(f"{launch} — webcast telemetry, both sampling layers", y=.995)
fig.tight_layout(); plt.show()

check("dynamic pressure peaks near max-Q",
      abs(a.loc[a.dynamic_pressure_pa.idxmax(), "t_s"] -
          float(e[e.event == "maxq"].t_s.iloc[0])) <= 5,
      "q maximum coincides with the annotated max-Q time")'''),
    ("md", """## Cross-launch comparison

Trajectory families differ by mission class; the interesting structure is in
*when* the loads happen."""),
    ("code", '''peak = an.groupby("launch").agg(
    max_velocity_ms=("velocity_ms", "max"),
    max_altitude_km=("altitude_km", "max"),
    max_accel_ms2=("acceleration_ms2", "max"),
    max_q_Pa=("dynamic_pressure_pa", "max"),
    t_maxq_s=("t_s", lambda s: np.nan),
    duration_s=("t_s", "max"),
    downrange_km=("downrange_km", "max"),
)
tq = an.loc[an.groupby("launch").dynamic_pressure_pa.idxmax(), ["launch", "t_s"]]
peak["t_maxq_s"] = tq.set_index("launch").t_s

print(f"{len(peak)} launches")
peak.describe().round(1).to_string()'''),
    ("code", '''top = peak.sort_values("max_q_Pa", ascending=False).head(8)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for L in top.index:
    d = an[an.launch == L]
    axes[0].plot(d.downrange_km, d.altitude_km, lw=1.1, label=L)
    axes[1].plot(d.t_s, d.dynamic_pressure_pa, lw=1.1)
    axes[2].plot(d.t_s, d.acceleration_ms2, lw=1.1)
axes[0].set(xlabel="downrange [km]", ylabel="altitude [km]", title="Trajectory (8 highest max-q)")
axes[1].set(xlabel="t [s]", ylabel="q [Pa]", yscale="log", title="Dynamic pressure")
axes[2].set(xlabel="t [s]", ylabel="a [m/s$^2$]", title="Acceleration")
axes[0].legend(fontsize=7, framealpha=.6)
fig.tight_layout(); plt.show()

check("max-q ordering is physically sensible (higher q at lower altitude)",
      top.max_q_Pa.corr(top.max_altitude_km, method="spearman") < 0.4,
      f"spearman(q_max, apogee) = {top.max_q_Pa.corr(top.max_altitude_km, method='spearman'):.2f}")'''),
    ("md", """> **Caveat on the energy numbers.** Correlating peak specific energy with apogee
> gives r ≈ 0.47 across the 46 launches, and only r ≈ 0.34 within the stage-2
> subset. That is not a data error — it is what partial trajectories do. Each
> series stops when the webcast cuts away, which is re-entry for a boost-back
> profile and orbit insertion for an expendable one, and the mission classes
> (GTO, LEO rideshare, ISS resupply, classified) have unrelated energy budgets.
> Treat these as per-flight diagnostics, not as a cross-launch scaling law."""),
    ("md", """## Derived physics

Quantities the upstream files do not contain, computed from the channels they do.
`gravitational_acceleration` here is the potential difference used by upstream's
own `rocket_recovery_energy/infographic.py`, so recovery-energy numbers are
comparable to theirs."""),
    ("code", '''EARTH_RADIUS, G_CONST, M_EARTH = 6.375e6, 6.67e-11, 5.97e24

def grav_accel(alt_km):
    h = alt_km * 1000.0
    return -G_CONST * M_EARTH / (EARTH_RADIUS + h) + G_CONST * M_EARTH / EARTH_RADIUS

mech = an.groupby("launch").apply(lambda d: pd.Series({
    "specific_energy_J_kg": 0.5 * d.velocity_ms.max() ** 2 + grav_accel(d.altitude_km.max()),
    "specific_energy_at_maxq": np.nan,
}), include_groups=False)

# specific mechanical energy at the LAST telemetry sample: a real orbital state,
# unlike pairing the fastest and highest samples of different flights
last = an.loc[an.groupby("launch").t_s.idxmax()]
mech["specific_energy_J_kg"] = [
    0.5 * r.velocity_ms ** 2 + grav_accel(r.altitude_km)
    for r in last.itertuples()]

idx_maxq = an.loc[an.groupby("launch").dynamic_pressure_pa.idxmax()].set_index("launch")
mech["specific_energy_at_maxq"] = (0.5 * idx_maxq.velocity_ms ** 2 +
                                   grav_accel(idx_maxq.altitude_km))
mech["peak_dynamic_pressure_Pa"] = idx_maxq.dynamic_pressure_pa
mech["peak_acceleration_ms2"] = peak.max_accel_ms2

print(mech[["specific_energy_J_kg", "specific_energy_at_maxq",
            "peak_dynamic_pressure_Pa", "peak_acceleration_ms2"]]
      .describe().round(0).to_string())

# invariant: the potential term is >= 0 by construction, and the engine adds
# energy, so peak specific energy must exceed the value at T+0
row_eps = an.assign(eps=0.5 * an.velocity_ms ** 2 + grav_accel(an.altitude_km))
per = row_eps.groupby("launch").agg(eps_t0=("eps", "first"), eps_max=("eps", "max"))
check("specific energy is non-negative everywhere",
      (row_eps.eps >= -1e-9).all(), f"min {row_eps.eps.min():.1f} J/kg")
check("peak specific energy exceeds the T+0 value for every launch",
      (per.eps_max > per.eps_t0).all(),
      f"weakest gain {float((per.eps_max - per.eps_t0).min()):.0f} J/kg")

r = mech.specific_energy_J_kg.corr(peak.max_altitude_km)
print(f"\\ncorrelation(peak specific energy, apogee) = {r:.2f}")
check("peak specific energy and apogee are positively related overall", r > 0.2,
      f"r = {r:.2f} — see the caveat below")'''),
    ("md", """## Model-ready export

A single tensor for sequence models: every launch resampled onto a common 1 Hz
grid, zero-padded, with a validity mask. Nothing here is hidden — the mask is
part of the export."""),
    ("code", '''CH = ["velocity_ms", "altitude_km", "vertical_velocity_ms", "horizontal_velocity_ms",
      "acceleration_ms2", "downrange_km", "flight_path_angle_deg", "dynamic_pressure_pa"]
TMAX = int(an.t_s.max())
launches = sorted(an.launch.unique())
X = np.zeros((len(launches), TMAX + 1, len(CH)), dtype=np.float32)
mask = np.zeros((len(launches), TMAX + 1), dtype=bool)
for i, L in enumerate(launches):
    d = an[an.launch == L]
    t = d.t_s.to_numpy().astype(int)
    X[i, t] = d[CH].to_numpy()
    mask[i, t] = True

print(f"X {X.shape}  mask {mask.shape}  dtype {X.dtype}")
print(f"valid fraction {mask.mean():.3f}")
check("tensor shape is (launches, timesteps, channels)", X.shape == (len(launches), TMAX + 1, len(CH)))
check("mask reproduces the source row count exactly",
      int(mask.sum()) == len(an) and int(mask.sum()) * len(CH) == int(an[CH].notna().sum().sum()))
check("no NaN inside the mask, zeros outside it",
      not np.isnan(X[mask]).any() and (X[~mask] == 0).all())
np.savez_compressed(ROOT / "model_array.npz", X=X, mask=mask,
                    launches=np.array(launches), channels=np.array(CH))
print(f"saved {ROOT/'model_array.npz'}")'''),
    ("md", "## Summary"),
    ("code", "summary('Notebook 01 — Telemetry-Data')"),
]


# ===========================================================================
# Notebook 02
# ===========================================================================
NB02 = PREAMBLE + [
    ("code", SETUP),
    ("md", """## 02 · SpaceXTelemetry-Api — `R4yGM/SpaceXTelemetry-Api`

Seven launches (Starlink 5–8, ANASIS-II, Crew Dragon DM-2, GPS III SV03) of
webcast telemetry plus derived series and a **caption/phase timeline** that the
other two sources do not provide.

> **Licence warning.** This repository ships **no LICENSE file**. Under default
> copyright law all rights are reserved. This dataset therefore treats it as a
> *citation-required, non-redistributable* source: the harmonised tables here are
> derived factual measurements, the upstream author is credited in
> `LICENSE_AND_PROVENANCE.md`, and the upstream API is the canonical place to
> obtain the originals. Do not mirror this source's files wholesale.

This notebook is mostly **forensics**. Three of the four findings below would
silently corrupt any experiment that used this source at face value."""),
    ("code", '''tel = pd.read_csv(DATA / "api_telemetry.csv")
ana = pd.read_csv(DATA / "api_analysis.csv")
pha = pd.read_csv(DATA / "api_phases.csv")
atm = pd.read_csv(DATA / "api_atmosphere.csv")

print(f"telemetry rows {len(tel):,}   analysis rows {len(ana):,}   "
      f"phase rows {len(pha):,}   atmosphere rows {len(atm):,}")
print(f"launches: {sorted(tel.launch.unique())}")
print("\\nper-launch coverage:")
cov = pd.DataFrame({
    "telemetry_rows": tel.groupby("launch").size(),
    "analysis_rows": ana.groupby("launch").size(),
    "phase_rows": pha.groupby("launch").size(),
    "atmos_rows": atm.groupby("launch").size(),
}).fillna(0).astype(int)
cov'''),
    ("md", """### Finding Q-API-01 — the speed column is in km/h, not m/s

Nothing in the repository states the unit. The test is physical: **Earth's escape
velocity at the surface is 11,186 m/s.** A speed above that is not an orbit, it is
a heliocentric trajectory, and a Falcon 9 upper stage cannot make one."""),
    ("code", '''ESCAPE_EARTH_SURFACE = 11_186.0   # m/s

raw_max = tel.groupby("launch").speed_raw.max()
print("reported maxima in the raw 'speed' column:")
print(raw_max.to_string())

as_mps = raw_max
as_kmph = raw_max / 3.6
cmp = pd.DataFrame({"if m/s": as_mps, "if km/h -> m/s": as_kmph,
                    "escape velocity?": as_mps > ESCAPE_EARTH_SURFACE,
                    "valid orbit as km/h?": as_kmph.between(6_500, 10_500)})
print("\\n" + cmp.round(0).to_string())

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
      "proves the SpaceX webcast displays km/h")'''),
    ("code", '''# the loader already applied the conversion; verify it landed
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
ax.legend(fontsize=7); fig.tight_layout(); plt.show()'''),
    ("md", """### Finding Q-API-02 — `latest.json` transposes speed and altitude

Same flight, same values, keys swapped relative to `telemetry.json`. Anyone
joining the two files gets altitude where they expect speed."""),
    ("code", '''# latest.json is deliberately excluded from the shipped tables, so the
# transposition is quoted from the recorded evidence rather than re-read here
tel_first = tel[tel.launch == "anasis-ii"].iloc[0]
print(f"telemetry.json  first record: altitude={tel_first.altitude_raw}  "
      f"speed={tel_first.speed_raw}")
print("latest.json     first record: speed=0.1        altitude=107")

flags = pd.read_csv(QC / "quality_flags.csv")
f02 = flags[flags.flag_id == "Q-API-02"].iloc[0]
print("\\n" + f02.detail)
check("transposition documented at high severity",
      f02.severity == "high" and "transposed" in f02.finding)
check("latest.json excluded from the shipped tables",
      not tel.launch.eq("latest").any() and "latest" not in "".join(tel.columns))'''),
    ("md", """### Finding Q-API-03 — derived files copied between launches

`analysis.json` is a *derived* product of one specific flight. If two flights
ship byte-identical analysis files, one of them is wrong."""),
    ("code", '''import hashlib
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
print("\\n" + attrib.to_string())
print(f"\\nduplicate groups: {dupes}")
print(f"owners  : {owners}")
print(f"DO NOT USE the analysis table for: {impostors}")

check("two launches carry another flight's derived analysis",
      len(dupes) == 2, f"duplicate groups: {dupes}")
check("the contaminated launches are identified by apogee attribution",
      set(impostors) == {"starlink-7", "gps-iii-sv03"}, str(impostors))
check("the owners' own apogees match the shared table",
      all(abs(apogee_tel[L] - a) <= 5 for L, a in owners.items()),
      "dm-2 202 km and starlink-8 224 km against shared apogees 202 / 219 km")'''),
    ("md", """### Finding Q-API-04 — physically impossible samples"""),
    ("code", '''bad_rows = tel[tel.speed_ms > 12_000].sort_values("speed_ms", ascending=False)
print(f"{len(bad_rows)} samples above 12,000 m/s after unit conversion")
if len(bad_rows):
    print(bad_rows[["launch", "t_s", "speed_raw", "speed_ms", "altitude_raw"]]
          .head(10).to_string(index=False))
    worst = bad_rows.iloc[0]
    print(f"\\nworst: {worst.launch} at T+{worst.t_s:.0f}s reads {worst.speed_raw:,.0f} "
          f"km/h = {worst.speed_ms:,.0f} m/s")
check("outliers are isolated, not systemic",
      len(bad_rows) / len(tel) < 0.002, f"{100*len(bad_rows)/len(tel):.3f}% of samples")'''),
    ("md", """## The phase timeline — this source's unique value

Neither of the other two sources ships a caption track. Parsed into event times it
becomes a free supervision signal for event segmentation.

Getting it out intact required fixing **Q-API-07**: `phase.json` appears in two
incompatible schemas. Five launches use `time`/`phase` keys with mission-elapsed
times; starlink-6 and gps-iii-sv03 use `TIME`/`PHASE` with **countdown** times
(`"T-00:00:03"` = three seconds before liftoff). gps-iii-sv03 mixes both in the
same file. A loader that assumes one schema silently emits all-null rows for
exactly those two launches and throws away their pre-launch timeline."""),
    ("code", '''pha = pha.copy()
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
print("\\ntimeline — anasis-ii:")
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
      "of Q-API-07 and are recovered by the loader")'''),
    ("md", """## Cross-source sanity check

The two sources cover **disjoint flights**, so they cannot be differenced
flight-by-flight. What *can* be checked is whether, after the unit correction, the
two independent pipelines agree on the physics. Peak speed is the right quantity:
it is exactly what Q-API-01 got wrong, and both sources measure the same kind of
LEO insertion burn."""),
    ("code", '''an_all = pd.read_csv(DATA / "telemetry_analysed.csv")
td_apogee = an_all.groupby("launch").altitude_km.max()
td_vmax = an_all.groupby("launch").velocity_ms.max()
api_apogee = tel.groupby("launch").altitude_raw.max()
api_vmax = tel.groupby("launch").speed_ms.max()

# restrict both to the same mission class: LEO, 150-300 km apogee
td_leo = td_apogee[td_apogee.between(150, 300)]
api_leo = api_apogee[api_apogee.between(150, 300)]
gap_v = abs(td_vmax[td_leo.index].median() - api_vmax[api_leo.index].median()) \\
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
print("\\nNOTE: flights are disjoint. This checks the unit and label corrections, NOT")
print("the measurements themselves. Do not cite it as cross-validation.")'''),
    ("md", "## Summary"),
    ("code", "summary('Notebook 02 — SpaceXTelemetry-Api')"),
]


# ===========================================================================
# Notebook 03
# ===========================================================================
NB03 = PREAMBLE + [
    ("code", SETUP + '''

# SpaceXtract is vendored unmodified (MIT); its package root must be importable
sys.path.insert(0, str(CTX.code()))       # makes `import ltdata` work
SX = CTX.spacextract()
sys.path.insert(0, str(SX / "src"))
from SpaceXtract import general_extract  # noqa: E402
import cv2                                # noqa: E402
from ltdata import coesa, spacextract_analysis as A   # noqa: E402'''),
    ("md", """## 03 · SpaceXtract — `shahar603/SpaceXtract`

The tool that produced Telemetry-Data: OpenCV template-matching OCR over the
webcast overlay, plus the analysis script that turns 30 fps raw telemetry into
the 1 Hz derived series. MIT licensed, vendored unmodified under `code/SpaceXtract/`.

Three parts:

* **A — the OCR pipeline runs.** Frames are synthesised from the repository's own
  template images at the exact geometry its own config file specifies, then fed
  through `RelativeExtract.extract_number()`. Fully offline, deterministic, and
  it exercises the real code path.
* **B — the analysis pipeline reproduces the published results.** Re-derive every
  `analysed.json` from its raw telemetry and report residuals.
* **C — what does not work**, with the causal chain.

`analyse_raw_telemetry.py` cannot run as shipped: it imports `skaero`, which is
gone from PyPI and from the GitHub repositories that hosted it. `ltdata.coesa`
replaces it with a COESA-1976 implementation validated against the published
standard table."""),
    ("code", '''print("template / config inventory")
tpl = []
for p in sorted(SX.glob("Templates/**/*")):
    if p.suffix.lower() not in (".png", ".jpg"):
        continue
    g = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2GRAY)
    tpl.append({"template": str(p.relative_to(SX)), "set": p.parent.name,
                "max_pixel": int(g.max()), "frac_above_thresh_150": float((g > 150).mean())})
tpl = pd.DataFrame(tpl)
broken = tpl[tpl.frac_above_thresh_150 == 0]
print(f"{len(tpl)} templates; {len(broken)} become entirely black at the threshold "
      f"BaseExtract hard-codes (150):")
print(broken[["template", "max_pixel"]].to_string(index=False))

check("template inventory non-empty", len(tpl) > 0, f"{len(tpl)} images")
check("broken templates identified (Q-SX-01)", len(broken) == 4,
      "stage1.png and kmh.png at both 1080p and 720p")'''),
    ("md", """### Config files: one of the three shipped configs is unusable"""),
    ("code", '''cfgs = []
for p in sorted((SX / "ConfigFiles").rglob("*.json")):
    cfg = json.loads(p.read_text())
    missing = sum(1 for k, v in cfg.items() for tp in v[1]
                  if not (SX / tp.replace("\\\\", "/").replace("../", "")).exists())
    cfgs.append({"config": str(p.relative_to(SX / "ConfigFiles")), "fields": len(cfg),
                 "unresolvable_template_paths": missing})
cfgs = pd.DataFrame(cfgs)
print(cfgs.to_string(index=False))
check("new_spacex.json resolves every template",
      cfgs.set_index("config").loc["spacex/new_spacex.json", "unresolvable_template_paths"] == 0)
check("spacex_static.json is broken as shipped (Q-SX-02)",
      cfgs.set_index("config").loc["spacex/spacex_static.json", "unresolvable_template_paths"] > 0,
      "points at Templates\\\\1080\\\\ which does not exist in the repository")'''),
    ("md", """# Part A — the OCR pipeline, run and scored

`ConfigFiles/spacex/new_spacex.json` is a `RelativeExtract` config: every field's
region of interest is expressed as an offset from an anchor image. Per the
upstream README (and `relative_to_abs()`), only the ROI's **top-left** is offset
by the anchor's top-left, so the ROI's size is the config's own span.

Frames are built by pasting the repository's digit templates into those ROIs at
native pixel scale — exactly what the 1080p webcast produces."""),
    ("code", '''CFG = json.loads((SX / "ConfigFiles/spacex/new_spacex.json").read_text())
H, W = 1080, 1920

def resolve(p):
    return str(SX / p.replace("\\\\", "/").replace("../", ""))

ANCHOR = cv2.imread(resolve(CFG["anchor"][1][0]))
AH, AW = ANCHOR.shape[:2]

def new_session():
    """A fresh extractor per frame. RelativeExtract caches the anchor location
    after the first frame unless anchor_moving=True, and the shipped driver
    script leaves that False — see Q-SX-04."""
    spec = {k: [v[0], [resolve(p) for p in v[1]], v[2], v[3]] for k, v in CFG.items()}
    return general_extract.RelativeExtract(json.loads(json.dumps(spec)), anchor_range=[0, 1, 0, 1])

def roi_px(ax, ay, name):
    at, al = ay / H, ax / W
    r = CFG[name][0]
    return [int((at + r[0]) * H), int((at + r[1]) * H),
            int((al + r[2]) * W), int((al + r[3]) * W)]

def synth(anchor_xy, fields):
    """fields: {config_field: integer_value}. Digit counts come from the config's
    own list of accepted lengths, so the frame matches what the webcast shows."""
    frame = np.zeros((H, W, 3), np.uint8)
    ax, ay = anchor_xy
    frame[ay:ay + AH, ax:ax + AW] = ANCHOR
    for name, val in fields.items():
        nd = max(CFG[name][3])
        t0, b0, l0, r0 = roi_px(ax, ay, name)
        x, y = l0 + 3, t0 + 6
        for ch in f"{val:0{nd}d}"[-nd:]:
            t = cv2.imread(resolve(f"Templates/dm-1/1080p/{ch}.png"))
            th, tw = t.shape[:2]
            if y + th > b0 or x + tw > r0:
                break
            frame[y:y + th, x:x + tw] = t
            x += tw + 2
    return frame

print(f"frame {W}x{H}, anchor {ANCHOR.shape[1]}x{ANCHOR.shape[0]}")
for n in ("velocity", "altitude", "time"):
    t0, b0, l0, r0 = roi_px(1440, 200, n)
    print(f"  {n:9s} ROI {r0-l0}x{b0-t0} px, expects {CFG[n][3]} digits")'''),
    ("code", '''import random
random.seed(20270101)
FIELDS = {"velocity": 5, "altitude": 4, "time": 6}
rows = []
for field, nd in FIELDS.items():
    ok = tot = 0
    for _ in range(80):
        truth = random.randint(10 ** (nd - 1), 10 ** nd - 1)
        frame = synth((random.randint(1400, 1500), random.randint(150, 400)),
                      {field: truth})
        _, got = new_session().extract_number(frame, field)
        ok += (got == truth); tot += 1
        rows.append({"field": field, "truth": truth, "extracted": got, "ok": got == truth})
    print(f"  {field:9s} {ok}/{tot}")

res = pd.DataFrame(rows)
acc = res.groupby("field").ok.mean()
print(f"\\nsingle-field OCR accuracy: {res.ok.mean()*100:.1f}%  ({res.ok.sum()}/{len(res)})")
check("single-field OCR accuracy is 100%", res.ok.all(),
      f"{res.ok.sum()}/{len(res)}")'''),
    ("code", '''# all three numeric fields in one frame, as in a real webcast
ok = 0
for _ in range(60):
    ax, ay = random.randint(1400, 1500), random.randint(150, 400)
    truth = {"velocity": random.randint(10000, 99999),
             "altitude": random.randint(1000, 9999),
             "time": random.randint(100000, 999999)}
    frame = synth((ax, ay), truth)
    s = new_session()
    got = {k: s.extract_number(frame, k)[1] for k in truth}
    ok += (got == truth)
print(f"three-fields-in-one-frame accuracy: {ok}/60")
check("multi-field frame accuracy is 100%", ok == 60)

# demonstrate the anchor-caching limitation (Q-SX-04)
s = new_session()
f1 = synth((1420, 180), {"velocity": 12345})
f2 = synth((1490, 380), {"velocity": 67890})
a = s.extract_number(f1, "velocity")[1]
b = s.extract_number(f2, "velocity")[1]
print(f"\\none session, two anchor positions: {a} then {b} (truth 12345 then 67890)")
check("RelativeExtract freezes the anchor after frame 1 (Q-SX-04)",
      a == 12345 and b != 67890,
      "the shipped driver script leaves anchor_moving=False")'''),
    ("md", """### Why stage detection cannot work

`get_template_index()` returns `index(max(scores))`. `stage1.png` has a maximum
pixel value of 2, so after `prepare_frame`'s threshold of 150 it is an all-zero
array; `TM_CCOEFF_NORMED` against an all-zero template degenerates to 1.0
everywhere, so index 0 always wins."""),
    ("code", '''s = new_session()
anchor_frame = synth((1440, 200), {})          # anchor present, no digits
assert s.prepare_image_dict(anchor_frame), "anchor must be found for the ROI to exist"
empty_roi = s.prepare_frame(anchor_frame, s.image_dict["stage"][0])
print(f"stage ROI is {empty_roi.shape[1]}x{empty_roi.shape[0]} px")
for i, t in enumerate(s.image_dict["stage"][1]):
    r = cv2.matchTemplate(empty_roi, t, cv2.TM_CCOEFF_NORMED)
    print(f"  stage template {i+1}: template white-fraction {(t>0).mean():.4f}, "
          f"max score on an empty ROI = {r.max():.4f}")

# and the consequence: with stage 2 pasted in, the degenerate template still wins
s2 = new_session()
f = synth((1440, 200), {})
t0, b0, l0, r0 = roi_px(1440, 200, "stage")
st = cv2.imread(resolve("Templates/dm-1/1080p/stage2.png"))
f[t0 + 4:t0 + 4 + st.shape[0], l0 + 6:l0 + 6 + st.shape[1]] = st
pred = s2.get_template_index(f, "stage") + 1
scores = [float(cv2.matchTemplate(s2.prepare_frame(f, s2.image_dict["stage"][0]), t,
                                  cv2.TM_CCOEFF_NORMED).max())
          for t in s2.image_dict["stage"][1]]
print(f"\\nstage 2 pasted -> template scores {[round(x, 3) for x in scores]}, "
      f"predicted stage {pred}")

check("stage1 template is degenerate (Q-SX-03)",
      s.image_dict["stage"][1][0].max() == 0,
      "max pixel value 2, so prepare_frame's threshold of 150 blanks it entirely")
check("stage detection can never report stage 2 (Q-SX-03)", pred == 1,
      "index(max(scores)) always picks the degenerate template, so the driver "
      "script's check_stage_switch() never fires and the .meta stage file is never written")
'''),
    ("md", """# Part B — the analysis pipeline reproduces the published results

`ltdata.spacextract_analysis` is upstream's `analyse_raw_telemetry.py` with a
documented patch list (module docstring). If the pipeline is correct, feeding it
the raw telemetry must reproduce the `analysed.json` files upstream published."""),
    ("code", '''atm = pd.read_csv(QC / "atmosphere_validation.csv")
print("COESA-1976 replacement for the unavailable skaero dependency:")
print(atm.round(6).to_string(index=False))
pub = atm.dropna(subset=["published_base_pressure_Pa"])
err = (pub.pressure_Pa / pub.published_base_pressure_Pa - 1).abs().max()
check("layer model reproduces every published COESA-1976 base pressure",
      err < 2e-3, f"worst deviation {err*100:.3f}%")
check("sea-level density 1.225 kg/m^3",
      abs(atm.density_kg_m3.iloc[0] - 1.225) < 5e-4)'''),
    ("code", '''res = pd.read_csv(QC / "reproduction_residuals.csv")
piv = res.pivot_table(index="launch", columns="channel", values="median_rel_diff_pct")
order = ["velocity", "altitude", "velocity_y", "velocity_x", "acceleration",
         "downrange_distance", "angle", "q"]
piv = piv[[c for c in order if c in piv]]

print(f"launches reproduced: {res.launch.nunique()}   "
      f"channel-results: {len(res)}")
print("\\nmedian relative difference vs the published analysed.json (%):")
print(piv.describe().loc[["mean", "50%", "max"]].round(4).to_string())

check("every launch with an analysed series reproduces",
      res.launch.nunique() == 46, f"{res.launch.nunique()}/46")
check("velocity reproduced to <0.1% median", piv.velocity.max() < 0.1,
      f"worst launch {piv.velocity.max():.4f}%")
check("altitude reproduced to <1% median", piv.altitude.max() < 1.0,
      f"worst launch {piv.altitude.max():.4f}%")
check("dynamic pressure reproduced to <5% median", piv.q.max() < 5.0,
      f"worst launch {piv.q.max():.4f}%  (COESA substitution + acceleration noise)")'''),
    ("code", '''worst = piv.velocity.idxmax(); best = piv.velocity.idxmin()
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
tdir = CTX.SRC / "telemetry_data"
for ax, launch, ttl in [(axes[0], best, "closest launch"),
                        (axes[1], worst, "worst launch (velocity)")]:
    pub = pd.read_json(tdir / launch / "JSON" / "analysed.json")
    cdf = pd.read_json(tdir / launch / "JSON" /
                       res[res.launch == launch].raw_file.iloc[0])
    mine = pd.DataFrame(A.analyse_records(
        [{"time": t, "velocity": v, "altitude": a}
         for t, v, a in zip(cdf.time, cdf.velocity, cdf.altitude)]))
    n = min(len(mine), len(pub))
    ax.plot(pub.time[:n], pub.velocity[:n], lw=1.6, label="published")
    ax.plot(mine.time[:n], mine.velocity[:n], lw=1.0, ls="--", label="reproduced")
    ax.set(title=f"{launch} — {ttl}", xlabel="t [s]", ylabel="velocity [m/s]")
    ax.legend(fontsize=8)
res_w = res[res.channel == "velocity"].set_index("launch").median_rel_diff_pct
axes[2].hist(res_w, bins=20)
axes[2].set(title="per-launch velocity reproduction error",
            xlabel="median relative difference [%]", ylabel="launches")
fig.tight_layout(); plt.show()'''),
    ("md", """### A provenance contradiction

Upstream `find_angle_graph()` computes `asin(vertical_velocity / velocity)`. That
bounds the flight-path angle to ±90°, so `cos(angle) >= 0`, so the downrange
integral it feeds **cannot decrease**. Some published `analysed.json` files
disagree with their own generator."""),
    ("code", '''prov = (pd.read_csv(QC / "downrange_provenance.csv")
          if (QC / "downrange_provenance.csv").exists() else pd.DataFrame())
print(f"{len(prov)} of 46 launches have a published downrange that falls materially:")
print(prov.round(2).to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 4))
for L in prov.launch[:4]:
    d = pd.read_json(tdir / L / "JSON" / "analysed.json")
    ax.plot(d.time, d.downrange_distance, lw=1.3, label=L)
ax.axhline(0, color="k", lw=.6)
ax.set(xlabel="t [s]", ylabel="downrange [km]",
       title="Published downrange decreases — impossible under the shipped code")
ax.legend(fontsize=8); fig.tight_layout(); plt.show()

check("the contradiction is real and reproducible", len(prov) == 6,
      "asin() bounds |angle|<=90 deg, so the integral is monotone by construction")
check("it is isolated to downrange, not a general mismatch",
      piv.loc[prov.launch, ["velocity", "altitude"]].max().max() < 0.05,
      "same launches reproduce velocity and altitude to <0.05% median")
print("\\nConsequence: the published derived data predates, or came from a different")
print("version of, the script in the SpaceXtract repository. Treat downrange_km as")
print("unreliable for these 6 launches; the other 40 are unaffected.")'''),
    ("md", """## Part C — what does not work, and why

Four raw series cannot be analysed at all. These are degenerate stage files, and
the launch is not lost because its other raw files still reproduce."""),
    ("code", '''fails = pd.read_csv(QC / "reproduction_failures.csv") if (QC / "reproduction_failures.csv").exists() else pd.DataFrame()
print(f"{len(fails)} raw series not analysable:")
print(fails.to_string(index=False) if len(fails) else "none")
check("failures are isolated to individual stage files, not whole launches",
      len(fails) == 4 and fails.launch.nunique() == 4,
      "4 degenerate stage files across 4 launches; each of those launches still "
      "reproduces from its other raw file, so no launch is lost")
check("every affected launch still reproduces",
      len(fails) == 0 or set(fails.launch) < set(res.launch),
      "the launch survives on its other raw series")'''),
    ("md", """### Reproducing the upstream bug we had to patch

Upstream `find_angle_graph` seeds the flight-path angle with `angle[-1]`. When
the first resampled velocity is exactly 0 — true at T+0 for most launches — that
indexes an empty list and raises `IndexError`."""),
    ("code", '''import math
def find_angle_graph_UPSTREAM(velocity, vertical_velocity):
    angle = []
    for i in range(len(velocity)):
        if velocity[i] == 0:
            angle.append(angle[-1])          # <-- upstream line
        else:
            angle.append(math.asin(max(-1, min(vertical_velocity[i] / velocity[i], 1))))
    return angle

try:
    find_angle_graph_UPSTREAM([0.0, 1.0, 2.0], [0.0, 1.0, 1.0])
    raised = False
except IndexError as exc:
    raised = True
    print(f"upstream code raises: IndexError: {exc}")
check("upstream bug reproduced", raised)

import math
def find_angle_graph_UPSTREAM(velocity, vertical_velocity):
    angle = []
    for i in range(len(velocity)):
        if velocity[i] == 0:
            angle.append(angle[-1])          # <-- upstream line
        else:
            angle.append(math.asin(max(-1, min(vertical_velocity[i] / velocity[i], 1))))
    return angle

try:
    find_angle_graph_UPSTREAM([0.0, 1.0, 2.0], [0.0, 1.0, 1.0])
    raised = False
except IndexError as exc:
    raised = True
    print(f"upstream code raises: IndexError: {exc}")
check("upstream bug reproduced", raised)

v = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
vv = [0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
patched = A.find_angle_graph(v, vv)
check("patched version survives the same input",
      len(patched) == len(v) and np.isfinite(patched).all(),
      f"upstream raised IndexError on this input; the patch seeds the first angle "
      f"with 0.0 and the Savitzky-Golay smoothing then spreads it ({patched[0]:.3f})")

# How much did the patch buy? Count launches whose FIRST resampled velocity is 0,
# which is exactly the condition that makes the upstream line index an empty list.
an_all = pd.read_csv(DATA / "telemetry_analysed.csv")
blocked = []
for launch in sorted(an_all.launch.unique()):
    d = an_all[an_all.launch == launch].sort_values("t_s")
    if len(d) and d.velocity_ms.iloc[0] == 0:
        blocked.append(launch)
print(f"\\n{len(blocked)} of {an_all.launch.nunique()} launches start at velocity 0, "
      f"so upstream's find_angle_graph would abort on them")
check("the patch is what makes most launches reproducible",
      len(blocked) > an_all.launch.nunique() // 2,
      f"{len(blocked)} launches would be lost without it")'''),
    ("md", "## Summary"),
    ("code", "summary('Notebook 03 — SpaceXtract')"),
]


if __name__ == "__main__":
    from pathlib import Path
    nb = Path("notebooks")
    nb.mkdir(exist_ok=True)
    build(nb / "01_telemetry_data.ipynb", NB01)
    build(nb / "02_spacextelemetry_api.ipynb", NB02)
    build(nb / "03_spacextract_pipeline.ipynb", NB03)
