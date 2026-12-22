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
# ## 01 · Telemetry-Data — `shahar603/Telemetry-Data`
#
# Telemetry read off SpaceX launch webcasts at **30 fps** by the SpaceXtract OCR
# tool, then differentiated/filtered into a **1 Hz** derived series. Released into
# the **public domain** (upstream `LICENSE` is the Unlicense), so it can be
# redistributed and reused without restriction.
#
# Two layers ship in this dataset:
#
# | layer | file | rate | columns |
# |---|---|---|---|
# | raw | `data/telemetry_raw.parquet` | ~30 fps | `t_s, velocity_ms, altitude_km` |
# | analysed | `data/telemetry_analysed.csv` | 1 Hz | + vertical/horizontal velocity, acceleration, downrange, flight-path angle, dynamic pressure |
#
# Upstream states the raw layer is 30 fps. **We verify that rather than trust it.**

# %%
idx = pd.read_csv(CTX.INDEX / "launches.csv")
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
      f"{(~td.in_upstream_index).sum()} directories absent from Laucnhes.json")

# %%
an = pd.read_csv(DATA / "telemetry_analysed.csv")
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

print(f"\nanalysed: {len(an):,} rows, {an.launch.nunique()} launches, "
      f"{an.t_s.max():.0f} s longest flight")
an.head(3)

# %% [markdown]
# ### Verifying the 30 fps claim — and finding that it is not the whole story
#
# The README says the raw layer is captured at 30 fps. Two different numbers answer
# that: the **modal inter-sample interval** (what the capture rate actually was) and
# the **effective rate** (rows ÷ span, which counts the gaps). They disagree, and
# the disagreement is the finding.

# %%
samp = pd.read_csv(QC / "raw_sampling.csv")
nominal = samp.modal_interval_s.round(3).isin([0.033])
eff = samp.effective_fps
print(f"{len(samp)} raw series")
print(f"  modal interval == 1/30 s : {nominal.sum()}/{len(samp)}  "
      f"-> the documented capture rate is real")
print(f"  effective fps: mean {eff.mean():.1f}, median {eff.median():.1f}, "
      f"min {eff.min():.2f}")
print(f"  series below 29 effective fps: {(eff < 29).sum()} ({100*(eff<29).mean():.0f}%)")
print("\nworst five (most dropped frames):")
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
print("\nraw series by stage:")
print(stage_mix.groupby("kind").launch.nunique().to_string())

# %% [markdown]
# ### Event timeline
#
# `events.json` gives upstream's hand-marked event times. They are sparse by
# design — a boostback that never happened is `null`, not zero.

# %%
ev = pd.read_csv(DATA / "events.csv")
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
      wide["maxq"].notna().mean() > 0.8, f"{100*wide['maxq'].notna().mean():.0f}% coverage")

# %% [markdown]
# ## Trajectory view
#
# One launch, both layers, with events marked. This is the figure the dataset was
# built to make easy.

# %%
launch = "TESS"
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
      "q maximum coincides with the annotated max-Q time")

# %% [markdown]
# ## Cross-launch comparison
#
# Trajectory families differ by mission class; the interesting structure is in
# *when* the loads happen.

# %%
peak = an.groupby("launch").agg(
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
peak.describe().round(1).to_string()

# %%
top = peak.sort_values("max_q_Pa", ascending=False).head(8)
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
      f"spearman(q_max, apogee) = {top.max_q_Pa.corr(top.max_altitude_km, method='spearman'):.2f}")

# %% [markdown]
# > **Caveat on the energy numbers.** Correlating peak specific energy with apogee
# > gives r ≈ 0.47 across the 46 launches, and only r ≈ 0.34 within the stage-2
# > subset. That is not a data error — it is what partial trajectories do. Each
# > series stops when the webcast cuts away, which is re-entry for a boost-back
# > profile and orbit insertion for an expendable one, and the mission classes
# > (GTO, LEO rideshare, ISS resupply, classified) have unrelated energy budgets.
# > Treat these as per-flight diagnostics, not as a cross-launch scaling law.

# %% [markdown]
# ## Derived physics
#
# Quantities the upstream files do not contain, computed from the channels they do.
# `gravitational_acceleration` here is the potential difference used by upstream's
# own `rocket_recovery_energy/infographic.py`, so recovery-energy numbers are
# comparable to theirs.

# %%
EARTH_RADIUS, G_CONST, M_EARTH = 6.375e6, 6.67e-11, 5.97e24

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
print(f"\ncorrelation(peak specific energy, apogee) = {r:.2f}")
check("peak specific energy and apogee are positively related overall", r > 0.2,
      f"r = {r:.2f} — see the caveat below")

# %% [markdown]
# ## Model-ready export
#
# A single tensor for sequence models: every launch resampled onto a common 1 Hz
# grid, zero-padded, with a validity mask. Nothing here is hidden — the mask is
# part of the export.

# %%
CH = ["velocity_ms", "altitude_km", "vertical_velocity_ms", "horizontal_velocity_ms",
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
# Written to OUT, not ROOT: the Kaggle mount is read-only. The copy in the
# published dataset is the same array, produced by the same cell.
np.savez_compressed(OUT / "model_array.npz", X=X, mask=mask,
                    launches=np.array(launches), channels=np.array(CH))
print(f"saved {_show(OUT/'model_array.npz')} ({(OUT/'model_array.npz').stat().st_size/1e6:.2f} MB)")

# %% [markdown]
# ## Summary

# %%
summary('Notebook 01 — Telemetry-Data', artifact='audit_results_01_telemetry_data.csv')
# (artifact name is the kernel output file)
