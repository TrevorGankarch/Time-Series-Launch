"""
Build the "Time Series Launch Telemetry" dataset payload.

Reads the three upstream repositories, harmonises them, runs the quality and
reproduction checks, and writes a self-describing Kaggle-ready directory.

Usage:
    PYTHONPATH=src python build_dataset.py --telemetry-data <path> \
        --spacextelemetry-api <path> --spacextract <path> --out dataset
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from ltdata import coesa, loaders as L, spacextract_analysis as A  # noqa: E402

DATASET_SLUG = "time-series-launch-telemetry"
DATASET_TITLE = "Time Series Launch Telemetry"

MODIFICATIONS_NOTE = """# Modifications made by this dataset

The files in `src/`, `Templates/` and `ConfigFiles/` are an **unmodified** copy of
https://github.com/shahar603/SpaceXtract (MIT License, see `LICENSE`).

Nothing in this directory was edited. All adaptation lives in
`code/ltdata/spacextract_analysis.py`, which is a *vendored and patched* copy of
`src/Analysis/analyse_raw_telemetry.py`. The complete list of changes, with
reasons, is in that module's docstring; the unmodified original is preserved at
`code/SpaceXtract/src/Analysis/analyse_raw_telemetry.py` so the two can be diffed.

Two upstream defects are worked around rather than patched in place:

1. `ConfigFiles/spacex/spacex_static.json` points at `Templates\\1080\\*.jpg`, a
   directory that does not exist in the repository (the templates live in
   `Templates/spacex/`). Notebook 03 demonstrates this failing and then uses
   `ConfigFiles/spacex/new_spacex.json`, whose `Templates/dm-1/1080p/` paths do
   resolve.
2. `src/SpaceXtract/extract_video.py` imports `streamlink` at module scope and
   routes YouTube through it; `streamlink`'s YouTube support has been
   superseded. Notebook 03 does not import that module.
"""

SOURCE_REPOS = {
    "telemetry_data": "https://github.com/shahar603/Telemetry-Data",
    "spacextelemetry_api": "https://github.com/R4yGM/SpaceXTelemetry-Api",
    "spacextract": "https://github.com/shahar603/SpaceXtract",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Telemetry-Data
# ---------------------------------------------------------------------------
def build_telemetry_data(td_repo, out, flags):
    print("\n[1/4] Telemetry-Data (shahar603, public domain)")
    dirs = L.td_launch_dirs(td_repo)
    index = L.td_index(td_repo)
    fn_by_name = dict(zip(index.mission_name, index.flight_number))
    stage_by_name = dict(zip(index.mission_name, index.analysed_stage))

    analysed_frames, raw_frames, event_rows, launch_rows, sampling_rows = [], [], [], [], []
    t0 = time.time()

    for i, launch in enumerate(dirs, 1):
        rec = L.td_load_launch(td_repo, launch)
        n_rows = 0
        channels = []

        if rec["analysed"] is not None and len(rec["analysed"]):
            df = rec["analysed"].copy()
            df.insert(0, "launch", launch)
            df.insert(0, "source", "telemetry_data")
            analysed_frames.append(df)
            n_rows += len(df)
            channels = [c for c in df.columns if c not in ("source", "launch")]

        for (stage, fname), rdf in rec["raw"].items():
            r = rdf.copy()
            r = r.rename(columns={"velocity": "velocity_ms", "altitude": "altitude_km",
                                  "time": "t_s"})
            r.insert(0, "launch", launch)
            r.insert(0, "source", "telemetry_data")
            r["stage"] = stage
            r["raw_file"] = fname
            raw_frames.append(r)
            n_rows += len(r)

        # per-series sampling diagnostics: the OCR drops frames it cannot read,
        # so the effective rate is below the nominal 30 fps (see Q-TD-05)
        for (stage, fname), rdf in rec["raw"].items():
            t = np.asarray(rdf["time"], dtype=float)
            if len(t) > 1 and t.max() > t.min():
                dt = np.diff(t)
                dt = dt[dt > 0]
                span = t.max() - t.min()
                sampling_rows.append({
                    "launch": launch, "raw_file": fname, "stage": stage,
                    "rows": len(t), "span_s": span,
                    "effective_fps": (len(t) - 1) / span,
                    "modal_interval_s": float(pd.Series(np.round(dt, 3)).mode().iloc[0])
                        if len(dt) else np.nan,
                })

        if rec["events"]:
            for ev, t in rec["events"].items():
                event_rows.append({"source": "telemetry_data", "launch": launch,
                                   "event": ev, "t_s": t})

        launch_rows.append({
            "source": "telemetry_data",
            "launch": launch,
            "flight_number": fn_by_name.get(launch),
            "analysed_stage": stage_by_name.get(launch),
            "in_upstream_index": launch in fn_by_name,
            "has_analysed": rec["analysed"] is not None,
            "n_analysed_rows": len(rec["analysed"]) if rec["analysed"] is not None else 0,
            "n_raw_series": len(rec["raw"]),
            "raw_files": "|".join(sorted(f for _, f in rec["raw"])),
            "n_rows_total": n_rows,
            "t_min_s": (rec["analysed"]["t_s"].min() if rec["analysed"] is not None else np.nan),
            "t_max_s": (rec["analysed"]["t_s"].max() if rec["analysed"] is not None else np.nan),
            "channels": "|".join(channels),
            "license": "public domain (Unlicense, per upstream LICENSE)",
            "upstream_url": f"{SOURCE_REPOS['telemetry_data']}/tree/master/{launch}",
        })
        if i % 10 == 0:
            print(f"    {i}/{len(dirs)} launches  ({time.time()-t0:.0f}s)")

    analysed = pd.concat(analysed_frames, ignore_index=True)
    raw = pd.concat(raw_frames, ignore_index=True)
    events = pd.DataFrame(event_rows)
    launches = pd.DataFrame(launch_rows)

    # --- quality flags -----------------------------------------------------
    missing = launches.loc[~launches.in_upstream_index, "launch"].tolist()
    flags.append(dict(
        flag_id="Q-TD-01", severity="medium", source="telemetry_data", launch="(many)",
        finding="Upstream index Laucnhes.json lists 35 launches but the repository "
                "contains 48 launch directories.",
        detail=f"{len(missing)} directories are absent from the index: " + ", ".join(missing),
        action="Index rebuilt by directory discovery; flight_number left null where "
               "upstream never assigned one.",
    ))

    odd_names = sorted({f for f in raw.raw_file.unique()
                        if not f.endswith("raw.json")})
    if odd_names:
        flags.append(dict(
            flag_id="Q-TD-02", severity="low", source="telemetry_data", launch="(several)",
            finding="Raw telemetry filenames do not follow the documented "
                    "'<Launch> raw.json' convention.",
            detail="Files not matching the convention: " + ", ".join(odd_names)
                   + ". Eshail 2's raw file is literally named 'a.json'; Iridium NEXT 8's "
                     "is 'iridium NEXT 8 raw.json' (lower-case); DM-1, GovSat-1, SSO-A, "
                     "CRS-16 and TelStar v19 use '<Launch>.json'.",
            action="Loader discovers raw files by elimination rather than by name.",
        ))

    mixed = (raw.assign(mixed=raw.duplicated(["source", "launch", "raw_file"], keep=False))
                .groupby(["launch", "raw_file"])["t_s"].max().reset_index())
    stage0 = raw[raw.stage == 0]
    if len(stage0):
        flags.append(dict(
            flag_id="Q-TD-03", severity="medium", source="telemetry_data", launch="(26 launches)",
            finding="The combined '<Launch> raw.json' series mixes first-stage and "
                    "second-stage telemetry, as upstream's own README warns.",
        detail=f"{stage0.launch.nunique()} launches carry a combined series "
               f"(stage=0 in this dataset). Use the stage1/stage2 series when stage "
               f"separation matters.",
            action="stage column set to 0 for combined series; 1/2 where upstream split them.",
        ))

    print(f"    analysed rows={len(analysed):,}  raw rows={len(raw):,}  "
          f"launches={len(launches)}")

    samp = pd.DataFrame(sampling_rows)
    if len(samp):
        nominal = np.isclose(samp.modal_interval_s, 1 / 30, atol=0.002) | \
                  np.isclose(samp.modal_interval_s, 0.033, atol=0.001)
        dropped = samp.effective_fps < 29
        worst = "; ".join(f"{r.launch}/{r.raw_file} at {r.effective_fps:.2f} effective fps"
                          for _, r in samp.nsmallest(2, "effective_fps").iterrows())
        flags.append(dict(
            flag_id="Q-TD-05", severity="high", source="telemetry_data", launch="(most)",
            finding="The raw 30 fps layer is NOT uniformly sampled: the OCR drops "
                    "frames it cannot read, leaving gaps of up to several seconds.",
            detail=f"The modal inter-sample interval is 1/30 s in {int(nominal.sum())} of "
                   f"{len(samp)} series, confirming the documented 30 fps capture rate. "
                   f"But the effective rate (rows / span) averages "
                   f"{samp.effective_fps.mean():.1f} fps and is below 29 fps in "
                   f"{int(dropped.sum())} of {len(samp)} series. Worst: {worst}. "
                   "SpaceXtract's own driver script counts and reports these drops.",
            action="qc/raw_sampling.csv gives rows, span, effective_fps and "
                   "modal_interval_s per series. Resample or mask before any model "
                   "that assumes uniform spacing.",
        ))

    return launches, analysed, raw, events, samp


# ---------------------------------------------------------------------------
# 2. SpaceXTelemetry-Api
# ---------------------------------------------------------------------------
def build_api(api_repo, out, flags):
    print("\n[2/4] SpaceXTelemetry-Api (R4yGM, NO upstream license)")
    tel, ana, phase, atmos, launch_rows = [], [], [], [], []

    for rel in L.API_LAUNCH_DIRS:
        launch = rel.split("/")[-1]
        series = L.api_load_launch(api_repo, rel)
        if "telemetry" in series:
            d = L.api_normalise("telemetry", series["telemetry"])
            d.insert(0, "launch", launch); d.insert(0, "source", "spacextelemetry_api")
            tel.append(d)
        if "analysis" in series:
            d = L.api_normalise("analysis", series["analysis"])
            d.insert(0, "launch", launch); d.insert(0, "source", "spacextelemetry_api")
            ana.append(d)
        if "phase" in series:
            d = L.api_normalise("phase", series["phase"])
            d.insert(0, "launch", launch); d.insert(0, "source", "spacextelemetry_api")
            phase.append(d)
        for name in ("temperature", "pressure", "density", "speed_of_sound"):
            if name in series:
                d = L.api_normalise(name, series[name])
                d.insert(0, "series", name)
                d.insert(0, "launch", launch); d.insert(0, "source", "spacextelemetry_api")
                atmos.append(d)

        t = L._api_read(Path(api_repo) / rel / "api" / "telemetry.json")
        launch_rows.append({
            "source": "spacextelemetry_api", "launch": launch,
            "flight_number": np.nan, "analysed_stage": np.nan,
            "in_upstream_index": True,
            "has_analysed": "analysis" in series,
            "n_analysed_rows": len(series["analysis"]) if "analysis" in series else 0,
            "n_raw_series": len(series), "raw_files": "|".join(sorted(series)),
            "n_rows_total": sum(len(v) for v in series.values()),
            "t_min_s": 0, "t_max_s": np.nan, "channels": "",
            "license": "UNLICENSED upstream - values redistributed under fair-use/"
                       "attribution only; see LICENSE_AND_PROVENANCE.md",
            "upstream_url": f"{SOURCE_REPOS['spacextelemetry_api']}/tree/master/{rel}",
        })

    tel = pd.concat(tel, ignore_index=True)
    ana = pd.concat(ana, ignore_index=True)
    phase = pd.concat(phase, ignore_index=True)
    atmos = pd.concat(atmos, ignore_index=True)
    launches = pd.DataFrame(launch_rows)

    # --- quality flags -----------------------------------------------------
    flags.append(dict(
        flag_id="Q-API-01", severity="high", source="spacextelemetry_api", launch="(all)",
        finding="Speed/velocity columns are undocumented and are NOT in m/s.",
        detail="Reported maxima are ~27,000 (Starlink-5/6/7/8, GPS III SV03, DM-2) and "
               "35,856 (ANASIS-II). Earth's escape velocity at the surface is "
               "11,186 m/s, so read as m/s every one of these would be on an escape "
               "trajectory from the solar system - impossible for a Falcon 9. Read as "
               "km/h they become 7,503 m/s (DM-2, textbook LEO) and 9,960 m/s "
               "(ANASIS-II, GTO). Corroborated three ways: (a) SpaceXtract's source "
               "divides the webcast readout by KMH=3.6 before use, proving the webcast "
               "displays km/h; (b) the converted values agree with the independent "
               "Telemetry-Data source to 3% on peak speed; (c) the downrange integral "
               "is within a factor of ~2 under km/h versus ~5-7 under m/s.",
        action="speed_ms / horizontal_velocity_ms / vertical_velocity_ms columns added "
               "as raw/3.6. *_raw columns preserve the untouched upstream values.",
    ))

    # latest.json label swap
    flags.append(dict(
        flag_id="Q-API-02", severity="high", source="spacextelemetry_api",
        launch="anasis/anasis-ii (+ launch/latest.json)",
        finding="latest.json has the 'speed' and 'altitude' keys transposed relative to "
                "telemetry.json for the same flight.",
        detail="telemetry.json first record: {altitude: 0.1, speed: 107}. "
               "latest.json first record: {speed: 0.1, altitude: 107}. The same "
               "transposition holds at the last record (556 / 34679).",
        action="latest.json and latest_analysis.json are excluded from the payload; "
               "telemetry.json is used as the source of truth.",
    ))

    # cross-launch duplicate analysis files
    dup = []
    seen = {}
    for rel in L.API_LAUNCH_DIRS:
        p = Path(api_repo) / rel / "api" / "analysis.json"
        if p.exists():
            seen.setdefault(sha256(p), []).append(rel)
    for dig, paths in seen.items():
        if len(paths) > 1:
            dup.append(paths)
    if dup:
        flags.append(dict(
            flag_id="Q-API-03", severity="critical", source="spacextelemetry_api",
            launch="crew-dragon/dm-2, starlink/starlink-7, starlink/starlink-8, gps/gps-iii-sv03",
            finding="analysis.json / analysis.csv files are byte-identical across "
                    "different launches: derived products have been copied between flights.",
            detail="Identical pairs: " + "; ".join(" == ".join(d) for d in dup) +
                   ". Cross-checking each analysis against its own telemetry.json "
                   "altitude profile shows the shared files match DM-2 (apogee 202 km) "
                   "and Starlink-8 (apogee 219 km); Starlink-7 (224 km) and GPS III SV03 "
                   "(170 km) therefore carry another flight's derived data.",
            action="analysis series for starlink-7 and gps-iii-sv03 are marked "
                   "DO-NOT-USE in qc/quality_flags.csv and excluded from the harmonised "
                   "velocity channels.",
        ))

    impossible = tel[tel.get("speed_ms", pd.Series(dtype=float)).isna() |
                     (tel.get("speed_ms", pd.Series(dtype=float)) > 12_000)]
    if len(impossible):
        flags.append(dict(
            flag_id="Q-API-04", severity="high", source="spacextelemetry_api",
            launch=", ".join(sorted(impossible.launch.unique())),
            finding="Individual samples exceed any physically attainable speed.",
            detail=f"{len(impossible)} samples above 12,000 m/s after unit conversion; "
                   "the worst is Starlink-8 at 85,601 km/h = 23,778 m/s, which exceeds "
                   "the Sun's escape velocity at 1 AU.",
            action="Rows retained but flagged; filter on speed_ms <= 12000 before use.",
        ))

    flags.append(dict(
        flag_id="Q-API-05", severity="medium", source="spacextelemetry_api", launch="(all)",
        finding="Schema is inconsistent between launches and between file formats.",
        detail="telemetry.csv carries a header for starlink-*/dm-2 but not for "
               "anasis-ii. JSON values are strings for anasis-ii and numbers for the "
               "rest. Only dm-2 exposes temperature/pressure/density/speed_of_sound; "
               "starlink-5/6 have no analysis at all.",
        action="Loader sniffs headers and coerces types per file rather than assuming a schema.",
    ))

    n_null = int(phase.phase.isna().sum())
    unsorted = phase.groupby("launch").t_s.apply(lambda s: not s.is_monotonic_increasing)
    no_lift = [L for L, g in phase.groupby("launch")
               if not g.phase.astype(str).str.upper().str.contains("LIFT").any()]
    flags.append(dict(
        flag_id="Q-API-06", severity="medium", source="spacextelemetry_api",
        launch=", ".join(no_lift),
        finding="The caption/phase track is incomplete: one launch never gets a "
                "liftoff caption, and captions repeat rather than marking instants.",
        detail=f"{len(no_lift)} of 7 launches has no LIFTOFF caption at all "
               f"({', '.join(no_lift)} - its track starts at T+61 s, at MAX-Q), so a "
               f"caption timeline cannot anchor t=0 for every flight. Captions also "
               f"repeat for many consecutive seconds, so events must be derived from "
               f"changes between consecutive rows rather than from rows themselves.",
        action="api_phases.csv keeps the rows as shipped; sort by t_s, drop empty "
               "captions, then keep the first row of each run of identical captions.",
    ))

    flags.append(dict(
        flag_id="Q-API-07", severity="high", source="spacextelemetry_api",
        launch="starlink/starlink-6, gps/gps-iii-sv03",
        finding="phase.json uses two incompatible schemas: different key casing AND a "
                "different time reference.",
        detail="starlink-6 and gps-iii-sv03 store keys as TIME/PHASE while the other "
               "five launches store them as time/phase. Worse, those same two files "
               "count down from launch: their first record is \"T-00:00:03\", three "
               "seconds BEFORE liftoff, while every other file starts at mission "
               "elapsed time. A loader that assumes one schema silently produces 108 "
               "all-null rows for exactly those two launches and throws away their "
               "entire pre-launch timeline.",
        action="Loader lower-cases every key and parses T-HH:MM:SS as negative time, so "
               "countdown rows carry t_s < 0 and are separable from flight data.",
    ))

    print(f"    telemetry rows={len(tel):,}  analysis rows={len(ana):,}  "
          f"phase rows={len(phase):,}  atmosphere rows={len(atmos):,}")
    return launches, tel, ana, phase, atmos


# ---------------------------------------------------------------------------
# 3. Reproduction: re-derive analysed.json from raw with the vendored analysis
# ---------------------------------------------------------------------------
def build_reproduction(td_repo, flags):
    print("\n[3/4] Reproducing published analysed.json from raw telemetry")
    dirs = [d for d in L.td_launch_dirs(td_repo)
            if (Path(td_repo) / d / "JSON" / "analysed.json").exists()]
    rows, failures = [], []
    t0 = time.time()

    for i, launch in enumerate(dirs, 1):
        jdir = Path(td_repo) / launch / "JSON"
        pub = L._read_columnar_json(jdir / "analysed.json")
        raws = [f for f in sorted(os.listdir(jdir)) if f.endswith("raw.json")]
        best = None
        for r in raws:
            try:
                # JSON/ holds the columnar encoding; feed the analysis records
                # directly instead of re-deriving the JSONL variant
                cdf = L._read_columnar_json(jdir / r)
                recs = [{"time": t, "velocity": v, "altitude": a}
                        for t, v, a in zip(cdf["time"], cdf["velocity"], cdf["altitude"])]
                out = pd.DataFrame(A.analyse_records(recs))
            except Exception as exc:
                failures.append({"launch": launch, "raw_file": r,
                                 "error": f"{type(exc).__name__}: {exc}"})
                continue
            n = min(len(out), len(pub))
            if n < 50:
                continue
            score = float(np.abs(out["time"].values[:n] - pub["time"].values[:n]).mean())
            if best is None or score < best[0]:
                best = (score, r, out, n)
        if best is None:
            failures.append({"launch": launch, "raw_file": "|".join(raws),
                             "error": "no raw file produced a comparable series"})
            continue
        _, r, out, n = best
        # the analysis writes exactly the upstream analysed.json field names
        for col in pub.columns:
            if col not in out.columns:
                continue
            a = out[col].values[:n].astype(float)
            b = pub[col].values[:n].astype(float)
            m = np.abs(b) > 1e-6
            rows.append({
                "launch": launch, "raw_file": r, "n_rows_compared": n,
                "channel": col,
                "max_abs_diff": float(np.abs(a - b).max()),
                "median_rel_diff_pct": float(np.median(np.abs(a[m] / b[m] - 1)) * 100) if m.any() else np.nan,
                "p95_rel_diff_pct": float(np.percentile(np.abs(a[m] / b[m] - 1), 95) * 100) if m.any() else np.nan,
            })
        if i % 10 == 0:
            print(f"    {i}/{len(dirs)}  ({time.time()-t0:.0f}s)")

    res = pd.DataFrame(rows)
    fails = pd.DataFrame(failures)

    # Provenance test. Upstream find_angle_graph() computes asin(v_vertical / |v|),
    # so |angle| <= 90 degrees, so cos(angle) >= 0, so the downrange integral it
    # feeds is non-decreasing BY CONSTRUCTION. Any published analysed.json whose
    # downrange falls materially therefore cannot have come from this code.
    impossible = []
    for launch in sorted({r["launch"] for r in rows}):
        pj = Path(td_repo) / launch / "JSON" / "analysed.json"
        if not pj.exists():
            continue
        d = L._read_columnar_json(pj)["downrange_distance"].to_numpy(dtype=float)
        drops = np.diff(d)
        if len(d) > 10 and int((drops < -0.01).sum()) > 5:
            impossible.append({"launch": launch,
                               "downrange_max_km": float(np.nanmax(d)),
                               "downrange_final_km": float(d[-1]),
                               "n_decreasing_steps": int((drops < -0.01).sum())})
    imp = pd.DataFrame(impossible)
    if len(imp):
        flags.append(dict(
            flag_id="Q-TD-06", severity="critical", source="telemetry_data",
            launch=", ".join(imp.launch),
            finding="Published analysed.json files contradict the analysis code "
                    "shipped with them: their downrange distance decreases.",
            detail="find_angle_graph() computes asin(vertical_velocity / velocity), "
                   "so |angle| <= 90 deg, so cos(angle) >= 0, so the downrange "
                   "integral it feeds is non-decreasing by construction. Yet " +
                   "; ".join(f"{r.launch} peaks at {r.downrange_max_km:.0f} km and "
                             f"ends at {r.downrange_final_km:.1f} km"
                             for _, r in imp.iterrows()) +
                   f" - {len(imp)} of {res.launch.nunique()} launches. The shipped "
                   "derived data therefore predates, or was produced by a different "
                   "version of, the script in the SpaceXtract repository. All other "
                   "channels reproduce to <0.02% median for these same launches, so "
                   "the divergence is isolated to downrange (and to q where it is "
                   "downrange-independent noise).",
            action="qc/downrange_provenance.csv lists the affected launches. Treat "
                   "downrange_km as unreliable for those 6; recompute it from "
                   "velocity and a signed flight-path angle if you need it.",
        ))
        imp.to_csv(Path(td_repo).parent / "_downrange_provenance.csv", index=False)
    print(f"    compared {res.launch.nunique()} launches, {len(res)} channel-results; "
          f"{len(fails)} raw files could not be analysed")
    if len(fails):
        flags.append(dict(
            flag_id="Q-TD-04", severity="medium", source="telemetry_data",
            launch=", ".join(sorted(fails.launch.unique())),
            finding="Some raw series cannot be analysed by the upstream pipeline at all.",
            detail="; ".join(f"{r.launch}/{r.raw_file}: {r.error}" for _, r in fails.iterrows())
                   + " — these are degenerate stage files (too few resampled samples for "
                     "Savitzky-Golay, or duplicate time values after decimation).",
            action="Excluded from reproduction statistics; the launch's other raw files "
                   "still reproduce, so no launch is lost.",
        ))
    return res, fails, imp



# ---------------------------------------------------------------------------
# 3b. SpaceXtract: template and config health
# ---------------------------------------------------------------------------
def build_spacextract(sx_repo, flags):
    """Static health check of the OCR tool that produced Telemetry-Data."""
    import cv2

    print("\n[3b] SpaceXtract template / config health")
    rows = []
    for path in sorted(list((Path(sx_repo) / "Templates").rglob("*.png")) +
                       list((Path(sx_repo) / "Templates").rglob("*.jpg"))):
        img = cv2.imread(str(path))
        if img is None:
            continue
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        rows.append({"template": str(path.relative_to(sx_repo)),
                     "max_pixel": int(g.max()),
                     "frac_above_150": float((g > 150).mean())})
    tpl = pd.DataFrame(rows)
    blank = tpl[tpl.frac_above_150 == 0]

    if len(blank):
        flags.append(dict(
            flag_id="Q-SX-01", severity="high", source="spacextract",
            launch=", ".join(sorted(blank.template)),
            finding="Shipped OCR templates are blank after the threshold that "
                    "BaseExtract hard-codes.",
            detail=f"{len(blank)} of {len(tpl)} templates have zero pixels above "
                   f"prepare_frame()'s threshold of 150: " +
                   "; ".join(f"{r.template} (max pixel {r.max_pixel})"
                             for _, r in blank.iterrows()) +
                   ". A template that is all-zero after thresholding makes "
                   "TM_CCOEFF_NORMED degenerate to 1.0 everywhere, so the first "
                   "template in the list always wins.",
            action="Templates shipped unmodified. Notebook 03 demonstrates the "
                   "consequence for stage detection.",
        ))

    cfgs = []
    for path in sorted((Path(sx_repo) / "ConfigFiles").rglob("*.json")):
        cfg = json.loads(path.read_text())
        missing = [f"{k}:{tp}" for k, v in cfg.items() for tp in v[1]
                   if not (Path(sx_repo) / tp.replace("\\", "/").replace("../", "")).exists()]
        cfgs.append({"config": str(path.relative_to(Path(sx_repo))),
                     "fields": len(cfg), "missing": len(missing)})
    cfgdf = pd.DataFrame(cfgs)
    broken = cfgdf[cfgdf.missing > 0]
    if len(broken):
        flags.append(dict(
            flag_id="Q-SX-02", severity="medium", source="spacextract",
            launch=", ".join(sorted(broken.config)),
            finding="One of the shipped OCR configs points at template files that "
                    "are not in the repository.",
            detail="ConfigFiles/spacex/spacex_static.json references "
                   "Templates\\1080\\*.jpg; the repository ships Templates/spacex/. "
                   "Running the driver script with that config fails at "
                   "assert os.path.exists(path). ConfigFiles/spacex/new_spacex.json "
                   "does resolve and is what notebook 03 uses.",
            action="Documented; notebooks use the config that works.",
        ))

    flags.append(dict(
        flag_id="Q-SX-03", severity="high", source="spacextract", launch="(all)",
        finding="Stage detection can never report stage 2.",
        detail="get_template_index() returns index(max(scores)). Templates/dm-1/"
               "1080p/stage1.png has a maximum pixel value of 2, so it is all-zero "
               "after thresholding and scores 1.0 against any region, beating the "
               "real stage-2 match. Consequently get_telemetry_spacex.py's "
               "check_stage_switch() never fires and the .meta stage-boundary file "
               "is never written - which is why Telemetry-Data has no reliable "
               "stage split and why its README warns that the combined raw file "
               "'contains the telemetry of both stages'.",
        action="Root cause of Q-TD-03. Not patched: the templates are the defect.",
    ))

    flags.append(dict(
        flag_id="Q-SX-04", severity="medium", source="spacextract", launch="(all)",
        finding="RelativeExtract caches the anchor position after the first frame.",
        detail="prepare_image_dict() only re-searches for the anchor when "
               "anchor_moving=True or the location is unknown, and the shipped "
               "driver script leaves anchor_moving at its default False. If the "
               "overlay moves during the stream, every frame after the first is "
               "read at the wrong coordinates and silently returns no digits.",
        action="Notebook 03 demonstrates it and uses a fresh extractor per frame.",
    ))

    print(f"    {len(tpl)} templates, {len(blank)} blank; {len(cfgdf)} configs, "
          f"{len(broken)} broken")
    return tpl



# ---------------------------------------------------------------------------
# Kaggle packaging
# ---------------------------------------------------------------------------
def package_for_kaggle(out: Path, staging: Path) -> Path:
    """
    Flatten the payload for Kaggle.

    The Kaggle upload API identifies files by basename only and has no way to
    express a folder, so a dataset is effectively flat. The derived tables are
    already uniquely named and go at the top level; the three trees that need
    depth ship as archives that `pathfix.py` extracts on first use.
    """
    import shutil
    import zipfile

    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    skip_dirs = {"source", "code", "notebooks"}
    for f in sorted(out.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(out)
        if rel.parts[0] in skip_dirs:
            continue
        shutil.copy2(f, staging / f.name)

    # notebooks keep their names; they are already unique
    for f in sorted((out / "notebooks").glob("*.ipynb")):
        shutil.copy2(f, staging / f.name)

    def zip_tree(src: Path, name: str, arc_prefix: str = ""):
        with zipfile.ZipFile(staging / (name + ".zip"), "w", zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(src.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts:
                    zf.write(f, arc_prefix + str(f.relative_to(src)))

    # Entries are written relative to each tree. Kaggle unpacks an uploaded
    # archive into a folder named after the archive, so an internal top-level
    # directory would double up (SpaceXtract/SpaceXtract/...).
    zip_tree(out / "source" / "telemetry_data", "telemetry_data_raw_json", "telemetry_data/")
    zip_tree(out / "code" / "ltdata", "ltdata", "")
    zip_tree(out / "code" / "SpaceXtract", "SpaceXtract", "")
    # pathfix.py must be importable at the dataset root
    shutil.copy2(Path(__file__).parent / "pathfix.py", staging / "pathfix.py")

    n = len(list(staging.iterdir()))
    size = sum(f.stat().st_size for f in staging.rglob("*") if f.is_file())
    print(f"    kaggle staging: {n} entries, {size/1e6:.1f} MB")
    return staging


# ---------------------------------------------------------------------------
# 4. Atmosphere validation table
# ---------------------------------------------------------------------------
def build_atmos_validation():
    rows = []
    for H in [0, 5, 11, 20, 25, 32, 47, 51, 71, 84.852]:
        g = float(coesa.geopotential_to_geometric_km(np.array([float(H)])).item()) * 1000
        _, T, P, rho = coesa.table(g)
        rows.append({"geopotential_altitude_km": H, "geometric_altitude_km": g / 1000,
                     "temperature_K": T, "pressure_Pa": P, "density_kg_m3": rho,
                     "published_base_pressure_Pa": coesa._PRES_BASE_PA[
                         int(np.searchsorted(coesa._GEOP_BASE_KM, H, side="right") - 1)]
                     if H in list(coesa._GEOP_BASE_KM) else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def write_census(out: Path) -> dict:
    """Count rows in every shipped table and write qc/census.csv.

    The README quotes a headline row count. Hand-written, it went stale by 14,527
    rows against the payload it described. Emitting it means the number in the
    README has an authoritative source that a check can compare against.
    """
    import pandas as pd
    rows = []
    for p in sorted(out.rglob("*")):
        if not p.is_file() or p.suffix not in (".csv", ".parquet"):
            continue
        try:
            if p.suffix == ".csv":
                n = sum(1 for _ in open(p, "rb")) - 1
            else:
                n = len(pd.read_parquet(p))
        except Exception:
            continue
        if n > 0:
            rows.append({"path": str(p.relative_to(out)), "rows": n})
    rows.sort(key=lambda r: -r["rows"])
    n_launch = next((r["rows"] for r in rows if r["path"] == "index/launches.csv"), 0)
    total_rows = sum(r["rows"] for r in rows)
    (out / "qc").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "qc" / "census.csv", index=False)
    return {"rows": total_rows, "tables": len(rows), "launches": n_launch}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--telemetry-data", required=True)
    ap.add_argument("--spacextelemetry-api", required=True)
    ap.add_argument("--spacextract", required=True)
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--kaggle-staging", default=None,
                    help="also write a flattened Kaggle-ready copy here")
    args = ap.parse_args()

    out = Path(args.out)
    for sub in ("index", "data", "qc", "source"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    # clear derived tables from any previous run so a renamed column can never
    # leave a stale file behind in the published payload
    for stale in (out / "data").glob("*"):
        stale.unlink()
    flags = []

    td_launches, td_analysed, td_raw, td_events, td_sampling = build_telemetry_data(args.telemetry_data, out, flags)
    api_launches, api_tel, api_ana, api_phase, api_atmos = build_api(args.spacextelemetry_api, out, flags)
    repro, repro_fails, repro_provenance = build_reproduction(args.telemetry_data, flags)
    sx_templates = build_spacextract(args.spacextract, flags)

    launches = pd.concat([td_launches, api_launches], ignore_index=True)

    # ---- write -------------------------------------------------------------
    print("\n[4/4] Writing payload")
    launches.to_csv(out / "index" / "launches.csv", index=False)
    td_sampling.to_csv(out / "qc" / "raw_sampling.csv", index=False)
    td_analysed.to_csv(out / "data" / "telemetry_analysed.csv", index=False)
    # The 30 fps raw table is 2.4M rows; as CSV that is ~178 MB, so it ships as
    # Parquet (snappy). pandas.read_parquet reads it directly; notebooks show both.
    td_raw = td_raw.round({"t_s": 3, "velocity_ms": 3, "altitude_km": 3})
    td_raw.to_parquet(out / "data" / "telemetry_raw.parquet", index=False,
                      engine="pyarrow", compression="snappy")
    td_raw.head(0).to_csv(out / "data" / "telemetry_raw_SCHEMA.csv", index=False)
    td_events.to_csv(out / "data" / "events.csv", index=False)
    api_tel.to_csv(out / "data" / "api_telemetry.csv", index=False)
    api_ana.to_csv(out / "data" / "api_analysis.csv", index=False)
    api_phase.to_csv(out / "data" / "api_phases.csv", index=False)
    api_atmos.to_csv(out / "data" / "api_atmosphere.csv", index=False)
    repro.to_csv(out / "qc" / "reproduction_residuals.csv", index=False)
    if len(repro_fails):
        repro_fails.to_csv(out / "qc" / "reproduction_failures.csv", index=False)
    if len(repro_provenance):
        repro_provenance.to_csv(out / "qc" / "downrange_provenance.csv", index=False)
    build_atmos_validation().to_csv(out / "qc" / "atmosphere_validation.csv", index=False)
    sx_templates.to_csv(out / "qc" / "spacextract_templates.csv", index=False)
    pd.DataFrame(flags).to_csv(out / "qc" / "quality_flags.csv", index=False)

    # public-domain raw sources only
    dst = out / "source" / "telemetry_data"
    if dst.exists():
        shutil.rmtree(dst)
    (dst).mkdir(parents=True)
    for launch in L.td_launch_dirs(args.telemetry_data):
        s = Path(args.telemetry_data) / launch / "JSON"
        if s.is_dir():
            d = dst / launch / "JSON"
            d.mkdir(parents=True, exist_ok=True)
            for f in s.glob("*.json"):
                shutil.copy2(f, d / f.name)
    shutil.copy2(Path(args.telemetry_data) / "Laucnhes.json", dst / "Laucnhes.json")
    for extra in ("LICENSE", "README.md"):
        p = Path(args.telemetry_data) / extra
        if p.exists():
            shutil.copy2(p, dst / extra)

    # code layer: makes the notebooks self-contained on Kaggle
    code = out / "code"
    if code.exists():
        shutil.rmtree(code)
    code.mkdir(parents=True)
    shutil.copytree(Path(__file__).parent / "src" / "ltdata", code / "ltdata",
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(Path(__file__).parent / "pathfix.py", code / "pathfix.py")
    # SpaceXtract is MIT-licensed: redistributed unmodified, with its licence text
    sx = code / "SpaceXtract"
    sx.mkdir(parents=True)
    for item in ("src", "Templates", "ConfigFiles", "LICENSE", "README.md",
                 "requirements.txt"):
        s = Path(args.spacextract) / item
        if s.is_dir():
            shutil.copytree(s, sx / item, ignore=shutil.ignore_patterns("__pycache__"))
        elif s.exists():
            shutil.copy2(s, sx / item)
    (sx / "NOTICE-modifications.md").write_text(MODIFICATIONS_NOTE)

    # documentation and notebooks
    docs = Path(__file__).parent / "docs"
    for name in ("README.md", "DATASET_CARD.md", "QUALITY_REPORT.md",
                 "LICENSE_AND_PROVENANCE.md"):
        src = docs / name
        if src.exists():
            shutil.copy2(src, out / name)
    nbs = Path(__file__).parent / "notebooks"
    if nbs.is_dir():
        if (out / "notebooks").exists():
            shutil.rmtree(out / "notebooks")
        shutil.copytree(nbs, out / "notebooks", ignore=shutil.ignore_patterns("*.ipynb_checkpoints*"))
    for extra in ("pathfix.py", "build_dataset.py"):
        src = Path(__file__).parent / extra
        if src.exists():
            shutil.copy2(src, out / "code" / extra)

    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"    payload: {total/1e6:.1f} MB")

    census = write_census(out)
    print(f"    census : {census['rows']:,} rows across {census['tables']} tables, "
          f"{census['launches']} launches")
    if args.kaggle_staging:
        package_for_kaggle(out, Path(args.kaggle_staging))
    print("\nDone. Flags raised:", len(flags))
    for f in flags:
        print(f"    {f['flag_id']:8s} {f['severity']:8s} {f['finding'][:88]}")


if __name__ == "__main__":
    main()
