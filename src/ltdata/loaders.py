"""Loaders for the three upstream sources.

Every loader returns plain pandas objects plus an inventory of what was found,
so that the notebooks can show their work and the quality report can be derived
rather than asserted.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Telemetry-Data (shahar603) — public domain
# ---------------------------------------------------------------------------

# directories in Telemetry-Data that are not launches
TD_NON_LAUNCH = {"rocket_recovery_energy"}

# analysed.json / raw.json column -> canonical channel name + SI unit
TD_ANALYSED_COLUMNS = {
    "time": ("t_s", "s"),
    "velocity": ("velocity_ms", "m/s"),
    "altitude": ("altitude_km", "km"),
    "velocity_y": ("vertical_velocity_ms", "m/s"),
    "velocity_x": ("horizontal_velocity_ms", "m/s"),
    "acceleration": ("acceleration_ms2", "m/s^2"),
    "downrange_distance": ("downrange_km", "km"),
    "angle": ("flight_path_angle_deg", "deg"),
    "q": ("dynamic_pressure_pa", "Pa"),
}

TD_EVENT_KEYS = ["maxq", "throttle_down_start", "throttle_down_end", "meco",
                 "boostback_start", "boostback_end", "apogee", "entry_start",
                 "entry_end", "landing_start", "landing_end",
                 "ses1", "seco1", "ses2", "seco2"]


def _read_columnar_json(path):
    """Read a Telemetry-Data ``JSON/`` file (one object whose values are arrays)."""
    with open(path) as fh:
        d = json.load(fh)
    if isinstance(d, list):  # defensive: some files are row lists
        return pd.DataFrame(d)
    n = max(len(v) for v in d.values())
    return pd.DataFrame({k: list(v) + [np.nan] * (n - len(v)) for k, v in d.items()})


def _read_jsonl(path):
    return pd.DataFrame([json.loads(line) for line in open(path) if line.strip()])


def td_launch_dirs(repo: str):
    """Every directory that holds a launch, plus the odd ones that need special handling."""
    out = []
    for name in sorted(os.listdir(repo)):
        p = os.path.join(repo, name)
        if not os.path.isdir(p) or name == ".git" or name in TD_NON_LAUNCH:
            continue
        out.append(name)
    return out


def td_index(repo: str) -> pd.DataFrame:
    """Parse Laucnhes.json (note the upstream typo in the filename)."""
    cand = [p for p in (repo / Path("Laucnhes.json"), repo / Path("Launches.json")) if Path(p).exists()]
    if not cand:
        return pd.DataFrame(columns=["mission_name", "flight_number", "analysed_stage"])
    with open(cand[0]) as fh:
        data = json.load(fh)
    df = pd.DataFrame([{
        "mission_name": d.get("mission_name"),
        "flight_number": d.get("flight_number"),
        "analysed_stage": d.get("analysed_stage"),
    } for d in data])
    return df


def td_load_launch(repo: str, launch: str) -> dict:
    """
    Load one Telemetry-Data launch.

    Returns a dict with keys:
      analysed   DataFrame (1 Hz derived channels) or None
      raw        dict of stage -> DataFrame (30 fps webcast telemetry)
      events     dict of event -> seconds or None
      stages     dict of stage -> [t_start]
      files      list of files actually read
    """
    jdir = Path(repo) / launch / "JSON"
    out = {"analysed": None, "raw": {}, "events": {}, "stages": {}, "files": []}
    if not jdir.is_dir():
        return out

    for f in sorted(os.listdir(jdir)):
        out["files"].append(f)

    ap = jdir / "analysed.json"
    if ap.exists():
        df = _read_columnar_json(ap)
        ren = {k: v[0] for k, v in TD_ANALYSED_COLUMNS.items() if k in df.columns}
        out["analysed"] = df.rename(columns=ren)

    # raw series: "<anything> raw.json", "stage1 raw.json", "stage2 raw.json", or a
    # bare "<Launch>.json" / "a.json" when upstream didn't follow its own convention
    for f in sorted(os.listdir(jdir)):
        if not f.endswith(".json"):
            continue
        low = f.lower()
        if low in ("analysed.json", "analysed2.json", "events.json", "stages.json", "launch.json"):
            continue
        if low.endswith("raw.json"):
            if "stage1" in low:
                stage = 1
            elif "stage2" in low:
                stage = 2
            else:
                stage = 0  # combined / stage not stated in the filename
        else:
            stage = 0
        try:
            df = _read_columnar_json(jdir / f)
        except (json.JSONDecodeError, ValueError):
            continue
        if "time" not in df.columns:
            continue
        key = (stage, f)
        out["raw"][key] = df

    ep = jdir / "events.json"
    if ep.exists():
        with open(ep) as fh:
            ev = json.load(fh)
        out["events"] = {k: ev.get(k) for k in TD_EVENT_KEYS}
        for k, v in ev.items():  # keep any non-standard events too
            out["events"].setdefault(k, v)

    sp = jdir / "stages.json"
    if sp.exists():
        with open(sp) as fh:
            out["stages"] = json.load(fh)

    return out


# ---------------------------------------------------------------------------
# SpaceXTelemetry-Api (R4yGM) — NO LICENSE upstream; values are fetched, not
# redistributed. Schemas vary per launch; nothing here can assume a header.
# ---------------------------------------------------------------------------

API_LAUNCH_DIRS = ["starlink/starlink-5", "starlink/starlink-6", "starlink/starlink-7",
                   "starlink/starlink-8", "anasis/anasis-ii", "crew-dragon/dm-2",
                   "gps/gps-iii-sv03"]

# the api stores speed/velocity in km/h (see QUALITY_REPORT.md Q-API-01)
API_SPEED_IS_KMH = True

API_CHANNEL_MAP = {
    "telemetry": [("time", "t_raw"), ("altitude", "altitude_raw"), ("speed", "speed_raw")],
    "analysis": [("time", "t_s"), ("downrange", "downrange_raw"),
                 ("horizontal_velocity", "horizontal_velocity_raw"),
                 ("vertical_velocity", "vertical_velocity_raw"),
                 ("altitude", "altitude_raw")],
    "acceleration": [("time", "t_s"), ("acceleration", "acceleration_raw")],
    "downrange": [("time", "t_s"), ("downrange", "downrange_raw")],
    "horizontal_speed": [("time", "t_s"), ("speed", "horizontal_speed_raw")],
    "vertical_speed": [("time", "t_s"), ("speed", "vertical_speed_raw")],
    "temperature": [("time", "t_s"), ("temperature", "temperature_raw"), ("altitude", "altitude_raw")],
    "pressure": [("time", "t_s"), ("pressure", "pressure_raw"), ("altitude", "altitude_raw")],
    "density": [("time", "t_s"), ("density", "density_raw"), ("altitude", "altitude_raw")],
    "speed_of_sound": [("time", "t_s"), ("speed_of_sound", "speed_of_sound_raw"), ("altitude", "altitude_raw")],
    "phase": [("time", "t_raw"), ("phase", "phase")],
}


def _hhmmss_to_s(v):
    """
    Convert a SpaceXTelemetry-Api timestamp to mission-elapsed seconds.

    Two incompatible conventions appear across launches (see Q-API-07):
      "00:09:49"     mission elapsed time
      "T-00:00:03"   countdown, i.e. 3 s BEFORE liftoff -> -3.0
      "T+00:09:49"   explicit mission elapsed time
    Bare numbers and 'mm:ss' are also accepted.
    """
    if v is None:
        return np.nan
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    s = str(v).strip().upper()
    if not s:
        return np.nan
    sign = 1.0
    if s.startswith("T"):
        s = s[1:]
        if s.startswith("-"):
            sign = -1.0
            s = s[1:]
        elif s.startswith("+"):
            s = s[1:]
    parts = s.split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return np.nan
    if len(nums) == 3:
        return sign * (nums[0] * 3600 + nums[1] * 60 + nums[2])
    if len(nums) == 2:
        return sign * (nums[0] * 60 + nums[1])
    return sign * nums[0]


def _api_read(path: Path) -> pd.DataFrame:
    """Read an api file as a DataFrame, coping with header/no-header CSVs, JSON
    lists of string-or-number dicts, and inconsistent key casing: starlink-6 and
    gps-iii-sv03 use TIME/PHASE where every other launch uses time/phase, so keys
    are lower-cased here (see Q-API-07)."""
    def normalise(df):
        """Lower-case keys, then coalesce columns that collide as a result. A
        single file can mix both key casings (gps-iii-sv03's phase.json does), in
        which case pandas yields duplicate columns whose non-null values must be
        merged rather than chosen arbitrarily."""
        df.columns = [str(c).strip().lower() for c in df.columns]
        if df.columns.duplicated().any():
            merged = {}
            for name in pd.unique(df.columns):
                cols = df[name]
                merged[name] = cols if isinstance(cols, pd.Series) \
                    else cols.bfill(axis=1).iloc[:, 0]
            df = pd.DataFrame(merged, index=df.index)
        return df

    if path.suffix == ".json":
        with open(path) as fh:
            d = json.load(fh)
        if isinstance(d, dict):
            d = d.get("telemetry") or [d]
        return normalise(pd.DataFrame(d))
    text = path.read_text().strip().splitlines()
    if not text:
        return pd.DataFrame()
    has_header = not re.match(r"^[\d.]+[,.\d:\s\-eE]*$", text[0])
    names = API_CHANNEL_MAP.get(path.stem)
    if has_header:
        return normalise(pd.read_csv(path, dtype=str))
    df = pd.read_csv(path, header=None, dtype=str)
    if names and df.shape[1] == len(names):
        df.columns = [n[1] for n in names]
    else:
        df.columns = [f"col{i}" for i in range(df.shape[1])]
    return df


def api_load_launch(repo: str, rel: str) -> dict:
    """Load one SpaceXTelemetry-Api launch. Returns {series_name: DataFrame}."""
    ap = Path(repo) / rel / "api"
    out = {}
    if not ap.is_dir():
        return out
    for path in sorted(ap.glob("*.json")):
        stem = path.stem
        if stem in ("latest", "latest_analysis", "raw_phase"):
            continue
        if stem not in API_CHANNEL_MAP:
            continue
        try:
            df = _api_read(path)
        except Exception:
            continue
        if df.empty:
            continue
        out[stem] = df
    return out


def api_normalise(series_name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Apply the documented channel map and unit conversion; keep raw values."""
    mapping = API_CHANNEL_MAP.get(series_name, [])
    ren = {src: dst for src, dst in mapping if src in df.columns}
    out = df.rename(columns=ren).copy()

    tcol = "t_raw" if "t_raw" in out.columns else ("t_s" if "t_s" in out.columns else None)
    if tcol:
        out["t_s"] = out[tcol].map(_hhmmss_to_s)
        if tcol != "t_s":
            out = out.drop(columns=[tcol])

    for col in list(out.columns):
        if col == "phase":
            out[col] = out[col].astype(str).str.strip()
            continue
        if col == "t_s":
            continue
        out[col] = pd.to_numeric(out[col], errors="coerce")

    # SI conversion. Speeds/velocities in the api are km/h (QUALITY_REPORT Q-API-01).
    if API_SPEED_IS_KMH:
        for col in out.columns:
            if col.endswith("_raw") and any(k in col for k in
                                            ("speed", "velocity")):
                si = col[: -len("_raw")] + "_ms"
                out[si] = out[col] / 3.6
    for col in out.columns:
        if col == "downrange_raw":
            out["downrange_km"] = out[col]  # already km; alias for the harmonised schema
    return out


# ---------------------------------------------------------------------------
# SpaceXtract (shahar603) — MIT. Code, not data; nothing to load here.
# ---------------------------------------------------------------------------

def sx_templates(root: str) -> pd.DataFrame:
    """Inventory the OCR template images shipped with SpaceXtract."""
    rows = []
    for p in sorted(Path(root).rglob("*")):
        if p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        rows.append({"path": str(p.relative_to(root)), "set": p.parent.name,
                     "name": p.stem, "ext": p.suffix.lower(), "bytes": p.stat().st_size})
    return pd.DataFrame(rows)


def sx_configs(root: str) -> pd.DataFrame:
    """Inventory the OCR config files and report whether their template paths resolve."""
    rows = []
    for p in sorted(Path(root).rglob("*.json")):
        cfg = json.loads(p.read_text())
        missing = []
        for key, spec in cfg.items():
            for tp in (spec[1] if len(spec) > 1 else []):
                # config paths are Windows-style and relative to src/SpaceXtract
                cand = [p.parent / tp, p.parent / ".." / tp.replace("\\", "/"),
                        Path(str(p).replace("ConfigFiles", "Templates"))]
                resolved = False
                for base in (p.parent, p.parent.parent, p.parent / ".."):
                    if (base / tp.replace("\\", "/")).exists():
                        resolved = True
                        break
                if not resolved:
                    missing.append(f"{key}:{tp}")
        rows.append({"config": str(p), "fields": len(cfg),
                     "field_names": "|".join(cfg.keys()),
                     "missing_template_paths": len(missing),
                     "example_missing": missing[0] if missing else ""})
    return pd.DataFrame(rows)
