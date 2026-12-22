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
import json, os, sys, types, warnings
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

# SpaceXtract is vendored unmodified (MIT); its package root must be importable
sys.path.insert(0, str(CTX.code()))       # makes `import ltdata` work
SX = CTX.spacextract()
sys.path.insert(0, str(SX / "src"))

# `SpaceXtract/__init__.py` imports extract_video, which imports streamlink to
# download YouTube VODs. This notebook never downloads anything -- it synthesises
# frames from the repository's own templates -- so streamlink is only needed to
# exist. Stubbing it keeps the kernel offline and reproducible instead of
# pulling a media-stack dependency in to satisfy an import.
try:
    import streamlink  # noqa: F401
except ImportError:
    _stub = types.ModuleType("streamlink")
    def _no_stream(*a, **k):
        raise NotImplementedError(
            "streamlink is stubbed: this notebook reads synthesised frames, not video")
    _stub.streamlink = _no_stream
    sys.modules["streamlink"] = _stub
    print("streamlink stubbed (only needed by SpaceXtract's package __init__)")

from SpaceXtract import general_extract  # noqa: E402
import cv2                                # noqa: E402
from ltdata import coesa, spacextract_analysis as A   # noqa: E402

# %% [markdown]
# ## 03 · SpaceXtract — `shahar603/SpaceXtract`
#
# The tool that produced Telemetry-Data: OpenCV template-matching OCR over the
# webcast overlay, plus the analysis script that turns 30 fps raw telemetry into
# the 1 Hz derived series. MIT licensed, vendored unmodified under `code/SpaceXtract/`.
#
# Three parts:
#
# * **A — the OCR pipeline runs.** Frames are synthesised from the repository's own
#   template images at the exact geometry its own config file specifies, then fed
#   through `RelativeExtract.extract_number()`. Fully offline, deterministic, and
#   it exercises the real code path.
# * **B — the analysis pipeline reproduces the published results.** Re-derive every
#   `analysed.json` from its raw telemetry and report residuals.
# * **C — what does not work**, with the causal chain.
#
# `analyse_raw_telemetry.py` cannot run as shipped: it imports `skaero`, which is
# gone from PyPI and from the GitHub repositories that hosted it. `ltdata.coesa`
# replaces it with a COESA-1976 implementation validated against the published
# standard table.

# %%
print("template / config inventory")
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
      "stage1.png and kmh.png at both 1080p and 720p")

# %% [markdown]
# ### Config files: one of the three shipped configs is unusable

# %%
cfgs = []
for p in sorted((SX / "ConfigFiles").rglob("*.json")):
    cfg = json.loads(p.read_text())
    missing = sum(1 for k, v in cfg.items() for tp in v[1]
                  if not (SX / tp.replace("\\", "/").replace("../", "")).exists())
    cfgs.append({"config": str(p.relative_to(SX / "ConfigFiles")), "fields": len(cfg),
                 "unresolvable_template_paths": missing})
cfgs = pd.DataFrame(cfgs)
print(cfgs.to_string(index=False))
check("new_spacex.json resolves every template",
      cfgs.set_index("config").loc["spacex/new_spacex.json", "unresolvable_template_paths"] == 0)
check("spacex_static.json is broken as shipped (Q-SX-02)",
      cfgs.set_index("config").loc["spacex/spacex_static.json", "unresolvable_template_paths"] > 0,
      "points at Templates\\1080\\ which does not exist in the repository")

# %% [markdown]
# # Part A — the OCR pipeline, run and scored
#
# `ConfigFiles/spacex/new_spacex.json` is a `RelativeExtract` config: every field's
# region of interest is expressed as an offset from an anchor image. Per the
# upstream README (and `relative_to_abs()`), only the ROI's **top-left** is offset
# by the anchor's top-left, so the ROI's size is the config's own span.
#
# Frames are built by pasting the repository's digit templates into those ROIs at
# native pixel scale — exactly what the 1080p webcast produces.

# %%
CFG = json.loads((SX / "ConfigFiles/spacex/new_spacex.json").read_text())
H, W = 1080, 1920

def resolve(p):
    return str(SX / p.replace("\\", "/").replace("../", ""))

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
    print(f"  {n:9s} ROI {r0-l0}x{b0-t0} px, expects {CFG[n][3]} digits")

# %%
import random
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
print(f"\nsingle-field OCR accuracy: {res.ok.mean()*100:.1f}%  ({res.ok.sum()}/{len(res)})")
check("single-field OCR accuracy is 100%", res.ok.all(),
      f"{res.ok.sum()}/{len(res)}")

# %%
# all three numeric fields in one frame, as in a real webcast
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
print(f"\none session, two anchor positions: {a} then {b} (truth 12345 then 67890)")
check("RelativeExtract freezes the anchor after frame 1 (Q-SX-04)",
      a == 12345 and b != 67890,
      "the shipped driver script leaves anchor_moving=False")

# %% [markdown]
# ### Why stage detection cannot work
#
# `get_template_index()` returns `index(max(scores))`. `stage1.png` has a maximum
# pixel value of 2, so after `prepare_frame`'s threshold of 150 it is an all-zero
# array; `TM_CCOEFF_NORMED` against an all-zero template degenerates to 1.0
# everywhere, so index 0 always wins.

# %%
s = new_session()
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
print(f"\nstage 2 pasted -> template scores {[round(x, 3) for x in scores]}, "
      f"predicted stage {pred}")

check("stage1 template is degenerate (Q-SX-03)",
      s.image_dict["stage"][1][0].max() == 0,
      "max pixel value 2, so prepare_frame's threshold of 150 blanks it entirely")
check("stage detection can never report stage 2 (Q-SX-03)", pred == 1,
      "index(max(scores)) always picks the degenerate template, so the driver "
      "script's check_stage_switch() never fires and the .meta stage file is never written")

# %% [markdown]
# # Part B — the analysis pipeline reproduces the published results
#
# `ltdata.spacextract_analysis` is upstream's `analyse_raw_telemetry.py` with a
# documented patch list (module docstring). If the pipeline is correct, feeding it
# the raw telemetry must reproduce the `analysed.json` files upstream published.

# %%
atm = pd.read_csv(QC / "atmosphere_validation.csv")
print("COESA-1976 replacement for the unavailable skaero dependency:")
print(atm.round(6).to_string(index=False))
pub = atm.dropna(subset=["published_base_pressure_Pa"])
err = (pub.pressure_Pa / pub.published_base_pressure_Pa - 1).abs().max()
check("layer model reproduces every published COESA-1976 base pressure",
      err < 2e-3, f"worst deviation {err*100:.3f}%")
check("sea-level density 1.225 kg/m^3",
      abs(atm.density_kg_m3.iloc[0] - 1.225) < 5e-4)

# %%
res = pd.read_csv(QC / "reproduction_residuals.csv")
piv = res.pivot_table(index="launch", columns="channel", values="median_rel_diff_pct")
order = ["velocity", "altitude", "velocity_y", "velocity_x", "acceleration",
         "downrange_distance", "angle", "q"]
piv = piv[[c for c in order if c in piv]]

print(f"launches reproduced: {res.launch.nunique()}   "
      f"channel-results: {len(res)}")
print("\nmedian relative difference vs the published analysed.json (%):")
print(piv.describe().loc[["mean", "50%", "max"]].round(4).to_string())

check("every launch with an analysed series reproduces",
      res.launch.nunique() == 46, f"{res.launch.nunique()}/46")
check("velocity reproduced to <0.1% median", piv.velocity.max() < 0.1,
      f"worst launch {piv.velocity.max():.4f}%")
check("altitude reproduced to <1% median", piv.altitude.max() < 1.0,
      f"worst launch {piv.altitude.max():.4f}%")
check("dynamic pressure reproduced to <5% median", piv.q.max() < 5.0,
      f"worst launch {piv.q.max():.4f}%  (COESA substitution + acceleration noise)")

# %%
worst = piv.velocity.idxmax(); best = piv.velocity.idxmin()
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
fig.tight_layout(); plt.show()

# %% [markdown]
# ### A provenance contradiction
#
# Upstream `find_angle_graph()` computes `asin(vertical_velocity / velocity)`. That
# bounds the flight-path angle to ±90°, so `cos(angle) >= 0`, so the downrange
# integral it feeds **cannot decrease**. Some published `analysed.json` files
# disagree with their own generator.

# %%
prov = (pd.read_csv(QC / "downrange_provenance.csv")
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
print("\nConsequence: the published derived data predates, or came from a different")
print("version of, the script in the SpaceXtract repository. Treat downrange_km as")
print("unreliable for these 6 launches; the other 40 are unaffected.")

# %% [markdown]
# ## Part C — what does not work, and why
#
# Four raw series cannot be analysed at all. These are degenerate stage files, and
# the launch is not lost because its other raw files still reproduce.

# %%
fails = pd.read_csv(QC / "reproduction_failures.csv") if (QC / "reproduction_failures.csv").exists() else pd.DataFrame()
print(f"{len(fails)} raw series not analysable:")
print(fails.to_string(index=False) if len(fails) else "none")
check("failures are isolated to individual stage files, not whole launches",
      len(fails) == 4 and fails.launch.nunique() == 4,
      "4 degenerate stage files across 4 launches; each of those launches still "
      "reproduces from its other raw file, so no launch is lost")
check("every affected launch still reproduces",
      len(fails) == 0 or set(fails.launch) < set(res.launch),
      "the launch survives on its other raw series")

# %% [markdown]
# ### Reproducing the upstream bug we had to patch
#
# Upstream `find_angle_graph` seeds the flight-path angle with `angle[-1]`. When
# the first resampled velocity is exactly 0 — true at T+0 for most launches — that
# indexes an empty list and raises `IndexError`.

# %%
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
print(f"\n{len(blocked)} of {an_all.launch.nunique()} launches start at velocity 0, "
      f"so upstream's find_angle_graph would abort on them")
check("the patch is what makes most launches reproducible",
      len(blocked) > an_all.launch.nunique() // 2,
      f"{len(blocked)} launches would be lost without it")

# %% [markdown]
# ## Summary

# %%
summary('Notebook 03 — SpaceXtract', artifact='audit_results_03_spacextract.csv')
# (artifact name is the kernel output file)
