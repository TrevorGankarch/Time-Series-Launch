# Time Series Launch Telemetry

![checks](https://github.com/TrevorGankarch/Time-Series-Launch/actions/workflows/ci.yml/badge.svg)

**55 launches. 2,426,083 rows. 17 documented data-quality findings, 2 of them
critical — each with a test that reproduces it.**

Rocket-launch telemetry harmonised from three upstream GitHub repositories, plus
the audit that came with it. The audit turned out to be the interesting part.

**Data:** [kaggle.com/datasets/trevoragankarch/time-series-launch-telemetry](https://www.kaggle.com/datasets/trevoragankarch/time-series-launch-telemetry)
**Run it on Kaggle, no setup:** [1 · Telemetry-Data](https://www.kaggle.com/code/trevoragankarch/time-series-launch-telemetry-1-telemetry-data) ·
[2 · SpaceXTelemetry-Api](https://www.kaggle.com/code/trevoragankarch/time-series-launch-telemetry-2-spacextelemetry-api) ·
[3 · The OCR pipeline](https://www.kaggle.com/code/trevoragankarch/time-series-launch-telemetry-3-ocr-pipeline)
**This repo:** the code, the notebooks and the evidence. The payload is not committed — see [Running it](#running-it).

All three notebooks run on Kaggle against the attached dataset and emit their
checks table as a downloadable output — currently **64/64 checks passing** on
Kaggle's own servers, not just locally.

---

## What the audit found, in one picture

![Ground track of all 46 analysed launches, animated](docs/figures/ground_track.gif)

Every analysed launch plotted as altitude against downrange. The six in red are
the critical finding: their published `downrange_km` decreases, which the shipped
analysis code cannot produce. Regenerate with `python animate_launch.py`.

## Basic results

Counts below are emitted by the builder into `dataset/qc/census.csv`, not typed
in by hand — `python check_readme.py` fails if this table and the payload ever
disagree.

### The payload

| | |
|---|---|
| Launches catalogued | **55** |
| Launches with a re-derivable analysed series | **46** |
| Rows, all shipped tables | **2,426,083** across 18 tables |
| — raw 30 fps telemetry (Parquet) | 2,388,551 |
| — analysed series, 1 Hz | 23,378 |
| — source 2 telemetry / analysis / atmosphere / phases | 6,329 / 4,426 / 1,607 / 371 |
| — hand-marked flight events | 690 |
| Payload size | 79 MB unpacked, 27 MB for Kaggle |

### The findings

| severity | count | examples |
|---|---|---|
| **critical** | **2** | Q-TD-06 downrange decreases on 6 launches; Q-API-03 byte-identical `analysis.json` across different launches |
| high | 7 | speeds are km/h not m/s; raw 30 fps is not uniformly sampled (effective 22.2 fps); two incompatible `phase.json` schemas |
| medium | 7 | upstream index lists 35 launches but the repo holds 48; schema drift between launches |
| low | 1 | raw filenames violate the documented convention |

### That the code actually works

| claim | measured |
|---|---|
| Re-derive published `analysed.json` from its own raw telemetry | **46/46 launches** |
| Velocity agreement | median **<0.0001%**, worst case **0.017%** |
| Altitude agreement | median **0.003%**, worst case **0.264%** |
| Acceleration agreement | median **0.137%**, worst case **5.97%** |
| Dynamic pressure agreement | median **0.656%**, worst case **4.05%** |
| COESA-1976 atmosphere model vs the published standard table | all 8 layer base pressures within **0.032%** |
| OCR pipeline on frames synthesised from the repo's own templates | **220/220** fields |
| Notebook checks | **64/64**, in all three payload layouts and on Kaggle |

The two critical findings are argued below; the other fifteen are in
[`docs/QUALITY_REPORT.md`](docs/QUALITY_REPORT.md).

---

## The two critical findings

### 1. The published derived data contradicts the code that produced it

`analyse_raw_telemetry.py` computes the flight-path angle as:

```python
ratio = max(-1, min(vertical_velocity[i] / velocity[i], 1))
angle.append(asin(ratio))
```

`asin` returns values in [−90°, +90°]. Downrange is then integrated as
`Σ v·cos(angle)·dt`, and `cos(θ) ≥ 0` across that whole range. **The published
downrange series cannot decrease.**

Six launches' published `analysed.json` files do exactly that:

| launch | downrange peak | downrange final | decreasing steps |
|---|---|---|---|
| NROL-76 | 76.4 km | −6.2 km | 328 |
| SAOCOM 1A | 62.6 km | 1.3 km | 257 |
| SpaceX CRS-11 | 91.3 km | −6.5 km | 246 |
| SpaceX CRS-12 | 87.9 km | −6.4 km | 246 |
| X-37B OTV-5 | 75.5 km | −4.7 km | 280 |
| ZUMA | 87.6 km | −3.4 km | 266 |

All six are boost-back profiles, where the booster genuinely does fly home — so
the *data* is plausibly right and the *code* is what changed. The shipped derived
files were produced by a version of the script that is not the one in the repo.

### 2. Derived files were copied between launches

Four `analysis.json` files are byte-identical across two flights each. At most one
member of each pair can be correct, and apogee says which:

| launch | own telemetry apogee | shared analysis apogee | verdict |
|---|---|---|---|
| dm-2 | 202 km | 202 km | owner |
| starlink-7 | 224 km | 202 km | **carries DM-2's data** |
| starlink-8 | 224 km | 219 km | owner |
| gps-iii-sv03 | 170 km | 219 km | **carries Starlink-8's data** |

## The high-severity ones

**The speed column is km/h, not m/s, and nothing says so.** Earth's escape
velocity at the surface is 11,186 m/s. Read as m/s, every one of source 2's seven
launches exceeds it — ANASIS-II at 35,856 would be leaving the solar system. Read
as km/h they become 9,960 m/s (GTO) and 7,503 m/s (DM-2, textbook LEO). Three
independent confirmations, including SpaceXtract's own source dividing the webcast
readout by 3.6, and 3.1% agreement with the other source on peak speed.

**The "30 fps" layer is not uniformly sampled.** Modal inter-sample interval is
1/30 s in 98 of 102 series, so the capture rate is real — but the *effective* rate
averages 22.2 fps and 64 of 102 series lose frames to OCR dropout. Worst is 0.42
effective fps. Any model assuming uniform spacing is silently mis-sampled.

**`phase.json` ships in two incompatible schemas.** Five launches use `time`/`phase`
with mission-elapsed times; two use `TIME`/`PHASE` with *countdown* times
(`"T-00:00:03"` = three seconds before liftoff). One file mixes both internally. A
loader assuming one schema emits 108 all-null rows and quietly discards those
flights' pre-launch timeline.

**Stage detection can never report stage 2.** `Templates/dm-1/1080p/stage1.png` has
a maximum pixel value of **2**, so it is all-zero after the threshold `BaseExtract`
hard-codes at 150, and `TM_CCOEFF_NORMED` against an all-zero template degenerates
to 1.0 everywhere. `index(max(scores))` always returns stage 1. That is the root
cause of the stage mixing that Telemetry-Data's own README warns about.

[All 17 findings, with severity and evidence →](docs/QUALITY_REPORT.md)

## Reproducibility

Not asserted — measured, in the notebooks, against the payload.

| | result |
|---|---|
| Published `analysed.json` re-derived from its own raw telemetry | **46/46 launches**; velocity median <0.0001%, worst case 0.017% |
| Atmosphere model | COESA-1976, all 8 layer base pressures to **<0.032%** vs the published table |
| OCR pipeline end to end | **220/220** fields on frames synthesised from the repo's own templates |
| Notebook checks | **64 pass**, in all three layouts, and against files downloaded back from Kaggle |

Upstream's `analyse_raw_telemetry.py` cannot run as shipped: it imports `skaero`,
which is gone from PyPI. `src/ltdata/coesa.py` replaces it. A second upstream bug —
`find_angle_graph` seeding with `angle[-1]` on an empty list when the first
resampled velocity is 0 — blocks **29 of 46** launches; both patches are in
`src/ltdata/spacextract_analysis.py` with a documented change list, and the
unmodified original is preserved in `vendor/` so you can diff them.

## Layout

```
notebooks/
  01_telemetry_data.py            THE CODE — real Python, one file per notebook
  02_spacextelemetry_api.py
  03_spacextract_pipeline.py
  *.ipynb                         generated from the .py above; do not hand-edit
results/                          the notebooks executed — outputs and plots, rendered by GitHub
docs/figures/ground_track.gif     the animated finding below, regenerated by animate_launch.py
src/ltdata/
  coesa.py                        COESA-1976 atmosphere model (replaces the dead skaero)
  loaders.py                      loaders for all three sources, defects and all
  spacextract_analysis.py         vendored + patched upstream analysis pipeline
nbcells.py                        percent-format reader/writer the generator uses
make_notebooks.py                 notebooks/*.py -> notebooks/*.ipynb
pathfix.py                        finds the payload in any layout; lazy by design
build_dataset.py                  the whole pipeline, from three checkouts to a payload
run_notebooks.py                  executes the notebooks headlessly, reports pass/fail
animate_launch.py                 the animated ground track at the top of this file
check_readme.py                   holds the prose to the builder's census
verify_layouts.py                 the regression gate (see below)
kernels/                          the three notebooks as Kaggle Kernels (kernel-metadata.json each)
fetch_data.py                     pulls the payload from Kaggle
tests/
  test_coesa.py                   atmosphere model vs the published standard (standalone)
  test_repo.py                    pytest wrappers over every repo-level guarantee
.github/workflows/ci.yml          runs the non-payload checks on every push
vendor/                           unmodified upstream sources, for diffing
docs/                             dataset card, quality report, licence and provenance
```

## Checks

`pytest` runs the whole set; CI runs the parts that do not need the Kaggle payload.

| command | what it protects |
|---|---|
| `pytest` | 6 tests: atmosphere model, notebook/source sync, census agreement, kernel metadata, animation renders, no credentials in tracked files |
| `python verify_layouts.py` | 7 gates — notebooks run in every payload layout, including Kaggle's real mount shape and a read-only payload |
| `python check_readme.py` | quoted counts match `dataset/qc/census.csv` |
| `python make_notebooks.py --check` | no committed `.ipynb` has drifted from its `.py` |
| `python sync_kernels.py --check` | kernel titles still slugify to their ids |

The census check exists because the README's headline row count was hand-written
and quietly went 14,527 rows out of date. A documentation number nobody compares
to the data is a guess stated confidently.

### Kaggle Kernels

`kernels/` holds the three notebooks as publishable Kaggle Kernels, each declaring
the dataset as a `dataset_sources` entry, so they appear on the dataset's **Code**
tab and anyone can hit *Copy and Edit* and run them with zero setup. They run
offline — no internet, no GPU.

```bash
python make_notebooks.py && python sync_kernels.py     # notebooks/ -> kernels/
kaggle kernels push -p kernels/<slug>
kaggle kernels status trevoragankarch/<slug>
```

Getting these to run surfaced three bugs that every local test passed, which is
why `verify_layouts.py` grew the Kaggle-shaped gates it has today:

| what broke | why local tests missed it |
|---|---|
| setup cell mixed `Path` with `str`, so `_c / "pathfix.py"` raised `TypeError` | the string candidate is only reached when cwd isn't the payload — i.e. only on Kaggle |
| notebook 01 wrote `model_array.npz` into the dataset root | Kaggle mounts the dataset **read-only**; a writable local payload never notices |
| payload assumed to be at `/kaggle/input/<slug>` | kernels declaring datasources get `/kaggle/input/datasets/<owner>/<slug>` |
| `SpaceXtract/__init__` imports `streamlink` to download video | installed locally; the notebook never downloads video, so it is now stubbed |

Two Kaggle API constraints worth knowing: a kernel **title must slugify to its
`id`** (em-dashes and periods do not survive slugification, and a 57-character
title is rejected with a bare 400), and `kernels pull` returns the *source*
notebook, not the executed one — use `kernels output` to get artifacts back.

### The notebooks are generated — edit the `.py`

Each notebook's source of truth is a jupytext **percent-format** Python file:
markdown cells commented, code cells plain Python between `# %%` markers. That is
what you read, grep, lint and diff; the `.ipynb` is just JSON wrapping so Jupyter
and GitHub have something to render.

```bash
python make_notebooks.py           # notebooks/*.py -> notebooks/*.ipynb
python make_notebooks.py --check   # exit 1 if an .ipynb no longer matches its .py
```

Until this split the notebook code lived as string literals inside a generator,
which meant the actual code of the project was invisible in review — unreadable,
ungreppable, and only diffable as escaped text. `verify_layouts.py` runs the
`--check` as its first gate, so the two cannot drift silently.

## Running it

```bash
pip install -r requirements.txt
python fetch_data.py                  # -> ./payload  (needs Kaggle credentials)
jupyter lab notebooks/01_telemetry_data.ipynb
```

The notebooks find the payload automatically. If it is somewhere unusual, set
`LT_ROOT`. On Kaggle they need no configuration at all — `pathfix.py` knows
`/kaggle/input/time-series-launch-telemetry`.

To rebuild the payload from scratch instead of downloading it:

```bash
git clone https://github.com/shahar603/Telemetry-Data      /tmp/spx/Telemetry-Data
git clone https://github.com/R4yGM/SpaceXTelemetry-Api     /tmp/spx/SpaceXTelemetry-Api
git clone https://github.com/shahar603/SpaceXtract         /tmp/spx/SpaceXtract

python build_dataset.py \
    --telemetry-data      /tmp/spx/Telemetry-Data \
    --spacextelemetry-api /tmp/spx/SpaceXTelemetry-Api \
    --spacextract         /tmp/spx/SpaceXtract \
    --out dataset --kaggle-staging kaggle_upload
```

Three things worth knowing before you touch this:

- **`verify_layouts.py` is the regression gate**, five checks: the `.py` sources
  match the committed `.ipynb`, and the notebooks pass in four payload layouts —
  nested, flat+zip, server-extracted, and a faithful reproduction of the Kaggle
  execution context. That last one exists because a bug that only manifests on
  Kaggle is invisible to the other three: the setup cell once mixed `Path`
  objects with a bare string, so `_c / "pathfix.py"` raised `TypeError` exactly
  when only the `/kaggle/input/...` candidate existed — which is to say, always,
  on Kaggle, and never locally. `pathfix.py` is deliberately lazy so a notebook
  never pays for an archive it does not read; the flat layouts test that.
- **`dir_mode` cannot nest folders.** Kaggle's API identifies uploads by basename
  only, so the payload is flattened and deep trees ship as `.zip`. Kaggle then
  auto-extracts an uploaded zip into a folder named after the zip — so an internal
  top-level directory doubles it (`SpaceXtract/SpaceXtract/`).
- **A `KGAT_` key goes in `KAGGLE_API_TOKEN`, not `KAGGLE_KEY`.** With `KAGGLE_KEY`
  authentication succeeds and metadata calls work, but blob uploads 401.

## Sources

| Repository | Licence | Contribution |
|---|---|---|
| [shahar603/Telemetry-Data](https://github.com/shahar603/Telemetry-Data) | Public domain | 48 launches, 30 fps + 1 Hz derived |
| [R4yGM/SpaceXTelemetry-Api](https://github.com/R4yGM/SpaceXTelemetry-Api) | **None** | 7 launches + a broadcast caption track |
| [shahar603/SpaceXtract](https://github.com/shahar603/SpaceXtract) | MIT | the OCR + analysis tool behind source 1 |

This repository is MIT-licensed **for the code only**. The telemetry is not
licensed to you by anything here — one upstream publishes no licence at all, which
is why the payload is not committed to this repo. Read
[docs/LICENSE_AND_PROVENANCE.md](docs/LICENSE_AND_PROVENANCE.md) before
redistributing any of it.

"SpaceX" and mission names belong to their owners. This project is unaffiliated
and unendorsed.
