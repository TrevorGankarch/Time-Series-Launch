# Time Series Launch Telemetry

Rocket-launch telemetry for time-series research, assembled and audited from three
upstream GitHub repositories. **55 launches, 2,426,083 rows, 17 documented quality
findings — 2 of them critical.**

What distinguishes this dataset is not the rows, it is the audit. Every claim in
this README is produced by code in the notebooks, not copied from upstream
documentation — and where upstream documentation is wrong, this dataset says so
and ships the evidence.

| | |
|---|---|
| **Launches** | 55 (48 + 7; the two sources cover disjoint flights) |
| **Rows** | 2,426,083 |
| **Sampling** | ~30 fps raw (2,388,551 rows) + 1 Hz derived (23,378 rows) |
| **Channels** | velocity, altitude, vertical/horizontal velocity, acceleration, downrange, flight-path angle, dynamic pressure |
| **Extras** | 690 hand-marked flight events, 371 broadcast captions, atmospheric profiles |
| **Licence** | public domain for the bulk; one source is unlicensed — see `LICENSE_AND_PROVENANCE.md` |

## Quick start

```python
import pandas as pd

an   = pd.read_csv("data/telemetry_analysed.csv")    # 1 Hz derived, 46 launches
raw  = pd.read_parquet("data/telemetry_raw.parquet") # ~30 fps webcast, 102 series
idx  = pd.read_csv("index/launches.csv")             # what exists, and what is wrong with it
flags = pd.read_csv("qc/quality_flags.csv")          # 17 findings, with evidence

# always start here
print(flags[flags.severity.isin(["critical", "high"])][["flag_id", "finding"]])
```

A model-ready tensor ships at `model_array.npz` (`X`, `mask`, `launches`,
`channels`) — every launch resampled onto a common 1 Hz grid with an explicit
validity mask.

## Layout

```
index/launches.csv                 one row per launch: coverage, licence, known defects
data/telemetry_analysed.csv        1 Hz derived channels (public domain)
data/telemetry_raw.parquet         ~30 fps webcast telemetry (Parquet; 13 MB vs 178 MB as CSV)
data/telemetry_raw_SCHEMA.csv      column list for the Parquet table
data/events.csv                    hand-marked flight events
data/api_telemetry.csv             source-2 telemetry, raw values + unit-corrected
data/api_analysis.csv              source-2 derived series  (2 launches: DO NOT USE, Q-API-03)
data/api_phases.csv                broadcast caption timeline
data/api_atmosphere.csv            temperature / pressure / density / speed of sound
qc/quality_flags.csv               the 17 findings
qc/reproduction_residuals.csv      can the published analysis be re-derived? 414 results
qc/reproduction_failures.csv       4 raw series that cannot be analysed at all
qc/downrange_provenance.csv        6 launches whose published data contradicts its generator
qc/raw_sampling.csv                per-series effective frame rate
qc/atmosphere_validation.csv       COESA-1976 model vs the published standard table
qc/spacextract_templates.csv       OCR template health
source/telemetry_data/             public-domain raw JSON, unmodified
code/ltdata/                       loaders, COESA model, patched analysis pipeline
code/SpaceXtract/                  MIT-licensed upstream, unmodified
notebooks/                         three notebooks, one per source
```

## The three sources

| # | Repository | Licence | What it is |
|---|---|---|---|
| 1 | [`shahar603/Telemetry-Data`](https://github.com/shahar603/Telemetry-Data) | **Public domain** (Unlicense) | 48 launches, 30 fps webcast telemetry + 1 Hz derived |
| 2 | [`R4yGM/SpaceXTelemetry-Api`](https://github.com/R4yGM/SpaceXTelemetry-Api) | **None** | 7 launches + a broadcast caption track no one else has |
| 3 | [`shahar603/SpaceXtract`](https://github.com/shahar603/SpaceXtract) | **MIT** | the OCR + analysis tool that produced source 1 |

## What the audit found

Full detail in `QUALITY_REPORT.md`. The ones that would have silently corrupted an
experiment:

**Q-TD-06 (critical) — the published derived data contradicts the code that
supposedly produced it.** `find_angle_graph()` computes `asin(vertical / velocity)`,
which bounds the flight-path angle to ±90°, so `cos(angle) ≥ 0`, so the downrange
integral it feeds **cannot decrease**. Six launches' published `analysed.json`
files do exactly that — NROL-76 peaks at 76 km and ends at −6 km. Those files were
not produced by the script shipped alongside them.

**Q-API-03 (critical) — derived files were copied between launches.** Four
`analysis.json` files are byte-identical across two flights each. Matching each
shared table against its own flight's telemetry apogee identifies the owners
(DM-2 at 202 km, Starlink-8 at 219 km) and therefore the contaminated launches:
**Starlink-7 and GPS III SV03 carry another flight's derived data.**

**Q-API-01 (high) — the speed column is in km/h, not m/s.** Reported maxima are
~27,000. Earth's escape velocity at the surface is 11,186 m/s, so read as m/s every
one of those would be a solar-escape trajectory. Read as km/h they become 7,503 m/s
(DM-2, textbook LEO) and 9,960 m/s (ANASIS-II, GTO). Three independent
confirmations: SpaceXtract's source divides the webcast readout by 3.6; the
converted values agree with source 1 to **3.1%** on peak speed; and the downrange
integral is within a factor of 2 under km/h versus 5–7 under m/s.

**Q-TD-05 (high) — the "30 fps" layer is not uniformly sampled.** The modal
inter-sample interval is 1/30 s in 98 of 102 series, so the capture rate is real —
but the *effective* rate averages 22.2 fps and 64 of 102 series lose frames to OCR
drops. Worst is 0.42 effective fps. Resample or mask.

**Q-API-07 (high) — `phase.json` ships in two incompatible schemas.** Five launches
use `time`/`phase` with mission-elapsed times; Starlink-6 and GPS III SV03 use
`TIME`/`PHASE` with **countdown** times (`"T-00:00:03"` = three seconds before
liftoff). GPS III SV03 mixes both in one file. A loader assuming one schema emits
108 all-null rows and silently discards those flights' pre-launch timeline.

**Q-SX-03 (high) — stage detection can never report stage 2.**
`Templates/dm-1/1080p/stage1.png` has a maximum pixel value of 2, so it is all-zero
after the threshold `BaseExtract` hard-codes, and `TM_CCOEFF_NORMED` against an
all-zero template degenerates to 1.0 everywhere. `index(max(scores))` therefore
always returns stage 1, `check_stage_switch()` never fires, and the `.meta`
stage-boundary file is never written. This is the root cause of source 1's own
README warning that the combined raw file "contains the telemetry of both stages".

## Reproducibility

Source 1's published `analysed.json` is re-derived from its own raw telemetry in
notebook 03, for all 46 launches:

| channel | median relative difference | worst launch |
|---|---|---|
| velocity | <0.0001% | 0.017% |
| altitude | 0.003% | 0.264% |
| flight-path angle | 0.046% | 1.461% |
| downrange | 0.021% | see Q-TD-06 |
| acceleration | 0.137% | 5.97% |
| dynamic pressure | 0.656% | 4.05% |

Acceleration and dynamic pressure are the noisiest because both are second
derivatives of OCR'd positions; dynamic pressure additionally depends on the
atmosphere model.

`analyse_raw_telemetry.py` cannot run as shipped — it imports `skaero`, which is
gone from PyPI and from the repositories that hosted it. `ltdata/coesa.py` replaces
it with a COESA-1976 implementation validated against the published standard table
(all eight layer base pressures to <0.032%; sea-level density 1.225 kg/m³).

Two upstream bugs are patched, with the full change list in
`code/ltdata/spacextract_analysis.py`. The significant one: `find_angle_graph`
seeds the flight-path angle with `angle[-1]`, which raises `IndexError` when the
first resampled velocity is 0 — true at T+0 for most launches. Without that patch
only 17 of 46 launches are reproducible.

Notebook 03 also runs the OCR pipeline end to end on frames synthesised from the
repository's own templates at its own config geometry: **220/220 fields extracted
correctly**, including all three numeric fields simultaneously.

## Citing

Cite the three upstream repositories as the source of the measurements, and this
dataset for the harmonisation and audit. `LICENSE_AND_PROVENANCE.md` gives the
per-source terms — **source 2 has no licence**, so read it before redistributing.

## Known limitations

- The two sources cover **disjoint flights**; they cannot be differenced
  flight-by-flight. Notebook 02's cross-source check validates the unit correction,
  nothing more. Do not cite it as cross-validation.
- Source 1 spans 2013–2019 missions; source 2 is 2020. Mission mixes differ, which
  is why apogee distributions disagree by 31% while peak speeds agree to 3%.
- `downrange_km` is unreliable for the six Q-TD-06 launches.
- The caption track has no liftoff caption for DM-2 (Q-API-06).
- Four raw series cannot be analysed at all (degenerate stage files); their launches
  survive on their other raw series.
