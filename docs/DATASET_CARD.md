# Dataset card

## Identification

| | |
|---|---|
| Name | Time Series Launch Telemetry |
| Content | Rocket-launch telemetry read off SpaceX launch webcasts, plus derived physical channels |
| Instances | 2,440,610 rows across 55 launches |
| Sampling | ~30 fps raw (non-uniform — see Q-TD-05) and 1 Hz derived |
| Period | Source 1: 2013–2019 missions · Source 2: 2020 missions |
| Languages | English (broadcast captions only) |
| License | Mixed — **read `LICENSE_AND_PROVENANCE.md`**. Bulk is public domain; one source has no licence |
| Table format | CSV + Parquet + NumPy `.npz` |

## Composition

### `data/telemetry_analysed.csv` — 23,378 rows, 46 launches

| column | unit | description |
|---|---|---|
| `source` | — | always `telemetry_data` |
| `launch` | — | mission name, e.g. `TESS` |
| `t_s` | s | mission elapsed time, 1 Hz grid |
| `velocity_ms` | m/s | total speed |
| `altitude_km` | km | altitude above sea level |
| `vertical_velocity_ms` | m/s | signed, positive up |
| `horizontal_velocity_ms` | m/s | unsigned magnitude |
| `acceleration_ms2` | m/s² | from smoothed velocity |
| `downrange_km` | km | **unreliable for 6 launches — Q-TD-06** |
| `flight_path_angle_deg` | deg | bounded to ±90 by construction |
| `dynamic_pressure_pa` | Pa | needs the COESA-1976 atmosphere model |

### `data/telemetry_raw.parquet` — 2,388,551 rows, 102 series

`source, launch, stage, raw_file, t_s, velocity_ms, altitude_km`.
`stage` is 0 for combined series (mixed stages, Q-TD-03), 1 or 2 when upstream split
them. Ships as Parquet: 13 MB versus 178 MB as CSV.

### `data/events.csv` — 690 rows

`source, launch, event, t_s`. Hand-marked: `maxq`, `meco`, `ses1`, `seco1`,
`boostback_start/end`, `apogee`, `entry_start/end`, `landing_start/end`,
`throttle_down_start/end`. Nulls mean the event did not occur, not that it is unknown.

### `data/api_telemetry.csv` — 6,329 rows, 7 launches

`source, launch, t_s, altitude_raw, speed_raw, speed_ms`.
`*_raw` are untouched upstream values; `speed_ms = speed_raw / 3.6` (Q-API-01).

### `data/api_analysis.csv` — 4,426 rows

`source, launch, t_s, downrange_raw, horizontal_velocity_raw, vertical_velocity_raw,
altitude_raw, *_ms, downrange_km`.
**Starlink-7 and GPS III SV03 must be excluded — Q-API-03.**

### `data/api_phases.csv` — 371 rows

`source, launch, t_s, phase`. Broadcast captions. `t_s < 0` is countdown (Q-API-07).
Derive events from changes between consecutive rows (Q-API-06).

### `data/api_atmosphere.csv` — 1,607 rows

`source, launch, series, t_s, temperature_raw, pressure_raw, density_raw,
speed_of_sound_raw, altitude_raw`. DM-2 only.

### `index/launches.csv` — 55 rows

`source, launch, flight_number, analysed_stage, in_upstream_index, has_analysed,
n_analysed_rows, n_raw_series, raw_files, n_rows_total, t_min_s, t_max_s, channels,
license, upstream_url`.

### `qc/` — audit outputs

| file | rows | contents |
|---|---|---|
| `quality_flags.csv` | 17 | `flag_id, severity, source, launch, finding, detail, action` |
| `reproduction_residuals.csv` | 414 | per-launch, per-channel difference vs published |
| `reproduction_failures.csv` | 4 | raw series that cannot be analysed |
| `downrange_provenance.csv` | 6 | launches whose published data contradicts its generator |
| `raw_sampling.csv` | 102 | per-series effective fps and modal interval |
| `atmosphere_validation.csv` | 10 | COESA model vs published standard |
| `spacextract_templates.csv` | 59 | OCR template health |

### `model_array.npz`

`X` (46, 627, 8) float32, `mask` (46, 627) bool, `launches` (46,), `channels` (8,).
Every launch on a common 1 Hz grid out to the longest mission (626 s), zero-padded,
with an explicit validity mask. The timestep dimension is derived from the data, so
rebuilding on a different payload width can change it.
Valid fraction ≈ 7% — **the mask is not optional.**

## Collection

Not automated here. Each upstream repository has its own collection pipeline; the
provenance chain is in `LICENSE_AND_PROVENANCE.md`. This dataset was built by:

```
python build_dataset.py \
    --telemetry-data      <Telemetry-Data checkout> \
    --spacextelemetry-api <SpaceXTelemetry-Api checkout> \
    --spacextract         <SpaceXtract checkout> \
    --out                 dataset
```

The build is idempotent and deterministic: it clears `data/` before writing, derives
every statistic from the sources, and records all findings in `qc/`.

## Recommended usage

```python
import pandas as pd, numpy as np

flags = pd.read_csv("qc/quality_flags.csv")
bad_downrange = set(pd.read_csv("qc/downrange_provenance.csv").launch)

an = pd.read_csv("data/telemetry_analysed.csv")
an = an[~an.launch.isin(bad_downrange)]          # Q-TD-06

api = pd.read_csv("data/api_telemetry.csv")
api = api[api.speed_ms <= 12_000]                # Q-API-04
```

For sequence models, load `model_array.npz` and mask the loss — never treat padded
zeros as observations.

## Intended uses

- Time-series classification and event segmentation on real flight data, with the
  690 hand-marked events and 371 captions as free labels.
- Anomaly detection: max-Q, MECO, stage separation and re-entry are all physically
  distinctive and labelled.
- **Data-provenance and data-quality research.** This dataset is unusually well
  suited to this: 17 findings, 2 critical, each with a reproducible test, spanning
  unit ambiguity, cross-record contamination, schema drift, silent frame loss, and
  derived data that contradicts its own generator.
- Physics-informed sequence models: the derived channels are genuine mechanics
  (energy, dynamic pressure, flight-path angle), not arbitrary features.

## Limitations and out-of-scope

- **Not vehicle instrumentation.** Everything is OCR'd from a broadcast video
  stream. Expect OCR dropout and differentiation noise.
- **The two sources cover disjoint flights.** They cannot be differenced
  flight-by-flight. Notebook 02's cross-source check validates the unit correction
  only — do not cite it as cross-validation.
- **Mission mix differs between sources** (2013–2019 vs 2020), which is why apogee
  distributions differ by 31% while peak speeds agree to 3%.
- **Not exhaustive.** 55 launches of several hundred; only 7 from source 2.
- **No payload, environmental, or recovery-outcome data.**
- `downrange_km` unreliable for 6 launches; `analysis` unusable for 2.
- Mission names are SpaceX's; this dataset is unaffiliated and unendorsed.

## Recommendations for maintainers

Ask upstream to (a) add a licence to source 2, (b) regenerate the six Q-TD-06
`analysed.json` files or document which script version produced them, (c) replace
the four blank templates in source 3, and (d) reconcile `Laucnhes.json` with the
48 directories actually present.

## Citation

Cite the three upstream repositories for the measurements and this dataset for the
harmonisation and audit. Details in `LICENSE_AND_PROVENANCE.md`.
