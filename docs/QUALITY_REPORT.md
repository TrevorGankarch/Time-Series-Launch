# Quality report

17 findings across the three upstream sources: **2 critical, 7 high, 7 medium,
1 low**. Every one is reproducible from the payload — `qc/quality_flags.csv` is the
machine-readable version of this file, and the notebooks re-derive each finding at
runtime rather than asserting it.

Findings are numbered `Q-<source>-<n>`: `TD` = Telemetry-Data, `API` =
SpaceXTelemetry-Api, `SX` = SpaceXtract.

Severity is assigned by consequence, not by how interesting the bug is:

- **critical** — silently produces wrong results for identifiable rows
- **high** — will break or badly mislead a naive pipeline
- **medium** — requires care but is survivable
- **low** — cosmetic or already documented upstream

---

## Critical

### Q-TD-06 — published derived data contradicts its own generator

`analyse_raw_telemetry.py`'s `find_angle_graph()` computes the flight-path angle as

```python
ratio = max(-1, min(vertical_velocity[i] / velocity[i], 1))
angle.append(asin(ratio))
```

`asin` returns values in [−90°, +90°]. `downrange` is then integrated as
`Σ v·cos(angle)·dt`, and `cos(θ) ≥ 0` throughout that range. **The published
downrange series is therefore non-decreasing by construction.**

Six launches' published `analysed.json` files have a downrange that falls materially:

| launch | downrange peak | downrange final | decreasing steps |
|---|---|---|---|
| NROL-76 | 76.4 km | −6.2 km | 328 |
| SAOCOM 1A | 62.6 km | 1.3 km | 257 |
| SpaceX CRS-11 | 91.3 km | −6.5 km | 246 |
| SpaceX CRS-12 | 87.9 km | −6.4 km | 246 |
| X-37B OTV-5 | 75.5 km | −4.7 km | 280 |
| ZUMA | 87.6 km | −3.4 km | 266 |

All six are boost-back profiles, where the booster really does fly home — so the
*data* is plausibly correct and the *code* is the thing that changed. The published
derived files were produced by a version of the analysis script that is not the one
in the repository.

**Consequence.** `downrange_km` is untrustworthy for these six launches. Every
other channel reproduces to <0.05% median for the same launches, so the divergence
is isolated.

**Evidence.** `qc/downrange_provenance.csv`; notebook 03 plots the four worst.

### Q-API-03 — derived files copied between launches

Four `analysis.json` files are byte-identical across two flights each:

```
crew-dragon/dm-2  ==  starlink/starlink-7
starlink/starlink-8  ==  gps/gps-iii-sv03
```

`analysis.json` is a *derived* product of one specific flight, so at most one member
of each pair can be correct. Attribution is by apogee: within each pair, the launch
whose own `telemetry.json` apogee matches the shared `analysis.json` apogee is the
owner.

| launch | telemetry apogee | analysis apogee | verdict |
|---|---|---|---|
| dm-2 | 202 km | 202 km | **owner** |
| starlink-8 | 224 km | 219 km | **owner** (5 km, decimated series) |
| starlink-7 | 224 km | 202 km | **carries DM-2's data** |
| gps-iii-sv03 | 170 km | 219 km | **carries Starlink-8's data** |

**Consequence.** Do not use the `analysis` series for Starlink-7 or GPS III SV03.
Their `telemetry` series are unaffected.

---

## High

### Q-API-01 — the speed column is in km/h, not m/s

No file in the repository states the unit. The physical test: Earth's escape
velocity at the surface is **11,186 m/s**. A speed above that is not an orbit.

| launch | raw max | as m/s | as km/h → m/s |
|---|---|---|---|
| anasis-ii | 35,856 | 35,856 ✗ | 9,960 ✓ (GTO) |
| dm-2 | 27,012 | 27,012 ✗ | 7,503 ✓ (LEO) |
| gps-iii-sv03 | 27,429 | 27,429 ✗ | 7,619 ✓ |
| starlink-5/6/7 | ~27,150 | ✗ | ~7,542 ✓ |
| starlink-8 | 85,601 | ✗ | 23,778 ✗ (see Q-API-04) |

Read as m/s, all seven exceed escape velocity. Read as km/h, six become textbook
orbital speeds.

Three independent confirmations:

1. **SpaceXtract's source** (`get_telemetry_spacex.py`) contains `KMH = 3.6` and
   `velocity /= KMH` before using the webcast readout — direct proof the webcast
   displays km/h.
2. **Cross-source agreement.** After conversion, peak speed matches the independent
   Telemetry-Data source to **3.1%** on comparable LEO missions.
3. **Downrange integral.** Integrating horizontal velocity reproduces the reported
   downrange within a factor of ~2 under km/h, versus 5–7 under m/s.

**Action.** `speed_ms`, `horizontal_velocity_ms`, `vertical_velocity_ms` added as
`raw / 3.6`. The `*_raw` columns preserve untouched upstream values so the inference
can be re-checked.

### Q-API-07 — `phase.json` ships in two incompatible schemas

Five launches use `time`/`phase` keys with mission-elapsed times. Starlink-6 and
GPS III SV03 use `TIME`/`PHASE` — and those two files count **down**: their first
record is `"T-00:00:03"`, three seconds before liftoff. GPS III SV03 mixes both
schemas inside one file (45 records uppercase, 7 lowercase).

A loader assuming one schema emits 108 all-null rows for exactly those two launches
and silently discards their entire pre-launch timeline.

**Action.** Keys are lower-cased; `T-HH:MM:SS` parses as negative time, so countdown
rows carry `t_s < 0` and stay separable from flight data.

### Q-API-02 — `latest.json` transposes speed and altitude

For the same flight, `latest.json` swaps the two keys relative to `telemetry.json`:

```
telemetry.json  first record:  {"altitude": 0.1, "speed": 107}
latest.json     first record:  {"speed":    0.1, "altitude": 107}
```

The same holds at the last record (556 / 34,679). **Action:** `latest.json` and
`latest_analysis.json` are excluded; `telemetry.json` is the source of truth.

### Q-API-04 — physically impossible samples

Two samples exceed 12,000 m/s after unit conversion. Worst: Starlink-8 at T+232 s
reads 85,601 km/h = 23,778 m/s, which exceeds the Sun's escape velocity at 1 AU.
0.032% of samples. **Action:** retained but flagged; filter `speed_ms <= 12000`.

### Q-TD-05 — the "30 fps" layer is not uniformly sampled

Two different numbers answer "is it 30 fps?":

- **Modal inter-sample interval** is 1/30 s in **98 of 102** series → the documented
  capture rate is real.
- **Effective rate** (rows ÷ span) averages **22.2 fps**, and **64 of 102** series
  fall below 29 fps. Worst: Eshail 2 stage-1 at 0.42 effective fps.

The OCR drops frames it cannot read — SpaceXtract's own driver script counts and
reports these drops. **Consequence:** any model assuming uniform spacing is
silently mis-sampled. **Evidence:** `qc/raw_sampling.csv`.

### Q-SX-01 — shipped OCR templates are blank after thresholding

`BaseExtract.prepare_frame()` thresholds at 150. Four templates have **zero** pixels
above it:

| template | max pixel value |
|---|---|
| `Templates/dm-1/1080p/stage1.png` | **2** |
| `Templates/dm-1/720p/stage1.png` | 11 |
| `Templates/dm-1/1080p/kmh.png` | 114 |
| `Templates/dm-1/720p/kmh.png` | 136 |

An all-zero template makes `TM_CCOEFF_NORMED` degenerate to 1.0 everywhere.
**Evidence:** `qc/spacextract_templates.csv` scans all 59 templates.

### Q-SX-03 — stage detection can never report stage 2

`get_template_index()` returns `index(max(scores))`. Because `stage1.png` is
degenerate (Q-SX-01), it scores 1.0 against any region and beats the genuine
stage-2 match, so index 0 always wins.

Notebook 03 demonstrates it: paste `stage2.png` into a frame, and the classifier
still answers stage 1.

**Consequence.** `get_telemetry_spacex.py`'s `check_stage_switch()` never fires, so
the `.meta` stage-boundary file is never written. **This is the root cause of
Q-TD-03** — it is why Telemetry-Data has no reliable stage split and why its README
warns that the combined raw file "contains the telemetry of both stages".

---

## Medium

### Q-TD-01 — the upstream index is incomplete

`Laucnhes.json` (upstream typo preserved) lists 35 launches; the repository contains
**48** launch directories. Thirteen are absent: DM-1, Eshail 2, GPS III SV01,
Iridium NEXT 6/7/8, SAOCOM 1A, SES-12, SSO-A, SpaceX CRS-16, TelStar v19, and the two
experimental BFR directories. **Action:** index rebuilt by directory discovery;
`flight_number` left null where upstream never assigned one.

### Q-TD-03 — combined series mix stages

26 launches ship a combined `<Launch> raw.json` interleaving first- and second-stage
telemetry, as upstream's own README warns. `stage` is 0 for combined, 1/2 where
upstream split them. This is a consequence of Q-SX-03.

### Q-TD-04 — four raw series cannot be analysed

| launch | file | error |
|---|---|---|
| Eshail 2 | `stage1 raw.json` | Savitzky-Golay derivative count mismatch |
| KoreaSat 5A | `stage2 raw.json` | `IndexError` — empty resampled series |
| SpaceX CRS-12 | `stage2 raw.json` | Savitzky-Golay derivative count mismatch |
| SpaceX CRS-13 | `stage1 raw.json` | duplicate time values after decimation |

All four are degenerate stage files. Each launch still reproduces from its other raw
series, so no launch is lost.

### Q-API-05 — schema varies between launches and formats

`telemetry.csv` has a header for Starlink/DM-2 but not for ANASIS-II. JSON values
are strings for ANASIS-II and numbers elsewhere. Only DM-2 exposes
temperature/pressure/density/speed-of-sound. Starlink-5/6 have no analysis at all.
**Action:** the loader sniffs headers and coerces types per file.

### Q-API-06 — the caption track is incomplete

DM-2's track starts at T+61 s (MAX-Q), so it has no liftoff caption and cannot anchor
t=0. Captions also repeat for many consecutive seconds, so events must be derived
from **changes** between consecutive rows, not from rows themselves. After
normalisation, 6 of 7 launches do have a liftoff caption — the other five gaps were
an artefact of Q-API-07.

### Q-SX-02 — one shipped config is unusable

`ConfigFiles/spacex/spacex_static.json` points at `Templates\1080\*.jpg`; the
repository ships `Templates/spacex/`. Running the driver script with that config
fails at `assert os.path.exists(path)`. `new_spacex.json` resolves and is what the
notebooks use.

### Q-SX-04 — the anchor position is cached

`prepare_image_dict()` only re-searches for the anchor when `anchor_moving=True`, and
the shipped driver leaves it `False`. If the overlay moves mid-stream, every later
frame is read at the wrong coordinates and silently returns no digits. Notebook 03
demonstrates it and uses a fresh extractor per frame.

---

## Low

### Q-TD-02 — filenames break the documented convention

The README specifies `<Launch> raw.json`. Exceptions include `Eshail 2/a.json`,
`iridium NEXT 8 raw.json` (lower-case), and `<Launch>.json` for DM-1, GovSat-1,
SSO-A, CRS-16 and TelStar v19. **Action:** the loader discovers raw files by
elimination rather than by name.

---

## Reproduction results

Source 1's published `analysed.json` re-derived from its own raw telemetry, 46/46
launches, 414 channel-results:

| channel | median of per-launch medians | worst launch |
|---|---|---|
| velocity | <0.0001% | 0.017% |
| altitude | 0.003% | 0.264% |
| downrange | 0.021% | 104.9% — Q-TD-06 |
| flight-path angle | 0.046% | 1.461% |
| acceleration | 0.137% | 5.972% |
| dynamic pressure | 0.656% | 4.045% |

Acceleration and dynamic pressure are second derivatives of OCR'd positions, so they
carry the noise amplification directly; dynamic pressure additionally depends on the
atmosphere model. Full per-launch detail in `qc/reproduction_residuals.csv`.

## Atmosphere model validation

`skaero` is unavailable, so `ltdata/coesa.py` implements COESA-1976. Validated
against the published standard table — all eight layer base pressures reproduce to
**<0.032%**, and sea-level density is 1.225 kg/m³. See `qc/atmosphere_validation.csv`.

## Upstream bugs patched

Both patches live in `code/ltdata/spacextract_analysis.py`; the unmodified original
is preserved so the two can be diffed.

1. **`find_angle_graph` `IndexError`.** Seeds the angle with `angle[-1]`, which
   indexes an empty list when the first resampled velocity is 0 — true at T+0 for
   most launches. Affects **29 of 46**. Without the patch only 17 launches are
   reproducible.
2. **`skaero` import.** Removed and replaced by `ltdata/coesa.py`.

Also: dead imports removed, and `analyse_raw_telemetry.py` refactored from a
`sys.argv` script into an importable function.
