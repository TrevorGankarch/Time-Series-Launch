# Licence and provenance

Read this before redistributing or building a public artefact on this dataset.
The three sources do **not** share a licence, and one of them has none.

## Per-source terms

| Source | Upstream | Licence | Status in this dataset |
|---|---|---|---|
| 1 | [`shahar603/Telemetry-Data`](https://github.com/shahar603/Telemetry-Data) | **Public domain** — upstream `LICENSE` is the Unlicense | Raw JSON redistributed unmodified under `source/telemetry_data/`. Free to copy, modify, sell. |
| 2 | [`R4yGM/SpaceXTelemetry-Api`](https://github.com/R4yGM/SpaceXTelemetry-Api) | **No licence file** | Values only. Upstream files are **not** mirrored. |
| 3 | [`shahar603/SpaceXtract`](https://github.com/shahar603/SpaceXtract) | **MIT** | Vendored unmodified under `code/SpaceXtract/` with its `LICENSE`. |

### Source 1 — public domain

Upstream ships the Unlicense, so the telemetry and derived series in
`data/telemetry_analysed.csv`, `data/telemetry_raw.parquet`, `data/events.csv` and
`source/telemetry_data/` carry no restrictions. Attribution is not required but is
courteous; the upstream author also built the tool that produced them (source 3).

### Source 2 — no licence, treat as all rights reserved

`R4yGM/SpaceXTelemetry-Api` contains no `LICENSE` file. Under the default terms of
copyright law in most jurisdictions that means **all rights reserved**, and it is
not a licence grant.

This dataset therefore takes a deliberately narrow position:

- Upstream files are **not** copied into the payload. There is no
  `source/spacextelemetry_api/` directory.
- `data/api_*.csv` contain *derived factual measurements* — times, altitudes,
  speeds — re-expressed in a harmonised schema with the upstream author credited on
  every row via the `source` column.
- The canonical place to obtain the originals is the upstream repository.
- If you need to redistribute source 2's files verbatim, **ask the upstream author
  first**. Do not rely on this dataset for that right.

The measurements themselves are facts about publicly broadcast launches; the
selection and arrangement is what copyright would attach to, and this dataset
rearranges them rather than reproducing them.

### Source 3 — MIT

`code/SpaceXtract/` is an unmodified copy distributed under its MIT licence, with
`LICENSE` included. `code/SpaceXtract/NOTICE-modifications.md` records that nothing
in that directory was edited, and explains the two upstream defects that are worked
around *outside* the vendored tree instead of patched in place.

## What this dataset's own code is

`code/ltdata/` and the three notebooks are original work by this dataset's author.
They are released under the MIT licence.

`code/ltdata/spacextract_analysis.py` is a **vendored and patched** derivative of
source 3's `src/Analysis/analyse_raw_telemetry.py` (MIT). It stays under MIT terms.
The complete change list, with the reason for each change, is in that module's
docstring, and the unmodified original is preserved at
`code/SpaceXtract/src/Analysis/analyse_raw_telemetry.py` so the two can be diffed.

## Provenance chain

```
SpaceX launch webcast (video, broadcast)
        │
        │  SpaceXtract: OpenCV template-matching OCR  [source 3, MIT]
        │  → ~30 fps {time, velocity, altitude}
        ▼
  raw telemetry  ──────────────────────────────┐
        │                                      │
        │  analyse_raw_telemetry.py            │  hand-marked events.json,
        │  (resample 1 Hz, Savitzky-Golay,     │  stages.json
        │   differentiate, COESA atmosphere)   │
        ▼                                      ▼
  analysed.json  ───────────────────►  Telemetry-Data  [source 1, public domain]

  Separate lineage: R4yGM scraped a different set of webcasts in 2020 and
  published its own raw + derived series and a broadcast caption track.
  No overlap with source 1's flights.                        [source 2, unlicensed]
```

Both lineages are **measurements read off a video stream**, not vehicle
instrumentation. That is the single most important fact about this dataset's error
budget: the OCR drops frames it cannot read (Q-TD-05), and differentiation
amplifies whatever noise that leaves.

## Verification performed

| Check | Result |
|---|---|
| Source 1 raw → published `analysed.json` re-derived | 46/46 launches, velocity median <0.0001%, worst case 0.017% |
| COESA-1976 replacement for the unavailable `skaero` | all 8 layer base pressures to <0.032%; sea-level density 1.225 kg/m³ |
| OCR pipeline end to end on synthetic frames | 220/220 fields correct |
| Source 2 unit inference | 3 independent confirmations (see Q-API-01) |
| Source 2 file contamination | SHA-256 duplicate detection + apogee attribution |
| Source 1 published data vs its own generator | 6 launches contradict it (Q-TD-06) |

## Upstream issues reported

Nothing has been reported upstream yet. Before doing so, note that Q-TD-06 and
Q-SX-03 are the two findings most worth raising, and that both are provable from
the repositories as they stand:

- **Q-SX-03** — `Templates/dm-1/1080p/stage1.png` has a maximum pixel value of 2.
  Stage detection is structurally broken, not merely inaccurate.
- **Q-TD-06** — six `analysed.json` files have a decreasing downrange, which the
  shipped `find_angle_graph()` cannot produce.

## Third-party names

"SpaceX", "Falcon 9", "Falcon Heavy", "Dragon" and mission names are the property of
their owners. This dataset describes publicly observable launches and is not
affiliated with or endorsed by SpaceX.
