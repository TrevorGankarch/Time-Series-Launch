# Modifications made by this dataset

The files in `src/`, `Templates/` and `ConfigFiles/` are an **unmodified** copy of
https://github.com/shahar603/SpaceXtract (MIT License, see `LICENSE`).

Nothing in this directory was edited. All adaptation lives in
`code/ltdata/spacextract_analysis.py`, which is a *vendored and patched* copy of
`src/Analysis/analyse_raw_telemetry.py`. The complete list of changes, with
reasons, is in that module's docstring; the unmodified original is preserved at
`code/SpaceXtract/src/Analysis/analyse_raw_telemetry.py` so the two can be diffed.

Two upstream defects are worked around rather than patched in place:

1. `ConfigFiles/spacex/spacex_static.json` points at `Templates\1080\*.jpg`, a
   directory that does not exist in the repository (the templates live in
   `Templates/spacex/`). Notebook 03 demonstrates this failing and then uses
   `ConfigFiles/spacex/new_spacex.json`, whose `Templates/dm-1/1080p/` paths do
   resolve.
2. `src/SpaceXtract/extract_video.py` imports `streamlink` at module scope and
   routes YouTube through it; `streamlink`'s YouTube support has been
   superseded. Notebook 03 does not import that module.
