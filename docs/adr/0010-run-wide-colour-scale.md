# 0010. Compute colour limits once over the whole run, never per frame

## Status

Accepted, retrospective, inferred 2026-12-07

## Context

README 'One design decision worth defending' and `render.py`: per-frame normalisation makes a resting moment look as vivid as a startling one.

## Decision

`compute_limits` returns `vmax` (99th percentile of |x| by default, robust to one outlier) and a threshold (25% of vmax) from the whole prediction matrix. `render_series`, `render_pip_series`, overlay spin palettes, `export.build_payload` and `sonify_from_run` all call it once and reuse the values. The energy ribbon uses a shared peak with a sqrt compression, described as monotone and honest. `tests/test_render.py` has a test that fails if per-frame rescaling returns.

## Consequences

Positive:

- Quiet moments stay quiet across PNGs, video, 3-D viewer and audio.

Negative:

- A long run with one loud section makes the rest hard to see; users can only change percentile/threshold, not scale per window (A-006).

## Alternatives considered

- Per-frame normalisation (rejected in README).

## Evidence

src/videocortex_spark/render.py `compute_limits`; export.py; sonify.py; spin.py; tests/test_render.py; README.md; commit e83ba42, extended in 3e997a8 and 6a26e5c.
