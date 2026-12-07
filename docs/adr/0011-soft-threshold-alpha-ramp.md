# 0011. Fade colour in across a threshold band with a soft alpha ramp

## Status

Accepted, retrospective, inferred 2026-12-07

## Context

`render.soft_threshold_cmap` docstring: nilearn's hard `threshold=` pops blobs on and off, which strobes during a spin. `spin.vertex_palette` says a hard edge strobes as vertices cross threshold per frame.

## Decision

`RenderConfig`/`OverlayConfig.ramp_frac` defaults to 0.5. The ramp is pushed into the colormap alpha channel (and nilearn is passed `threshold=None`) over `[thr*(1-ramp), thr]`; `ramp_frac=0` restores the hard cut. The same maths is reproduced in `spin.vertex_palette` and in the viewer's JavaScript `colorize`. The data colour is capped at 0.7 alpha over the sulcal grey, mirroring nilearn's `bg_on_data`.

## Consequences

Positive:

- No strobing in video; consistent look across PNG, spin and 3-D viewer.

Negative:

- The ramp is implemented three times (Python render, Python spin, JS viewer) and must be kept in step by hand (A-007).

## Alternatives considered

- Hard threshold (kept as `--ramp-frac 0`).

## Evidence

src/videocortex_spark/render.py; spin.py; export_template.html; tests/test_viz_polish.py; commit e83ba42, 3e997a8.
