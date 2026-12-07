# 0013. Render the spinning-globe overlay from a baked face-ID atlas and numpy palette lookups

## Status

Accepted, retrospective, inferred 2026-12-07

## Context

`spin.py` docstring: nilearn `plot_surf_stat_map` per video frame "would be hours"; no VTK is allowed (`render.py` stays nilearn-only).

## Decision

`bake_atlas` renders the joined inflated mesh once at K azimuths (default az_step 2 degrees, 180 poses, 384 px) with antialiasing off so face IDs survive, storing face-id buffers and per-face Lambert shade. Each output frame is a palette lookup (`composite_frame`), blended between two poses and two TR palettes (adjacent TRs correlate ~0.94+ per a docstring), with alpha feathering. Frames are piped as raw RGBA to ffmpeg (`compose_ffmpeg_pipe`). The atlas is cached with a fingerprint (`pip_spin/atlas_meta.json`). Yaw rate is clamped to 12-48 deg/s.

## Consequences

Positive:

- Spin overlay is a numpy-speed operation after a one-off bake.

Negative:

- The `_rot_azim_elev` rotation is documented as an approximation of matplotlib's `view_init`.
- `iter_spin_frames` is only referenced by tests and its docstring says it yields RGBA arrays while it yields `(key, duration)` (observation from reading).

## Alternatives considered

- Per-frame nilearn rendering (rejected).

## Evidence

src/videocortex_spark/spin.py; overlay.py `_overlay_spin`; tests/test_overlay.py; commit e83ba42.
