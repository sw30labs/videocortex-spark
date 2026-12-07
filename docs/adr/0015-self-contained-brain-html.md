# 0015. Export each run as one self-contained brain.html with an inline WebGL viewer

## Status

Accepted, retrospective, inferred 2026-12-07

## Context

`export.py` docstring: the deliverable you email, no server, no JavaScript dependencies, no network. Introduced in 3e997a8 and refined in 46b454b (nilearn-style shaded relief).

## Decision

`export_viewer` packs the inflated fsaverage5 mesh (uint16 faces, per-vertex normals, sulcal map), the whole prediction matrix quantised to uint8 at the run-wide vmax (128 = 0), the colormap LUT, energy curve, region table and per-TR top regions as base64 inside a `application/json` data island in `export_template.html`. The viewer (orbit, zoom, pick-vertex time course, scrub, hash-link pose) is hand-written WebGL 1. `</` in the payload is escaped so a run title cannot break out of the island. Tests assert no external script/link/URL and size under 3 MB for 2 TRs, and syntax-check the script if `node` exists.

## Consequences

Positive:

- Shareable by double-click; atlas failure degrades to no region names.

Negative:

- Quantisation error up to vmax/254 per vertex; payload grows with run length (no cap in code).
- The viewer does not draw the events caption or ticks (`--events` is not an export option) (observation from reading).

## Alternatives considered

- A server-backed viewer; CDN libraries (rejected by the self-contained requirement).

## Evidence

src/videocortex_spark/export.py; export_template.html; tests/test_export.py; commits 3e997a8, 46b454b.
