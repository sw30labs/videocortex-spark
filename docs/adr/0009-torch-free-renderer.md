# 0009. Keep the renderer torch-free and separate model config from render config

## Status

Accepted, retrospective, inferred 2026-12-07

## Context

`render.py` and `config.py` docstrings: nilearn alone, no torch or VTK, so a saved prediction can be re-rendered on a machine that never had the model and the renderer is testable in CI. Two dataclasses, `RunConfig` (model half) and `RenderConfig` (picture half), keep `draw` torch-free. Inference costs minutes, so `predictions.npy` and `timestamps.npy` are always saved unless `--no-save-predictions`.

## Decision

Dependencies in `pyproject.toml` are light (numpy, nilearn, nibabel, matplotlib, scipy, pillow, huggingface_hub). `pipeline.render_only` re-renders from `.npy` with no model; overlay, sonify and export all work from saved runs. Imports of heavy modules are deferred inside functions. `doctor --renderer` skips the model stack.

## Consequences

Positive:

- Picture iteration is free after one inference; works without a GPU (`tests/test_render.py`, `tests/test_doctor.py`).

Negative:

- Many tests rasterise real fsaverage5 surfaces; marked `slow` so `make test-fast` skips them.

## Alternatives considered

- Embed rendering in the model pipeline (not evidenced).

## Evidence

src/videocortex_spark/render.py; config.py; pipeline.py; pyproject.toml; Makefile; tests/test_render.py; commit e83ba42.
