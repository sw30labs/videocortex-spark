# 0003. Override the checkpoint's cluster-era config with Spark-sized loader defaults (batch 4, feature batch 2, workers 4)

## Status

Accepted, retrospective, inferred 2026-12-07

## Context

The published checkpoint config hard-codes `device: cuda` on each of the four frozen feature extractors, and upstream ships batch_size=8 / num_workers=20 for a Slurm node (comments in `model.py`, `config.py`, `spark.py`). The Mac port dropped these to 1 / 0. GB10 shares 128 GB unified memory with the OS and has 273 GB/s LPDDR5x (constants in `spark.py`).

## Decision

`FEATURE_EXTRACTORS` in `config.py` lists each extractor's repo and exact dotted device/batch keys; `model.build_config_overrides` writes `data.batch_size=4`, `data.num_workers=4`, per-extractor `batch_size=2` and the chosen device onto every key via `config_update`. Defaults are constants in `spark.py` and are the CLI defaults (`test_cli.py::test_render_defaults_are_spark_shaped`).

## Consequences

Positive:

- A run does not crash on a missed hard-coded `cuda` key; a test asserts every extractor is covered.
- Memory pressure shared with the desktop is bounded.

Negative:

- The 4/4/2 values are described as a compromise; no benchmark is in the repo (A-003).
- Dotted keys depend on the published config layout.

## Alternatives considered

- Upstream defaults 8/20 (rejected in comments); laptop defaults 1/0 (rejected in comments).

## Evidence

src/videocortex_spark/config.py; model.py; spark.py; tests/test_config.py; tests/test_cli.py; commit e83ba42.
