# 0020. Provide a `doctor` preflight with fix hints, renderer vs model scope, and a real gated-repo probe

## Status

Accepted, retrospective, inferred 2026-12-07

## Context

`doctor.py` docstring: nearly all failure modes are discoverable before a 20 GB download or forty-minute run. Llama-3.2-3B is manually gated and `model_info` answers for repos you cannot access.

## Decision

`doctor.run_all(network, model)` returns `Check(name, status, detail, fix)` items: python, whisperx python, arch, torch/CUDA 13/accelerator/compute capability, UMA, ptxas, tribev2 import (neuralset warnings suppressed), render stack, ffmpeg/nvenc/uvx, fsaverage5, disk (needs ~20 GB), HF token, and per-repo access (gated repos are proven by downloading one small file). Exit code is nonzero only on FAIL. `--renderer` runs only python, render stack, ffmpeg, fsaverage5; the deck exposes the same two scopes.

## Consequences

Positive:

- First-run problems surface in about five seconds with a suggested command.

Negative:

- Checks encode Spark-specific constants (CUDA major 13, capability 12.1) that must be edited for other hardware.

## Alternatives considered

- Let the first run fail (the stated alternative).

## Evidence

src/videocortex_spark/doctor.py; spark.py; cli.py; web/runner.py; tests/test_doctor.py; commit e83ba42.
