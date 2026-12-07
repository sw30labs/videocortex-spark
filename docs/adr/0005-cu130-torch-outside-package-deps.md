# 0005. Install CUDA 13 torch from the cu130 index outside `pyproject` dependencies, then restore it after tribev2

## Status

Accepted, retrospective, inferred 2026-12-07

## Context

A bare `pip install torch` on aarch64 gives a CPU or CUDA-12 wheel; tribev2's own dependencies pull torch from PyPI and would replace the GPU build (comments in `pyproject.toml`, `Makefile`, `setup_and_run.sh`, README). Python 3.14 on DGX OS breaks whisperx/pyannote.

## Decision

Torch is deliberately not listed in `pyproject.toml`. `make install-predict` and `setup_and_run.sh --predict` install torch/torchvision/torchaudio from `https://download.pytorch.org/whl/cu130`, install `.[predict,dev]`, then `--force-reinstall` the cu130 wheels; the script then verifies `torch.cuda.is_available()`. The Dockerfile starts from `nvcr.io/nvidia/pytorch:25.12-py3` and asserts `torch.version.cuda` starts with 13 after installing. `.python-version` is 3.12; the venv step creates 3.12 (3.11 accepted, 3.13+ rejected by the script). The README says not to `pip install flash-attn`.

## Consequences

Positive:

- The default install is renderer-only and light (`draw` works with no torch).
- A clobbered torch is detected at install time.

Negative:

- Install is a multi-step ritual; a plain `pip install -e .[predict]` yields a broken GPU stack.
- Container tag and index URL are hard-coded in several places (Makefile, script, spark.py, Dockerfile).

## Alternatives considered

- Declare torch in dependencies (rejected in `pyproject.toml` comment).

## Evidence

pyproject.toml; Makefile; setup_and_run.sh; Dockerfile; .python-version; README.md Install; commit e83ba42.
