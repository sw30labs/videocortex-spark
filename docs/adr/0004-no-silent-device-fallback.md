# 0004. Refuse a CUDA-less torch on Spark instead of silently running on CPU

## Status

Accepted, retrospective, inferred 2026-12-07

## Context

Upstream's `device="auto"` resolves to cuda-or-cpu. On aarch64 a CPU-only or CUDA-12 wheel imports fine and reports no GPU, so a run silently uses the Arm cores (`device.py` docstring, README Spark note 1).

## Decision

`select_device` is a pure function: `auto` picks cuda if available else cpu, but an explicit `--device cuda` raises `DeviceError` with reinstall instructions rather than falling back. `probe()` flags torch built against a non-13 CUDA and a GPU visible to the driver but not to torch. `VALID_DEVICES` is `(auto, cuda, cpu)`; `mps` is rejected. `resolve_device` raises if torch is missing.

## Consequences

Positive:

- Failure is loud and early; decision logic is unit-testable without torch (`tests/test_device.py`).

Negative:

- `auto` can still land on CPU (it logs "expect this to be slow on Spark"); only an explicit cuda request is strict.

## Alternatives considered

- Falling back with a warning (the upstream behaviour).

## Evidence

src/videocortex_spark/device.py; spark.py; README.md Spark notes; tests/test_device.py; commit e83ba42.
