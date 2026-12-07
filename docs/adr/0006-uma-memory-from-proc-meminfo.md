# 0006. Report unified memory from /proc/meminfo, never nvidia-smi or cudaMemGetInfo

## Status

Accepted, retrospective, inferred 2026-12-07

## Context

On GB10 `nvidia-smi` prints `Memory-Usage: Not Supported` and `cudaMemGetInfo` under-reports because it ignores reclaimable CPU pages (`spark.py`, README 'One design decision worth defending').

## Decision

`spark.read_meminfo` / `uma_report` compute total/available/swap from `/proc/meminfo`; `doctor.check_uma` fails under 16 GB available and warns under 48 GB; `device.describe_device` prints available GB from the same source. `query_nvidia_smi` deliberately ignores memory fields and is used only for board identity.

## Consequences

Positive:

- Avoids concluding the machine is out of memory with ~100 GB idle (README).

Negative:

- The 16/48 GB thresholds are not justified in the repo (A-004).
- Linux-only source; unreadable on other OSes (reported as `unknown`).

## Alternatives considered

- Use `torch.cuda.mem_get_info` (stated as misleading).

## Evidence

src/videocortex_spark/spark.py; doctor.py `check_uma`; device.py; tests/test_device.py; commit e83ba42.
