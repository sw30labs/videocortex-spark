# 0001. Maintain a separate DGX Spark (GB10) port rather than extending the laptop tree

## Status

Accepted, retrospective, inferred 2026-12-07

## Context

README.md says this is a "separate project" from `videocortex`, the Apple Silicon / laptop port: same renderer, same model, different machine. GB10 is described as Grace Blackwell (20 Arm cores, Blackwell iGPU cc 12.1, 128 GB unified memory, CUDA 13). `spark.py` says the original tree is a laptop port (Metal, batch size 1, VideoToolbox) and this module is the Spark equivalent.

## Decision

Keep a dedicated repository whose device selection, batch sizes, overlay encode, whisperx handling and preflight checks are all GB10-shaped. `render.py` is described as "identical to the laptop tree", so the picture half is deliberately kept equivalent while the machine-specific half diverges.

## Consequences

Positive:

- Machine-specific behaviour (device, batch sizes, NVENC, preflight) lives in one place and is testable without a GPU (`spark.py` imports no torch).
- The renderer stays a drop-in match for the laptop tree.

Negative:

- Two trees must be kept in sync by hand for the shared renderer; nothing in this repo enforces that (see A-001).
- README states it is "not a drop-in for the Mac tree".

## Alternatives considered

- One tree with a platform switch. No evidence in the repo of this being weighed; inferred only from the "separate project" wording.

## Evidence

README.md (opening and 'Spark notes'); src/videocortex_spark/spark.py docstring; render.py docstring; initial commit e83ba42.
