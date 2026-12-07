# 0007. Intercept the upstream `uvx whisperx` call to pin Python, torch backend and CPU int8 on aarch64

## Status

Accepted, retrospective, inferred 2026-12-07

## Context

tribev2 builds a fixed `uvx whisperx ... --device {cuda|cpu} --compute_type float16` command. `patches.py` lists five failure modes on Spark: uvx following a Python 3.14 stub, Triton's ptxas not knowing sm_121a, torch>=2.6 `weights_only` breaking pyannote pickles, uvx pulling CPU torch from PyPI, and CTranslate2's aarch64 wheels being CPU-only.

## Decision

`pipeline.predict` runs `get_events_dataframe` inside `whisperx_compat()`, which replaces `subprocess.run` for uv/uvx commands containing `whisperx`. `_rewrite_uvx_whisperx` inserts `--python` (capped at 3.12) and `--torch-backend` (cpu or cu130); on aarch64 it changes `--device cuda` to `cpu` and `float16` to `int8`; on x86 CUDA it raises `--batch_size` from <32 to 32. It also sets `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` and `TRITON_PTXAS_PATH` in the child environment. The old name `whisperx_cpu_compat` is kept as an alias.

## Consequences

Positive:

- Transcript parsing stays upstream's; unrelated subprocess calls pass through (tested).

Negative:

- Transcription runs on the CPU on Spark until a CUDA 13 aarch64 CTranslate2 wheel exists (stated in `_uvx_whisperx_force_cpu`).
- `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` loosens torch's safe-unpickle default for that subprocess (observation from reading; no risk assessment in the repo).

## Alternatives considered

- Patch upstream or run whisperx in-process (not evidenced as considered).

## Evidence

src/videocortex_spark/patches.py; pipeline.py; tests/test_patches.py; README.md Spark note 4; commit e83ba42.
