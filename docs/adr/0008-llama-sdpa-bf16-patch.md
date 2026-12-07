# 0008. Load the text extractor (Llama 3.2) with SDPA attention and bfloat16 on CUDA via a class-level patch

## Status

Accepted, retrospective, inferred 2026-12-07

## Context

`patches.py`: neuralset's `HuggingFaceText._load_model` otherwise loads whatever dtype the checkpoint ships (often fp32) and moves it to cuda. The Mac port must force eager + float32 because Metal's fused SDPA aborts on grouped-query attention; CUDA does not. README says SDPA is the Blackwell attention path and flash-attn wheels pull CUDA 12.

## Decision

`llama_cuda_sdpa()` (idempotent, called from `load_model` only when device is cuda) wraps `_load_model` to `setdefault` `attn_implementation="sdpa"` and `torch_dtype=bfloat16` (float16 fallback).

## Consequences

Positive:

- Uses Blackwell tensor-core dtype on a 3B LM; no flash-attn dependency.

Negative:

- Depends on a private method of a third-party class.
- Output precision differs from upstream's default load; the effect on predictions is not evaluated in the repo (A-005).

## Alternatives considered

- Leave fp32 (stated as leaving GB10 performance on the table); install flash-attn (rejected).

## Evidence

src/videocortex_spark/patches.py `cuda_text_from_pretrained_kwargs`, `llama_cuda_sdpa`; model.py; commit e83ba42.
