# Architecture decision records

Retrospective ADRs for `videocortex-spark`, inferred on 2026-12-07 from the repository at `ca91bc8` (master). Rationale not stated in the repo is labelled inferred and tracked in [../assumptions.md](../assumptions.md). Nothing here was run; see assumption A-012.

| # | Decision |
|---|---|
| 0001 | [Maintain a separate DGX Spark (GB10) port rather than extending the laptop tree](0001-separate-spark-port.md) |
| 0002 | [Wrap upstream TRIBE v2 and patch it at runtime instead of forking it](0002-wrap-upstream-tribev2.md) |
| 0003 | [Override the checkpoint's cluster-era config with Spark-sized loader defaults (batch 4, feature batch 2, workers 4)](0003-spark-sized-loader-defaults.md) |
| 0004 | [Refuse a CUDA-less torch on Spark instead of silently running on CPU](0004-no-silent-device-fallback.md) |
| 0005 | [Install CUDA 13 torch from the cu130 index outside `pyproject` dependencies, then restore it after tribev2](0005-cu130-torch-outside-package-deps.md) |
| 0006 | [Report unified memory from /proc/meminfo, never nvidia-smi or cudaMemGetInfo](0006-uma-memory-from-proc-meminfo.md) |
| 0007 | [Intercept the upstream `uvx whisperx` call to pin Python, torch backend and CPU int8 on aarch64](0007-whisperx-uvx-command-rewrite.md) |
| 0008 | [Load the text extractor (Llama 3.2) with SDPA attention and bfloat16 on CUDA via a class-level patch](0008-llama-sdpa-bf16-patch.md) |
| 0009 | [Keep the renderer torch-free and separate model config from render config](0009-torch-free-renderer.md) |
| 0010 | [Compute colour limits once over the whole run, never per frame](0010-run-wide-colour-scale.md) |
| 0011 | [Fade colour in across a threshold band with a soft alpha ramp](0011-soft-threshold-alpha-ramp.md) |
| 0012 | [Build the PIP overlay from per-TR cards composed by ffmpeg, separate from the contact-sheet sample](0012-pip-overlay-via-ffmpeg-concat.md) |
| 0013 | [Render the spinning-globe overlay from a baked face-ID atlas and numpy palette lookups](0013-spin-overlay-baked-atlas.md) |
| 0014 | [Make NVENC an opt-in `--fast` encode that falls back to libx264](0014-nvenc-opt-in-fast.md) |
| 0015 | [Export each run as one self-contained brain.html with an inline WebGL viewer](0015-self-contained-brain-html.md) |
| 0016 | [Serve the command deck on stdlib HTTP, loopback only, one job at a time](0016-loopback-command-deck.md) |
| 0017 | [Annotate overlays with a validated events file and a fixed 'encoding is not attention' caption](0017-events-file-and-honesty-caption.md) |
| 0018 | [Sonify a run with numpy and stdlib `wave`, using the same shared scale as the plates](0018-sonify-numpy-wav-shared-scale.md) |
| 0019 | [Name active regions with nilearn's Destrieux surface atlas on fsaverage5 vertex order](0019-destrieux-region-names.md) |
| 0020 | [Provide a `doctor` preflight with fix hints, renderer vs model scope, and a real gated-repo probe](0020-preflight-doctor.md) |
| 0021 | [Load a checkout `.env` into the environment with a small in-house parser](0021-local-dotenv-loader.md) |
| 0022 | [MIT wrapper that never vendors the non-commercial model, with licence terms documented up front](0022-licence-and-provenance-stance.md) |
