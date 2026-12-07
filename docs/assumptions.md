# Assumptions register

Open assumptions behind the retrospective ADRs (2026-12-07, from reading `ca91bc8`).

| ID | Assumption | Why needed | Evidence / source | How to verify | Confidence | Status |
|---|---|---|---|---|---|---|
| A-001 | The shared renderer is kept equivalent to the laptop `videocortex` tree by hand. | ADR 0001 | render.py docstring, README layout ('identical to the laptop tree') | Diff render.py against sw30labs/videocortex (public API read of that repo) | medium | open |
| A-002 | tribev2 is intentionally left unpinned (`git+https://...tribev2.git`), with patches written against main. | ADR 0002 | pyproject.toml predict extra; patches.py docstring | Ask the owner; check whether a commit pin or the open pin PR (vulnops/pin-20261104) is meant to cover it | medium | open |
| A-003 | Batch 4 / feature batch 2 / workers 4 were chosen by hand-tuning on a Spark, not by a recorded benchmark. | ADR 0003 | config.py and spark.py comments call it a compromise that 'actually saturates GB10' | Look for benchmark notes outside the repo | low | open |
| A-004 | UMA thresholds (fail <16 GB, warn <48 GB) reflect rough estimates of the four-extractor footprint. | ADR 0006 | doctor.check_uma comment: 'fit comfortably in ~40 GB' | Measure peak memory on a real run | low | open |
| A-005 | bf16 + SDPA for Llama does not materially change predictions versus upstream fp32. | ADR 0008 | patches.py docstring rationale is performance only | Compare predictions.npy from both loads on one clip | low | open |
| A-006 | Percentile-based vmax is acceptable for long clips with one loud section; no windowed scale is wanted. | ADR 0010 | README design decision; no per-window option exists | Confirm with the owner | medium | open |
| A-007 | The soft-ramp maths is intentionally duplicated in render.py, spin.py and the viewer JS and kept in step manually. | ADR 0011 | Same formula in three files; tests cover Python cmap and palette only | Add a cross-check test or confirm duplication is accepted | medium | open |
| A-008 | Loopback binding plus Host pinning is considered sufficient security for the deck (no auth/CSRF token beyond Content-Type JSON). | ADR 0016 | server.py docstrings and tests | Confirm threat model with the owner | medium | open |
| A-009 | The caption sentence is fixed on purpose so it cannot be paraphrased on slides. | ADR 0017 | events.py comment 'Do not paraphrase it away' | Confirm | high | open |
| A-010 | Voice frequencies/gains (G3-D4-A4 triad, bed one octave below, fixed gains) are aesthetic choices, not derived. | ADR 0018 | sonify.py comments | Confirm with the owner | medium | open |
| A-011 | Walking up to a parent `.env` inside the checkout is intended and only HF_TOKEN is expected in it. | ADR 0021 | spark.py docstring mentions HF_TOKEN only | Check intended .env contents | medium | open |
| A-012 | No tests, doctor, or encode were executed by the steward; all statements come from reading. | All | Review method of this ADR pass | Run `make test-fast` and `videocortex-spark doctor` on a Spark | high | open |
| A-013 | Repo was last changed 2026-08-30 (ten commits that day); design may have moved since in unpushed or local work. | All | git log of default branch master at ca91bc8 | Compare with local checkout on the Spark | medium | open |
