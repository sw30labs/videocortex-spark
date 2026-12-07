# 0012. Build the PIP overlay from per-TR cards composed by ffmpeg, separate from the contact-sheet sample

## Status

Accepted, retrospective, inferred 2026-12-07

## Context

`overlay.py` docstring: `frames/` from a contact-sheet run has the wrong geometry and sampling and is never reused. Overlay is "a second product next to draw".

## Decision

`overlay_from_run` renders one rounded RGBA card per TR (stride optional, never widened, with a `meta.json` cache keyed by layout/colour settings), writes an ffconcat file with per-card hold durations (`hold_schedule`; last card holds to EOF; gaps become longer holds), and composites with ffmpeg `overlay`. `OverlayConfig` is separate from `RenderConfig` so the sheet's `max_frames` cannot leak in. Default lag mode is `stimulus` (card matches the picture); `scanner` delays by the 5 s haemodynamic offset. Output is tagged bt709 via `setparams` because untagged 4:2:0 is guessed as bt601 and desaturates red/green.

## Consequences

Positive:

- Animation stays in sync with the source clock; cards are cached between runs.

Negative:

- Many PNGs on disk per run (`pip/`); ffmpeg is a hard requirement for overlay.
- Portrait and 360p sources get special sizing rules (`pip_box`).

## Alternatives considered

- Reusing `frames/` (rejected in docstring).

## Evidence

src/videocortex_spark/overlay.py; config.py; tests/test_overlay.py; README.md Overlay; commit e83ba42, 12b5050.
