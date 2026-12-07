# 0018. Sonify a run with numpy and stdlib `wave`, using the same shared scale as the plates

## Status

Accepted, retrospective, inferred 2026-12-07

## Context

`sonify.py` docstring: put the activation on the audio channel; it is not what a brain sounds like, not a decoder, not EEG. Added in 6a26e5c, with CLI in 203ae1e and deck support in dddc594.

## Decision

Three Destrieux-substring voices (occipital 196 Hz left, fusiform 294 Hz centre, parahippocampal 440 Hz right) over a whole-brain bed at 98 Hz; each track is mean |BOLD| per TR, scaled `sqrt(clip(env/vmax))` with one run-wide vmax and gated at the run threshold, linearly interpolated to 48 kHz with a 50 ms smooth, constant-power panned, soft-clipped with `tanh`, fixed gains, written as 16-bit stereo WAV with a tracks `.npz`. Offline atlas gives a whole-brain-only bed. `overlay --sonify` ducks the original audio (~-6 dB) and mixes the bed (~-18 dB) under a limiter; `--sonify-only` replaces audio.

## Consequences

Positive:

- No audio framework; deterministic; quiet tracks stay quiet (tests assert this).

Negative:

- Voice mapping is labelled a stand-in, not a localizer; carrier frequencies and gains are aesthetic constants with no stated rationale beyond "plain triad" (A-010).

## Alternatives considered

- Per-track normalisation (explicitly rejected in docstring).

## Evidence

src/videocortex_spark/sonify.py; overlay.py `_audio_args`; tests/test_sonify.py; commits 6a26e5c, 203ae1e, 12b5050, dddc594.
