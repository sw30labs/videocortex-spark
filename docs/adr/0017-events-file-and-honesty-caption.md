# 0017. Annotate overlays with a validated events file and a fixed 'encoding is not attention' caption

## Status

Accepted, retrospective, inferred 2026-12-07

## Context

`events.py`: the pipeline predicts cortical drive from pixels; it does not predict what a viewer counting passes will notice. The demo is a counting-task clip where an unexpected walker still drives visual cortex (README 'Encoding is not attention'). Added in 61e1582 and 12b5050.

## Decision

Schema `videocortex.events.v1` (`unexpected` windows on the stimulus clock, optional hand-written `human_report`). Loading is strict: missing file, bad JSON, wrong schema, unlabelled entry or backwards window raises `EventsError`; the CLI and overlay stop before rendering. Nothing is ever inferred from predictions, and an absent report draws no ticks. The caption text is a single constant, rendered as a PNG lower-third (PIL, because ffmpeg `drawtext` needs libfreetype), and also on the `draw` contact-sheet footer. Cards stay events-free so the card cache survives a changed caption. Ticks are drawn only on the spin overlay's ribbon.

## Consequences

Positive:

- The honesty statement ships with the artifact; a typo'd events path cannot silently drop it.

Negative:

- The sentence is hard-coded; changing wording means editing code and tests (A-009).
- 2-D PIP overlay shows the caption but no ribbon ticks (observation from reading).

## Alternatives considered

- Skip a missing events file with a warning (rejected in the `load_events` docstring).

## Evidence

src/videocortex_spark/events.py; overlay.py; cli.py; tests/test_events.py; examples/encode-is-not-attention/; commits 61e1582, 12b5050, ca91bc8.
