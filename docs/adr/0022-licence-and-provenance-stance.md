# 0022. MIT wrapper that never vendors the non-commercial model, with licence terms documented up front

## Status

Accepted, retrospective, inferred 2026-12-07

## Context

TRIBE v2 code and weights are CC-BY-NC-4.0; Llama-3.2-3B is gated under its own community licence; other encoders carry their own terms (`NOTICE.md`, README Licence).

## Decision

The wrapper is MIT (`LICENSE`, `pyproject.toml`). Nothing from tribev2, the weights, or whisperx is vendored; they are fetched at runtime (`weights.py`, `uvx`). `NOTICE.md` lists each encoder's terms and the attribution; the deck footer repeats 'CC-BY-NC model' and the Dockerfile copies `NOTICE.md`. The example recipe tells users to film their own clip rather than download others' footage.

## Consequences

Positive:

- Licence obligations are visible to every user and in the container.

Negative:

- MIT wrapper around a non-commercial model can be misread as commercially usable; NOTICE says neither is available for commercial use.

## Alternatives considered

- Not evidenced.

## Evidence

LICENSE; NOTICE.md; README.md Licence; pyproject.toml; Dockerfile; src/videocortex_spark/web/static/index.html; commits e83ba42, ca91bc8.
