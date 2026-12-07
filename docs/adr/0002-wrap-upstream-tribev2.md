# 0002. Wrap upstream TRIBE v2 and patch it at runtime instead of forking it

## Status

Accepted, retrospective, inferred 2026-12-07

## Context

The model code and weights belong to Meta (`facebookresearch/tribev2`, `facebook/tribev2`). `__init__.py` says upstream owns the model and this package owns everything around it. `patches.py` says each patch names the upstream code it compensates for so it can be deleted when upstream catches up, and was "written against facebookresearch/tribev2 @ main".

## Decision

`model.load_model` returns the unwrapped upstream `TribeModel` ("we deliberately don't wrap it"). Spark-specific behaviour is applied by (a) dotted-path config overrides at load time, (b) a monkeypatch of `neuralset.extractors.text.HuggingFaceText._load_model`, and (c) a context manager that rewrites `subprocess.run` for the `uvx whisperx` command. `tribev2` is an optional extra installed from a git URL.

## Consequences

Positive:

- No fork to maintain; anything upstream adds is reachable directly.
- Each workaround is isolated and individually removable.

Negative:

- Patches reach into upstream internals (class attribute, command line shape) and can break silently when upstream changes; the repo pins no tribev2 commit (A-002).
- Global `subprocess.run` replacement inside `whisperx_compat` is process-wide for the duration of the block.

## Alternatives considered

- Fork tribev2 and edit it (not evidenced as considered).

## Evidence

src/videocortex_spark/model.py; patches.py; pyproject.toml `[project.optional-dependencies].predict`; commit e83ba42.
