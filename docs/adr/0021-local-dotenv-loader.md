# 0021. Load a checkout `.env` into the environment with a small in-house parser

## Status

Accepted, retrospective, inferred 2026-12-07

## Context

`spark.load_local_env` docstring: `huggingface_hub` reads `HF_TOKEN` from the environment and a local `.env` is the usual place; no python-dotenv dependency for one file. `.gitignore` ignores `.env` and `.env.*` except `.env.example` with the comment 'HF_TOKEN for gated Llama / pyannote'.

## Decision

`load_local_env` walks from the cwd upward (stopping at a directory with `.git` or `pyproject.toml`) and also checks the package's repo root, parses `KEY=VAL` lines (optional `export`, quotes, comments) and uses `os.environ.setdefault`, so existing env vars win. It runs at CLI start and in `apply_runtime_env`.

## Consequences

Positive:

- Gated model access works without exporting variables by hand; no extra dependency.

Negative:

- Any `.env` found by the upward walk is loaded, not only HF_TOKEN; behaviour of a stray parent `.env` inside the repo boundary is untested beyond one tmp-path test (A-011).

## Alternatives considered

- python-dotenv (avoided per docstring).

## Evidence

src/videocortex_spark/spark.py `load_local_env`; cli.py `main`; .gitignore; tests/test_device.py; commit e83ba42.
