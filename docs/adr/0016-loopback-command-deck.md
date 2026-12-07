# 0016. Serve the command deck on stdlib HTTP, loopback only, one job at a time

## Status

Accepted, retrospective, inferred 2026-12-07

## Context

`web/server.py` and `web/runner.py` docstrings: stdlib HTTP, no FastAPI; a render is minutes of GB10; no WebSocket and no extra dependency. The deck can launch encodes and delete run folders, so exposure matters.

## Decision

`serve` refuses a non-loopback `--host`; `ThreadingHTTPServer` binds loopback; the `Host` header is pinned to a loopback name and the listener port (DNS-rebinding defence); `/api/` and `/media/` also refuse non-loopback peers; POST bodies need `application/json`, a Content-Length and a 64 KB cap; security headers (nosniff, `X-Frame-Options: DENY`, no-referrer) are added to every response; media is served by suffix allowlist with run ids restricted to a single path component inside the runs dir; Range requests are supported for video. A single `_BUSY` lock allows one job; jobs live in an in-memory ring (max 25 jobs, 200 events); the browser polls every 1.5 s. `set_job_handler` is a test hook so tests never load TRIBE.

## Consequences

Positive:

- Small attack surface, no new dependencies, tested for traversal, bad Host and non-JSON POSTs (`tests/test_web.py`).

Negative:

- Jobs and history are lost on restart; second job gets HTTP 409.
- There is no authentication beyond loopback (A-008).

## Alternatives considered

- FastAPI/WebSocket (rejected in docstring); a job queue ("not something to queue behind").

## Evidence

src/videocortex_spark/web/server.py; runner.py; static/index.html; tests/test_web.py; commits e83ba42, 3e997a8, dddc594.
