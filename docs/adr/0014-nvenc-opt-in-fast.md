# 0014. Make NVENC an opt-in `--fast` encode that falls back to libx264

## Status

Accepted, retrospective, inferred 2026-12-07

## Context

README: `--fast` is NVENC (`h264_nvenc`), not VideoToolbox; stock Ubuntu ffmpeg often has no NVENC; GB10 has one NVENC and one NVDEC.

## Decision

`spark.video_encode_args(fast, crf)` returns NVENC args (preset p4, tune hq, vbr cq 19, 8M, high profile, yuv420p) only when `fast` and the ffmpeg binary lists `h264_nvenc`; otherwise libx264 crf 16 medium. `doctor.check_nvenc` warns when absent. Default (not `--fast`) is software encode.

## Consequences

Positive:

- Same command works on a Spark with or without NVENC ffmpeg.

Negative:

- Quality/size differs between the two paths; not compared in repo.

## Alternatives considered

- Always NVENC; always software (not evidenced).

## Evidence

src/videocortex_spark/spark.py; doctor.py; overlay.py; tests/test_device.py; commit e83ba42.
