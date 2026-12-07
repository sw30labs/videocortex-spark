# 0019. Name active regions with nilearn's Destrieux surface atlas on fsaverage5 vertex order

## Status

Accepted, retrospective, inferred 2026-12-07

## Context

`regions.py`: a coloured bump says something happened; a region name is a claim a reviewer can read. The docstring states nilearn's Destrieux atlas ships at 10242 vertices per hemisphere, the same order as fsaverage5, and that a mesh-edge label agreement of ~87% was verified (a wrong ordering gives ~1%). That verification is not reproduced in the repo's tests.

## Decision

`load_region_labels` fetches the atlas, offsets right-hemisphere ids so one bincount covers both, and treats region 0 (medial wall) as unlabelled and excluded from ranking. `top_regions_per_tr` ranks by mean |signal| per region (k=3). Every consumer (contact sheet, overlay, export, sonify) catches atlas failures and continues without names.

## Consequences

Positive:

- Plates and overlays carry readable labels; offline use still works.

Negative:

- Atlas is downloaded on first use (not bundled), so first run needs network; ranking by mean |x| is not the same as thresholded activation (the `min_signum` parameter exists but callers use the default 0) (observation from reading).

## Alternatives considered

- Unlabelled blobs only.

## Evidence

src/videocortex_spark/regions.py; render.py; export.py; sonify.py; tests/test_viz_polish.py; commit e83ba42.
