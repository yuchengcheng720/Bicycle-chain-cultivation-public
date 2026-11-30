# -*- coding: utf-8 -*-
"""Campaign layer (pure CPU, never touches the decode path).

  identity.py    two-level identity: the A layer (algo_identity: package-code tree sha +
                 defaults digest + dependency code + assets + counting basis +
                 shots_per_chunk + seed domain) decides whether products may be merged; the
                 B layer (build_fingerprint: .so / torch / triton / nvcc / GPU) is recorded
                 only.
  rollup.py      per-wave merging (default) or full-chunk renumbered merging; A-layer
                 comparison + seed dedup.
  hieragg.py     hierarchical aggregation over chunk-form products.

Scope: route-2 T blocks only (the production format of bench_twopass_fullgpu
--production-out, route2_magna.CHUNK_FIELDS).
"""
from __future__ import annotations

VERSION = "2.0.0"
