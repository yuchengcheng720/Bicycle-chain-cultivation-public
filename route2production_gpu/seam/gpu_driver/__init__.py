# -*- coding: utf-8 -*-
"""magna GPU query-replay engine — production subset.

Package layout:
* ``nvrtc_engine`` — single-kernel NVRTC 13-query engine (production path).
* ``twopass_gpu`` — pass-1 v2 kernel, device settlement, host mirrors.
* ``cuda_graph`` / ``engine_cache`` — graph replay and build-product cache.
* ``derive_gpu`` / ``history_batch`` / ``torch_engine`` — data-dependent per-lane
  rescue paths of the NVRTC engine (gate-reject history lanes, reference-only
  network queries); reached in normal production.
* ``mg*`` — CPU single-lane exact reference semantics (per-lane residual path).
* ``schedule_io`` — schedule npz contract and in-memory snapshot parsing.

The synthetic self-test (``synth``) and the CLI entry (``engine``) were not
carried over.
"""
