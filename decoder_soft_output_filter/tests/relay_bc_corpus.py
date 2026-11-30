# -*- coding: utf-8 -*-
"""Shared corpus and helpers of the three relay_bp_bc gates (test_relay_bc_gates.py).

Corpus (fixtures/relay_bc_corpus_inputs.npz, frozen): the undecomposed DEM of the route-1 default
stim circuit (switching module routes/route1.py build_route1(), p=1e-3) as (H, priors, A) plus
syndrome rows in four groups:
  group 0 zero syndrome (1 row); 1 typical (the first unique nonzero syndromes in sampling order,
  taking only shots with first_layer > 1, the same decode set as the formal entry point);
  2 hard (the heaviest unique syndromes from a large sample pool); 3 random (density-0.1 random
  syndromes, usually inconsistent with H -> non-convergent, all legs exhausted).
The parameter sets are frozen inside the fixture (they do not follow later changes of
production_relay_kwargs): prod = an intermediate BC(3,7) parameter set (alpha 1.15, gamma0 0.2,
gamma_dist_interval (-0.24, 0.54), num_sets 400, pre_iter 80, set_max_iter 60, stop_nconv 5; the bitwise gates do
not use the Table V parameters - the name "prod" is a fixture key); alt = generic alpha 0.85,
num_sets 50, stop_nconv 1 (covers the early-return-on-first-converged-leg branch and short leg
counts). Sub-corpora: prod (all rows, f32), alt (a subset, f32), f64 (a subset, prod parameters,
f64 decoder).
"""
from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

HERE = Path(__file__).resolve().parent
MODULE_ROOT = HERE.parent
INPUTS = HERE / "fixtures" / "relay_bc_corpus_inputs.npz"
EXPECTED_REF = HERE / "fixtures" / "relay_bc_corpus_expected_ref.npz"
SUBCORPORA = ("prod", "alt", "f64")
N_POST_FULL = 4                       # gate B: the first 4 rows per sub-corpus store whole posteriors,
                                      # all other rows store blake2b-128 digests
GROUP_NAMES = {0: "zero", 1: "typical", 2: "hard", 3: "random"}


def _ensure_path():
    if str(MODULE_ROOT) not in sys.path:
        sys.path.insert(0, str(MODULE_ROOT))


@functools.lru_cache(maxsize=1)
def load_inputs(path: str = str(INPUTS)):
    """-> dict(H csr, A csr, priors, det (N, ndet) uint8, group (N,), meta dict, params {name: kwargs})."""
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    H = sparse.csr_matrix((np.ones(z["H_indices"].shape[0], np.uint8), z["H_indices"], z["H_indptr"]),
                          shape=tuple(z["H_shape"]))
    A = sparse.csr_matrix((np.ones(z["A_indices"].shape[0], np.uint8), z["A_indices"], z["A_indptr"]),
                          shape=tuple(z["A_shape"]))
    ndet = int(z["H_shape"][0])
    det = np.unpackbits(z["det_packed"], axis=1, count=ndet, bitorder="little").astype(np.uint8)
    params = {k: dict(v, gamma_dist_interval=tuple(v["gamma_dist_interval"])) for k, v in meta["params"].items()}
    return {"H": H, "A": A, "priors": z["priors"].copy(), "det": det, "group": z["group"].copy(),
            "run_seed": int(meta["run_seed"]), "meta": meta, "params": params}


def subcorpus(name: str, inp: dict | None = None) -> tuple[np.ndarray, dict, str]:
    """Sub-corpus -> (row indices, seven parameters, precision)."""
    inp = inp or load_inputs()
    g = inp["group"]
    idx = np.arange(g.shape[0])
    if name == "prod":
        return idx, inp["params"]["prod"], "f32"
    if name == "alt":
        rows = np.concatenate([idx[g == 0], idx[g == 1][:30], idx[g == 2][:10], idx[g == 3]])
        return rows, inp["params"]["alt"], "f32"
    if name == "f64":
        rows = np.concatenate([idx[g == 0], idx[g == 1][:16], idx[g == 2][:8]])
        return rows, inp["params"]["prod"], "f64"
    raise KeyError(name)


def make_decoder(params: dict, precision: str = "f32", cache_size: int = 0, check_version: bool = True):
    _ensure_path()
    from _vendor.relay_fast import FastRelayDecoder
    inp = load_inputs()
    return FastRelayDecoder((inp["H"], inp["priors"], inp["A"]), run_seed=inp["run_seed"], relay_kwargs=params,
                            cache_size=cache_size, precision=precision, check_version=check_version)


def post_digest(post: np.ndarray) -> np.ndarray:
    """(n, cols) f64 -> (n, 16) uint8: per-row blake2b-128 over the little-endian float64 bytes."""
    import hashlib
    p = np.ascontiguousarray(post, dtype="<f8")
    return np.array([np.frombuffer(hashlib.blake2b(r.tobytes(), digest_size=16).digest(), np.uint8) for r in p],
                    dtype=np.uint8).reshape(p.shape[0], 16)


# ---- gate C multiprocessing worker (each spawn subprocess builds its own decoder from H/A/priors) ----
_WORKER = {}


def worker_init(module_root: str, tests_dir: str, params: dict, cache_size: int) -> None:
    for p in (module_root, tests_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    _WORKER["dec"] = make_decoder(params, cache_size=cache_size)


def worker_decode(det: np.ndarray) -> dict:
    r = _WORKER["dec"].decode_batch(det)
    return {k: r[k] for k in ("predicted", "converged", "iterations", "iterations_raw", "n_conv_legs")}
