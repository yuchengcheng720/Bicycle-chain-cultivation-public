# -*- coding: utf-8 -*-
"""Relay-BP invocation core: DEM-to-Relay input conversion and the plain (sequentially seeded)
RelayDecoder wrapper around the upstream ``relay_bp`` package.

Contents: the seven RELAY_KWARGS parameters, RelayDemInputs, dem_to_relay_inputs (unmerged
convention: one column per DEM error instruction, via ``_dem_to_unmerged``), the accessors
_detail_iterations/_detail_converged, and RelayDecoder.decode_batch, which takes the observable row
count from the DEM's num_observables. Only the unmerged convention is implemented; the module does
not depend on beliefmatching.

FastRelayDecoder in ``relay_fast.py`` is the production Relay backend of this release;
RelayDecoder here wraps upstream ``relay_bp`` 0.1.0, which is not part of the release (see
_vendor/README.md).

Parameter provenance. RELAY_KWARGS is the module default (alpha 0.85) and the tuning baseline;
it is deliberately left untouched so that every default construction and the corpus gates stay
reproducible. PRODUCTION_RELAY_OVERRIDES / production_relay_kwargs(<code>) record an intermediate
tuning stage on top of that baseline (BC(3,7): alpha 1.15 from a refinement campaign on the
[[42,6,6]] switching circuit; BC(3,13): the baseline values) and are kept because the corpus gates
and tests use them. They are not the parameters of the formal runs. The formal runs pass their
seven parameters explicitly: route 1 (BC(3,7)) uses switching/routes/route1.py
RELAY_KWARGS_ROUTE1 (alpha 1.15, gamma0 0.2, interval [-0.24, 0.54], pre_iter 40, num_sets 500,
set_max_iter 80, stop_nconv 5) and route 2 (BC(5,13)) uses route2production_gpu/config/decode.py
RELAY_PROD_KW, also recorded in switching/run/route2_magna.py (alpha 0.85, gamma0 0.2, interval
[-0.24, 0.48], pre_iter 60, num_sets 500, set_max_iter 60, stop_nconv 5); these are the values of
Table V of the paper. RelayDecoder(relay_kwargs=None) and the SoftOutputDecoder default path keep
using RELAY_KWARGS.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

# ---- module baseline values (the corpus gates pin them; the formal runs pass their own parameters, paper Table V) ----
RELAY_KWARGS = {
    "alpha": 0.85,
    "gamma0": 0.2,
    "gamma_dist_interval": (-0.24, 0.54),
    "num_sets": 400,
    "pre_iter": 80,
    "set_max_iter": 60,
    "stop_nconv": 5,
}

# ---- per-code overrides of the baseline (RELAY_KWARGS remains the module default / tuning baseline) ----
# Only keys differing from RELAY_KWARGS are listed; the other six parameters keep the baseline values.
# These are an intermediate tuning stage kept for the corpus gates and tests, not the formal-run
# parameters (those are RELAY_KWARGS_ROUTE1 in switching/routes/route1.py and RELAY_PROD_KW in
# route2production_gpu/config/decode.py, i.e. Table V of the paper; see the module docstring).
# The RelayDecoder(relay_kwargs=None) default path is unaffected.
#   BC(3,7)  [[42,6,6]]:  alpha 1.15 (refinement campaign on the switching circuit).
#   BC(3,13) [[78,6,10]]: the baseline values.
PRODUCTION_RELAY_OVERRIDES = {
    "BC(3,7)": {"alpha": 1.15},
    "BC(3,13)": {},          # = the baseline values
}


def production_relay_kwargs(code: str) -> dict:
    """Per-code production seven-parameter set = RELAY_KWARGS updated with PRODUCTION_RELAY_OVERRIDES[code]
    (unknown codes raise KeyError; no silent fallback)."""
    return {**RELAY_KWARGS, **PRODUCTION_RELAY_OVERRIDES[code]}


@dataclass(frozen=True)
class RelayDemInputs:
    """Sparse Relay-BP inputs derived from an undecomposed Stim DEM."""
    check_matrix: object
    observables_matrix: object
    error_priors: np.ndarray
    metadata: dict


def _dem_to_unmerged(dem):
    """Raw DEM -> unmerged (H, A, p): one column per error instruction (reference projection original)."""
    rows_H, cols_H, rows_A, cols_A, priors = [], [], [], [], []
    nD, nL = dem.num_detectors, dem.num_observables
    col = 0
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        priors.append(inst.args_copy()[0])
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                rows_H.append(t.val)
                cols_H.append(col)
            elif t.is_logical_observable_id():
                rows_A.append(t.val)
                cols_A.append(col)
        col += 1
    H = sparse.csr_matrix(
        (np.ones(len(rows_H), np.uint8), (rows_H, cols_H)), shape=(nD, col))
    A = sparse.csr_matrix(
        (np.ones(len(rows_A), np.uint8), (rows_A, cols_A)), shape=(nL, col))
    return H.tocsr(), A.tocsr(), np.asarray(priors, dtype=np.float64)


def dem_to_relay_inputs(dem) -> RelayDemInputs:
    """DEM -> Relay input (unmerged: one column per error instruction, no syndrome-mask merging)."""
    H, A, priors = _dem_to_unmerged(dem)
    if H.shape[0] != dem.num_detectors:
        raise ValueError("Relay check matrix detector dimension mismatch")
    if A.shape[0] != dem.num_observables:
        raise ValueError("Relay observables matrix dimension mismatch")
    if H.shape[1] != A.shape[1] or H.shape[1] != priors.shape[0]:
        raise ValueError("Relay matrices / priors column mismatch")
    return RelayDemInputs(
        check_matrix=H, observables_matrix=A, error_priors=priors,
        metadata={
            "decompose_errors": False, "unmerged": True,
            "num_detectors": int(dem.num_detectors),
            "num_observables": int(dem.num_observables),
            "num_errors": int(dem.num_errors),
            "num_error_mechanisms": int(H.shape[1]),
            "prior_min": float(np.min(priors)) if priors.size else None,
            "prior_max": float(np.max(priors)) if priors.size else None,
        },
    )


# ---- accessors for the relay_bp decoder's per-shot detail object ----
def _detail_iterations(detail) -> int:
    if hasattr(detail, "iterations"):
        return int(detail.iterations)
    decode_result = getattr(detail, "decode_result", None)
    if decode_result is not None and hasattr(decode_result, "iterations"):
        return int(decode_result.iterations)
    return 0


def _detail_converged(detail) -> bool:
    if hasattr(detail, "converged"):
        return bool(detail.converged)
    if hasattr(detail, "success"):
        return bool(detail.success)
    decode_result = getattr(detail, "decode_result", None)
    if decode_result is not None and hasattr(decode_result, "success"):
        return bool(decode_result.success)
    return False


class RelayDecoder:
    """Build once, decode per batch; seed injectable (distinct per worker process);
    relay_kwargs=None locks the seven parameters to RELAY_KWARGS."""

    def __init__(self, inputs: RelayDemInputs, *, seed: int = 0, relay_kwargs: dict | None = None):
        """relay_kwargs=None uses the current RELAY_KWARGS (the default path pinned by the corpus gates);
        a tuning harness may inject a full replacement dict (partial-merge merging is the caller's job,
        this class does not merge)."""
        import relay_bp

        self.inputs = inputs
        kwargs = dict(RELAY_KWARGS) if relay_kwargs is None else dict(relay_kwargs)
        kwargs["seed"] = int(seed)
        self._decoder = relay_bp.RelayDecoderF32(
            inputs.check_matrix, inputs.error_priors, **kwargs)
        self._runner = relay_bp.ObservableDecoderRunner(
            self._decoder, inputs.observables_matrix, include_decode_result=True)

    def decode_batch(self, detector_samples: np.ndarray):
        """Per-shot observable prediction plus convergence / iteration diagnostics.

        Returns dict(predicted (n,k) uint8, converged (n,) bool, iterations (n,) int32).
        """
        detectors = np.ascontiguousarray(detector_samples, dtype=np.uint8)
        n_det = int(self.inputs.metadata["num_detectors"])
        n_obs = int(self.inputs.metadata["num_observables"])
        if detectors.ndim != 2 or detectors.shape[1] != n_det:
            raise ValueError("detector_samples has the wrong shape")
        if detectors.shape[0] == 0:
            return {"predicted": np.zeros((0, n_obs), np.uint8),
                    "converged": np.zeros(0, bool), "iterations": np.zeros(0, np.int32)}
        details = self._runner.decode_observables_detailed_batch(
            detectors, parallel=False, progress_bar=False)
        predicted = np.asarray(
            [np.asarray(d.observables, dtype=np.uint8) for d in details],
            dtype=np.uint8).reshape(len(details), n_obs)
        return {
            "predicted": predicted,
            "converged": np.asarray([_detail_converged(d) for d in details], dtype=bool),
            "iterations": np.asarray([_detail_iterations(d) for d in details], dtype=np.int32),
        }
