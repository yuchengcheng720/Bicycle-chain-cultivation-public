# -*- coding: utf-8 -*-
"""CSS sector projection: switching circuit -> per-sector (H, A, p) for the BP-OSD sub-problems of the
forced-gap soft output.

Method (as in the sector projection of the authors' earlier in-house decoder this module was adapted
from, called "the reference" below; it is not third-party code): copy the circuit, keep only
the DETECTOR annotations of one sector (and that sector's OBSERVABLE_INCLUDE entries, renumbered to
0..k-1), let stim regenerate the undecomposed DEM from the filtered circuit, then build one column
per error instruction after re-parsing the persisted text (unmerged).

Difference from the reference: the reference circuit has a single observable class (Z-basis rings;
forced problems exist in one sector only), while this circuit's 12 observables split over two
sectors:
  sector 0 (X-check detectors, detector_basis == 0): detects Z-type physical errors;
          observables = Xbar_d * X_R (description-string head "Xbar_ring")
  sector 1 (Z-check detectors, detector_basis == 1): detects X-type physical errors;
          observables = Zbar_d * Z_R (description-string head "Zbar_ring")
Sector membership is taken from the switching module's interface (``SwitchCircuit.detector_basis`` and
``SwitchCircuit.observables``), never from coordinates. Consistency self-checks: sector 1 has no
dangling columns (circuit distance >= 3) and sector 0's dangling columns are exactly the 6 p_init
mechanisms (pinned in tests).

sector_matrices_from_dem (used by SoftOutputDecoder's external-DEM interface): the same projection
done directly on a DEM (no circuit filtering), with an optional det_mask that keeps only columns whose
detectors all fall inside the mask (the layer >= 4 sub-DEM of route 2); without a mask it yields the
same column set and priors as sector_matrices (pinned in tests/test_external_dem.py). The original
sector_matrices and the default decoding path are unchanged.
"""
from __future__ import annotations

import numpy as np
import stim

from _vendor.relay_core import _dem_to_unmerged


def observable_basis(descriptions: list[str]) -> np.ndarray:
    """Observable description strings -> sector (0 = X-check sector / Xbar type, 1 = Z-check sector / Zbar type)."""
    out = []
    for d in descriptions:
        head = d.split(":", 1)[-1].split("*", 1)[0]      # e.g. "ring(0, 0): Xbar_ring * X_ref0 (...)" -> " Xbar_ring "
        has_x, has_z = "Xbar" in head, "Zbar" in head
        if has_x == has_z:
            raise ValueError(f"cannot determine the observable's sector: {d!r}")
        out.append(0 if has_x else 1)
    return np.asarray(out, dtype=np.int8)


def filter_circuit(circuit: stim.Circuit, keep_det: np.ndarray, obs_map: dict[int, int]) -> stim.Circuit:
    """Copy of the circuit: keep only DETECTOR with keep_det[i] true; OBSERVABLE_INCLUDE(k) keeps only
    k in obs_map, renumbered to obs_map[k]."""
    out = stim.Circuit()
    idx = 0
    for inst in circuit.flattened():
        if inst.name == "DETECTOR":
            if keep_det[idx]:
                out.append(inst.name, inst.targets_copy(), inst.gate_args_copy())
            idx += 1
        elif inst.name == "OBSERVABLE_INCLUDE":
            k = int(inst.gate_args_copy()[0])
            if k in obs_map:
                out.append(inst.name, inst.targets_copy(), [obs_map[k]])
        else:
            out.append(inst.name, inst.targets_copy(), inst.gate_args_copy())
    if idx != len(keep_det):
        raise ValueError("keep_det length does not match the circuit's detector count")
    return out


def sector_matrices(circuit: stim.Circuit, detector_basis: np.ndarray, obs_basis: np.ndarray, sector: int) -> dict:
    """Sector (H, A, priors) and index tables. det_idx / obs_idx are the sector's detector / observable
    indices in the full circuit."""
    detector_basis = np.asarray(detector_basis)
    det_idx = np.flatnonzero(detector_basis == sector)
    obs_idx = np.flatnonzero(np.asarray(obs_basis) == sector)
    projected = filter_circuit(circuit, detector_basis == sector, {int(k): j for j, k in enumerate(obs_idx)})
    dem = projected.detector_error_model(decompose_errors=False)   # no text round-trip: use the stim object directly
    if dem.num_detectors != len(det_idx) or dem.num_observables != len(obs_idx):
        raise ValueError("sector DEM dimensions do not match")
    H, A, priors = _dem_to_unmerged(dem)
    no_det = np.asarray(H.sum(axis=0)).ravel() == 0
    dangling = np.zeros(len(obs_idx))
    for c in np.flatnonzero(no_det):
        for o in A[:, c].nonzero()[0]:
            dangling[o] += priors[c]
    return {"sector": int(sector), "H": H, "A": A, "priors": priors, "det_idx": det_idx, "obs_idx": obs_idx,
            "num_columns": int(H.shape[1]), "dangling_per_obs": dangling,
            "num_dangling_columns": int((no_det & (np.asarray(A.sum(axis=0)).ravel() > 0)).sum())}


def sector_matrices_from_dem(dem: stim.DetectorErrorModel, detector_basis: np.ndarray, obs_basis: np.ndarray,
                             sector: int, det_mask: np.ndarray | None = None) -> dict:
    """Sector projection at the DEM level (used by SoftOutputDecoder's external-DEM interface; the
    circuit-filtering sector_matrices above is unchanged).

    Per error instruction: when det_mask is given, a column with any detector outside the mask is
    dropped entirely (the "sub-DEM": route 2 passes layer > 3 - layers <= 3 are hard-postselected and
    accepted shots are all zero there, so columns triggered by those detectors alone must not appear);
    every other column keeps only this sector's detectors (inside the mask) and this sector's
    observables, renumbered. Columns empty in both projections after filtering are dropped; identical
    projected columns are merged as independent XOR probabilities (p <- p + q - 2pq, the same merging
    stim applies when generating a DEM from a filtered circuit), column order = first occurrence.
    Returns the same keys as sector_matrices plus num_excluded_columns (dropped original DEM columns)
    and excluded_mass (their probability sum)."""
    basis = np.asarray(detector_basis)
    nd = len(basis)
    if dem.num_detectors != nd:
        raise ValueError(f"DEM detector count {dem.num_detectors} != detector_basis length {nd}")
    ob = np.asarray(obs_basis)
    if dem.num_observables != len(ob):
        raise ValueError("DEM observable count does not match obs_basis length")
    mask = np.ones(nd, bool) if det_mask is None else np.asarray(det_mask, dtype=bool)
    if mask.shape != (nd,):
        raise ValueError("det_mask length must equal the detector count")
    det_idx = np.flatnonzero((basis == sector) & mask)
    obs_idx = np.flatnonzero(ob == sector)
    dmap = np.full(nd, -1, dtype=np.int64)
    dmap[det_idx] = np.arange(len(det_idx))
    omap = np.full(len(ob), -1, dtype=np.int64)
    omap[obs_idx] = np.arange(len(obs_idx))
    merged: dict = {}
    n_excl, m_excl = 0, 0.0
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        ds, os_ = [], []
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                ds.append(t.val)
            elif t.is_logical_observable_id():
                os_.append(t.val)
        if not all(mask[d] for d in ds):
            n_excl += 1
            m_excl += p
            continue
        # repeated targets inside one error instruction count mod 2 (stim normally never emits them)
        dk = tuple(sorted(x for x, c in _odd(dmap[d] for d in ds if dmap[d] >= 0)))
        ok = tuple(sorted(x for x, c in _odd(omap[o] for o in os_ if omap[o] >= 0)))
        if not dk and not ok:
            continue
        q = merged.get((dk, ok), 0.0)
        merged[(dk, ok)] = q + p - 2.0 * q * p
    keys = list(merged)
    ncol = len(keys)
    rH = [d for dk, _ in keys for d in dk]
    cH = [j for j, (dk, _) in enumerate(keys) for _ in dk]
    rA = [o for _, ok in keys for o in ok]
    cA = [j for j, (_, ok) in enumerate(keys) for _ in ok]
    from scipy import sparse
    H = sparse.csr_matrix((np.ones(len(rH), np.uint8), (rH, cH)), shape=(len(det_idx), ncol))
    A = sparse.csr_matrix((np.ones(len(rA), np.uint8), (rA, cA)), shape=(len(obs_idx), ncol))
    priors = np.asarray([merged[k] for k in keys], dtype=np.float64)
    no_det = np.asarray(H.sum(axis=0)).ravel() == 0
    dangling = np.zeros(len(obs_idx))
    for c in np.flatnonzero(no_det):
        for o in A[:, c].nonzero()[0]:
            dangling[o] += priors[c]
    return {"sector": int(sector), "H": H.tocsr(), "A": A.tocsr(), "priors": priors, "det_idx": det_idx,
            "obs_idx": obs_idx, "num_columns": int(ncol), "dangling_per_obs": dangling,
            "num_dangling_columns": int((no_det & (np.asarray(A.sum(axis=0)).ravel() > 0)).sum()),
            "num_excluded_columns": int(n_excl), "excluded_mass": float(m_excl)}


def _odd(items):
    """Mod-2 counting: return (element, count) pairs with an odd count."""
    cnt: dict = {}
    for x in items:
        cnt[int(x)] = cnt.get(int(x), 0) + 1
    return [(x, c) for x, c in cnt.items() if c % 2]
