# -*- coding: utf-8 -*-
"""SoftOutputDecoder external-DEM interface (dem= / sector_det_mask=, added for route 2) and
sector_matrices_from_dem.

The circuit is the route-1 default (BC(3,7), rebuilt from the switching module); the syndromes are
the first 40 rows of the relay_bp_bc corpus fixture:
1. DEM-level sector projection == circuit-filtering projection: both sectors' {(detector set,
   observable set): prior} agree (relative prior difference <= 1e-9), det_idx / obs_idx equal;
2. with the external DEM equal to the decoder's own DEM, the Relay output (predicted / converged /
   iterations) is bitwise identical to the default path and decode_ok equal; the soft quantities gap /
   g_eff / gap_aug / g_eff_aug agree to a relative difference <= 1e-9 (the two paths merge priors
   independently with different column orders - in practice only a final-ulp difference);
3. sector_det_mask: all-true == not given; after dropping some detectors no kept column touches a
   dropped detector, and the dropped-column counts and probability mass are recorded faithfully;
4. dimension mismatch -> ValueError.
The default path (no dem, no sector_det_mask) staying unaffected is pinned by the fast-backend
determinism gate (test_soft_output_fast.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
MODULE_ROOT = HERE.parent
SWITCHING = MODULE_ROOT.parent / "switching"
for _p in (str(MODULE_ROOT), str(HERE), str(SWITCHING)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

pytest.importorskip("relay_bp_bc")

from sector_matrices import observable_basis, sector_matrices, sector_matrices_from_dem  # noqa: E402
from soft_output_decoder import SoftOutputDecoder  # noqa: E402

RUN_SEED = 20261022


@pytest.fixture(scope="module")
def v1():
    from routes.route1 import build_route1
    from _vendor.relay_core import production_relay_kwargs
    from relay_bc_corpus import load_inputs
    inp = load_inputs()
    sw = build_route1(p=1e-3, version="stim")
    dets = inp["det"][:40]
    return sw, dict(production_relay_kwargs("BC(3,7)")), dets


def _cols(sec: dict) -> dict:
    H, A = sec["H"].tocsc(), sec["A"].tocsc()
    out = {}
    for j in range(H.shape[1]):
        key = (tuple(sorted(H[:, j].indices.tolist())), tuple(sorted(A[:, j].indices.tolist())))
        assert key not in out, "duplicate column within one sector"
        out[key] = float(sec["priors"][j])
    return out


def test_dem_projection_matches_circuit_projection(v1):
    sw = v1[0]
    dem = sw.circuit.detector_error_model(decompose_errors=False)
    ob = observable_basis(sw.observables)
    for s in (0, 1):
        a = sector_matrices(sw.circuit, sw.detector_basis, ob, s)
        b = sector_matrices_from_dem(dem, sw.detector_basis, ob, s)
        assert np.array_equal(a["det_idx"], b["det_idx"]) and np.array_equal(a["obs_idx"], b["obs_idx"])
        ca, cb = _cols(a), _cols(b)
        assert set(ca) == set(cb), f"sector {s} column sets differ: {len(set(ca) ^ set(cb))} columns"
        for k, pa in ca.items():
            assert abs(cb[k] - pa) <= 1e-9 * pa, (s, k, pa, cb[k])
        assert b["num_excluded_columns"] == 0 and b["excluded_mass"] == 0.0
        assert np.allclose(a["dangling_per_obs"], b["dangling_per_obs"], rtol=1e-9, atol=0)


def test_external_dem_same_relay_and_soft_output(v1):
    sw, rk, dets = v1
    ref = SoftOutputDecoder(sw, seed=RUN_SEED, relay_kwargs=rk, relay_backend="fast", row_cache_size=0)
    ext = SoftOutputDecoder(sw, seed=RUN_SEED, relay_kwargs=rk, relay_backend="fast", row_cache_size=0,
                            dem=sw.circuit.detector_error_model(decompose_errors=False))
    a, b = ref.decode(dets), ext.decode(dets)
    for k in ("predicted", "converged", "iterations"):
        assert np.asarray(a[k]).tobytes() == np.asarray(b[k]).tobytes(), k
    assert np.array_equal(a["decode_ok"], b["decode_ok"])
    for k in ("gap", "g_eff", "gap_aug", "g_eff_aug"):     # priors merged independently per path, final-ulp differences only
        x, y = np.asarray(a[k], np.float64), np.asarray(b[k], np.float64)
        assert np.array_equal(np.isfinite(x), np.isfinite(y)) and np.array_equal(x[~np.isfinite(x)], y[~np.isfinite(y)]), k
        assert np.allclose(x[np.isfinite(x)], y[np.isfinite(y)], rtol=1e-9, atol=1e-9), k


def test_sector_det_mask(v1):
    sw = v1[0]
    dem = sw.circuit.detector_error_model(decompose_errors=False)
    ob = observable_basis(sw.observables)
    nd = int(sw.num_detectors)
    full = [sector_matrices_from_dem(dem, sw.detector_basis, ob, s) for s in (0, 1)]
    allt = [sector_matrices_from_dem(dem, sw.detector_basis, ob, s, det_mask=np.ones(nd, bool)) for s in (0, 1)]
    for x, y in zip(full, allt):
        assert _cols(x) == _cols(y) and np.array_equal(x["det_idx"], y["det_idx"])
    layer = np.asarray(sw.detector_layer)
    mask = layer > 1
    total_mass = sum(float(i.args_copy()[0]) for i in dem.flattened() if i.type == "error")
    for s in (0, 1):
        sec = sector_matrices_from_dem(dem, sw.detector_basis, ob, s, det_mask=mask)
        assert np.all(mask[sec["det_idx"]]) and np.array_equal(
            sec["det_idx"], np.flatnonzero((np.asarray(sw.detector_basis) == s) & mask))
        assert sec["num_excluded_columns"] > 0 and 0 < sec["excluded_mass"] < total_mass
    dec = SoftOutputDecoder(sw, seed=RUN_SEED, relay_kwargs=v1[1], relay_backend="fast", row_cache_size=0,
                            dem=dem, sector_det_mask=mask)
    out = dec.decode(v1[2][:5])
    assert out["predicted"].shape == (5, sw.num_observables)


def test_external_dem_errors(v1):
    sw = v1[0]
    nd = int(sw.num_detectors)
    with pytest.raises(ValueError):
        SoftOutputDecoder(sw, relay_backend="fast", dem=stim_small_dem())
    with pytest.raises(ValueError):
        SoftOutputDecoder(sw, relay_backend="fast", sector_det_mask=np.ones(nd - 1, bool))
    with pytest.raises(ValueError):
        SoftOutputDecoder(sw, backend="mle", dem=sw.circuit.detector_error_model(decompose_errors=False))


def stim_small_dem():
    import stim
    return stim.DetectorErrorModel("error(0.1) D0 L0")
