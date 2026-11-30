"""The batched native entry equals per-combo native calls (bitwise); behavior when the batch entry is missing
(raise by default, allow_slow fallback with a warning); use_variant guards."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import FIX

L3 = FIX / "l3_r2_sync_zflag_b1_ring.base.magna"


def _draws(mf, fc, scale, b, seed):
    mat, k, _ = mf.FaultSampler(fc, scale).draw(np.random.default_rng(seed), b)
    return mat, k


def test_installed_magna_has_batch(mf):
    info = mf.magna_info()
    assert info["has_batch"], info
    assert mf.batch_available()
    if info["variant"] is None:
        assert info["distribution_version"].endswith("+" + mf.PATCH_TAG), info


def test_batch_equals_single_calls_l3(mf):
    """ell=3 route-2 zflag_b1 circuit (p sector): on multi-fault draws (scale 30, up to a dozen faults) the batch
    entry equals per-combo calls, bitwise."""
    fc = mf.FastCircuit(str(L3), nobs=6)
    assert fc.has_batch
    mat, k = _draws(mf, fc, 30.0, 1500, 20261019)
    assert k.max() >= 8
    a1, e1 = fc.evaluate(mat)
    a2, e2 = fc.evaluate(mat, force_python=True)
    assert np.array_equal(a1, a2) and np.array_equal(e1, e2)
    # the chunking boundary does not change the results
    a3, e3 = fc.evaluate(mat, chunk=7)
    assert np.array_equal(a1, a3) and np.array_equal(e1, e3)
    assert np.isfinite(a1).all() and (a1 >= 0).all() and (e1 <= a1 + 1e-15).all()


def test_batch_equals_single_calls_double(mf, fc_double):
    mat, k = _draws(mf, fc_double, 40.0, 2000, 7)
    a1, e1 = fc_double.evaluate(mat)
    a2, e2 = fc_double.evaluate(mat, force_python=True)
    assert np.array_equal(a1, a2) and np.array_equal(e1, e2)
    # list input (variable length) agrees with matrix input
    combos = [[int(i) for i in row if i >= 0] for row in mat[:200]]
    a4, e4 = fc_double.evaluate(combos)
    assert np.array_equal(a4, a1[:200]) and np.array_equal(e4, e1[:200])


def test_batch_rejects_bad_index(mf, fc_double):
    with pytest.raises(Exception):
        fc_double._native.sample_selected_many(fc_double.handle, fc_double.rng,
                                               np.array([[10 ** 9]], np.int64).tobytes(), 1)


def test_missing_batch_raises_by_default(mf, fc_double, monkeypatch):
    """Simulate an unpatched magna (delete _native.sample_selected_many): by default raise MagnaBatchUnavailable
    with the vendored-wheel installation hint."""
    from magna import _native
    mat, _ = _draws(mf, fc_double, 40.0, 300, 11)
    ref = fc_double.evaluate(mat)
    monkeypatch.delattr(_native, "sample_selected_many")
    assert not mf.batch_available()
    with pytest.raises(mf.MagnaBatchUnavailable) as ei:
        mf.FastCircuit(str(FIX / "enum_double_uniform_T.magna"), nobs=1)
    assert "pip install --no-deps" in str(ei.value) and "allow_slow" in str(ei.value)
    with pytest.raises(mf.MagnaBatchUnavailable):
        mf.require_batch()
    with pytest.warns(RuntimeWarning, match="allow_slow"):
        fc = mf.FastCircuit(str(FIX / "enum_double_uniform_T.magna"), nobs=1, allow_slow=True)
    assert fc.has_batch is False and fc.allow_slow
    a, e = fc.evaluate(mat)                       # falls back to per-combo native calls; bitwise equal to the batch version
    assert np.array_equal(a, ref[0]) and np.array_equal(e, ref[1])


def test_use_variant_guards(mf, fc_double, tmp_path):
    with pytest.raises(RuntimeError, match="use_variant"):
        mf.use_variant(str(tmp_path))
    mf.use_variant(None)                           # None: no-op
    assert mf.magna_info()["has_batch"]


def test_fastcircuit_requires_nobs_or_task(mf):
    with pytest.raises(ValueError):
        mf.FastCircuit(str(FIX / "enum_double_uniform_T.magna"))
