# -*- coding: utf-8 -*-
"""Curves and statistics: layering, bit masks, full threshold sweep vs brute force, Wilson, the
W = R+1 baseline."""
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

from acceptance_curve import (NO_DETECTION, failure_metrics, first_detection_layer, max_retention_at,  # noqa: E402
                              resid_bits, summarize, sweep, unpack_bits, wilson_interval)
from routes.route1 import stim_weighted_failure  # noqa: E402


def test_first_detection_layer():
    layer = np.array([1, 1, 2, 3, 3])
    dets = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 1, 0], [0, 1, 1, 1, 0], [0, 0, 1, 0, 1]], bool)
    assert first_detection_layer(dets, layer).tolist() == [NO_DETECTION, 3, 1, 2]


def test_resid_bits_roundtrip_and_weighted_matches_upstream():
    rng = np.random.default_rng(1)
    obs = rng.integers(0, 2, (500, 12)).astype(np.uint8)
    pred = (rng.random((500, 12)) < 0.1).astype(np.uint8)
    m = resid_bits(obs, pred)
    assert np.array_equal(unpack_bits(m, 12), obs ^ pred)
    fm = failure_metrics(m)
    assert np.array_equal(fm["any"], (obs ^ pred).any(axis=1))
    assert np.allclose(fm["weighted"], stim_weighted_failure(obs ^ pred)[1])


def test_sweep_matches_bruteforce():
    rng = np.random.default_rng(2)
    n = 400
    conf = np.round(rng.normal(5, 3, n), 1)
    conf[:5] = np.nan
    fail = rng.random(n) < 1 / (1 + np.exp(np.nan_to_num(conf, nan=-5.0)))
    hard = rng.random(n) < 0.7
    cur = sweep(n, hard, conf, fail)
    for j in range(0, len(cur["tau"]), 7):
        t = cur["tau"][j]
        keep = hard & (np.nan_to_num(conf, nan=-np.inf) >= t)
        assert cur["n_keep"][j] == keep.sum()
        assert cur["fail_count"][j] == fail[keep].sum()
        assert cur["retention"][j] == pytest.approx(keep.sum() / n)
    assert np.all(np.diff(cur["retention"]) <= 0)
    best = max_retention_at(cur, 0.05)
    ok = cur["err"] <= 0.05
    assert best["retention"] == pytest.approx(cur["retention"][ok].max())


def test_wilson():
    lo, hi = wilson_interval(0, 1000)
    assert lo == 0.0 and hi == pytest.approx(0.0038267, rel=1e-3)
    lo, hi = wilson_interval(50, 1000)
    assert lo < 0.05 < hi


def test_summarize_full_hard_baseline_uses_raw():
    first = np.array([NO_DETECTION, NO_DETECTION, 1, 3, 2], np.uint8)
    raw = np.array([0, 1, 5, 0, 0], np.uint16)
    resid = np.array([0, 1, 0, 0, 1], np.uint16)
    data = {"decoded": np.ones(5, bool), "resid": resid, "raw_obs": raw,
            "g_eff": np.array([14.0, 14.0, 3.0, 9.0, 1.0]), "g_eff_aug": np.array([14.0, 14.0, 3.0, 9.0, 0.5])}
    s = summarize(first, data, [0, 2, 7], [1e-1], rounds=6)
    assert s["windows"]["7"]["hard_keep"] == 2 and s["windows"]["7"]["any"]["fail_count"] == 1
    assert s["windows"]["7"]["decoded_equals_raw"]
    assert s["windows"]["2"]["hard_keep"] == 3
    assert s["windows"]["0"]["any"]["no_gap_filter"]["fail_count"] == 2
    cur = s["windows"]["0"]["any"]["g_eff_aug"]["_curve"]
    assert cur["tau"].tolist() == [0.5, 3.0, 9.0, 14.0] and cur["fail_count"].tolist() == [2, 1, 1, 1]


# =====================================================================================
# Per-state (per_ring) metrics (the paper's Megaquop-route section: failed rings per shot / 2l,
# operating points chosen on the any curve)
# =====================================================================================
def test_per_ring_metric_bruteforce_and_any_weighted_unchanged():
    from acceptance_curve import default_ring_pairs
    rng = np.random.default_rng(11)
    bits = (rng.random((2000, 12)) < 0.08).astype(np.uint8)
    m = resid_bits(bits, np.zeros_like(bits))
    fm = failure_metrics(m)
    assert default_ring_pairs(12) == [(r, r + 6) for r in range(6)]
    brute = np.array([sum(bool(b[r] or b[r + 6]) for r in range(6)) / 6 for b in bits])
    assert np.array_equal(fm["per_ring"], brute)
    assert np.array_equal(fm["any"], bits.any(axis=1))                       # any unchanged
    assert np.allclose(fm["weighted"], stim_weighted_failure(bits)[1])       # weighted unchanged
    assert np.all(fm["per_ring"][fm["any"]] >= 1 / 6) and np.all(fm["per_ring"][~fm["any"]] == 0)
    # per_ring_weighted: single-ring weight = the w_d of stim_weighted_failure (only Xbar*X_R flipped
    # -> 1, Zbar*Z_R flipped (double flips included) -> 1/2), linear average across rings
    wd, _ = stim_weighted_failure(bits)
    assert np.allclose(fm["per_ring_weighted"], wd.mean(axis=1))
    brute_w = np.array([sum(1.0 if (b[r] and not b[r + 6]) else 0.5 if b[r + 6] else 0.0 for r in range(6)) / 6
                        for b in bits])
    assert np.array_equal(fm["per_ring_weighted"], brute_w)
    assert np.all(fm["per_ring_weighted"] <= fm["per_ring"]) and np.all(fm["per_ring_weighted"] >= fm["per_ring"] / 2)
    one = np.zeros((3, 12), np.uint8); one[0, 2] = 1; one[1, 8] = 1; one[2, [2, 8]] = 1   # ring 2: Zbar / Xbar / Ybar residual
    f1 = failure_metrics(resid_bits(one, np.zeros_like(one)))
    assert np.allclose(f1["per_ring_weighted"] * 6, [1.0, 0.5, 0.5]) and np.allclose(f1["per_ring"] * 6, [1, 1, 1])
    # custom layout: pairing rings as (2r, 2r+1) counts by that layout
    pairs = [(2 * r, 2 * r + 1) for r in range(6)]
    alt = failure_metrics(m, ring_pairs=pairs)["per_ring"]
    assert np.array_equal(alt, np.array([sum(bool(b[2 * r] or b[2 * r + 1]) for r in range(6)) / 6 for b in bits]))


def test_v1_observable_ring_layout_from_circuit(switch):
    """Route-1 stim circuit: observable r = Xbar*X_ref_r of rings()[r], observable r+6 = the same
    ring's Zbar*Z_ref_r (verified from the MPP supports)."""
    from acceptance_curve import observable_ring_layout
    from bc_code import BC_L, ring_qubits, rings
    pairs = observable_ring_layout(switch.circuit)
    assert pairs == [(r, r + 6) for r in range(6)]
    # support = the ring's 7 data qubits + the reference qubit (refs are numbered n + 2*nchk + r)
    flat = switch.circuit.flattened()
    groups_all = [g for inst in flat if inst.name == "MPP" for g in inst.target_groups()]
    last12 = groups_all[-12:]                              # tail: 6 Xbar*X_R first, then 6 Zbar*Z_R (stim may merge adjacent MPPs)
    for pauli, groups in (("X", last12[:6]), ("Z", last12[6:])):
        for r, (d, grp) in enumerate(zip(rings(BC_L), groups)):
            qs = sorted(t.value for t in grp)
            assert all((t.is_x_target if pauli == "X" else t.is_z_target) for t in grp)
            assert qs == sorted(list(ring_qubits(d, BC_L, 7)) + [42 + 42 + r])


def test_observable_ring_layout_rejects_malformed():
    import stim
    from acceptance_curve import observable_ring_layout
    bad_mixed = stim.Circuit("MPP X0*Z1\nOBSERVABLE_INCLUDE(0) rec[-1]")
    with pytest.raises(ValueError):
        observable_ring_layout(bad_mixed)
    bad_unpaired = stim.Circuit("MPP X0*X1 X2*X3\nOBSERVABLE_INCLUDE(0) rec[-2]\nOBSERVABLE_INCLUDE(1) rec[-1]")
    with pytest.raises(ValueError):
        observable_ring_layout(bad_unpaired)
    ok = stim.Circuit("MPP X0*X1 Z0*Z1\nOBSERVABLE_INCLUDE(0) rec[-2]\nOBSERVABLE_INCLUDE(1) rec[-1]")
    assert observable_ring_layout(ok) == [(0, 1)]


def test_summarize_per_ring_at_any_operating_point():
    """per_ring sections: the operating-point tau is chosen on the any curve (same tau / n_keep /
    retention as any's point), err = the per_ring mean over the kept set; the any / weighted section
    structure is unchanged; pure-hard windows report per_ring of the raw observables."""
    rng = np.random.default_rng(5)
    n = 3000
    first = rng.choice(np.array([1, 2, 3, NO_DETECTION], np.uint8), n, p=[0.2, 0.1, 0.1, 0.6])
    conf = np.round(rng.normal(6, 3, n), 2)
    pflip = 1 / (1 + np.exp(conf))
    bits = (rng.random((n, 12)) < pflip[:, None] * 0.5).astype(np.uint8)
    resid = resid_bits(bits, np.zeros_like(bits))
    raw = resid.copy()
    raw[first == NO_DETECTION] = resid[first == NO_DETECTION]
    data = {"decoded": np.ones(n, bool), "resid": resid, "raw_obs": raw, "g_eff": conf, "g_eff_aug": conf - 0.1}
    s = summarize(first, data, [1, 3], [1e-2, 3e-2], rounds=2)
    row = s["windows"]["1"]
    assert set(row) == {"hard_keep", "hard_retention", "any", "weighted", "per_ring", "per_ring_weighted",
                        "per_ring_counts"}
    pr = row["per_ring"]
    assert pr["selection"] == "any" and "_curve" not in pr["g_eff_aug"]
    fm = failure_metrics(resid)
    hard = first > 1
    assert pr["no_gap_filter"]["err"] == pytest.approx(fm["per_ring"][hard].mean())
    for t in ("1e-02", "3e-02"):
        pa = row["any"]["g_eff_aug"]["targets"][t]["point"]
        pp = pr["g_eff_aug"]["targets"][t]["point"]
        assert pa is not None and pp is not None
        assert (pp["tau"], pp["n_keep"], pp["retention"]) == (pa["tau"], pa["n_keep"], pa["retention"])
        assert pp["any_err"] == pa["err"]
        keep = hard & (data["g_eff_aug"] >= pp["tau"])
        assert keep.sum() == pp["n_keep"]
        assert pp["err"] == pytest.approx(fm["per_ring"][keep].mean())
        assert pp["err"] <= pp["any_err"] + 1e-15
        pw = row["per_ring_weighted"]["g_eff_aug"]["targets"][t]["point"]
        assert (pw["tau"], pw["n_keep"]) == (pa["tau"], pa["n_keep"])
        assert pw["err"] == pytest.approx(fm["per_ring_weighted"][keep].mean())
    full = s["windows"]["3"]["per_ring"]
    hk = first > 3
    assert full["err"] == pytest.approx(failure_metrics(raw)["per_ring"][hk].mean())
    assert s["windows"]["3"]["per_ring_weighted"]["err"] == pytest.approx(
        failure_metrics(raw)["per_ring_weighted"][hk].mean())
    s2 = summarize(first, data, [1], [1e-2], rounds=2, keep_per_ring_curve=True)
    assert "_curve" in s2["windows"]["1"]["per_ring"]["g_eff"]


def test_per_ring_counts_at_operating_point_and_consistency():
    """Per-ring three-class counts: at the operating point the X/Y/Z per-ring counts equal the brute
    force; the derived sums / (6*n_keep) equal the per_ring / per_ring_weighted point values; the
    block-level fail_any and 1-prod(1-w) read at the same tau; ring order = beta{beta}_i{i}."""
    from acceptance_curve import ring_class_codes
    rng = np.random.default_rng(9)
    n = 4000
    first = rng.choice(np.array([1, 2, NO_DETECTION], np.uint8), n, p=[0.2, 0.2, 0.6])
    conf = np.round(rng.normal(6, 3, n), 2)
    bits = (rng.random((n, 12)) < (1 / (1 + np.exp(conf)))[:, None] * 0.6).astype(np.uint8)
    resid = resid_bits(bits, np.zeros_like(bits))
    data = {"decoded": np.ones(n, bool), "resid": resid, "raw_obs": resid.copy(), "g_eff": conf, "g_eff_aug": conf}
    s = summarize(first, data, [1, 3], [3e-2, 1e-1], rounds=2)
    rc = s["windows"]["1"]["per_ring_counts"]
    assert rc["ring_order"] == ["beta0_i0", "beta0_i1", "beta0_i2", "beta1_i0", "beta1_i1", "beta1_i2"]
    hard = first > 1
    fm = failure_metrics(resid)
    for t in ("3e-02", "1e-01"):
        pt = rc["g_eff_aug"]["targets"][t]["point"]
        pa = s["windows"]["1"]["any"]["g_eff_aug"]["targets"][t]["point"]
        assert pt["tau"] == pa["tau"] and pt["n_keep"] == pa["n_keep"]
        keep = hard & (conf >= pt["tau"])
        b = bits[keep]
        for r in range(6):
            x, z = b[:, r].astype(bool), b[:, r + 6].astype(bool)
            assert pt["X"][r] == int((z & ~x).sum()) and pt["Y"][r] == int((x & z).sum())
            assert pt["Z"][r] == int((x & ~z).sum())
        assert pt["fail_unweighted"] == [pt["X"][r] + pt["Y"][r] + pt["Z"][r] for r in range(6)]
        pr = s["windows"]["1"]["per_ring"]["g_eff_aug"]["targets"][t]["point"]["err"]
        pw = s["windows"]["1"]["per_ring_weighted"]["g_eff_aug"]["targets"][t]["point"]["err"]
        assert sum(pt["fail_unweighted"]) / (6 * pt["n_keep"]) == pytest.approx(pr)
        assert sum(pt["fail_weighted"]) / (6 * pt["n_keep"]) == pytest.approx(pw)
        assert pt["fail_any_err"] == pa["err"] and pt["fail_any_count"] == int(fm["any"][keep].sum())
        assert pt["block_weighted_err"] == pytest.approx(fm["weighted"][keep].mean())
        assert set(pt["uniformity"]) == {"unweighted", "weighted"}
    full = s["windows"]["3"]["per_ring_counts"]["point"]
    assert full["n_keep"] == int((first > 3).sum())
    assert np.array_equal(ring_class_codes(resid)[:, 0] == 2, bits[:, 0].astype(bool) & bits[:, 6].astype(bool))


def test_ring_uniformity_test():
    from acceptance_curve import ring_uniformity_test
    # perfectly uniform: S = 0, p = 1
    eq = np.array([[2] * 6, [1] * 6, [3] * 6])
    r = ring_uniformity_test(eq, 1000, weighted=False)
    assert r["stat_chi2"] == 0 and r["p_value"] == pytest.approx(1.0) and r["values"] == [6] * 6
    rw = ring_uniformity_test(eq, 1000, weighted=True)
    assert rw["values"] == [1 + 0.5 + 3] * 6 and rw["p_value"] == pytest.approx(1.0)
    # maximally skewed: everything in one ring -> tiny p, max points at that ring
    skew = np.zeros((3, 6), int); skew[2, 4] = 40
    r = ring_uniformity_test(skew, 1000, weighted=False)
    assert r["p_value"] < 1e-3 and r["max"]["ring"] == 4 and r["max"]["label"] == "beta1_i1"
    assert r["max"]["rate"] == pytest.approx(0.04) and r["max"]["ci95"][0] < 0.04 < r["max"]["ci95"][1]
    assert r["min"]["value"] == 0 and r["max_over_min_rate"] is None
    # zero counts: p = 1
    z = ring_uniformity_test(np.zeros((3, 6), int), 10, weighted=True)
    assert z["p_value"] == 1.0 and z["total"] == 0
    # under H0 the p values are roughly uniform (calibration): 200 uniform multinomial samples, the
    # fraction with p < 0.05 stays within [0, 0.12]
    rng = np.random.default_rng(3)
    ps = [ring_uniformity_test(rng.multinomial(10, [1 / 6] * 6, size=3), 10 ** 4, weighted=w, n_sim=2000,
                               seed=k)["p_value"] for k, w in zip(range(200), [False, True] * 100)]
    assert np.mean(np.array(ps) < 0.05) <= 0.12
    # fixed seed -> reproducible
    a = ring_uniformity_test(skew + 1, 500, weighted=True)
    b = ring_uniformity_test(skew + 1, 500, weighted=True)
    assert a == b
