# -*- coding: utf-8 -*-
"""Decoder: sector projection layout, p_init-free structural facts, two-sector gap identity, reference
parameter pinning."""
import numpy as np
import pytest

from _vendor.forced_gap import build_forced_problem, build_same_problem, soft_scores
from _vendor.relay_core import RELAY_KWARGS
from sector_matrices import observable_basis
from soft_output_decoder import combine_sector_gaps


def test_relay_and_bposd_config_is_reference():
    from _vendor.forced_gap import BPOSD_KWARGS
    # alpha=0.85: the [[66,6,8]] initial values remain the all-purpose default (RELAY_KWARGS doubles
    # as the tuning baseline; the BC(3,7) production override lives in
    # production_relay_kwargs / PRODUCTION_RELAY_OVERRIDES, see the next test).
    assert RELAY_KWARGS == {"alpha": 0.85, "gamma0": 0.2, "gamma_dist_interval": (-0.24, 0.54), "num_sets": 400,
                            "pre_iter": 80, "set_max_iter": 60, "stop_nconv": 5}
    assert dict(BPOSD_KWARGS) == {"bp_method": "minimum_sum", "ms_scaling_factor": 1.0, "max_iter": 10,
                                  "osd_method": "OSD_CS", "osd_order": 30}


def test_production_relay_overrides_by_code():
    """Per-code production table: BC(3,7) alpha 1.15, BC(3,13) keeps the generic values; the
    RELAY_KWARGS body (the tuning baseline) is unaffected and unknown codes do not fall back
    silently."""
    from _vendor.relay_core import PRODUCTION_RELAY_OVERRIDES, production_relay_kwargs
    assert PRODUCTION_RELAY_OVERRIDES == {"BC(3,7)": {"alpha": 1.15}, "BC(3,13)": {}}
    assert production_relay_kwargs("BC(3,7)") == {**RELAY_KWARGS, "alpha": 1.15}
    assert production_relay_kwargs("BC(3,13)") == RELAY_KWARGS
    assert RELAY_KWARGS["alpha"] == 0.85
    with pytest.raises(KeyError):
        production_relay_kwargs("BC(3,9)")


def test_observable_basis(switch):
    assert observable_basis(switch.observables).tolist() == [0] * 6 + [1] * 6


def test_sector_partition(switch, decoder):
    s0, s1 = decoder.sectors
    assert sorted(np.r_[s0["det_idx"], s1["det_idx"]].tolist()) == list(range(switch.num_detectors))
    assert (switch.detector_basis[s0["det_idx"]] == 0).all() and (switch.detector_basis[s1["det_idx"]] == 1).all()
    assert s0["obs_idx"].tolist() == list(range(6)) and s1["obs_idx"].tolist() == list(range(6, 12))
    assert decoder.relay_inputs.metadata["num_error_mechanisms"] == decoder.dem.num_errors


def test_gap_two_sector_identity():
    rng = np.random.default_rng(0)
    for _ in range(50):
        same = list(rng.normal(-10, 3, 2))
        forced = [s - rng.uniform(0, 20, 6) for s in same]
        g = combine_sector_gaps(same, forced)
        assert g == pytest.approx(min(s - f.max() for s, f in zip(same, forced)))
        assert g >= 0


def test_problem_builders_general_k():
    from scipy import sparse
    H = sparse.csr_matrix(np.array([[1, 1, 0], [0, 1, 1]], np.uint8))
    A = sparse.csr_matrix(np.array([[1, 0, 0], [0, 0, 1], [1, 1, 1]], np.uint8))
    m, v = build_same_problem(H, A, [1, 0], [1, 0, 1])
    assert m.shape == (5, 3) and v.tolist() == [1, 0, 1, 0, 1]
    m, v = build_forced_problem(H, A, [1, 0], [1, 0, 1], 2)
    assert m.shape == (3, 3) and v.tolist() == [1, 0, 0]
    with pytest.raises(ValueError):
        build_forced_problem(H, A, [1, 0], [1, 0, 1], 3)
    gap, eff, q = soft_scores([0.0, -1.0], np.array([[-5.0, -3.0, -9.0], [-2.0, -2.0, -2.0]]), [True, False], [0, 3])
    assert gap.tolist() == [3.0, 1.0] and eff.tolist() == [3.0, 0.0]
    assert q[0] == 3.0 and q[1] == pytest.approx(-2.4 * np.log1p(3) ** 0.9)


def test_g_eff_aug_iter_penalty(switch):
    """The augmented effective gap carries the iteration penalty (c = 2.4, exp = 0.9);
    c = 0 restores the unpenalised semantics and leaves every other field identical."""
    import numpy as np
    from soft_output_decoder import AUG_ITER_PENALTY_C, AUG_ITER_PENALTY_EXP, SoftOutputDecoder
    assert (AUG_ITER_PENALTY_C, AUG_ITER_PENALTY_EXP) == (2.4, 0.9)
    dets, _ = switch.circuit.compile_detector_sampler(seed=21).sample(6, separate_observables=True)
    new = SoftOutputDecoder(switch, seed=9).decode(dets)
    old = SoftOutputDecoder(switch, seed=9, aug_iter_penalty_c=0.0).decode(dets)
    for k in new:
        if k != "g_eff_aug":
            a, b = np.asarray(new[k]), np.asarray(old[k])
            assert np.array_equal(a, b, equal_nan=(a.dtype.kind == "f")), k
    eff = new["converged"] & new["decode_ok"]
    assert np.array_equal(old["g_eff_aug"], np.where(eff, old["gap_aug"], -np.inf))
    pen = 2.4 * np.log1p(new["iterations"].astype(np.float64)) ** 0.9
    assert np.array_equal(new["g_eff_aug"], old["g_eff_aug"] - pen)
    assert np.array_equal(new["q_balanced"], new["g_eff"] - pen)


def test_decode_dedup_matches_rowwise(switch, decoder):
    dets, _ = switch.circuit.compile_detector_sampler(seed=5).sample(6, separate_observables=True)
    dets = np.r_[dets, dets[:2], np.zeros((2, dets.shape[1]), bool)]
    a = decoder.decode(dets)
    assert a["num_unique"] <= 7
    assert np.array_equal(a["predicted"][6:8], a["predicted"][:2]) and np.array_equal(a["gap"][6:8], a["gap"][:2])
    assert not a["predicted"][8:].any()
