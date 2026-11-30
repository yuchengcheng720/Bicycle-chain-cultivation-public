# -*- coding: utf-8 -*-
"""Exact-T clifft runs (small samples, single thread): p=0 with full-detector postselection gives 0 discards and
0 logical errors, a negative control, and noisy small samples reconciled against stim."""
import math

import numpy as np
import pytest

from routes.route1 import build_route1, stim_weighted_failure

clifft = pytest.importorskip("clifft")


def test_clifft_noiseless_true_t():
    # hir_passes=None: otherwise at p=0 HIR cancels the TPP Zbar against the TPP_DAG Zbar
    sw = build_route1(p=0.0, p_init=0.0, version="clifft")
    prog = clifft.compile(sw.circuit, postselection_mask=[1] * sw.num_detectors, hir_passes=None)
    r = clifft.sample_survivors(prog, shots=10_000, seed=1, threads=1)
    assert int(r.discards) == 0 and int(r.logical_errors) == 0 and int(prog.peak_active_width) == 6
    assert [int(x) for x in r.observable_ones] == [0] * 6


def test_clifft_noiseless_negative_control():
    sw = build_route1(p=0.0, p_init=0.0, version="clifft")
    text = "\n".join(x for x in sw.circuit.splitlines() if not x.startswith("TPP_DAG")) + "\n"
    prog = clifft.compile(text, postselection_mask=[1] * sw.num_detectors, hir_passes=None)
    r = clifft.sample_survivors(prog, shots=2000, seed=2, threads=1)
    assert int(r.logical_errors) > 1000     # per block sin^2(pi/8) ≈ 0.146 → any single block ≈ 0.61


@pytest.mark.parametrize("W", [1, 4])
def test_clifft_noisy_small_vs_stim(W):
    """p=1e-3: retention of the clifft exact-T run agrees with the stim spectator-Clifford run (1e4 shots, z < 5);
    W = R+1 (full hard postselection) gives 0 logical errors."""
    n = 10_000
    sc = build_route1(version="clifft", postselect_layers=W)
    prog = clifft.compile(sc.circuit, postselection_mask=sc.postselect_mask.astype(np.uint8).tolist())
    assert int(prog.peak_active_width) == 6
    r = clifft.sample_survivors(prog, shots=n, seed=4, threads=1)
    kc = r.passed_shots / r.total_shots
    ss = build_route1(version="stim", postselect_layers=W)
    d, o = ss.circuit.compile_detector_sampler(seed=3).sample(n, separate_observables=True)
    keep = ~np.any(d[:, ss.postselect_mask], axis=1)
    ks = keep.mean()
    z = (kc - ks) / math.hypot(math.sqrt(kc * (1 - kc) / n), math.sqrt(ks * (1 - ks) / n))
    assert abs(z) < 5 and 0.1 < ks < 0.9
    _, anyf = stim_weighted_failure(o[keep].astype(np.uint8))
    if W == 4:
        assert int(r.logical_errors) == 0 and float(anyf.sum()) == 0.0
