# -*- coding: utf-8 -*-
"""Route 1: defaults, noiseless determinism, E(p_init) undetectability, l=5 structure, stim/clifft detector agreement,
postselect_layers parameter, downstream field compatibility."""
import sys

import numpy as np
import pytest

from conftest import DECODER_DIR
from core.codes import BCCode
from core.detectors import anchor_basis
from routes.route1 import (DEFAULT_POSTSELECT_LAYERS, P_INIT_STEANE_CULTIVATION, P_INIT_STEANE_CULTIVATION_LEGACY,
                           build_route1)

P, PI, R = 1e-3, 8.88e-7, 3


def test_defaults():
    assert P_INIT_STEANE_CULTIVATION == 3.356e-7  # formal default (first-stage zflag + reshuffle 1e10 batch)
    assert P_INIT_STEANE_CULTIVATION_LEGACY == 8.88e-7  # a further stage-1 value, used by circuit-hash tests
    sw = build_route1()
    assert sw.params["p"] == 1e-3 and sw.params["p_init"] == 3.356e-7 and sw.params["rounds"] == 3
    assert sw.params["l"] == 3 and sw.params["code"] == "BC(3,7)=[[42,6]]"
    assert sw.params["postselect_layers"] == 1 == DEFAULT_POSTSELECT_LAYERS
    assert sw.params["num_steps"] == 10 * R


@pytest.mark.parametrize("l", [3, 5])
def test_noiseless_deterministic(l):
    sw = build_route1(p=0.0, p_init=0.0, l=l, rounds=R, version="stim")
    d, o = sw.circuit.compile_detector_sampler(seed=7).sample(2000, separate_observables=True)
    assert int(d.sum()) == 0 and int(o.sum()) == 0
    assert sw.circuit.detector_error_model().num_errors == 0       # non-deterministic detectors/observables raise here
    assert not any("(" in x.split()[0] for x in sw.text.splitlines() if x and not x.startswith(("DETECTOR", "OBSERVABLE")))


def test_l5_structure():
    l = 5
    code = BCCode(l, 7)
    na = anchor_basis(code.H, code.steane_stabilizer_vectors()).shape[0]
    sw = build_route1(p=P, p_init=PI, l=l, rounds=R, version="stim")
    assert sw.num_observables == 4 * l and code.k == 2 * l and code.n == 70
    assert np.bincount(sw.detector_layer)[1:].tolist() == [2 * na] + [2 * code.nchk] * R
    assert sw.num_qubits == sw.circuit.num_qubits == 70 + 70 + 10
    c = build_route1(p=P, p_init=PI, l=l, rounds=R, version="clifft")
    assert [x for x in c.circuit.splitlines() if x.startswith("DETECTOR")] == \
           [x for x in sw.text.splitlines() if x.startswith("DETECTOR")]
    # every input data qubit idles exactly once before the first CX layer: exactly one DEP1 line before the first CX,
    # covering all 70 data qubits
    lines = sw.text.splitlines()
    first_rx = next(i for i, x in enumerate(lines) if x.startswith("RX "))
    first_cx = next(i for i in range(first_rx, len(lines)) if lines[i].startswith("CX "))
    pre = [x for x in lines[:first_cx] if x.startswith("DEPOLARIZE1")]
    assert pre == [f"DEPOLARIZE1({P}) " + " ".join(map(str, range(70)))]


def test_p_init_is_undetectable_weight1():
    """E(p_init) Zbar is invisible to the detectors: the only undetectable logical mechanism family has 2l members,
    each flipping exactly one XbarX_R observable."""
    sw = build_route1(p=P, p_init=PI, rounds=R, version="stim")
    dem = sw.circuit.detector_error_model(decompose_errors=False)
    undet = []
    for inst in dem.flattened():
        if inst.type == "error":
            tg = inst.targets_copy()
            if not any(t.is_relative_detector_id() for t in tg) and any(t.is_logical_observable_id() for t in tg):
                undet.append(sorted(t.val for t in tg if t.is_logical_observable_id()))
    assert sorted(undet) == [[k] for k in range(6)]


def test_stim_and_clifft_detectors_match():
    a = build_route1(version="stim")
    b = build_route1(version="clifft")
    da = [x for x in a.text.splitlines() if x.startswith("DETECTOR")]
    db = [x for x in b.circuit.splitlines() if x.startswith("DETECTOR")]
    assert da == db and np.array_equal(a.detector_layer, b.detector_layer)
    assert np.array_equal(a.detector_basis, b.detector_basis)
    assert "TPP " in b.circuit and "TPP_DAG " in b.circuit and b.num_qubits == 84


@pytest.mark.parametrize("W,expected", [(0, 0), (1, 24), (2, 66), (4, 150), (9, 150)])
def test_postselect_layers_parameter(W, expected):
    sw = build_route1(postselect_layers=W)
    assert sw.postselect_mask.dtype == bool and int(sw.postselect_mask.sum()) == expected
    assert np.array_equal(sw.postselect_mask, sw.detector_layer <= W)


def test_downstream_field_compat():
    """Fields the downstream decoder (decoder_soft_output_filter) takes from the circuit object: observable
    descriptions decide sectors, ring grouping (k, k+2l)."""
    if str(DECODER_DIR) not in sys.path:
        sys.path.append(str(DECODER_DIR))
    ac = pytest.importorskip("acceptance_curve")
    sw = build_route1()
    assert ac.observable_ring_layout(sw.circuit) == [(k, k + 6) for k in range(6)]
    sm = pytest.importorskip("sector_matrices")
    assert sm.observable_basis(sw.observables).tolist() == [0] * 6 + [1] * 6
    sec = sm.sector_matrices(sw.circuit, sw.detector_basis, sm.observable_basis(sw.observables), 0)
    assert sec["H"].shape[0] == int((sw.detector_basis == 0).sum())
