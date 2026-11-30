# -*- coding: utf-8 -*-
"""Route 2 check structures seq2 / seq2b (two independent T-sandwich sequential checks): default single unchanged,
structure and layer numbering, step counts, clifft/stim alignment, p=0 determinism (l=3/5, stim and stim_ref),
negative controls, argument validation. Small scale, stim only."""
import re

import numpy as np
import pytest
import stim

from core.codes import BCCode
from core.detectors import anchor_basis, junction_anchor
from routes.route2 import build_route2


def _det_free(c, shots=200):
    d, o = c.compile_detector_sampler(seed=5).sample(shots, separate_observables=True)
    return int(d.any(1).sum()), int(o.any(1).sum())


def test_default_merge_is_none():
    # the default check is "catm3z" (see test_route2_catm3z); here we only check the check_merge default = "none"
    a = build_route2(check="single", l=3, rounds13=1, version="stim")
    b = build_route2(l=3, rounds13=1, version="stim", check="single", check_merge="none")
    assert str(a.circuit) == str(b.circuit) and a.params["check"] == "single"
    assert build_route2(rounds13=1, version="stim").params["check"] == "catm3z"


@pytest.mark.parametrize("bad", [dict(check="seq2"), dict(check="seq2", schedule="pipe"), dict(check="seq2b", schedule="jit"),
                                 dict(check="seq3", schedule="sync"), dict(check="seq2", schedule="sync", check_merge="x")])
def test_bad_args(bad):
    with pytest.raises(ValueError):
        build_route2(l=3, rounds13=1, version="stim", **bad)


@pytest.mark.parametrize("l", [3, 5])
@pytest.mark.parametrize("merge", ["none", "merge"])
def test_seq2_structure(l, merge):
    sw = build_route2(l=l, rounds13=2, version="stim", schedule="sync", check="seq2", check_merge=merge)
    c7, c13 = BCCode(l, 7), BCCode(l, 13)
    nI1 = anchor_basis(c7.H, c7.steane_stabilizer_vectors()).shape[0]
    nJ = junction_anchor(l).shape[0]
    cnt = np.bincount(sw.detector_layer).tolist()[1:]
    assert cnt == [2 * nI1, 2, 2 * nJ] + [2 * c13.nchk] * 2                # the check layer has only two root detectors
    h = sw.params["tree_depth"]
    assert sw.params["check_steps"] == (4 * h + 6 if merge == "none" else 4 * h + 4)
    assert sw.params["n_partners"] == 0 and len(sw.params["check_roles"]) == 2
    lab = sw.params["step_labels"]
    assert lab.count("check1:cxR") == 1 and lab.count("check2:cxR") == 1
    assert ("check1:Tdag" in lab) == (merge == "none") and ("check2:T" in lab) == (merge == "none")
    txt = build_route2(l=l, rounds13=2, version="clifft", schedule="sync", check="seq2", check_merge=merge).circuit
    lines = txt.splitlines()
    nT = sum(x.startswith("T ") for x in lines)
    nTd = sum(x.startswith("T_DAG ") for x in lines)
    assert (nT, nTd) == ((2, 2) if merge == "none" else (1, 1))
    for x in lines:                                                         # every T/T-dagger layer acts on all 14l data
        if x.startswith(("T ", "T_DAG ")):
            assert len(x.split()) - 1 == c7.n
    roots = [int(q) for q in sw.params["check_roles"]]
    mx = [x for x in lines if x.startswith("MX ")]
    for r in roots:                                                         # each root is measured exactly once
        assert sum(str(r) in x.split()[1:] for x in mx) == 1


def test_seq2b_structure():
    sw = build_route2(l=3, rounds13=1, version="stim", schedule="sync", check="seq2b")
    c7 = BCCode(3, 7)
    assert int((sw.detector_layer == 2).sum()) == 2 * c7.n and sw.params["n_partners"] == 2 * (c7.n - 1)
    assert len(set(sw.params["check_roles"])) == 2 * (c7.n - 1)


@pytest.mark.parametrize("check,merge", [("seq2", "none"), ("seq2", "merge"), ("seq2b", "none")])
def test_clifft_stim_aligned_seq(check, merge):
    kw = dict(l=3, rounds13=1, schedule="sync", check=check, check_merge=merge)
    a, b = build_route2(version="clifft", **kw), build_route2(version="stim", **kw)
    t = re.sub(r"^T_DAG ", "S_DAG ", a.circuit, flags=re.M)
    t = re.sub(r"^T ", "S ", t, flags=re.M)
    t = re.sub(r"^TPP", "SPP", t, flags=re.M)
    assert stim.Circuit(t) == b.circuit
    assert np.array_equal(a.detector_layer, b.detector_layer)


@pytest.mark.parametrize("l", [3, 5])
@pytest.mark.parametrize("version", ["stim", "stim_ref"])
@pytest.mark.parametrize("check,merge", [("seq2", "none"), ("seq2", "merge"), ("seq2b", "none"), ("seq2b", "merge")])
def test_seq_noiseless_deterministic(l, version, check, merge):
    rel = dict(_ref_frame="rel") if version == "stim_ref" else {}      # seq2/seq2b: stim_ref only has the
                                                                       # relative frame
    sw = build_route2(p=0.0, p_init=0.0, l=l, rounds13=2, version=version, schedule="sync", check=check,
                      check_merge=merge, **rel)
    assert _det_free(sw.circuit) == (0, 0)


def test_seq2_negative_controls_stim():
    sw = build_route2(p=0.0, p_init=0.0, l=3, rounds13=2, version="stim", schedule="sync", check="seq2")
    lines = str(sw.circuit).splitlines()
    S = [i for i, x in enumerate(lines) if x.startswith("S ")]
    lay = sw.detector_layer
    for k in (S[0], S[1]):                         # remove the leading S of either sandwich: that sandwich's root
                                                    # detectors go random
        c = stim.Circuit("\n".join(lines[:k] + lines[k + 1:]))
        d = c.compile_detector_sampler(seed=5).sample(200)
        assert d[:, lay == 2].any()
    k = max(i for i, x in enumerate(lines) if x.startswith("S_DAG "))
    assert _det_free(stim.Circuit("\n".join(lines[:k] + lines[k + 1:])))[1] > 0   # trailing S_DAG removed: readout random
