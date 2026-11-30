# -*- coding: utf-8 -*-
"""Route 2 check="zflag" (Chan et al. arXiv:2609.17706 style Z flags) and rounds7 (BC7 rounds before the check):
default bytes unchanged, p=0 determinism (stim / stim_ref, l=3/5), flag detectors enter hard postselection, the
flags really mark X on mid-segment internal nodes (negative control: single does not mark), argument validation.
Small scale, stim only."""
import hashlib

import numpy as np
import pytest

from core.codes import M7, BCCode, embedding
from core.double_check import plan_check, plan_zflags
from core.rounds import SyndromeLayout
from routes.route2 import POSTSELECT_LAYERS, build_route2


def _det_free(c, shots=200):
    d, o = c.compile_detector_sampler(seed=5).sample(shots, separate_observables=True)
    return int(d.any(1).sum()), int(o.any(1).sum())


def test_default_bytes_unchanged():
    a = build_route2(check="single", l=3, rounds13=1, version="stim", p_init=8.88e-7)
    b = build_route2(l=3, rounds13=1, version="stim", check="single", check_merge="none", rounds7=1, p_init=8.88e-7)
    assert str(a.circuit) == str(b.circuit) and a.params["rounds7"] == 1 and a.params["n_zflags"] == 0
    c = build_route2(check="single", l=3, rounds13=1, version="clifft", schedule="sync")
    d = build_route2(l=3, rounds13=1, version="clifft", schedule="sync", check="single", rounds7=1)
    assert c.circuit == d.circuit
    # pinned sha256 of the default circuit
    assert hashlib.sha256(str(a.circuit).encode()).hexdigest() == \
        "8794daea5b32387719486203611a72dcced951dea067674bb61ecabdbdbda9ef"


@pytest.mark.parametrize("bad", [dict(check="zflag"), dict(check="zflag", schedule="pipe"),
                                 dict(check="zflag", schedule="jit"), dict(check="single", rounds7=0)])
def test_bad_args(bad):
    with pytest.raises(ValueError):
        build_route2(l=3, rounds13=1, version="stim", **bad)


@pytest.mark.parametrize("l", [3, 5])
def test_zflag_structure(l):
    c7 = BCCode(l, M7)
    sw = build_route2(l=l, rounds13=1, version="stim", schedule="sync", check="zflag")
    base = build_route2(check="single", l=l, rounds13=1, version="stim", schedule="sync")
    nf = sw.params["n_zflags"]
    assert nf == len(sw.params["check_roles"]) > 0 and set(sw.params["check_roles"].values()) == {"zflag"}
    assert sw.params["n_partners"] == c7.n - 1
    # every node p with internal children: (p, c1), (c1, c2), ...; number of flags = number of non-root internal
    # nodes
    cols, _ = embedding(l)
    lay = SyndromeLayout(c7, data=[int(x) for x in cols], xanc=[], zanc=[])
    plan = plan_check(c7, lay, "ring", 0)
    assert nf == len([q for q in plan.internal if q != plan.root])
    # flag detectors: layer 2, Z basis, all inside hard postselection
    l2 = sw.detector_layer == 2
    assert int(l2.sum()) == c7.n + nf == int((base.detector_layer == 2).sum()) + nf
    assert int(((sw.detector_basis == 1) & l2).sum()) == nf          # basis encoding: 0 = X, 1 = Z
    assert sw.postselect_mask[l2].all() and POSTSELECT_LAYERS >= 2
    assert sw.params["check_steps"] == base.params["check_steps"] + sw.params["zflag_extra_layers"]


@pytest.mark.parametrize("l", [3, 5])
@pytest.mark.parametrize("version", ["stim", "stim_ref"])
@pytest.mark.parametrize("check,rounds7", [("zflag", 1), ("zflag", 3), ("single", 2), ("single", 4)])
def test_noiseless_deterministic(l, version, check, rounds7):
    rel = dict(_ref_frame="rel") if version == "stim_ref" else {}      # the sync root is data: stim_ref only has the
                                                                       # relative frame
    sw = build_route2(l=l, rounds13=1, version=version, schedule="sync", check=check, rounds7=rounds7, p=0, p_init=0, **rel)
    assert _det_free(sw.circuit) == (0, 0)
    sw.circuit.detector_error_model()            # stim raises on non-deterministic detectors


@pytest.mark.parametrize("rounds7", [2, 3, 4])
def test_rounds7_structure(rounds7):
    l = 3
    c7 = BCCode(l, M7)
    one = build_route2(check="single", l=l, rounds13=1, version="stim", schedule="sync")
    sw = build_route2(check="single", l=l, rounds13=1, version="stim", schedule="sync", rounds7=rounds7)
    extra = int((sw.detector_layer == 1).sum()) - int((one.detector_layer == 1).sum())
    assert extra == 2 * c7.nchk * (rounds7 - 1)
    assert sw.params["num_steps"] == one.params["num_steps"] + 10 * (rounds7 - 1)
    assert sw.num_detectors == one.num_detectors + extra
    # the default pipe schedule also accepts rounds7 (the head slot merges into the last round's measurement step)
    sp = build_route2(check="single", l=l, rounds13=1, version="stim", rounds7=rounds7, p=0, p_init=0)
    assert _det_free(sp.circuit) == (0, 0)


def _insert_after_step(text: str, labels: list, name: str, line: str) -> str:
    """Insert one line after the TICK that ends step name (one TICK offset after the input segment)."""
    lines = text.splitlines()
    ticks = [i for i, x in enumerate(lines) if x == "TICK"]
    off = len(ticks) - len(labels)
    k = ticks[labels.index(name) + off]
    return "\n".join(lines[:k + 1] + [line] + lines[k + 1:]) + "\n"


@pytest.mark.parametrize("l", [3, 5])
def test_zflag_marks_midcheck_x(l):
    """An X landing on a non-root internal node in the mid segment (after the root RX): the reverse tree copies it
    to the whole subtree (hook). The zflag version always has a layer-2 Z flag detector fired; the single version's
    layer 2 (root + partners, X basis) cannot see it."""
    import stim
    c7 = BCCode(l, M7)
    cols, _ = embedding(l)
    lay = SyndromeLayout(c7, data=[int(x) for x in cols], xanc=[], zanc=[])
    plan = plan_check(c7, lay, "ring", 0)
    zf = plan_zflags(plan, 10 ** 6)
    flagged = {q for e in zf.edges for q in e} - {plan.root}
    for q in [x for x in plan.internal if x != plan.root]:
        assert q in flagged
    q = [x for x in plan.internal if x != plan.root][0]
    for check, want in (("zflag", True), ("single", False)):
        sw = build_route2(l=l, rounds13=1, version="stim", schedule="sync", check=check, p=0, p_init=0)
        txt = _insert_after_step(str(sw.circuit), sw.params["step_labels"], "check:RXroot", f"X_ERROR(1) {lay.data[q]}")
        d = stim.Circuit(txt).compile_detector_sampler(seed=3).sample(64)
        fired = d[:, sw.detector_layer == 2].any(1)
        if want:
            assert fired.all()
        else:
            assert not fired.any()
