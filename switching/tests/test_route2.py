# -*- coding: utf-8 -*-
"""Route 2: layer structure and mask, line-by-line clifft/stim alignment, p=0 determinism (l=3/5), feedforward
presence, negative controls, H_XY machine check, clifft l=3 run."""
import re

import numpy as np
import pytest
import stim

from checks import hxy_logical as HX
from core.codes import BCCode
from core.detectors import anchor_basis, junction_anchor
from core.double_check import gauge_fix
from routes.route2 import POSTSELECT_LAYERS, build_route2


def _det_free(c, shots=200):
    d, o = c.compile_detector_sampler(seed=5).sample(shots, separate_observables=True)
    return int(d.any(1).sum()), int(o.any(1).sum())


@pytest.mark.parametrize("l", [3, 5])
def test_layers_and_mask(l):
    sw = build_route2(check="single", l=l, rounds13=7, version="stim")
    c7, c13 = BCCode(l, 7), BCCode(l, 13)
    nI1 = anchor_basis(c7.H, c7.steane_stabilizer_vectors()).shape[0]
    nJ = junction_anchor(l).shape[0]
    assert nJ == (4 * l + 4 if l % 5 == 0 else 4 * l)
    cnt = np.bincount(sw.detector_layer).tolist()[1:]
    assert cnt == [2 * nI1, c7.n, 2 * nJ] + [2 * c13.nchk] * 7
    assert np.array_equal(sw.postselect_mask, sw.detector_layer <= 3) and POSTSELECT_LAYERS == 3
    assert sw.params["num_layers"] == 10 and len(sw.params["step_labels"]) == sw.params["num_steps"]
    assert sw.num_observables == 2 * l and sw.params["n_partners"] == c7.n - 1
    assert np.all(sw.detector_basis[sw.detector_layer == 2] == 0)       # check detectors are all X type


@pytest.mark.parametrize("l,tree,lat", [(3, "ring", 0), (3, "flat", 1), (5, "ring", 0)])
def test_clifft_stim_aligned(l, tree, lat):
    """Same physical step sequence: after replacing T/T_DAG/TPP/TPP_DAG with S/S_DAG/SPP/SPP_DAG the clifft text is
    line-identical to the stim version; detector layers and bases align one to one."""
    kw = dict(l=l, rounds13=2, tree=tree, latency_steps=lat)
    a, b = build_route2(check="single", version="clifft", **kw), build_route2(check="single", version="stim", **kw)
    t = re.sub(r"^T_DAG ", "S_DAG ", a.circuit, flags=re.M)
    t = re.sub(r"^T ", "S ", t, flags=re.M)
    t = re.sub(r"^TPP", "SPP", t, flags=re.M)
    assert stim.Circuit(t) == b.circuit
    assert np.array_equal(a.detector_layer, b.detector_layer) and np.array_equal(a.detector_basis, b.detector_basis)
    assert a.params["step_labels"] == b.params["step_labels"]


@pytest.mark.parametrize("l", [3, 5])
@pytest.mark.parametrize("version", ["stim", "stim_ref"])
def test_noiseless_deterministic(l, version):
    for tree in ("ring", "flat"):
        sw = build_route2(check="single", p=0.0, p_init=0.0, l=l, rounds13=2, tree=tree, version=version)
        assert _det_free(sw.circuit) == (0, 0)


def test_feedforward_present_and_weights():
    for l, dimV in ((3, 9), (5, 15)):
        c7 = BCCode(l, 7)
        D1 = anchor_basis(c7.H, c7.steane_stabilizer_vectors())
        gf = gauge_fix(c7, D1)
        assert len(gf.gens) == dimV and all(len(g) == 4 for g in gf.gens)
        assert D1.sum(0).min() >= 1                                    # every BC7 record enters I1: a single
                                                                       # measurement error is always caught by layer 1
        sw = build_route2(check="single", p=0.0, p_init=0.0, l=l, rounds13=1, version="stim")
        txt = str(sw.circuit)
        n = sum(1 for x in txt.splitlines() if "rec[" in x and x.startswith(("CX ", "CZ ")))
        assert n > 0 and sw.params["n_feedforward_paulis"] == sum(len(v) for v in gf.rec_fix.values()) * 2


def test_negative_controls_stim():
    sw = build_route2(check="single", p=0.0, p_init=0.0, l=3, rounds13=2, version="stim")
    txt = str(sw.circuit)
    no_ff = "\n".join(x for x in txt.splitlines() if not ("rec[" in x and x.startswith(("CX ", "CZ "))))
    assert _det_free(stim.Circuit(no_ff))[0] > 0                         # feedforward removed: interface anchors random
    lines = txt.splitlines()
    k = max(i for i, x in enumerate(lines) if x.startswith("S_DAG "))
    assert _det_free(stim.Circuit("\n".join(lines[:k] + lines[k + 1:])))[1] > 0   # trailing S_DAG removed: readout random
    k = min(i for i, x in enumerate(lines) if x.startswith("S "))
    assert _det_free(stim.Circuit("\n".join(lines[:k] + lines[k + 1:])))[0] > 0   # leading S removed: check random
    # S-proxy blind spot: feedforward removed but I2 still references BC7 records -> still deterministic
    # under the S proxy (under true T the check is random)
    swa = build_route2(check="single", p=0.0, p_init=0.0, l=3, rounds13=2, version="stim", _ablate="no_ff_v2anchor")
    assert _det_free(swa.circuit) == (0, 0)


@pytest.mark.parametrize("l", [3, 5])
def test_hxy_logical(l):
    r = HX.verify(l)
    assert r["TDAG_first"]["stabilizers_preserved"] and r["T_first"]["stabilizers_preserved"]
    assert r["T_first"]["per_ring_logical"].startswith("H_{X,+Y}")
    assert r["TDAG_first"]["per_ring_logical"].startswith("H_{X,-Y}")
    assert r["T_first"]["global_sign_eps"] == 1 and r["S_proxy"]["Y_all_equals_prod_Ybar"]
    assert r["negative_Z_sign"]["U_minus_SX_equals_SX_SZ"] and r["negative_Z_sign"]["S_proxy_Yall_commutes_with_error"]


def test_hxy_steane_clifft_gate_order():
    pytest.importorskip("clifft")
    r = HX.steane_clifft_demo(shots=400)
    assert r["T_first"]["discards"] == 0
    assert 0.35 < r["TDAG_first"]["discard_rate"] < 0.65 and 0.35 < r["T_first_with_X0X1"]["discard_rate"] < 0.65


def test_clifft_l3_noiseless_and_widths():
    clifft = pytest.importorskip("clifft")
    sw = build_route2(check="single", p=0.0, p_init=0.0, l=3, rounds13=1, version="clifft")
    prog = clifft.compile(sw.circuit, postselection_mask=[1] * sw.num_detectors, hir_passes=None)
    assert int(prog.peak_active_width) == 24
    r = clifft.sample_survivors(prog, shots=2, seed=1, threads=1)
    assert int(r.discards) == 0 and int(r.logical_errors) == 0
    sw5 = build_route2(check="single", p=1e-3, l=5, rounds13=1, version="clifft")
    assert int(clifft.compile(sw5.circuit, postselection_mask=sw5.postselect_mask.astype(np.uint8).tolist())
               .peak_active_width) == 40                                  # l=5 state vector 2^40: infeasible


# ---------------------------------------------------------------- JIT schedule (round 2) ----
def _window_ops(sw):
    """Per-step (tick, instruction name, targets) between the BC7 measurement step and the BC13 round-1 reset step;
    ticks align with step_labels (tick t = step t-1)."""
    labels = sw.params["step_labels"]
    lo, hi = labels.index("bc7:meas") + 1, labels.index("bc13r1:reset") + 1
    tick, rows = 0, []
    for line in str(sw.circuit).splitlines():
        if line.startswith("TICK"):
            tick += 1
            continue
        if lo <= tick <= hi and "rec[" not in line and not line.startswith(("DETECTOR", "OBSERVABLE", "SHIFT", "QUBIT")):
            name = line.split(None, 1)[0].split("(")[0]
            rows.append((tick, name, [int(x) for x in line.split()[1:] if x.isdigit()]))
    return rows, lo, hi


@pytest.mark.parametrize("l", [3, 5])
@pytest.mark.parametrize("version", ["stim", "stim_ref"])
def test_schedules_noiseless_deterministic(l, version):
    for schedule in ("sync", "jit", "pipe"):
        for tree, lat in (("ring", 0), ("flat", 1)):
            rel = dict(_ref_frame="rel") if version == "stim_ref" and schedule != "pipe" else {}   # absolute frame:
                                                                                                   # pipe only
            sw = build_route2(check="single", p=0.0, p_init=0.0, l=l, rounds13=2, tree=tree, latency_steps=lat,
                              version=version, schedule=schedule, **rel)
            assert _det_free(sw.circuit) == (0, 0)


@pytest.mark.parametrize("l", [3, 5])
def test_jit_structure(l):
    """JIT: the check segment shrinks (l=5 merges steps at both ends, 2h+4; l=3 has too few feedforward-free rings and
    only merges the tail, 2h+5); the head-slot S lands only on data untouched by X feedforward; exactly one S and one
    S_DAG per BC7 data window; every partner enters and leaves immediately (first CX right after RX, MX right after
    the last CX); fewer idle slots."""
    from core.codes import embedding
    from core.double_check import ff_x_support
    sync = build_route2(check="single", l=l, rounds13=1, version="stim", schedule="sync")
    jit = build_route2(check="single", l=l, rounds13=1, version="stim", schedule="jit")
    h = jit.params["tree_depth"]
    assert sync.params["check_steps"] == 2 * h + 6
    assert jit.params["check_steps"] == 2 * h + (4 if l == 5 else 5)
    c7 = BCCode(l, 7)
    cols, _ = embedding(l)
    data = [int(x) for x in cols]
    gf = gauge_fix(c7, anchor_basis(c7.H, c7.steane_stabilizer_vectors()))
    ffs = {data[q] for q in ff_x_support(gf)}
    rows, lo, hi = _window_ops(jit)
    head_T = {q for t, n, qs in rows if t == lo and n == "S" for q in qs}
    assert not (head_T & ffs) and (bool(head_T) == (l == 5))
    for g in ("S", "S_DAG"):
        cnt = np.bincount([q for _, n, qs in rows if n == g for q in qs], minlength=max(data) + 1)
        assert all(cnt[q] == 1 for q in data)
    partners = {q for _, n, qs in rows if n == "RX" for q in qs if q >= 52 * l}      # partner indices start at 52l
    assert len(partners) == c7.n - 1
    for p in partners:
        ev = [(t, n) for t, n, qs in rows if p in qs and n in ("RX", "CX", "MX")]
        assert ev[0][1] == "RX" and ev[-1][1] == "MX" and ev[1][1] == "CX" and ev[-2][1] == "CX"
        assert ev[1][0] == ev[0][0] + 1 and ev[-1][0] == ev[-2][0] + 1
        assert len(ev) in (4, 6)

    def idle(sw):
        r, _, _ = _window_ops(sw)
        return sum(len(qs) for _, n, qs in r if n == "DEPOLARIZE1")
    assert idle(jit) < idle(sync)


def test_clifft_jit_l3_noiseless():
    """Under true T (clifft) the JIT schedule at p=0 discards nothing and errs nothing (l=3); width equals sync."""
    clifft = pytest.importorskip("clifft")
    sw = build_route2(check="single", p=0.0, p_init=0.0, l=3, rounds13=1, version="clifft", schedule="jit")
    prog = clifft.compile(sw.circuit, postselection_mask=[1] * sw.num_detectors, hir_passes=None)
    assert int(prog.peak_active_width) == 24
    r = clifft.sample_survivors(prog, shots=2, seed=1, threads=1)
    assert int(r.discards) == 0 and int(r.logical_errors) == 0


# ---------------------------------------------------------------- pipe schedule (round 3) ----
def test_pipe_config_lengths():
    """Shortest conveyor-belt bodies: l=5 (10 rings, 5 feedforward-free rings) 14 steps, l=3 (6 rings, 3 free rings)
    13 steps; flat is equally long."""
    from core.double_check import pipe_config, pipe_config_flat
    B5, seq5, need5 = pipe_config(10, 5)
    assert B5 == 14 and [f"{k}{i if isinstance(i, int) else len(i)}@{s}" for k, i, s in seq5] == [
        "H1@2", "H2@3", "H4@4", "W1@5", "W2@6", "W2@7", "W2@8", "W1@9", "T4@10", "T2@11", "T1@12"]
    assert sum(need5) == 4
    assert pipe_config(6, 3)[0] == 13
    assert pipe_config_flat(70, 35)[0] == 14 and pipe_config_flat(42, 21)[0] == 13


@pytest.mark.parametrize("l", [3, 5])
@pytest.mark.parametrize("tree", ["ring", "flat"])
def test_pipe_structure(l, tree):
    """pipe: body of 14 (l=5) / 13 (l=3) steps; the head-slot S lands only on feedforward-free data; one S and one
    S_DAG per data window (all S_DAG on the BC13 round-1 reset step); non-accumulator partners enter and leave
    immediately; r1 = the first new qubit after the reference qubit, r2 = d0's partner; detector and partner counts as
    with jit; fewer idles than jit."""
    from core.codes import embedding
    from core.double_check import ff_x_support
    sw = build_route2(check="single", l=l, rounds13=1, version="stim", tree=tree, schedule="pipe")
    jit = build_route2(check="single", l=l, rounds13=1, version="stim", tree=tree, schedule="jit")
    assert jit.params["schedule"] == "jit" and sw.params["schedule"] == "pipe" and sw.params["check_steps"] == (14 if l == 5 else 13)
    c7 = BCCode(l, 7)
    assert sw.params["n_partners"] == c7.n - 1 and int((sw.detector_layer == 2).sum()) == c7.n
    r1, r2 = sw.params["accumulators"]
    assert r1 == 52 * l + c7.n - 1 and 52 * l <= r2 < r1 and sw.num_qubits == r1 + 1
    cols, _ = embedding(l)
    data = [int(x) for x in cols]
    gf = gauge_fix(c7, anchor_basis(c7.H, c7.steane_stabilizer_vectors()))
    ffs = {data[q] for q in ff_x_support(gf)}
    rows, lo, hi = _window_ops(sw)
    head_T = {q for t, n, qs in rows if t == lo and n == "S" for q in qs}
    assert head_T and not (head_T & ffs)
    for g in ("S", "S_DAG"):
        cnt = np.bincount([q for _, n, qs in rows if n == g for q in qs], minlength=max(data) + 1)
        assert all(cnt[q] == 1 for q in data)
    assert {q for t, n, qs in rows if n == "S_DAG" for q in qs} == set(data)
    assert all(t == hi for t, n, qs in rows if n == "S_DAG")
    partners = {q for _, n, qs in rows if n == "RX" for q in qs if q >= 52 * l} - {r1, r2}
    assert len(partners) == c7.n - 2
    for p in partners:
        ev = [(t, n) for t, n, qs in rows if p in qs and n in ("RX", "CX", "MX")]
        assert ev[0][1] == "RX" and ev[-1][1] == "MX" and ev[1][1] == "CX" and ev[-2][1] == "CX"
        assert ev[1][0] == ev[0][0] + 1 and ev[-1][0] == ev[-2][0] + 1 and len(ev) in (4, 6)
    for acc in (r1, r2):                                   # accumulators: RX ... at most one CX per step ... MX,
                                                            # at most 1 idle step in between
        ev = [t for t, n, qs in rows if acc in qs and n in ("RX", "CX", "MX")]
        assert ev[-1] - ev[0] + 1 - len(ev) <= 1

    def idle(s):
        r, _, _ = _window_ops(s)
        return sum(len(qs) for _, n, qs in r if n == "DEPOLARIZE1")
    assert idle(sw) < idle(jit)
