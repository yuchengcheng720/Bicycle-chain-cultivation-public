# -*- coding: utf-8 -*-
"""Controller frame mapping and per-ring exact failure probabilities for route 2 T (magna true T;
compile_route2_task in run/route2_magna.py).

Fast tests (magna needed, importorskip):
1. compile_route2_task (own "record-success" lowering + 2l Z_{o_r} observables) and the magna spelling with task
   {"error_observables": [...]} are bit-identical per shot under the same rng (acceptance, error, sampled_records,
   weight); per-ring failure probabilities lie in [0, 1] with max_r <= block level <= sum_r.
2. small run_formal batch (l=2 single): chunks carry fail_prob_rings; the summary's unfiltered per_ring_weighted
   equals the mean of per-ring means, and each working point's tau / keep count matches the block-level fail_prob
   working points (read on the same tau); rings is 2l values.
slow (enabled by SWITCHING_SLOW=1; l=5 catm3z formal circuit, the r2 uniform full set about 1 minute, plus one ring
of r7 uniform):
3. inject a single-qubit Pauli after the BC13 round-1 measurement into the p=0 circuit (one data qubit of ring k),
   through the formal Route2Worker controller (Relay on the L' DEM): ctrl sets only 2k (Xbar, x_k) / 2k+1 (Zbar,
   z_k), and Y sets both; block and per-ring failure probabilities all 0; zero-frame control: ring k X -> 0.5,
   Z -> 1, Y -> 0.5, all other rings 0, block level = that ring's value; two rings each X (rings 0 and 3) with zero
   frames: 0.5 each, block level 0.75 (product state 1 - F). p=0 without injection: accepted, all 0; injection
   before the check (after the BC7 measurement): rejected by the layer <= 3 hard postselection.
Tests write only tmp_path and never touch results/.
"""
from __future__ import annotations

import json
import os
import random

import numpy as np
import pytest

from run import run_formal as rf

SLOW = pytest.mark.skipif(os.environ.get("SWITCHING_SLOW") != "1", reason="slow: enable with SWITCHING_SLOW=1")


@pytest.fixture(scope="module")
def r2():
    pytest.importorskip("magna")
    from run import route2_magna as r2
    ver, _, err = r2.magna_installed()
    if err is not None or ver != r2.EXPECTED_MAGNA_VERSION:
        pytest.skip(f"magna patched build not in place: {ver} {err}")
    return r2


def _params(r2, **kw):
    P = dict(route=2, state="T", check="catm3z", l=5, rounds=2, p=1e-3, p_init=3.356e-7, noise="uniform", min_layer=3,
             seed=123, relay_seed=123, relay_kwargs=dict(r2.RELAY_KWARGS_ROUTE2), aug_iter_penalty_c=2.4,
             row_cache_size=1000, relay_backend="fast")
    P.update(kw)
    return P


# ---------------------------------------------------------------------------------------------
# 1. lowered spelling == error_observables spelling
# ---------------------------------------------------------------------------------------------
def test_lowered_task_matches_error_observables(r2):
    import magna
    w = r2.Route2Worker(_params(r2, check="single", l=2, p_init=0.0))
    b = w.b
    reg = magna.ControllerRegistry()
    reg.register(r2.CTRL_NAME, w._callback, version="t")
    circ = magna.parse_circuit(b.magna_text, controllers=reg)
    old = magna.compile_circuit(circ, task={"schema_version": 1, "error_observables": list(range(b.nring)),
                                            "sample_records": list(range(b.num_sampled))},
                                options=dict(r2.MAGNA_OPTIONS))
    new = r2.compile_route2_task(circ, b.nring, b.num_sampled)
    ra, rb = random.Random(5), random.Random(5)
    n_acc = 0
    for _ in range(60):
        a, c = old.sample(ra), new.sample(rb)
        for k in ("acceptance", "error", "weight_scientific", "decoder_calls"):
            assert a[k] == c[k], k
        assert list(a["sampled_records"]) == list(c["sampled_records"])
        f = r2.ring_fail_probs(c["acceptance"], c["moments"], b.nring)
        e = float(c["error"])
        assert np.all(f >= -1e-12) and np.all(f <= 1 + 1e-12) and f.max() - 1e-12 <= e <= f.sum() + 1e-12
        n_acc += int(float(c["acceptance"]) == 1.0)
    assert n_acc > 0


# ---------------------------------------------------------------------------------------------
# 2. chunk fields and the summary's per_ring_weighted
# ---------------------------------------------------------------------------------------------
def test_summary_per_ring_weighted(tmp_path, r2):
    argv = ["--route", "2", "--check", "single", "--l", "2", "--rounds", "2", "--shots", "300", "--chunk", "100",
            "--seed", "41", "--out-root", str(tmp_path), "--run-id", "pr", "--workers", "1"]
    assert rf.main(argv) == 0
    rd = tmp_path / "pr"
    parts = [dict(np.load(f)) for f in sorted((rd / "chunks").glob("chunk_*.npz"))]
    rings = np.concatenate([p["fail_prob_rings"] for p in parts])
    f = np.concatenate([p["fail_prob"] for p in parts])
    acc = np.concatenate([p["accepted"] for p in parts])
    assert rings.shape == (300, 4) and rings.dtype == np.float64
    assert np.all(rings[~acc] == 0) and np.all(f + 1e-12 >= rings.max(axis=1)) and np.all(f <= rings.sum(axis=1) + 1e-12)
    s = json.loads((rd / "summary.json").read_text(encoding="utf-8"))
    row = s["windows"]["3"]
    pr = row["per_ring_weighted"]
    assert pr["selection"] == "fail_prob"
    assert np.isclose(pr["no_gap_filter"]["err"], float(rings[acc].mean(axis=1).mean()))
    assert np.allclose(pr["no_gap_filter"]["rings"], rings[acc].mean(axis=0))
    from run.settle import CONFIDENCES
    for conf in CONFIDENCES:
        for t, node in pr[conf]["targets"].items():
            blk = row["fail_prob"][conf]["targets"][t]
            for key in ("point", "wilson_upper"):
                if blk[key] is None:
                    assert node[key] is None
                    continue
                assert node[key]["tau"] == blk[key]["tau"] and node[key]["n_keep"] == blk[key]["n_keep"]
                assert len(node[key]["rings"]) == 4
                assert np.isclose(np.mean(node[key]["rings"]), node[key]["err"])
    assert "per_ring_weighted" in (rd / "curves.csv").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------
# 3. slow: frame injection on the l=5 catm3z formal circuit
# ---------------------------------------------------------------------------------------------
def _inject_runner(r2, w, lines0):
    """Return run(lines, zero_ctrl) -> (acceptance, block error, per-ring failure probabilities, controller output)."""
    import magna
    from to_magna import convert
    b = w.b
    ro, rings = r2._ring_qubits_clifft(lines0, b.nring)
    assert rings == b.rings
    ins = [f"CONTROL[{r2.CTRL_NAME}] " + " ".join(f"det[{i}]" for i in range(b.nd)) + " -> "
           + " ".join(f"ctrl[{j}]" for j in range(2 * b.nring))]
    for k, qs in enumerate(b.rings):
        ins += [f"CX ctrl[{2 * k}] {q}" for q in qs] + [f"CZ ctrl[{2 * k + 1}] {q}" for q in qs]

    def run(lines, zero_ctrl=False):
        ro, _ = r2._ring_qubits_clifft(lines, b.nring)
        txt = convert("\n".join(lines[:ro[0]] + ins + lines[ro[0]:]) + "\n", [int(i) for i in b.acc_idx])
        log = []

        def cb(bits, config):
            if zero_ctrl:
                log.append(w.zero)
                return w.zero
            out = w._callback(bits, config)
            log.append(out)
            return out
        reg = magna.ControllerRegistry()
        reg.register(r2.CTRL_NAME, cb, version="inject")
        circ = magna.parse_circuit(txt, controllers=reg)
        nsamp = circ.num_records - b.nring
        comp = r2.compile_route2_task(circ, b.nring, nsamp)
        r = comp.sample(random.Random(7))
        if w.st.error is not None:
            raise w.st.error
        a = float(r["acceptance"])
        return a, float(r["error"]), r2.ring_fail_probs(a, r["moments"], b.nring), tuple(log[-1])
    return run


def _expect_ctrl(nring, k, pa):
    c = [0] * (2 * nring)
    if pa in ("X", "Y"):
        c[2 * k] = 1
    if pa in ("Z", "Y"):
        c[2 * k + 1] = 1
    return tuple(c)


def _check_injections(r2, rounds, noise, ring_list, extra=False):
    from routes.route2 import build_route2
    from routes.route1 import p_init_default
    w = r2.Route2Worker(_params(r2, rounds=rounds, noise=noise, p_init=p_init_default("T", noise)))
    b = w.b
    kw = {} if noise == "uniform" else {"noise": noise}
    cl0 = build_route2(version="clifft", p=0.0, p_init=0.0, l=5, rounds13=rounds, coords=False, **kw)
    lines0 = cl0.circuit.splitlines()
    labels = cl0.params["step_labels"]
    ticks = [i for i, x in enumerate(lines0) if x.strip() == "TICK"]
    run = _inject_runner(r2, w, lines0)
    pos = ticks[labels.index("bc13r1:meas") + 1] + 1
    if extra:
        a, e, f, c = run(lines0)
        assert a == 1.0 and e == 0.0 and np.all(f == 0) and c == w.zero
    zero_val = {"X": 0.5, "Z": 1.0, "Y": 0.5}
    for k in ring_list:
        q = b.rings[k][5]
        for pa in ("X", "Z", "Y"):
            lines = lines0[:pos] + [f"{pa} {q}"] + lines0[pos:]
            a, e, f, c = run(lines)
            assert a == 1.0 and c == _expect_ctrl(b.nring, k, pa), (k, pa, c)
            assert e == 0.0 and np.all(np.abs(f) < 1e-12), (k, pa, e, f)
            a, e, f, c = run(lines, zero_ctrl=True)
            want = np.zeros(b.nring)
            want[k] = zero_val[pa]
            assert a == 1.0 and np.allclose(f, want, atol=1e-12) and np.isclose(e, zero_val[pa]), (k, pa, e, f)
    if extra:
        q0, q3 = b.rings[0][5], b.rings[3][5]
        a, e, f, _ = run(lines0[:pos] + [f"X {q0}", f"X {q3}"] + lines0[pos:], zero_ctrl=True)
        want = np.zeros(b.nring)
        want[[0, 3]] = 0.5
        assert a == 1.0 and np.allclose(f, want, atol=1e-12) and np.isclose(e, 0.75)
        pos7 = ticks[labels.index("bc7:meas") + 1] + 1
        for pa in ("X", "Z"):
            a, e, f, _ = run(lines0[:pos7] + [f"{pa} {b.rings[2][0]}"] + lines0[pos7:])
            assert a == 0.0 and e == 0.0 and np.all(f == 0)


@SLOW
def test_frame_injection_l5_r2_uniform(r2):
    _check_injections(r2, 2, "uniform", (0, 3, 9), extra=True)


@SLOW
def test_frame_injection_l5_r7_uniform(r2):
    _check_injections(r2, 7, "uniform", (9,))
