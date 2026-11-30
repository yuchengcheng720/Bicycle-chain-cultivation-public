# -*- coding: utf-8 -*-
"""Regression gate for route 2 check="catm3z" (cat-state three-tree CATM3_Z, the default check).

- Pinned bytes: the circuits for clifft / stim and rounds13 = 2 / 7 match the md5 values pinned here
  (coords=False, p=1e-3, default p_init).
- Structure: 365 qubits, 105 layer-2 detectors (X-type roots A, B xor A, C xor B + 102 merged Z-type MZ), a 4-step
  check body, no X frame; slots with t < 0 or t > B+1 touch only cat qubits, and the data operations on t = 0 / B+1
  are only T / T-dagger.
- p=0 stim / stim_ref deterministic; protocol proof 200/200 (checks/catm3z/proof.py); noise audit R1-R6 with 0
  violations (checks/catm3z/noise_audit.py).
- magna: p0 acceptance 1 with 0 errors; check-only brute gate with 0 mismatches; le3 small sample compatible with
  the reference 0.0554385.
- slow (enabled by SWITCHING_SLOW=1, about 1 minute): check-only weights 1/2/3 with 0 malignant.
Full-circuit weights 1/2 (about 40 minutes) and weight 3 (70 events, delta3 = 9.77e-12, all on bc7:cx2) are
re-checked by checks/catm3z_verify.py --full; the circuit bytes are pinned by md5 (test_reference_bytes) and the
expected counts are pinned in VALIDATED. Tests here run single-process with small blocks.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from routes.route2 import POSTSELECT_LAYERS, build_route2, catm3z_context, catm3z_roles

CHECKS = Path(__file__).resolve().parents[1] / "checks"
REF_MD5 = {("clifft", 2): "130bdc1c2cc0b9d23eb6c4a725280d9b", ("clifft", 7): "bc989b1759ac4dce598f1e5042eb85f1",
           ("stim", 2): "a12d5d44ed7e21fa6fa76abd3d1f8500", ("stim", 7): "508b1248057b66aee2fdd306fdb4cca0"}
# reference acceptance counts (reproduced by checks/catm3z_verify.py in this module)
VALIDATED = dict(gate_chk_mismatch=0, gate_full_mismatch=0, w12_chk_malignant=(0, 0), w12_full_malignant=(0, 0),
                 w3_chk_malignant=0, w3_full_malignant=70, w3_full_delta3=9.7716e-12, w3_full_steps={"bc7:cx2": 70},
                 proof_ok=200, noise_violations=0, le3=(0.0554385, 0.000229))
SLOW = pytest.mark.skipif(os.environ.get("SWITCHING_SLOW") != "1", reason="slow: enable with SWITCHING_SLOW=1")


def _text(sc):
    return sc.circuit if sc.version == "clifft" else str(sc.circuit) + "\n"


@pytest.mark.parametrize("version,r13", sorted(REF_MD5))
def test_reference_bytes(version, r13):
    sc = build_route2(p=1e-3, rounds13=r13, version=version, coords=False)
    assert hashlib.md5(_text(sc).encode()).hexdigest() == REF_MD5[(version, r13)]


def test_default_is_catm3z():
    a = build_route2(rounds13=2, version="clifft", coords=False)
    b = build_route2(rounds13=2, version="clifft", coords=False, check="catm3z")
    assert a.circuit == b.circuit and a.params["check"] == "catm3z"


def test_structure():
    sc = build_route2(rounds13=2, version="stim", coords=False)
    P = sc.params
    assert sc.num_qubits == 365 and P["n_cat"] == 105 and P["check_body_steps"] == 4 and P["check_steps"] == 4
    assert P["num_steps"] == 34 and sc.num_detectors == 453 and P["n_feedforward_paulis"] == 336
    assert P["cat_roots"] == {"A": 260, "B": 261, "C": 262} and P["cat_ops_t"] == [-5, 10]
    assert P["cat_qubits"] == list(range(260, 365))
    l2 = sc.detector_layer == 2
    assert int(l2.sum()) == 105 == P["n_check_detectors"]
    assert list(sc.detector_basis[l2]) == [0] * 3 + [1] * 102
    assert (sc.postselect_mask == (sc.detector_layer <= POSTSELECT_LAYERS)).all() and POSTSELECT_LAYERS == 3
    lab = P["step_labels"]
    assert lab[:10] == ["bc7:reset"] + [f"bc7:cx{t}" for t in range(1, 9)] + ["bc7:meas"]
    assert lab[10:14] == [f"check:cat{k}" for k in range(1, 5)] and lab[14] == "bc13r1:reset"
    # no X frame and no classically controlled X: rec controls after the check come only from BC7 feedforward
    # (same count as the reference)
    assert P["n_zflags"] == 0 and P["n_partners"] == 0


def _det_qubits(circ):
    """Each detector -> [(measured qubit, measurement kind)]."""
    import stim
    meas, dets = [], []
    for ins in circ.flattened():
        name = ins.name
        if name in ("M", "MX", "MY", "MR", "MRX"):
            for t in ins.targets_copy():
                meas.append((t.value, name))
        elif name == "MPP":
            meas.extend([(None, "MPP")] * len(ins.target_groups()))
        elif name == "DETECTOR":
            dets.append([meas[len(meas) + t.value] for t in ins.targets_copy()])
    assert isinstance(circ, stim.Circuit)
    return dets


def test_root_detectors_adjacent_differences():
    """The 3 X-type layer-2 detectors are A, B xor A, C xor B (adjacent pairwise differences; C xor A would be
    wrong)."""
    sc = build_route2(rounds13=1, version="stim", coords=False)
    dets = _det_qubits(sc.circuit)
    i2 = np.nonzero(sc.detector_layer == 2)[0]
    roots = [sorted(dets[i]) for i in i2[:3]]
    assert roots == [[(260, "MX")], [(260, "MX"), (261, "MX")], [(261, "MX"), (262, "MX")]]
    pl = catm3z_context(5)["plan"]
    for i, j in zip(i2[3:], range(102)):
        assert len(dets[i]) == 1 and dets[i][0][1] == "M" and dets[i][0][0] in pl.cat


def test_slots_touch_only_cat_outside_body():
    pl = catm3z_context(5)["plan"]
    cat, B = set(pl.cat), pl.B
    data = set(int(x) for x in catm3z_context(5)["lay7"].data)
    for t, o in pl.ops.items():
        qs = {q for k in ("RX", "R", "T", "Tdag") for q in o.get(k, [])}
        qs |= {q for c in o.get("CX", []) for q in c} | {q for _, q in o.get("MX", []) + o.get("MZ", [])}
        if t < 0 or t > B + 1:
            assert qs <= cat, t
        if t in (0, B + 1):
            assert (qs - cat) == set(o.get("T" if t == 0 else "Tdag", [])) <= data
    assert sum(len(pl.ops[t].get("T", [])) for t in pl.ops) == 70 and len(pl.ops[B + 1]["Tdag"]) == 70
    # data only ever appear as CX targets inside the segment
    assert all(c in cat for o in pl.ops.values() for c, _ in o.get("CX", []))


@pytest.mark.parametrize("version", ["stim", "stim_ref"])
@pytest.mark.parametrize("r13", [1, 2])
def test_noiseless_deterministic(version, r13):
    sc = build_route2(rounds13=r13, version=version, p=0, p_init=0, coords=False)
    d, o = sc.circuit.compile_detector_sampler(seed=5).sample(200, separate_observables=True)
    assert not d.any() and not o.any()
    sc.circuit.detector_error_model()


@pytest.mark.parametrize("bad", [dict(l=3), dict(schedule="pipe"), dict(tree="flat"), dict(latency_steps=1),
                                 dict(rounds7=2), dict(bc7_flags="fano013"), dict(check_merge="merge"),
                                 dict(ring_order=(1, 0, 2, 3, 4, 5, 6)), dict(check="zflag2")])
def test_bad_args(bad):
    with pytest.raises(ValueError):
        build_route2(rounds13=1, version="stim", **bad)


def test_slot_guard():
    from core.rounds import SyndromeLayout, syndrome_round
    from core.timeline import Timeline
    ctx = catm3z_context(5)
    tl = Timeline(1e-3)
    lay7 = ctx["lay7"]
    with pytest.raises(ValueError):
        syndrome_round(tl, lay7, step_slot=lambda i: (lambda s: s.reset("Z", [int(lay7.data[0])])) if i == 3 else None,
                       slot_qubits=set(ctx["plan"].cat))
    assert isinstance(lay7, SyndromeLayout)


def test_proof_tableau():
    sys.path.insert(0, str(CHECKS / "catm3z"))
    try:
        import proof
    finally:
        sys.path.pop(0)
    res = proof.prove(n_random=VALIDATED["proof_ok"], seed=20261021)
    assert res["pass_"] and res["B_tableau"]["ok"] == 200 and res["n_order_violations"] == 0 and res["n_gf2_bad"] == 0
    assert res["root_data_X_weight"] == {"rootA": 70, "rootB": 70, "rootC": 70}


@pytest.mark.parametrize("r13", [2, 7])
def test_noise_audit(r13):
    sys.path.insert(0, str(CHECKS / "catm3z"))
    try:
        import noise_audit
    finally:
        sys.path.pop(0)
    sc = build_route2(rounds13=r13, version="clifft", coords=False)
    roles = catm3z_roles(catm3z_context(5))
    meta = dict(step_labels=sc.params["step_labels"], roles={str(k): v for k, v in roles.items()},
                tick_offset=sc.circuit.splitlines().count("TICK") - sc.params["num_steps"], params=sc.params)
    summary, viol, r5, *_ = noise_audit.audit(sc.circuit, meta, 1e-3)
    assert viol == [] and r5 == [] and summary["n_violations"] == VALIDATED["noise_violations"]
    assert summary["total_idle_window"] == 78 and summary["check_qubits"] == 105
    assert summary["check_idle_total"] == 19 and summary["check_idle_max"] == 4 and summary["p_init_lines"] == 10


def _run(args, tmp):
    r = subprocess.run([sys.executable, "-I", "-B", *map(str, args)], capture_output=True, text=True, cwd=str(tmp))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r


@pytest.fixture(scope="module")
def magna_files(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("catm3z")
    _run([CHECKS / "catm3z" / "circuits.py", "--out", tmp, "--rounds13", 2, "--tag", "r2", "--no-stim"], tmp)
    meta = json.loads((tmp / "r2.meta.json").read_text())
    sys.path.insert(0, str(CHECKS.parents[1] / "magna_accel"))
    try:
        from to_magna import convert
    finally:
        sys.path.pop(0)
    lines = [x for x in (tmp / "r2.clifft.txt").read_text().splitlines() if not x.startswith("E(")]
    (tmp / "base.magna").write_text(convert("\n".join(lines) + "\n", list(range(meta["num_detectors"]))))
    _run([CHECKS / "catm3z" / "mk_checkonly_acc.py", tmp / "base.magna", tmp / "r2.meta.json", tmp / "chk.magna"], tmp)
    return tmp


def test_magna_p0(magna_files):
    t = magna_files
    _run([CHECKS / "catm3z" / "p0.py", "--magna", t / "base.magna", "--nobs", 10, "--out", t / "p0.json"], t)
    d = json.loads((t / "p0.json").read_text())
    assert d["acceptance"] == 1.0 and d["error"] == 0.0


def test_gate_brute_chk(magna_files):
    t = magna_files
    _run([CHECKS / "catm3z" / "gate_brute.py", "--magna", t / "chk.magna", "--nobs", 10, "--row-frac", 0.01,
          "--out", t / "gate.json"], t)
    d = json.loads((t / "gate.json").read_text())
    assert d["gate_pass"] and d["n_mismatch"] == VALIDATED["gate_chk_mismatch"] and d["n_singles"] == 6747


def test_le3_small_sample():
    sys.path.insert(0, str(CHECKS))
    try:
        import catm3z_le3
    finally:
        sys.path.pop(0)
    r = catm3z_le3.run(shots=40_000, seed=11)
    m, _ = VALIDATED["le3"]
    se = (m * (1 - m) / 40_000) ** 0.5
    assert r["status"] == "complete" and abs(r["acceptance"] - m) < 5 * se


@SLOW
def test_w123_chk(magna_files):
    t = magna_files
    _run([CHECKS / "catm3z" / "w2_drv.py", "--magna", t / "chk.magna", "--out", t / "w2.json", "--workers", 1], t)
    w2 = json.loads((t / "w2.json").read_text())
    assert (w2["w1_n_malignant"], w2["w2_n_malignant"]) == VALIDATED["w12_chk_malignant"]
    _run([CHECKS / "catm3z" / "w3x_all.py", "--magna", t / "chk.magna", "--nobs", 10, "--w2x", t / "w2.json", "--A0",
          w2["A0_used"], "--workers", 1, "--out", t / "w3.json"], t)
    w3 = json.loads((t / "w3.json").read_text())
    assert w3["w3_n_malignant"] == VALIDATED["w3_chk_malignant"]
