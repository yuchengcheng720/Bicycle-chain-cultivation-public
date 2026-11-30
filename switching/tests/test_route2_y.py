# -*- coding: utf-8 -*-
"""Route 2 |Y> version (build_route2(target="Y", check="H3p2"), run/route2_stim.py, run_formal --state Y).

1. Circuit: at p=0 both versions (stim / stim_ref) give all-zero detectors and observables, including +-Y inputs
   (Xbar_r / Zbar_r / Ybar_r injections on the input block: in the stim version the Ybar13 readout flips for Xbar
   and Zbar but not for Ybar; in the stim_ref version Zbar -> z_r, Xbar -> x_r, Ybar -> both, x_r xor z_r = 0;
   single and double rings); stim and stim_ref DEMs agree per signature on x xor z (after projecting stim_ref by
   w_r = z_r xor x_r the signatures and probabilities match the stim version entry by entry); the T-path parameters
   are untouched (invalid target, Y + clifft, Y + non-default variant parameters all raise ValueError).
2. Regression pins (H3p2 r2, p=1e-3, p_init=0, stim version, full-detector postselection): wt1 = wt2 = n3 = 0
   (checks/distance.exact_low_weight, about 15 s); n4 = 442, P4 = 4.837e-11 (checks/_plog.run, about 45 s, peak
   1.2 GB, slow: enabled by SWITCHING_SLOW=1).
3. Noise audit (checks/catm3z/noise_audit.audit, r2 / r7): 0 violations, 0 rule-5 deviations; the summary is pinned
   (chan_map counts lines of str(circuit)).
4. le3 (fraction fully silent through layer <= 3): a 4e4-shot sample compatible with the reference 0.068113 +-
   0.000252 (one standard error of a 1e6-shot sample at seed 11; that sample is not shipped).
5. run_formal --route 2 --state Y end to end (r2, a few hundred shots): rejections (a check other than H3p2,
   --baseline, --min-layer != 3) exit 2 and create no directory; batches can be created with no extra flag;
   default out-root = results/Y/, run_id carries the state segment and _H3p2; manifest params.relay_kwargs = the same final seven
   parameters as the T version, status starts with final; manifest / summary record state, p_init = P_INIT_Y (the
   source batch); chunk fail_rings consistent with resid; resume refills only the deleted chunk, bit-identical to
   the original value; a differing state is rejected on resume.
6. Route 1 Y: route-1 circuit identical to T except the p_init value (identical chunks when both use the same p_init),
   weights unit-tested; end to end (default out-root results/Y/); T / Y default
   out-roots and run_ids follow the state.
Tests write only tmp_path (the default-out-root cases point run_formal.MODULE_ROOT at tmp_path) and never touch
results/.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import stim

from checks.distance import exact_low_weight, signatures
from core.double_check_y import plan_y
from routes.route1 import P_INIT_Y, ring_failure_weight, stim_weighted_failure
from routes.route2 import build_route2, catm3z_context, catm3z_roles
from run import route2_stim as r2y
from run import run_formal as rf

CHECKS = Path(__file__).resolve().parents[1] / "checks"
SLOW = pytest.mark.skipif(os.environ.get("SWITCHING_SLOW") != "1", reason="slow: enable with SWITCHING_SLOW=1")
#: reference values pinned from separate runs that are not shipped (n4 / P4: checks/_plog.run; le3: a 1e6-shot
#: sample at seed 11)
REF = dict(n4=442, P4=4.8369e-11, le3=(0.068113, 0.000252))
#: noise-audit summary (chan_map counts lines of str(circuit))
AUDIT = {2: dict(n_steps=33, CX=34, M=8, MX=5, R=9, RX=6), 7: dict(n_steps=83, CX=74, M=13, MX=10, R=14, RX=11)}


def _sample(c: stim.Circuit, shots: int = 128, seed: int = 3):
    return c.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)


def _inject(sw, paulis: dict) -> stim.Circuit:
    """Inject a logical Pauli on ring r in the input block (after E(p_init), before the first TICK; Xbar_r = X(x)7,
    Zbar_r = Z(x)7, Ybar_r = both, Steane rings). Uses X_ERROR(1) / Z_ERROR(1): inserting plain Pauli gates would
    feed the noiseless reference sample and the sampler would not report the flip."""
    ctx = catm3z_context(5)
    c7, lay7 = ctx["c7"], ctx["lay7"]
    rings = c7.rings()
    lines = str(sw.circuit).splitlines()
    k = lines.index("TICK")
    add = []
    for r, P in paulis.items():
        qs = [int(q) for q in lay7.phys(c7.ring_qubits(rings[r]))]
        for g in (("X",) if P == "X" else ("Z",) if P == "Z" else ("X", "Z")):
            add.append(f"{g}_ERROR(1) " + " ".join(map(str, qs)))     # injected as a probability-1 error: the sampler
                                                                       # reports flips relative to the noiseless reference
    return stim.Circuit("\n".join(lines[:k] + add + lines[k:]))


# ---------------------------------------------------------------------------------------------
# 1. Circuit
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("version,r13", [("stim", 2), ("stim_ref", 2), ("stim", 7), ("stim_ref", 7)])
def test_noiseless_deterministic(version, r13):
    sw = build_route2(target="Y", p=0.0, p_init=0.0, rounds13=r13, version=version, coords=False)
    assert sw.params["target"] == "Y" and sw.params["check"] == "H3p2"
    assert sw.num_observables == (10 if version == "stim" else 20)
    assert sw.num_detectors == {2: 420, 7: 1070}[r13]
    d, o = _sample(sw.circuit)
    assert not d.any() and not o.any()
    sw.circuit.detector_error_model()                       # non-deterministic detectors / observables would raise


def _detected(paulis: dict) -> bool:
    """Input Ybar flips (Xbar_r / Zbar_r) are caught by the check root detectors: A1 = overall parity, H0 / H1 =
    parity of rings 0-4 / 5-9 (A2 xor A1 is always 0 for input errors)."""
    f = [r for r, P in paulis.items() if P in ("X", "Z")]
    return sum(r < 5 for r in f) % 2 == 1 or sum(r >= 5 for r in f) % 2 == 1


@pytest.mark.parametrize("paulis", [{0: "X"}, {3: "Z"}, {7: "Y"}, {1: "X", 8: "Z"}, {2: "Y", 9: "X"}, {4: "Y", 5: "Y"},
                                    {0: "X", 1: "Z"}])
def test_input_injection(paulis):
    """+-Y inputs: Xbar and Zbar flip Ybar (failure), Ybar does not (trivial for |Y>); single and double rings.
    Fired detectors live only in check layer 2 (discarded by hard postselection), and whether they fire = the flip
    parity of the two halves (two rings flipped in the same half are undetectable, i.e. the second-order term of the
    input sector)."""
    want_w = np.array([paulis.get(r) in ("X", "Z") for r in range(10)])
    for v in ("stim", "stim_ref"):
        sw = build_route2(target="Y", p=0.0, p_init=0.0, rounds13=2, version=v, coords=False)
        d, o = _sample(_inject(sw, paulis), 64)
        assert (sw.detector_layer[d.any(axis=0)] == 2).all() and (d == d[0]).all()
        assert d.any() == _detected(paulis)
        if v == "stim":
            assert (o == want_w).all()
            continue
        z, x = o[:, :10], o[:, 10:]
        assert (z == np.array([paulis.get(r) in ("Z", "Y") for r in range(10)])).all()
        assert (x == np.array([paulis.get(r) in ("X", "Y") for r in range(10)])).all()
        assert ((z ^ x) == want_w).all() and (r2y.y_ring_failures(o.astype(np.uint8)) == want_w).all()


def test_p_init_one_flips_every_ring():
    """p_init = 1 (E(1) Zbar_r fires with certainty): every ring's Ybar flips and check layer 2 fires (5 rings per
    half, odd); stim_ref flips only z_r."""
    for v in ("stim", "stim_ref"):
        sw = build_route2(target="Y", p=0.0, p_init=1.0, rounds13=2, version=v, coords=False)
        d, o = _sample(sw.circuit, 32)
        assert d.any(axis=1).all() and (sw.detector_layer[d.any(axis=0)] == 2).all()
        assert o[:, :10].all() and (v == "stim" or not o[:, 10:].any())


def test_twin_groups_postselected():
    """Ambiguous groups with differing x xor z come only from the input E(p_init) (p_init > 0: two groups = the two
    half trees), all inside the hard-postselect layers; none at p_init = 0."""
    P = dict(min_layer=3, check="H3p2", p=1e-3, l=5, rounds=2)
    t1 = r2y.Route2YBundle({**P, "p_init": 1.409e-7}).twin
    t0 = r2y.Route2YBundle({**P, "p_init": 0.0}).twin
    assert t1["ambiguous_groups_xor_differs"] == 2 and t0["ambiguous_groups_xor_differs"] == 0
    assert t1["ambiguous_groups"] == t0["ambiguous_groups"] + 2 == 14


def _xor(p, q):
    return p + q - 2 * p * q


def test_stim_vs_stim_ref_per_signature():
    """Same fault: the stim version's obs_r (Ybar13 flip) equals the stim_ref version's z_r xor x_r -- after
    projecting stim_ref signatures by w = z xor x and merging same-signature probabilities as independent xors, the
    signature dictionary matches the stim version entry by entry (detectors and layers identical one by one)."""
    a = build_route2(target="Y", p=1e-3, p_init=3.356e-7, rounds13=2, version="stim", coords=False)
    b = build_route2(target="Y", p=1e-3, p_init=3.356e-7, rounds13=2, version="stim_ref", coords=False)
    assert np.array_equal(a.detector_layer, b.detector_layer) and np.array_equal(a.detector_basis, b.detector_basis)
    Sa = signatures(a.circuit.detector_error_model(decompose_errors=False))
    Sb = signatures(b.circuit.detector_error_model(decompose_errors=False))
    proj: dict = {}
    for (d, o), p in Sb.items():
        k = (d, (o & 0x3FF) ^ (o >> 10))
        proj[k] = _xor(proj.get(k, 0.0), p)
    proj = {k: v for k, v in proj.items() if v > 0}
    assert set(proj) == set(Sa)
    assert all(np.isclose(proj[k], Sa[k], rtol=1e-9, atol=0) for k in Sa)


@pytest.mark.parametrize("kw", [dict(version="clifft"), dict(check="catm3z"), dict(tree="flat"), dict(l=3),
                                dict(target="Z")])
def test_bad_args(kw):
    with pytest.raises(ValueError):
        build_route2(target=kw.pop("target", "Y"), rounds13=2, **kw)


def test_t_defaults_untouched():
    """The target default stays T (catm3z, P_INIT_STEANE_CULTIVATION); H3p2 is for Y only."""
    sw = build_route2(rounds13=2, version="stim", coords=False)
    assert sw.params.get("target", "T") == "T" and sw.params["check"] == "catm3z"
    with pytest.raises(ValueError):
        build_route2(rounds13=2, version="stim", check="H3p2")


# ---------------------------------------------------------------------------------------------
# 2. Regression pins
# ---------------------------------------------------------------------------------------------
def _sigs_r2():
    sw = build_route2(target="Y", p=1e-3, p_init=0.0, rounds13=2, version="stim", coords=False)
    return sw


def test_low_weight_zero():
    P = signatures(_sigs_r2().circuit.detector_error_model(decompose_errors=False))
    ex = exact_low_weight(P)
    assert (ex["wt1"], ex["wt2"], ex["n3"]) == (0, 0, 0) and ex["P3"] == 0.0


@SLOW
def test_n4_plog():
    from checks import _plog
    r = _plog.run(_sigs_r2().circuit)
    assert r["n3"] == 0 and round(r["n4"]) == REF["n4"] and abs(r["P4"] / REF["P4"] - 1) < 1e-3


# ---------------------------------------------------------------------------------------------
# 3. Noise audit
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("r13", [2, 7])
def test_noise_audit(r13):
    sys.path.insert(0, str(CHECKS / "catm3z"))
    try:
        import noise_audit
    finally:
        sys.path.pop(0)
    sw = build_route2(target="Y", p=1e-3, p_init=3.356e-7, rounds13=r13, version="stim", coords=False)
    ctx = catm3z_context(5)
    roles = catm3z_roles(dict(ctx, plan=plan_y(ctx["c7"], ctx["lay7"], ctx["pbase"], "H3p2")))
    text = str(sw.circuit)
    meta = dict(step_labels=sw.params["step_labels"], roles={str(k): v for k, v in roles.items()},
                tick_offset=text.splitlines().count("TICK") - sw.params["num_steps"], params=dict(p_init=3.356e-7))
    summary, viol, r5, *_ = noise_audit.audit(text, meta, 1e-3)
    a = AUDIT[r13]
    assert viol == [] and r5 == [] and summary["n_violations"] == 0 and summary["rule5_deviations"] == 0
    assert summary["n_steps"] == a["n_steps"] and summary["p_init_lines"] == 10
    assert summary["idle_by_role_window"] == {"check_acc_or_partner": 6} and summary["total_idle_window"] == 6
    assert (summary["check_qubits"], summary["check_idle_total"], summary["check_idle_max"]) == (72, 14, 2)
    assert summary["chan_map"] == {"CX->DEPOLARIZE2": a["CX"], "M->X_ERROR": a["M"], "MX->Z_ERROR": a["MX"],
                                   "R->X_ERROR": a["R"], "RX->Z_ERROR": a["RX"], "S->DEPOLARIZE1": 1,
                                   "S_DAG->DEPOLARIZE1": 1}


# ---------------------------------------------------------------------------------------------
# 4. le3
# ---------------------------------------------------------------------------------------------
def test_le3_small_sample():
    sw = build_route2(target="Y", p=1e-3, p_init=3.356e-7, rounds13=7, version="stim_ref", coords=False)
    n = 40_000
    d, _ = _sample(sw.circuit, n, seed=11)
    acc = float((~d[:, sw.detector_layer <= 3].any(axis=1)).mean())
    m, se_ref = REF["le3"]
    se = (m * (1 - m) / n) ** 0.5
    assert abs(acc - m) < 5 * (se ** 2 + se_ref ** 2) ** 0.5


# ---------------------------------------------------------------------------------------------
# 5. run_formal --route 2 --state Y
# ---------------------------------------------------------------------------------------------
BASE_Y = ["--route", "2", "--state", "Y", "--rounds", "2", "--shots", "600", "--chunk", "300", "--seed", "5",
          "--workers", "1"]


@pytest.fixture
def fake_root(tmp_path, monkeypatch):
    """Default out-root pointed at tmp_path/results/<state>/ (run_formal.MODULE_ROOT stubbed; the real results/ is
    never touched)."""
    monkeypatch.setattr(rf, "MODULE_ROOT", tmp_path)
    return tmp_path


def _chunks(run_dir: Path) -> dict:
    return {f.name: dict(np.load(f)) for f in sorted((run_dir / "chunks").glob("chunk_*.npz"))}


def test_route2_y_rejections(fake_root):
    for bad in (["--check", "catm3z"], ["--check", "single"], ["--baseline"], ["--min-layer", "2"]):
        assert rf.main(BASE_Y + bad) == 2
    assert rf.main(["--route", "2", "--check", "H3p2", "--shots", "10", "--seed", "1"]) == 2
    assert not (fake_root / "results").exists()


def test_route2_y_end_to_end_and_resume(fake_root, capsys):
    assert rf.main(BASE_Y) == 0
    run_dir = fake_root / "results" / "Y" / "route2_Y_l5_p0.001_R2_H3p2_N600_seed5"
    assert (run_dir / "_COMPLETE").exists()
    man = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    P = man["params"]
    assert (P["state"], P["check"], P["p_init"], P["min_layer"]) == ("Y", "H3p2", P_INIT_Y, 3)
    assert P["p_init_status"].startswith("measured") and P["relay_params_status"].startswith("final")
    final = {"alpha": 0.85, "gamma0": 0.2, "gamma_dist_interval": [-0.24, 0.48], "num_sets": 500,
             "pre_iter": 60, "set_max_iter": 60, "stop_nconv": 5}
    assert P["relay_kwargs"] == final and man["relay_kwargs"] == final and "WARNING" not in man
    assert P["aug_iter_penalty_c"] == 2.4
    tw = man["circuit"]["twin"]
    assert man["circuit"]["target"] == "Y" and tw["ambiguous_groups_xor_differs"] == 2
    assert tw["ambiguous_groups_xor_differs_outside_postselect"] == 0
    assert man["circuit"]["ring_pairs"] == [[r, r + 10] for r in range(10)]
    assert "magna_quantum" not in man["env"] and "magna" not in man
    assert set(rf.code_files(2, "Y")) == set(man["code_sha256"])
    assert "switching/run/route2_stim.py" in man["code_sha256"] and "magna_accel/to_magna.py" not in man["code_sha256"]
    s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert s["state"] == "Y" and "WARNING" not in s and not s["partial"] and s["N"] == 600
    assert s["relay_params_status"].startswith("final")
    assert sorted(s["windows"], key=int) == ["3", "4", "5"]
    w3 = s["windows"]["3"]
    assert 0.02 < w3["hard_retention"] < 0.15                    # le3 ≈ 0.068
    ch = _chunks(run_dir)
    for a in ch.values():
        assert set(a) == set(r2y.CHUNK_FIELDS_Y)
        assert np.array_equal(a["decoded"], a["first_layer"] > 3)
    tm = [json.loads(x) for x in (run_dir / "timing.jsonl").read_text().splitlines()]
    assert set(tm[0]) == set(rf.TIMING_KEYS_ROUTE2_Y)
    # resume: delete one chunk, --resume refills only it, bit-identical to the original value
    (run_dir / "_COMPLETE").unlink()
    (run_dir / "chunks" / "chunk_000001.npz").unlink()
    capsys.readouterr()
    assert rf.main(["--resume", str(run_dir), "--workers", "1", "--state", "T"]) == 2
    assert "state" in capsys.readouterr().out
    assert rf.main(["--resume", str(run_dir), "--workers", "1"]) == 0
    again = _chunks(run_dir)
    for name in ch:
        for k in r2y.CHUNK_FIELDS_Y:
            assert ch[name][k].tobytes() == again[name][k].tobytes(), (name, k)
    assert (run_dir / "_COMPLETE").exists()


def test_settle_rejects_inconsistent_fail_rings(fake_root):
    assert rf.main(BASE_Y + ["--shots", "300"]) == 0
    run_dir = next((fake_root / "results" / "Y").iterdir())
    f = run_dir / "chunks" / "chunk_000000.npz"
    a = dict(np.load(f))
    a["fail_rings"] = a["fail_rings"] ^ np.uint16(1)
    np.savez_compressed(f, **a)
    from run.settle import write_summary
    with pytest.raises(ValueError, match="fail_rings"):
        write_summary(run_dir)


# ---------------------------------------------------------------------------------------------
# 6. Route 1 Y and T/Y symmetry
# ---------------------------------------------------------------------------------------------
def test_route1_y_weights():
    ox = np.array([[0, 1, 0, 1]], bool)
    oz = np.array([[0, 0, 1, 1]], bool)
    assert ring_failure_weight(ox, oz, "Y").tolist() == [[0.0, 1.0, 1.0, 0.0]]
    assert ring_failure_weight(ox, oz, "T").tolist() == [[0.0, 1.0, 0.5, 0.5]]
    obs = np.array([[1, 0, 0, 0, 0, 0], [1, 0, 0, 1, 0, 0], [0, 1, 0, 0, 0, 1], [0, 0, 0, 0, 1, 0]], np.uint8)
    w, blk = stim_weighted_failure(obs, "Y")
    assert w.tolist() == [[1, 0, 0], [0, 0, 0], [0, 1, 1], [0, 1, 0]] and blk.tolist() == [1, 0, 1, 1]
    w, blk = stim_weighted_failure(obs, "T")
    assert w.tolist() == [[1, 0, 0], [0.5, 0, 0], [0, 1, 0.5], [0, 0.5, 0]]
    from run.settle import failure_metrics_wide, pack_mask
    fm = failure_metrics_wide(pack_mask(obs), 6, [(0, 3), (1, 4), (2, 5)], state="Y")
    assert fm["any"].tolist() == [True, False, True, True]
    assert np.allclose(fm["per_ring"], [1 / 3, 0, 2 / 3, 1 / 3]) and np.allclose(fm["per_ring_weighted"], fm["per_ring"])
    fmT = failure_metrics_wide(pack_mask(obs), 6, [(0, 3), (1, 4), (2, 5)])
    assert fmT["any"].tolist() == [True, True, True, True]
    sys.path.insert(0, str(rf.DECODER_DIR))
    from acceptance_curve import RING_CLASS_WEIGHTS, ring_point
    assert RING_CLASS_WEIGHTS["Y"] == {"X": 1.0, "Y": 0.0, "Z": 1.0}
    counts = np.array([[1, 0, 0], [2, 0, 0], [0, 0, 3]])         # rows X, Y, Z
    rp = ring_point(counts, 100, state="Y")
    assert json.dumps(rp, default=float).count("NaN") == 0


def test_default_out_root_and_run_id_by_state(tmp_path):
    ap = rf.build_arg_parser()
    for state in ("T", "Y"):
        for route in ("1", "2"):
            args = ap.parse_args(["--route", route, "--state", state, "--shots", "100", "--seed", "9"])
            P = rf.make_params(args, tmp_path)
            rid = rf.default_run_id(P)
            assert rid.startswith(f"route{route}_{state}_l") and P["state"] == state
            assert rf.default_out_root(state) == rf.MODULE_ROOT / "results" / state
    P = rf.make_params(ap.parse_args(["--route", "2", "--shots", "100", "--seed", "9"]), tmp_path)
    assert P["state"] == "T" and P["check"] == "catm3z" and P["p_init"] == 3.356e-7
    assert rf.default_run_id(P) == "route2_T_l5_p0.001_R7_catm3z_N100_seed9"
    P = rf.make_params(ap.parse_args(["--route", "2", "--state", "Y", "--shots", "100", "--seed", "9"]), tmp_path)
    assert P["check"] == "H3p2" and P["p_init"] == 1.409e-7 and P["p_init_status"].startswith("measured")
    assert rf.default_run_id(P) == "route2_Y_l5_p0.001_R7_H3p2_N100_seed9"
    P = rf.make_params(ap.parse_args(["--route", "1", "--state", "Y", "--shots", "100", "--seed", "9",
                                      "--p-init", "1e-9"]), tmp_path)
    assert P["p_init"] == 1e-9 and P["p_init_status"].startswith("explicit")
    assert "p_init_status" not in rf.make_params(ap.parse_args(["--route", "1", "--shots", "1", "--seed", "1"]), tmp_path)


def test_route1_y_end_to_end(fake_root):
    """Route 1 Y: at equal p_init the circuit sha equals the T version and only the settlement weights change; default out-root
    results/Y/; an explicit --out-root still works."""
    base = ["--route", "1", "--shots", "400", "--chunk", "200", "--seed", "13", "--workers", "1",
            "--allow-seed-overlap"]                    # T and Y reconciled at the same seed (same circuit at
                                                       # equal p_init => chunks bit-identical)
    assert rf.main(base + ["--state", "Y"]) == 0
    assert rf.main(base) == 0
    dy = fake_root / "results" / "Y" / "route1_Y_l3_p0.001_R3_N400_seed13"
    dt = fake_root / "results" / "T" / "route1_T_l3_p0.001_R3_N400_seed13"
    my, mt = (json.loads((d / "manifest.json").read_text(encoding="utf-8")) for d in (dy, dt))
    assert my["params"]["p_init"] == P_INIT_Y and mt["params"]["p_init"] == 3.356e-7
    assert my["code_sha256"] == mt["code_sha256"] and "WARNING" not in my and "WARNING" not in mt
    sy = json.loads((dy / "summary.json").read_text(encoding="utf-8"))
    st = json.loads((dt / "summary.json").read_text(encoding="utf-8"))
    assert sy["state"] == "Y" and st["state"] == "T" and "WARNING" not in sy and sy["p_init"] == P_INIT_Y
    # with the same circuit (p_init set to P_INIT_Y for both states) the two states' chunks are bit-identical: only
    # settlement differs
    assert rf.main(base + ["--p-init", str(P_INIT_Y), "--run-id", "t0"]) == 0
    a, b = _chunks(dy), _chunks(fake_root / "results" / "T" / "t0")
    assert all(a[n][k].tobytes() == b[n][k].tobytes() for n in a for k in a[n])
    assert my["circuit"]["sha256"] == json.loads((fake_root / "results" / "T" / "t0" / "manifest.json")
                                                 .read_text(encoding="utf-8"))["circuit"]["sha256"]
    out = fake_root / "explicit"
    assert rf.main(base + ["--state", "Y", "--out-root", str(out)]) == 0
    assert (out / "route1_Y_l3_p0.001_R3_N400_seed13" / "_COMPLETE").exists()
