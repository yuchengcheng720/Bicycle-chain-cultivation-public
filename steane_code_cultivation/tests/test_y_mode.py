# -*- coding: utf-8 -*-
"""Gate: the stage-1 |Y⟩-version formal entry point (run_formal.py --mode Y).

- Defaults: the Y branch uses check=double, schedule=compact; the global defaults and T mode are unchanged; the T-default circuit's three texts have pinned sha256;
- Circuit: S↔S_DAG swap + the trailing Y^⊗7 boundary now reads −Y^⊗7 (circuit_schedule.y_target_compact); noise positions unchanged
  (DEM itemwise equal to the S version), noise_audit violations all zero;
- Sign: the noiseless output is Y^⊗7 = −1, i.e. Ȳ = +1 (Ȳ := iX̄Z̄; in the paper's sign convention the transversal Y on the ring is (−1)^{(m−1)/2} Ȳ, which equals −Ȳ for m = 7,
  the same sign convention as the BC13 ring Ȳ), consistent with the Ȳ = +1 input convention of switching/routes/route2_y.py; the unswapped S version gives Y^⊗7 = +1 (Ȳ = −1);
- clifft: noiseless keep = 1 and 0 logical errors; under noise, the counts match the S version itemwise at the same seed (swapping without changing the boundary makes clifft judge every surviving shot wrong);
- Distance regression pin: wt1 = wt2 = 0, n3 = 212 (exact enumeration from switching/checks/distance.py, loaded by file path, sys.path untouched);
- Results directory: the new-batch default out-root = results/<mode>/.
All single-process, small samples; results/ untouched.
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import clifft
import pytest
import stim

import circuit_schedule as CS
import injection_circuit as IC
import noise_audit
import run_formal as rf

Y_PARAMS = dict(style="unitary", mode="Y", p=1e-3, noise="uniform", check="double", schedule="compact")

#: sha256 of the three CRLF on-disk texts of the T-default circuit (unitary, zflag, compact, p=1e-3) before --mode Y was added
T_DEFAULT_SHA = {
    "cult_noiseless.stim": "53342d1434863d94f05882aa741215873458456500873b4cf606742447a505eb",
    "cult_noisy.stim": "590663ffc483388cf9eb7ad38a817ba02fd5d87e67ef8dae72bc5e7ba760a70b",
    "cult_input.clifft.txt": "bfcacd683aecce9cb5da3e7dd07754e6528f0cb440eca38efc38b4ba4999c566",
}
#: sha256 of the three texts of the Y-default circuit (unitary, double, compact, p=1e-3, after the swap)
Y_DEFAULT_SHA = {
    "cult_noiseless.stim": "cb294acc72c9760f758e8a75edfacddd602ae1f128cd4f523923aaf616208a77",
    "cult_noisy.stim": "b1ff73f2bf0413ac58659d652c946099f997d01c4cef81c2d4d7d67774c575c6",
    "cult_input.clifft.txt": "b1ff73f2bf0413ac58659d652c946099f997d01c4cef81c2d4d7d67774c575c6",
}


def _args(argv):
    return rf.build_arg_parser().parse_args(argv)


def _texts(**over):
    return rf.build_texts({**Y_PARAMS, **over})


def _distance_module():
    path = Path(__file__).resolve().parents[2] / "switching" / "checks" / "distance.py"
    if not path.exists():
        pytest.skip("switching module not present in this checkout")
    spec = importlib.util.spec_from_file_location("_switching_distance_for_y_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ defaults and T unchanged
def test_y_defaults_only_in_y_branch(tmp_path):
    P = rf.make_params(_args(["--mode", "Y", "--shots", "10", "--seed", "1"]), tmp_path)
    assert (P["mode"], P["check"], P["schedule"]) == ("Y", "double", "compact")
    P = rf.make_params(_args(["--shots", "10", "--seed", "1"]), tmp_path)
    assert (P["mode"], P["check"], P["schedule"]) == ("T", "zflag", "compact")
    P = rf.make_params(_args(["--mode", "S", "--shots", "10", "--seed", "1"]), tmp_path)
    assert P["check"] == "zflag"                                # S-proxy behavior unchanged
    P = rf.make_params(_args(["--mode", "Y", "--check", "zflag", "--shots", "10", "--seed", "1"]), tmp_path)
    assert P["check"] == "zflag"                                # when given explicitly, the CLI wins
    assert IC.DEFAULT_CHECK == "zflag" and rf.CLI_DEFAULTS["check"] == "zflag"
    assert rf.default_run_id({**Y_PARAMS, "shots": 10, "seed": 3}) == "unitary-Y-double-compact-shots10-formal-seed3"


def test_t_default_circuits_bytewise_unchanged():
    t = rf.build_texts(dict(style="unitary", mode="T", p=1e-3, noise="uniform", check="zflag", schedule="compact"))
    assert rf.circuit_sha256(t) == T_DEFAULT_SHA


def test_y_circuit_sha_pinned():
    assert rf.circuit_sha256(_texts()) == Y_DEFAULT_SHA


def test_y_rejects_gen_schedule():
    with pytest.raises(NotImplementedError):
        _texts(schedule="gen")


# ------------------------------------------------------------------ circuit structure and noise
def test_y_swap_structure_and_noise_positions():
    s = IC.make_cultivation_circuit(check="double", schedule="compact")
    y = CS.y_target_compact(s)
    s_txt, y_txt = str(s), str(y)
    assert CS.body_steps(y) == 37 and y.num_qubits == 15
    # the body only renames gates: the S ↔ S_DAG counts swap; exactly one trailing Y group is negated
    count = lambda txt, g: sum(len(l.split()) - 1 for l in txt.splitlines() if l.split()[:1] == [g])  # noqa: E731
    assert (count(y_txt, "S"), count(y_txt, "S_DAG")) == (count(s_txt, "S_DAG"), count(s_txt, "S"))
    assert count(y_txt, "S") > 0 and count(y_txt, "S_DAG") > 0
    assert y_txt.count("!Y") == 1 and "!" not in s_txt
    # noise positions unchanged: DEM itemwise equal to the unswapped S version
    assert y.rule_noisy(1e-3).detector_error_model() == s.rule_noisy(1e-3).detector_error_model()
    with pytest.raises(TypeError):
        CS.y_target_compact(stim.Circuit(s_txt))


def test_y_noise_audit_clean():
    a = noise_audit.audit_noise_steps(_texts()["noisy"], 1e-3)
    assert a["ok"] and not any(a["counts"].values())


# ------------------------------------------------------------------ sign
def _peek_before_tail(circ: stim.Circuit, seeds=range(16)):
    """Peek Y^⊗7 just before the trailing noiseless MPP boundary (data qubits taken from the trailing Y group); return the set of expectation values across seeds."""
    lines = str(circ).splitlines()
    k = next(i for i, l in enumerate(lines) if l.startswith("MPP"))
    data = [int(t.lstrip("!")[1:]) for t in lines[k].split()[1].split("*")]
    assert len(data) == 7
    body = stim.Circuit("\n".join(l for l in lines[:k] if not l.startswith(("DETECTOR", "OBSERVABLE_INCLUDE"))))
    seen = set()
    for sd in seeds:
        sim = stim.TableauSimulator(seed=sd)
        sim.do(body)
        ps = stim.PauliString(body.num_qubits)
        for q in data:
            ps[q] = "Y"
        seen.add(sim.peek_observable_expectation(ps))
    return seen


def test_y_output_eigenvalue():
    # Ȳ := i X̄ Z̄ = −Y^⊗7 (Steane, X̄ = X^⊗7, Z̄ = Z^⊗7); the paper's (−1)^{(m−1)/2} transversal-Y factor, with m = 7
    assert 1j * stim.PauliString("X" * 7) * stim.PauliString("Z" * 7) == -stim.PauliString("Y" * 7)
    s = IC.make_cultivation_circuit(check="double", schedule="compact")
    assert _peek_before_tail(CS.y_target_compact(s)) == {-1}   # Y version: Y^⊗7 = −1 ⇔ Ȳ = +1 (the Ȳ = +1 convention of switching/routes/route2_y.py)
    assert _peek_before_tail(s) == {+1}                         # unswapped S version: Y^⊗7 = +1 ⇔ Ȳ = −1


# ------------------------------------------------------------------ clifft
def test_y_noiseless_clifft_keep1_err0():
    t = _texts(p=0.0)
    r = clifft.sample_survivors(rf.compile_program(t), shots=2000, seed=11, threads=1, batch_size="auto")
    assert (r.passed_shots, r.logical_errors) == (2000, 0)
    d, o = t["noisy"].compile_detector_sampler(seed=11).sample(500, separate_observables=True)
    assert not d.any() and not o.any()


def test_y_clifft_matches_s_proxy_counts():
    """At the same seed, the Y version and the unswapped S version have itemwise-equal clifft counts (the swap is only a frame relabeling); logical_errors > 0 keeps obs nontrivial.
    With the swap but without the boundary fix, clifft judges obs by absolute parity and logical_errors would equal passed (verified empirically)."""
    rs = []
    for mode in ("Y", "S"):
        t = _texts(mode=mode, p=0.01)
        r = clifft.sample_survivors(rf.compile_program(t), shots=200_000, seed=5, threads=1, batch_size="auto")
        rs.append((int(r.passed_shots), int(r.logical_errors)))
    assert rs[0] == rs[1] and 0 < rs[0][1] < rs[0][0] // 100


# ------------------------------------------------------------------ distance regression pin
def test_y_distance_regression():
    D = _distance_module()
    ex = D.exact_low_weight(D.signatures(_texts()["noisy"].detector_error_model(decompose_errors=False)))
    assert (ex["wt1"], ex["wt2"], ex["n3"]) == (0, 0, 212)
    assert ex["P3"] == pytest.approx(1.3817093101740607e-07, rel=1e-9)


# ------------------------------------------------------------------ entry point and results directory
def test_default_out_root_follows_mode(tmp_path, monkeypatch):
    assert rf.default_out_root(None) == rf.MODULE_DIR / "results" / "T"
    for m in ("T", "Y", "S"):
        assert rf.default_out_root(m) == rf.MODULE_DIR / "results" / m
    monkeypatch.setattr(rf, "RESULTS_DIR", tmp_path / "results")   # artifacts land in tmp; results/ untouched
    assert rf.main(["--mode", "Y", "--shots", "2000", "--seed", "9", "--chunk", "1000", "--threads", "1"]) == 0
    d = tmp_path / "results" / "Y" / "unitary-Y-double-compact-shots2000-formal-seed9"
    assert (d / "_COMPLETE").exists()
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    assert man["circuits"] == Y_DEFAULT_SHA
    for name, sha in man["circuits"].items():
        assert hashlib.sha256((d / name).read_bytes()).hexdigest() == sha
    assert man["mode_semantics"] == s["mode_semantics"] == rf.MODE_SEMANTICS["Y"]
    assert "Ybar=+1" in man["mode_semantics"]
    assert man["circuit_info"]["noise_audit"]["ok"] and man["circuit_info"]["body_steps"] == 37
    assert 0.65 < s["keep_rate_raw"] < 0.80
    assert rf.main(["--shots", "1000", "--seed", "9", "--chunk", "1000", "--threads", "1"]) == 0
    assert (tmp_path / "results" / "T" / "unitary-T-zflag-compact-shots1000-formal-seed9" / "_COMPLETE").exists()
