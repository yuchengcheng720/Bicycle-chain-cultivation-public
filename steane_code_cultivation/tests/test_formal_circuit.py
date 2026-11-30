# -*- coding: utf-8 -*-
"""Gate: stage-1 formal circuit (check="zflag" + schedule="compact", noise written directly per switching rules 1-6) and reproduction of the double + gen circuit.

1. A default call is equivalent to explicit zflag + compact, bytewise; the compact circuits (zflag / double) have their noiseless, noisy S, and T texts
   sha256-pinned (UTF-8 bytes of str / to_t_mode_text, LF);
2. Same DEM: the rules-direct noise and the gen-noised version (same compact noiseless circuit, gen uniform_depolarizing, sha pinned) have
   itemwise-equal stim DEMs (non-decomposed / decomposed);
3. Step-by-step noise audit (noise_audit.py): the compact circuit is all-zero; the gen-schedule circuit is report-only (violation counts pinned);
   the audit catches hand-injected violations;
4. The three texts of the double + gen circuit, in the CRLF form run_formal.py writes, have pinned sha256 values (hardcoded; the test does not
   read results/);
5. p=0 determinism (stim noiseless all-zero; clifft true-T keep=1, 0 errors); a compact circuit that lost its step table rejects noisification;
6. S-proxy (stim) minimum undetectable logical error weight 3; detector counts match the gen schedule for the same check, and coordinates match;
7. Rules 3 / 5 census: no MR, no measurement and reset of the same qubit in one step, zero idle waits after reset, zero idle waits before measurement,
   no unmerged reset-only / measure-only steps; step counts 41 / 37;
8. True-T magna brute gate (zflag + compact): weight-1 / weight-2 pairwise direct decisions match the frame-equivalence-class deduplication bit for
   bit, malignant 0 / 0 (skipped when magna is unavailable);
9. Smoke: zflag + compact true-T keep magnitude (5000 shots).
"""
import hashlib
import re
from pathlib import Path

import pytest
import stim

import circuit_schedule
import clifft_simulator as simulate
import exact_t_mode as tmode
import injection_circuit as circuits
import noise_audit
import postselection_mask as postselect

P = 1e-3

# Compact-circuit sha256: UTF-8 bytes (LF) of str(circuit) / the T-rewritten text. noiselessT = the T-mode noiseless circuit.
# uniform / uniformT = rules-1-6 direct noise, S text / T text.
# gen_uniform / gen_uniformT = the same compact noiseless circuit noised via gen uniform_depolarizing, for DEM comparison only.
NEW_SHA256 = {
    "zflag": {
        "noiseless": "b5783ccf069335e6700fe16f5198b115bb985635228f77e6bff87ca8f0b05ec4",
        "uniform": "4cf8e065acb40ed9ca5e84088634eb3b50ab2a456bb8867aa388be5149aec0a5",
        "uniformT": "ace43e52c27c47d1dededa8bb089c0ff6d5f98fc362ef7ed446c8d588d1d02bf",
        "noiselessT": "7f088989c5bba39a1efc925a38ab7cf928050661c42fb38648578855bce54344",
    },
    "double": {
        "noiseless": "9a6128c5bacf6ff1a8f8975dd4af2b15b6437b81404b096f9e7ad70548d0fcdb",
        "uniform": "3223f958f85f8f604baceaef39ceb9795c8d41cbc72893f64c8a9db3a93a8c0d",
        "uniformT": "2b29e067f77faf65b8176655b3d5abef15290cf3fd86f4f20e211a7dc364beee",
        "noiselessT": "23286db22ce49da0e96ec08cb6d7cdf68641e9e4dc1ee2df81bcec5bfec5d1a9",
    },
}
GEN_NOISE_SHA256 = {
    "zflag": {"gen_uniform": "c938400c33dce52d9e0ef5910a4e82ddb02c283cd7e15f6eb4ac4fd976013e7b",
              "gen_uniformT": "5c4251abd533b4ba62c4917ebe978d910efc26326275ca8754d5b097c82595ab"},
    "double": {"gen_uniform": "4c51046d473db3829c44322e836b70ecbd1ce8e39e70cb3faef02baadd43f92c",
               "gen_uniformT": "b85426b3b43204aea736298c7e5d1108fcea266e9f28cad2513b2a581749410f"},
}
# Step-audit violation counts for the gen-schedule circuit (report-only; unlisted categories are 0)
GEN_SCHEDULE_AUDIT = {
    ("double", "gen"): {"noise_on_unprepared": 40, "noise_on_measured": 42, "parametrized_measurement": 14,
                        "gate_noise_missing": 14},
    ("zflag", "gen"): {"noise_on_unprepared": 96, "noise_on_measured": 60, "parametrized_measurement": 16,
                       "gate_noise_missing": 16},
}
# sha256 of the double + gen circuit files as run_formal.py writes them (CRLF on-disk bytes)
DOUBLE_GEN_FILE_SHA256 = {
    "cult_noiseless.stim": "775585d75f2a8eec622210aeb5d275bae4403adec991a05db9b519f5ad59fb9b",
    "cult_noisy.stim": "36312c3f2c49007e82f1e18e52b1ae4f02a124d0ee5d423cc85b71ff94a34f21",
    "cult_input.clifft.txt": "9dceb91da19f2e520dffb6249f5e0bf2baa40c449910cfd24ea374dc93076a67",
}
STEPS = {"zflag": (45, 41), "double": (39, 37)}       # body step counts (gen, compact)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _crlf_sha(text: str) -> str:
    return _sha(text.replace("\n", "\r\n"))


def test_defaults_are_formal_circuit():
    assert (circuits.DEFAULT_CHECK, circuits.DEFAULT_SCHEDULE) == ("zflag", "compact")
    assert (circuits.LEGACY_CHECK, circuits.LEGACY_SCHEDULE) == ("double", "gen")
    assert str(circuits.make_cultivation_circuit()) == \
        str(circuits.make_cultivation_circuit(inject_style="unitary", check="zflag", schedule="compact"))


@pytest.mark.parametrize("check", ["zflag", "double"])
def test_compact_circuit_sha(check):
    n = circuits.make_cultivation_circuit(check=check, schedule="compact")
    uni = str(circuits.make_noisy_circuit(n, p=P, noise="uniform"))
    got = {"noiseless": _sha(str(n)), "uniform": _sha(uni), "uniformT": _sha(tmode.to_t_mode_text(uni)),
           "noiselessT": _sha(tmode.to_t_mode_text(str(n)))}
    assert got == NEW_SHA256[check]


def _dem_items(circuit, decompose):
    d = {}
    for ins in circuit.detector_error_model(decompose_errors=decompose).flattened():
        if ins.type == "error":
            d.setdefault(tuple(str(t) for t in ins.targets_copy()), []).append(ins.args_copy()[0])
    return {k: sorted(v) for k, v in d.items()}


@pytest.mark.parametrize("check", ["zflag", "double"])
def test_rule_noise_dem_equals_gen_noise(check):
    """Same DEM: the rules-direct version and the same noiseless circuit noised via gen (sha pinned) have itemwise-equal stim DEMs."""
    n = circuits.make_cultivation_circuit(check=check)
    new = circuits.make_noisy_circuit(n, p=P)
    gen = circuits._gen_noisy(stim.Circuit(str(n)), p=P)
    assert {"gen_uniform": _sha(str(gen)), "gen_uniformT": _sha(tmode.to_t_mode_text(str(gen)))} == \
        GEN_NOISE_SHA256[check]
    assert str(new) != str(gen)
    for decompose in (False, True):
        a, b = _dem_items(new, decompose), _dem_items(gen, decompose)
        assert len(a) > 300 and a == b


@pytest.mark.parametrize("check", ["zflag", "double"])
def test_noise_audit_compact_circuit_clean(check):
    noisy = circuits.make_noisy_circuit(circuits.make_cultivation_circuit(check=check), p=P)
    r = noise_audit.audit_noise_steps(noisy, P)
    assert r["ok"], r
    assert r["steps"] == STEPS[check][1] + 1                          # body steps + the trailing MPP boundary step


@pytest.mark.parametrize("check", ["double", "zflag"])
def test_noise_audit_gen_schedule_report_only(check):
    """The gen-schedule circuit (gen noising) is report-only: idle DEPOLARIZE1 on unprepared qubits, DEPOLARIZE1 on measured qubits after measurement, M(p)."""
    n = circuits.make_cultivation_circuit(check=check, schedule="gen")
    r = noise_audit.audit_noise_steps(circuits.make_noisy_circuit(n, p=P), P)
    assert {k: v for k, v in r["counts"].items() if v} == GEN_SCHEDULE_AUDIT[(check, "gen")]


def _mutate(text, step_idx, extra=None, drop=None):
    """Append a line at the end of the step_idx-th TICK section, or delete the first line in the section that starts with drop."""
    parts = text.split("\nTICK\n")
    lines = parts[step_idx].split("\n")
    if extra:
        lines.append(extra)
    if drop:
        i = next(i for i, ln in enumerate(lines) if ln.startswith(drop))
        del lines[i]
    parts[step_idx] = "\n".join(lines)
    return stim.Circuit("\nTICK\n".join(parts))


def test_noise_audit_catches_injected_violations():
    base = str(circuits.make_noisy_circuit(circuits.make_cultivation_circuit(check="zflag"), p=P))
    assert "RX 7 10 12\nR 11 8 6\n" in base.split("\nTICK\n")[0]     # step 0 only prepares 7 10 12 11 8 6
    cases = {
        "noise_on_unprepared": _mutate(base, 0, extra="DEPOLARIZE1(0.001) 1"),       # qubit 1 not yet prepared
        "stacked_noise": _mutate(base, 1, extra="DEPOLARIZE1(0.001) 7"),            # an extra one stacked on top of post-CX DEP2
        "idle_missing_dep1": _mutate(base, 2, drop="DEPOLARIZE1"),                  # drop the idle DEP1
        "wrong_probability": _mutate(base, 2, extra="DEPOLARIZE1(0.002) 9"),
    }
    for cat, c in cases.items():
        r = noise_audit.audit_noise_steps(c, P)
        assert r["counts"][cat] >= 1, (cat, r["counts"])
    # parametrized measurement plus post-measurement noise: turn the first "M 5" step into M(p) and add DEP1 after it
    m = base.replace("X_ERROR(0.001) 5\nCX 2 3 6 7 8 9 11 12\nM 5\n",
                     "CX 2 3 6 7 8 9 11 12\nM(0.001) 5\nDEPOLARIZE1(0.001) 5\n", 1)
    assert m != base
    r = noise_audit.audit_noise_steps(stim.Circuit(m), P)
    assert r["counts"]["parametrized_measurement"] == 1 and r["counts"]["noise_on_measured"] >= 1
    assert r["counts"]["gate_noise_missing"] == 1


def test_stale_compact_rejected():
    """A compact circuit that lost its step table rejects noisification (no silent fallback to the gen writing)."""
    n = circuits.make_cultivation_circuit()
    assert isinstance(n, circuit_schedule.CompactCircuit)
    for stale in (n.copy(), stim.Circuit(str(n))):
        with pytest.raises(ValueError):
            circuits.make_noisy_circuit(stale, p=P)
    assert circuits.noise_writing("compact").startswith("rules-1-6-direct")
    assert circuits.noise_writing("gen").startswith("gen-uniform_depolarizing")


def test_double_gen_circuit_file_hashes():
    """The three double + gen texts in their persisted on-disk form (CRLF) match the pinned sha256 values."""
    n = circuits.make_cultivation_circuit(inject_style="unitary", check="double", schedule="gen")
    s = circuits.circuit_text(circuits.make_noisy_circuit(n, p=P))
    got = {"cult_noiseless.stim": _crlf_sha(str(n)), "cult_noisy.stim": _crlf_sha(s),
           "cult_input.clifft.txt": _crlf_sha(tmode.to_t_mode_text(s))}
    assert got == DOUBLE_GEN_FILE_SHA256


def test_bad_schedule_and_unsupported_combos_rejected():
    with pytest.raises(ValueError):
        circuits.make_cultivation_circuit(schedule="alap")
    for kw in (dict(inject_style="bell"), dict(inject_style="degenerate"), dict(check="single2")):
        with pytest.raises(NotImplementedError):
            circuits.make_cultivation_circuit(**kw)                     # compact is only defined for unitary + double/zflag
        circuits.make_cultivation_circuit(**kw, schedule="gen")        # gen works as usual


@pytest.mark.parametrize("check", ["zflag", "double"])
def test_compact_p0_deterministic(check):
    n = circuits.make_cultivation_circuit(check=check, schedule="compact")
    n.detector_error_model()                                           # all detectors / observables deterministic in the noiseless circuit
    assert not n.compile_detector_sampler().sample(256, append_observables=True).any()
    t0 = tmode.to_t_mode_text(str(circuits.make_noisy_circuit(n, p=0)))
    prog = simulate.compile_program(t0, postselect.full_postselection_mask(n))
    out = simulate.run_survivors(prog, shots=1000, seed=19)
    assert out.passed_shots == out.shots and out.logical_errors == 0


@pytest.mark.parametrize("check", ["zflag", "double"])
def test_compact_s_proxy_and_detectors(check):
    gen = circuits.make_cultivation_circuit(check=check, schedule="gen")
    new = circuits.make_cultivation_circuit(check=check, schedule="compact")
    assert new.num_detectors == gen.num_detectors and new.num_qubits == gen.num_qubits
    assert new.get_detector_coordinates() == gen.get_detector_coordinates()   # detector indices and coordinates unchanged
    noisy = circuits.make_noisy_circuit(new, p=P)
    errs = noisy.search_for_undetectable_logical_errors(
        dont_explore_detection_event_sets_with_size_above=6, dont_explore_edges_with_degree_above=9999,
        dont_explore_edges_increasing_symptom_degree=False, canonicalize_circuit_errors=True)
    assert len(errs) == 3


@pytest.mark.parametrize("check", ["zflag", "double"])
def test_rule5_census(check):
    gen = circuits.make_cultivation_circuit(check=check, schedule="gen")
    new = circuits.make_cultivation_circuit(check=check, schedule="compact")
    c = circuit_schedule.rule5_census(new)
    assert c == {"body_steps": STEPS[check][1], "mr_same_qubit_steps": 0, "reset_measure_same_step": 0,
                 "wait_after_reset": 0, "wait_before_measure": 0, "reset_only_mergeable": 0,
                 "measure_only_mergeable": 0, "max_ops_per_qubit_per_step": 1}
    g = circuit_schedule.rule5_census(gen)
    assert g["body_steps"] == STEPS[check][0] and g["wait_after_reset"] == 49 and g["wait_before_measure"] > 0
    for text in (str(new), str(circuits.make_noisy_circuit(new, p=P))):
        assert not re.search(r"^MR", text, flags=re.M)                 # no MR / MRX
    # compact only moves resets and measurements: with R/RX/M/MX stripped, the remaining gates' step sequence matches gen
    strip = lambda ticks: [[op for op in t if op[0] not in ("R", "RX", "M", "MX")] for t in ticks]  # noqa: E731
    nonempty = lambda ticks: [sorted(t) for t in ticks if t]                                          # noqa: E731
    assert nonempty(strip(circuit_schedule._split(new)[2])) == nonempty(strip(circuit_schedule._split(gen)[2]))


def test_compact_rejects_noisy_input():
    noisy = circuits.make_noisy_circuit(circuits.make_cultivation_circuit(check="zflag", schedule="gen"), p=P)
    with pytest.raises(ValueError):
        circuit_schedule.compact_schedule(noisy)


def test_zflag_compact_smoke_keep():
    n = circuits.make_cultivation_circuit()
    noisy = circuits.make_noisy_circuit(n, p=P)
    prog = simulate.compile_program(tmode.to_t_mode_text(str(noisy)), postselect.full_postselection_mask(noisy))
    out = simulate.run_survivors(prog, shots=5000, seed=20261019)
    assert abs(out.passed_shots / 5000 - 0.675) < 0.03                 # 2e5-shot smoke run: 0.6759; audited keep for weight <= 3: 0.675
    assert out.logical_errors <= 2


def test_magna_brute_gate_zflag_compact(tmp_path):
    """True-T weight-1 / weight-2: pairwise direct decisions (brute) match frame-equivalence-class deduplication bit for bit; malignant counts 0 / 0."""
    import sys
    from pathlib import Path
    magna_dir = Path(__file__).resolve().parents[2] / "magna_accel"
    if str(magna_dir) not in sys.path:
        sys.path.insert(0, str(magna_dir))
    try:
        import magna_fast as mf
        import gate
        import to_magna
        if not mf.batch_available():
            pytest.skip("magna batch native entry unavailable")
    except ImportError as e:
        pytest.skip(f"magna unavailable: {e}")
    n = circuits.make_cultivation_circuit()
    t = tmode.to_t_mode_text(str(circuits.make_noisy_circuit(n, p=P)))
    path = tmp_path / "zflag_compact.magna"
    path.write_text(to_magna.to_magna(t), encoding="utf-8")
    fc = mf.FastCircuit(str(path), nobs=1)
    r = gate.run_gate(fc, loop=False, brute=True, workers=1)
    assert r["gate_pass"] and r["singles_class_identical"] and r["per_pair_identical"]
    assert r["w1_n_malignant"] == 0
    assert r["brute"]["w2_n_malignant"] == 0 and r["vec"]["w2_n_malignant"] == 0
    assert r["brute"]["n_pairs"] == r["vec"]["n_pairs"] > 0
