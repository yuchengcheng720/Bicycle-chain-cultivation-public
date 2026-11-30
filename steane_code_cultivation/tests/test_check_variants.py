# -*- coding: utf-8 -*-
"""Gate: d=3 check fix variants (check="zflag" / "single2").

1. The circuit check="double" + schedule="gen" (passed explicitly) has pinned circuit text
   (sha256 pinned: three styles x noiseless / uniform / uniform T rewrite);
   the check_variants double cross-check path is likewise byte-identical;
   the remaining tests in this file also pass schedule="gen" explicitly (the compact-scheduled circuit is covered in test_formal_circuit.py);
2. p=0 determinism (S version: stim all-zero; T version: clifft keep=1, 0 logical errors);
3. flag / cat verification detectors exist and enter the full postselection mask;
4. weight-2 regression (subset): X hook X3 + Y on data qubit 9 (before the T layer, Wan & Zapirain's X3+Y9) or X (after the T layer)
   is accepted at 1/4 and wrong on double, 0 errors on zflag;
   S-proxy (stim) minimum undetectable logical error weight: 3 for double/zflag/single2 alike.
   Exhaustive weight-1 / weight-2 enumeration over all fault locations uses magna and is
   not part of the unit tests.
"""
import hashlib

import pytest

import clifft_simulator as simulate
import exact_t_mode as tmode
import injection_circuit as circuits
import postselection_mask as postselect

# sha256 of each style's circuit text before the change: UTF-8 bytes (LF) of str(circuit)
HEAD_SHA256 = {
    ("degenerate", "noiseless"): "9a10a1dd1a1a45b61e180cf326da686b6097a72d305c813f0589722130213a53",
    ("degenerate", "uniform"): "a8c012467a45c7641e1e54cc017c5dbb9b68476f7b131b8b32e92c2b3bcb6573",
    ("degenerate", "uniformT"): "60a0c6cf033889eca93b78ef1eb5b1634baf97659b546174d6592cb1693a83b0",
    ("bell", "noiseless"): "58e3c36cfd6ff12b09b950d144038c84ddb65aa00831a4abba3f507097e99e9e",
    ("bell", "uniform"): "a9742911b4dadd46d99262baf1230d135f10e600df4a9b2edcb2e0cc045fef04",
    ("bell", "uniformT"): "cb6688059c932c1a041b7c703f687c980d5bed3c5d351641349b1b3820bc151f",
    ("unitary", "noiseless"): "3256c46211d714221d3e4bf86dbc6f5f7556bf18cd18fc8e6826bf46633072d2",
    ("unitary", "uniform"): "665c371d59936567e8de3db4189bcdf710fc88754108788c082342cf32e09b58",
    ("unitary", "uniformT"): "056b56ebaa9e9a989898eb1382cb437824c67a9379c14d78af1929012a89286b",
}
P = 1e-3
NEW_CHECKS = ("zflag", "single2")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _texts(style, **kw):
    return _texts_of(circuits.make_cultivation_circuit(inject_style=style, **kw))


def _texts_of(n):
    uni = str(circuits.make_noisy_circuit(n, p=P))
    return {
        "noiseless": str(n),
        "uniform": uni,
        "uniformT": tmode.to_t_mode_text(uni),
    }


@pytest.mark.parametrize("style", circuits.INJECT_STYLES)
@pytest.mark.parametrize("path", ["injection_circuit", "check_variants"])
def test_double_gen_byte_identical(style, path):
    if path == "injection_circuit":
        texts = _texts(style, check="double", schedule="gen")
    else:                                                        # cross-check: check_variants' double block list = vendored
        import check_variants
        texts = _texts_of(check_variants.make_inject_and_cultivate_circuit_d3(inject_style=style, check="double"))
    for kind, text in texts.items():
        assert _sha(text) == HEAD_SHA256[(style, kind)], f"{style}/{kind} differs from the pinned circuit"


def test_bad_check_rejected():
    with pytest.raises(ValueError):
        circuits.make_cultivation_circuit(check="triple")
    with pytest.raises(NotImplementedError):
        circuits.make_cultivation_circuit(check="zflag", dcolor=5)


@pytest.mark.parametrize("check", NEW_CHECKS)
@pytest.mark.parametrize("style", circuits.INJECT_STYLES)
def test_p0_deterministic(check, style):
    n = circuits.make_cultivation_circuit(inject_style=style, check=check, schedule="gen")
    n.detector_error_model()                                   # all detectors / observables deterministic in the noiseless circuit (stim errors out otherwise)
    assert not n.compile_detector_sampler().sample(256, append_observables=True).any()
    for noise in circuits.NOISE_MODELS:
        t0 = tmode.to_t_mode_text(str(circuits.make_noisy_circuit(n, p=0, noise=noise)))
        prog = simulate.compile_program(t0, postselect.full_postselection_mask(n))
        out = simulate.run_survivors(prog, shots=500, seed=3)
        assert out.passed_shots == out.shots and out.logical_errors == 0, (check, style, noise)


def _flag_measure_detectors(circuit, qubits):
    """Insert X_ERROR(1) right before the last Z-basis measurement of each of qubits in the noiseless circuit; return the indices of the detectors that fire."""
    import stim
    lines = str(circuit).splitlines()
    last = {}
    for i, ln in enumerate(lines):
        if ln.startswith("M ") or ln.startswith("M("):
            for q in ln.split()[1:]:
                if int(q) in qubits:
                    last[int(q)] = i
    assert set(last) == set(qubits), "flag / cat qubits have no Z-basis measurement"
    fired = set()
    for q, i in last.items():
        mod = lines[:i] + [f"X_ERROR(1) {q}"] + lines[i:]      # noise channel (deterministic gates land in the reference sample and do not count as detection events)
        c = stim.Circuit("\n".join(mod))
        dets = c.compile_detector_sampler().sample(1)[0]
        fired |= set(map(int, dets.nonzero()[0]))
    return fired


def _qubits_at(circuit, coords):
    cmap = {tuple(v): k for k, v in circuit.get_final_qubit_coordinates().items()}
    return {cmap[c] for c in coords}


@pytest.mark.parametrize("noise", circuits.NOISE_MODELS)
def test_flag_detectors_in_postselection(noise):
    base = circuits.make_cultivation_circuit(check="double", schedule="gen")
    zf = circuits.make_cultivation_circuit(check="zflag", schedule="gen")
    s2 = circuits.make_cultivation_circuit(check="single2", schedule="gen")
    assert zf.num_detectors == base.num_detectors + 2          # 2 flag detectors
    assert s2.num_detectors == base.num_detectors + 17         # 12 per single check (11 cat Z verifications + the root MX), 24 over two rounds; 7 inside double's check
    flags = _qubits_at(zf, [(1.5, 0.5), (2.5, 0.5)])
    fired = _flag_measure_detectors(zf, flags)
    assert len(fired) == 2
    cats = _qubits_at(s2, [(10.0, 0.0), (13.0, 4.0)])
    assert len(_flag_measure_detectors(s2, cats)) >= 2
    for c, f in ((zf, fired), (s2, set(range(s2.num_detectors)))):
        noisy = circuits.make_noisy_circuit(c, p=P, noise=noise)
        mask = postselect.full_postselection_mask(noisy)
        assert len(mask) == noisy.num_detectors and all(mask[d] == 1 for d in f)
        prog = simulate.compile_program(tmode.to_t_mode_text(str(noisy)), mask)
        assert prog.num_detectors == noisy.num_detectors


def _inject(t_text, after_line, nth, gate):
    """Insert the gate line after the nth occurrence of the whole line after_line in t_text."""
    lines = t_text.splitlines()
    idx = [i for i, ln in enumerate(lines) if ln == after_line]
    assert len(idx) > nth, (after_line, len(idx))
    i = idx[nth]
    return "\n".join(lines[:i + 1] + [gate] + lines[i + 1:]) + "\n"


# Second fault: (anchor line, occurrence index, gate to insert, exact P(wrong | accepted))
SECOND_FAULTS = {
    "wan_Y9_before_T": ("CX 1 0 2 3 6 7 8 9 11 10 14 13", 1, "Y 9", 1.0),   # Wan & Zapirain §2.2.1: accepted 1/4, accepted implies wrong
    "X9_after_T": ("T 0 3 7 9 10 12 13", 0, "X 9", 0.5),                     # X9 after the T layer: accepted 1/4, accepted-and-wrong 1/8 (the other class from magna enumeration)
}


@pytest.mark.parametrize("second", sorted(SECOND_FAULTS))
@pytest.mark.parametrize("check", ["double", "zflag"])
def test_known_malignant_pairs(check, second):
    """Weight-2 regression (subset): X hook X3 (after the forward-tree CX 3->1) + a second fault on data qubit 9.
    On double: accepted at 1/4 and wrong; on zflag: 0 errors.
    (Qubit numbering here matches Wan & Zapirain's paper; the exhaustive enumeration over all locations uses magna,
    see the module README section on d=3 check fix options.)"""
    anchor, nth, gate, err_given_acc = SECOND_FAULTS[second]
    n = circuits.make_cultivation_circuit(check=check, schedule="gen")
    t0 = tmode.to_t_mode_text(str(circuits.make_noisy_circuit(n, p=0)))
    t = _inject(t0, "CX 3 1 7 8 11 14", 0, "X 3")
    t = _inject(t, anchor, nth, gate)
    prog = simulate.compile_program(t, postselect.full_postselection_mask(n))
    out = simulate.run_survivors(prog, shots=2000, seed=11)
    if check == "double":
        assert 0.2 < out.passed_shots / out.shots < 0.3                       # exact value 1/4
        assert abs(out.logical_errors / out.passed_shots - err_given_acc) < 0.12
    else:
        assert out.logical_errors == 0


@pytest.mark.parametrize("check", circuits.CHECKS)
def test_s_proxy_min_weight_3(check):
    n = circuits.make_cultivation_circuit(check=check, schedule="gen")
    noisy = circuits.make_noisy_circuit(n, p=P)
    errs = noisy.search_for_undetectable_logical_errors(
        dont_explore_detection_event_sets_with_size_above=6, dont_explore_edges_with_degree_above=9999,
        dont_explore_edges_increasing_symptom_degree=False, canonicalize_circuit_errors=True)
    assert len(errs) == 3


def test_run_id_and_manifest_record_check():
    """run_id composition (the formal entry point's run_id is also gated in
    tests/test_run_formal.py::test_default_run_id)."""
    import run_formal as rf
    kw = dict(style="unitary", mode="T", shots=10, seed=3)
    assert rf.default_run_id({**rf.CLI_DEFAULTS, **kw}) == "unitary-T-zflag-compact-shots10-formal-seed3"
    assert rf.default_run_id({**rf.CLI_DEFAULTS, **kw, "check": "double", "schedule": "gen"}) == \
        "unitary-T-double-gen-shots10-formal-seed3"
