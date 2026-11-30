# -*- coding: utf-8 -*-
"""Route 2 switch-round flags bc7_flags (core/flag_rounds): default bytes unchanged, p=0 determinism (stim /
stim_ref, l=3/5, check single, windows (1,2)/(0,2)/(1,8)), flag structure (one Fano line
{0,1,3} per row per type, flags use BC13 ancillas not yet active, layer-1 detectors folded into hard postselection,
2 extra steps), flags catch hooks (an X/Z flip on an in-window ancilla flips its flag; out-of-window and unflagged
checks do not flip).
Small scale, stim only."""
import hashlib

import numpy as np
import pytest

from core.flag_rounds import FANO_LINE, PRESETS, BC7FlagSpec, fano_line_spec, resolve_spec
from routes.route2 import POSTSELECT_LAYERS, build_route2

HEAD_ROUTE2 = "8794daea5b32387719486203611a72dcced951dea067674bb61ecabdbdbda9ef"


def _det_free(c, shots=200):
    d, o = c.compile_detector_sampler(seed=5).sample(shots, separate_observables=True)
    return int(d.any(1).sum()), int(o.any(1).sum())


def test_default_bytes_unchanged():
    a = build_route2(check="single", l=3, rounds13=1, version="stim", p_init=8.88e-7)
    b = build_route2(check="single", l=3, rounds13=1, version="stim", bc7_flags=None, p_init=8.88e-7)
    assert str(a.circuit) == str(b.circuit) and "bc7_flags" not in a.params
    assert hashlib.sha256(str(a.circuit).encode()).hexdigest() == HEAD_ROUTE2


@pytest.mark.parametrize("bad", [dict(check="single", bc7_flags="fano013", rounds7=2), dict(check="single", bc7_flags="nope")])
def test_bad_args(bad):
    with pytest.raises(ValueError):
        build_route2(l=3, rounds13=1, version="stim", **bad)


def test_spec():
    with pytest.raises(ValueError):
        BC7FlagSpec(x_checks=(0,), z_checks=(), window=(2, 2))
    s = resolve_spec("fano013", 5)
    assert s.window == (1, 2) and s.n_flags == 30 and s.x_checks == s.z_checks
    assert sorted(c % 7 for c in s.x_checks) == sorted(list(FANO_LINE) * 5)
    # the Fano line {0,1,3} intersects all 7 lines {0,1,3}+k (a blocking set)
    assert all({(j + k) % 7 for j in FANO_LINE} & set(FANO_LINE) for k in range(7))
    assert set(PRESETS) >= {"fano013", "fano013_w02", "fano013_w18"}


@pytest.mark.parametrize("l", [3, 5])
@pytest.mark.parametrize("check", ["single"])
@pytest.mark.parametrize("version", ["stim", "stim_ref"])
def test_noiseless_deterministic(l, check, version):
    sw = build_route2(l=l, rounds13=1, version=version, check=check, p=0, p_init=0, bc7_flags="fano013")
    assert _det_free(sw.circuit) == (0, 0)
    sw.circuit.detector_error_model()            # stim raises on non-deterministic detectors


@pytest.mark.parametrize("flags", ["fano013_w02", "fano013_w18", "fano013_X", "fano013_Z"])
def test_noiseless_windows(flags):
    sw = build_route2(l=3, rounds13=1, version="stim", check="single", p=0, p_init=0, bc7_flags=flags)
    assert _det_free(sw.circuit) == (0, 0)
    sw.circuit.detector_error_model()


@pytest.mark.parametrize("l", [3, 5])
def test_structure(l):
    base = build_route2(l=l, rounds13=1, version="stim", check="single")
    sw = build_route2(l=l, rounds13=1, version="stim", check="single", bc7_flags="fano013")
    info = sw.params["bc7_flags"]
    nf = info["n_flags"]
    assert nf == 6 * l == len(info["flag_qubits"]) and info["window"] == [1, 2]
    k7, k13, n13 = 7 * l, 13 * l, 26 * l
    spare = set(range(n13 + k7, n13 + k13)) | set(range(n13 + k13 + k7, n13 + 2 * k13))
    assert set(info["flag_qubits"]) <= spare and len(set(info["flag_qubits"])) == nf
    assert sw.num_qubits == base.num_qubits
    l1 = sw.detector_layer == 1
    assert int(l1.sum()) == int((base.detector_layer == 1).sum()) + nf
    assert sw.postselect_mask[l1].all() and POSTSELECT_LAYERS >= 1
    assert sw.num_detectors == base.num_detectors + nf
    lab = sw.params["step_labels"]
    assert sw.params["num_steps"] == base.params["num_steps"] + 2
    i = lab.index("bc7:cx1")
    assert lab[i:i + 5] == ["bc7:cx1", "bc7:flag1", "bc7:cx2", "bc7:flag2", "bc7:cx3"]
    assert lab[:lab.index("bc7:meas") + 1] == (["bc7:reset", "bc7:cx1", "bc7:flag1", "bc7:cx2", "bc7:flag2"]
                                              + [f"bc7:cx{t}" for t in range(3, 9)] + ["bc7:meas"])
    # flag detectors: X-check flags measure Z (basis 1), Z-check flags measure X (basis 0), 3l of each
    fl = np.nonzero(l1)[0][-nf:]
    assert list(sw.detector_basis[fl]) == [1] * (nf // 2) + [0] * (nf // 2)


def _insert_after_step(text: str, labels: list, name: str, line: str) -> str:
    lines = text.splitlines()
    ticks = [i for i, x in enumerate(lines) if x == "TICK"]
    off = len(ticks) - len(labels)
    k = ticks[labels.index(name) + off]
    return "\n".join(lines[:k + 1] + [line] + lines[k + 1:]) + "\n"


@pytest.mark.parametrize("l", [3, 5])
def test_flags_catch_hooks(l):
    """Insert an X (X-check) / Z (Z-check) on a flag-check ancilla after the layer-2 CX (between the two couplings):
    exactly its own flag flips; after layer 3 (outside the window) or on an unflagged check: no flag flips."""
    import stim
    sw = build_route2(l=l, rounds13=1, version="stim", check="single", p=0, p_init=0, bc7_flags="fano013")
    info = sw.params["bc7_flags"]
    nf, k13, n13 = info["n_flags"], 13 * l, 26 * l
    fl = np.nonzero(sw.detector_layer == 1)[0][-nf:]
    xs, zs = info["x_checks"], info["z_checks"]
    unflag = [c for c in range(7 * l) if c not in xs]
    cases = []
    for i, c in enumerate(xs):
        cases.append((f"X_ERROR(1) {n13 + c}", "bc7:cx2", i))
        cases.append((f"X_ERROR(1) {n13 + c}", "bc7:cx3", None))
    for i, c in enumerate(zs):
        cases.append((f"Z_ERROR(1) {n13 + k13 + c}", "bc7:cx2", len(xs) + i))
        cases.append((f"Z_ERROR(1) {n13 + k13 + c}", "bc7:cx3", None))
    for c in unflag:
        cases.append((f"X_ERROR(1) {n13 + c}", "bc7:cx2", None))
        cases.append((f"Z_ERROR(1) {n13 + k13 + c}", "bc7:cx2", None))
    for line, after, want in cases:
        txt = _insert_after_step(str(sw.circuit), sw.params["step_labels"], after, line)
        d = stim.Circuit(txt).compile_detector_sampler(seed=3).sample(8)[:, fl]
        exp = np.zeros(nf, bool)
        if want is not None:
            exp[want] = True
        assert (d == exp).all(), (l, line, after)
