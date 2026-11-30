# -*- coding: utf-8 -*-
"""Route 2 stim_ref absolute-frame completion and the twin-column gate (core/boundaries.py "route 2 boundaries",
checks/twin_gate.py).

- detectors unchanged (l=5 catm3z rounds13=7: 1103), the relative-frame circuit (_ref_frame="rel") and the
  clifft/stim versions match their pinned hashes;
- all 4l observables deterministic at p=0; per-column conversion absolute frame -> relative frame
  (a_r = z_r xor x_r, d_k = x_k xor x_0) equals the original DEM column by column;
- the description strings are recognized by the decoder's observable_basis
  (acceptance_curve.observable_ring_layout only accepts pure X/Z MPPs, so neither stim_ref frame applies);
  unsupported variants raise ValueError at abs;
- twin-column gate: l=5 catm3z rounds13=2 and l=2 single (pipe) rounds13=2 pass; magna true T recheck
  (importorskip).
Small scale, single process."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

from checks.distance import signatures
from checks.twin_gate import (TwinGateError, ambiguous_groups, apply_lprime, gc_twins, lprime_flips, relative_view,
                              twin_gate)
from routes.route2 import build_route2

DECODER_DIR = Path(__file__).resolve().parents[2] / "decoder_soft_output_filter"

# md5 before completion (str(circuit) + "\n", p=1e-3, default p_init, coords=False)
MD5_PRE = {
    ("catm3z", 5, 2, "clifft"): "130bdc1c2cc0b9d23eb6c4a725280d9b",
    ("catm3z", 5, 2, "stim"): "a12d5d44ed7e21fa6fa76abd3d1f8500",
    ("catm3z", 5, 2, "stim_ref"): "1e967bf76e4b4e03aede27b9c58df70b",
    ("catm3z", 5, 7, "stim_ref"): "16c09758f40eb1095b65555d9cacef2a",
    ("single", 2, 2, "clifft"): "92b10cce4616295a45aff1e8125b12bf",
    ("single", 2, 2, "stim"): "49430fa3369a916d2a58e05ec840629c",
    ("single", 2, 2, "stim_ref"): "e4b8577a08864cf708ccdd53ff3142fc",
}


def _kw(check, l, r13):
    return dict(l=l, rounds13=r13, **({} if check == "catm3z" else {"check": check}))


def _md5(sw):
    t = sw.circuit if isinstance(sw.circuit, str) else str(sw.circuit) + "\n"
    return hashlib.md5(t.encode()).hexdigest()


@pytest.mark.parametrize("key", sorted(MD5_PRE))
def test_pre_completion_bytes(key):
    """clifft/stim unaffected; _ref_frame="rel" matches its pinned hash."""
    check, l, r13, v = key
    extra = dict(_ref_frame="rel") if v == "stim_ref" else {}
    sw = build_route2(p=1e-3, version=v, coords=False, **_kw(check, l, r13), **extra)
    assert _md5(sw) == MD5_PRE[key]


def test_detectors_unchanged_r7():
    ab = build_route2(p=1e-3, version="stim_ref", coords=False, rounds13=7)
    rel = build_route2(p=1e-3, version="stim_ref", coords=False, rounds13=7, _ref_frame="rel")
    assert ab.num_detectors == rel.num_detectors == 1103
    assert np.array_equal(ab.detector_layer, rel.detector_layer)
    assert np.array_equal(ab.detector_basis, rel.detector_basis)
    assert (ab.num_observables, rel.num_observables) == (20, 19)
    assert ab.params["ref_coupling"]["step_label"] == "check:cat2" and ab.params["ref_coupling"]["qubits"] == [260, 261, 262]


@pytest.mark.parametrize("kw", [dict(rounds13=1), dict(rounds13=2),
                                dict(l=2, rounds13=2, check="single"), dict(l=3, rounds13=2, check="single", tree="flat"),
                                dict(l=3, rounds13=1, check="single", latency_steps=1),
                                dict(l=3, rounds13=1, check="single", rounds7=2),
                                dict(l=3, rounds13=1, check="single", bc7_flags="fano013")])
def test_abs_deterministic(kw):
    sw = build_route2(p=0.0, p_init=0.0, version="stim_ref", coords=False, **kw)
    l = kw.get("l", 5)
    assert sw.num_observables == 4 * l
    d, o = sw.circuit.compile_detector_sampler(seed=3).sample(256, separate_observables=True)
    assert not d.any() and not o.any()
    sw.circuit.detector_error_model()                   # non-deterministic detectors / observables would raise


@pytest.mark.parametrize("kw", [dict(rounds13=2), dict(l=2, rounds13=2, check="single")])
def test_relative_view_matches_original(kw):
    """Column by column: after converting a_r = z_r xor x_r, d_k = x_k xor x_0 (= c_k xor c_0) the signatures equal
    the original stim_ref DEM's per column (completion only adds the gc freedom)."""
    ab = build_route2(p=1e-3, p_init=0.0, version="stim_ref", coords=False, **kw)
    rel = build_route2(p=1e-3, p_init=0.0, version="stim_ref", coords=False, _ref_frame="rel", **kw)
    s_ab = relative_view(signatures(ab.circuit.detector_error_model(decompose_errors=False)), kw.get("l", 5))
    s_rel = signatures(rel.circuit.detector_error_model(decompose_errors=False))
    assert set(s_ab) == set(s_rel)
    assert all(np.isclose(s_ab[k], s_rel[k], rtol=1e-9, atol=0) for k in s_rel)


@pytest.mark.parametrize("kw", [dict(rounds13=1), dict(l=2, rounds13=1, check="single")])
def test_downstream_observable_layout(kw):
    if str(DECODER_DIR) not in sys.path:
        sys.path.append(str(DECODER_DIR))
    sm = pytest.importorskip("sector_matrices")
    sw = build_route2(version="stim_ref", coords=False, **kw)
    R = 2 * kw.get("l", 5)
    assert sm.observable_basis(sw.observables).tolist() == [0] * R + [1] * R
    assert all("Xbar13*Y_ref" in d for d in sw.observables[:R]) and all("Zbar13*Z_ref" in d for d in sw.observables[R:])
    assert all("Xbar/Ybar" in d for d in sw.observables[R:])            # the second group flips when the residual
                                                                         # is in {Xbar, Ybar}


@pytest.mark.parametrize("kw", [dict(schedule="sync"), dict(schedule="jit"), dict(schedule="sync", check="zflag"),
                                dict(schedule="sync", check="seq2"), dict(schedule="sync", check="seq2b")])
def test_abs_rejected_for_data_root_variants(kw):
    kw.setdefault("check", "single")
    with pytest.raises(ValueError):
        build_route2(l=3, rounds13=1, version="stim_ref", **kw)
    build_route2(l=3, rounds13=1, version="stim_ref", _ref_frame="rel", **kw)
    with pytest.raises(ValueError):
        build_route2(l=3, rounds13=1, version="stim", _ref_frame="rel", **kw)


@pytest.mark.parametrize("kw,n_twins", [(dict(l=5, rounds13=2), 8), (dict(l=2, rounds13=2, check="single"), 4)])
def test_twin_gate(kw, n_twins):
    r = twin_gate(**kw)
    assert r["groups_lprime"] == r["groups_orig"] and r["gc_twins_lprime"] == 0
    assert r["gc_twins"] == n_twins and r["groups_abs"] > r["groups_orig"]       # without the L' gate it would fail
    if kw.get("check") is None:
        assert r["groups_orig"] == 0 and abs(r["twin_mass"] - 7.469e-7) < 1e-9   # pinned sum of products
                                                                                 # p = 7.47e-7 (independent cross-check)
    gc = (1 << r["num_observables"]) - 1
    assert all(int(f["obs_after"], 16) ^ int(f["obs_before"], 16) == gc for f in r["flips"])


def test_twin_gate_raises_without_lprime():
    sw = build_route2(p=1e-3, p_init=0.0, version="stim_ref", coords=False, rounds13=1)
    dem = sw.circuit.detector_error_model(decompose_errors=False)
    sig = signatures(dem)
    gc = (1 << sw.num_observables) - 1
    flips = lprime_flips(sw.circuit, sig, gc, sw.params["ref_coupling"])
    assert len(gc_twins(signatures(apply_lprime(dem, flips)), gc)) == 0
    assert len(ambiguous_groups(signatures(apply_lprime(dem, flips[1:])))) == 1     # one group fewer flipped => one
                                                                                     # group more ambiguous
    bad = dict(sw.params["ref_coupling"], qubits=[0])
    with pytest.raises(TwinGateError):
        lprime_flips(sw.circuit, sig, gc, bad)


def test_magna_twin_pair():
    """magna true T (p=0): inject one twin pair; layer <= 3 fully accepted, zero-frame failure 0, global-c
    frame-flip failure 1 - 2^-10; the S-world original label = gc."""
    pytest.importorskip("magna")
    from checks.twin_gate import magna_twin_check
    r = twin_gate(l=5, rounds13=1)
    f = {k: (int(v, 16) if k in ("det", "obs_after", "obs_before") else v) for k, v in r["flips"][0].items()}
    m = magna_twin_check(f, shots=50, l=5, rounds13=1)
    assert m["sworld_label_is_gc"] and not m["sworld_le3_fired"]
    assert m["magna_zero"]["acc"] == 1.0 and m["magna_zero"]["err"] == 0.0
    assert abs(m["magna_gflip"]["err"] - (1 - 2 ** -10)) < 1e-9


# ---------------------------------------------------------------------------------------------
# After L' the remaining ambiguous groups must all contain layer <= 3 detectors (formal p_init);
# CLI default p_init = the formal default
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("noise", ["uniform"])
def test_lprime_residual_groups_in_postselect(noise):
    from checks.twin_gate import lprime_groups_outside
    from routes.route1 import p_init_default
    kw = dict(l=5, rounds13=2) if noise == "uniform" else dict(l=5, rounds13=2, noise=noise)
    r = twin_gate(p_init=p_init_default("T", noise), **kw)
    # p_init > 0: one group remains (the 2l E(p_init) Zbar_r sharing the layer-2 check root detectors), entirely
    # inside the hard-postselect layers
    assert r["groups_orig"] == r["groups_lprime"] == 1 and r["groups_lprime_outside_postselect"] == 0
    layer = build_route2(version="stim_ref", p=1e-3, p_init=p_init_default("T", noise), coords=False, **kw).detector_layer
    assert lprime_groups_outside(r["dem_lprime"], layer, 3) == []
    assert len(lprime_groups_outside(r["dem_lprime"], layer, 1)) == 1      # not counting layer 2 as postselection =>
                                                                           # this group shows up (the gate is effective)
    assert twin_gate(p_init=0.0, **kw)["groups_lprime"] == 0


def test_route2_bundle_rejects_residual_outside(monkeypatch):
    pytest.importorskip("magna")
    import checks.twin_gate as tg
    from run import route2_magna as r2
    P = dict(route=2, state="T", check="catm3z", l=5, rounds=2, p=1e-3, p_init=3.356e-7, noise="uniform", min_layer=3)
    b = r2.Route2Bundle(P)
    assert b.twin["groups_lprime_outside_postselect"] == 0 and b.twin["groups_lprime"] == 1
    monkeypatch.setattr(tg, "lprime_groups_outside", lambda *a, **k: [1])
    with pytest.raises(TwinGateError):
        r2.Route2Bundle(P)
    small = r2.Route2Bundle(dict(P, check="single", l=2, p_init=0.0))   # the small development case only records
                                                                         # the count, it does not reject
    assert small.twin["groups_lprime_outside_postselect"] == 1


def test_twin_gate_cli_p_init_default(capsys):
    import json
    from checks.twin_gate import main
    assert main(["--rounds13", "1"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["build"]["p_init"] == 3.356e-7 and out["groups_lprime_outside_postselect"] == 0
    assert main(["--rounds13", "1", "--p-init", "0"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["build"]["p_init"] == 0.0 and out["groups_lprime"] == 0
