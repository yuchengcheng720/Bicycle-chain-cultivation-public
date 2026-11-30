# -*- coding: utf-8 -*-
"""Circuit distance gate (p_init = 0): exact enumeration gives wt1 = wt2 = 0, n3 > 0, hence the route 1 l=3 distance
is exactly 3; plog reconciled against the pure-dict enumeration."""
import pytest

from checks import distance as D

# plog was copied verbatim into checks/_plog.py. Extraction bitwise gate: the table below pins the output of the
# original implementation on this same circuit (floats pinned by repr); _plog.run must reproduce it bit for bit.
PLOG_ORIG = {
    "uniform": dict(n_sig=7476, n3=189, P3=2.0561242124901952e-08, n4=5312.999999999836, P4=1.8799560505980147e-10),
}


@pytest.mark.parametrize("noise", ["uniform"])
def test_route1_l3_distance_exact_3(noise):
    r = D.check(l=3, rounds=3, p=1e-3, use_plog=True, use_stim=False, noise=noise)
    assert r["wt1"] == 0 and r["wt2"] == 0 and r["n3"] > 0 and r["distance"] == 3
    assert r["plog"]["agrees"] and r["plog"]["P1"] == 0.0
    for k, v in PLOG_ORIG[noise].items():                     # bit-identical to the original plog implementation
        got = r["plog"][k]
        assert got == v and repr(type(v)(got)) == repr(v), (k, got)
    w = r["witness_n3"]
    acc = set()
    for e in w:                                       # witness triples re-checked: detector xor empty, observable xor not
        acc ^= set(e["dets"])
    assert acc == set() and (set(w[0]["obs"]) ^ set(w[1]["obs"]) ^ set(w[2]["obs"]))


def test_p_init_positive_gives_weight1_not_distance():
    """With p_init > 0, E(p_init) is an undetectable weight-1 logical (2l signatures), so the distance gate is always
    judged at p_init = 0."""
    from routes.route1 import build_route1
    sw = build_route1(p=1e-3, p_init=8.88e-7)
    P = D.signatures(sw.circuit.detector_error_model(decompose_errors=False))
    assert sum(1 for (d, o) in P if d == 0 and o) == 6
