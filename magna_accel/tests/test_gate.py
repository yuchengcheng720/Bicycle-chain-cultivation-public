"""The brute gate (the basis of rule 1 in the README's usage rules): equivalence-class dedup = direct per-pair
evaluation, plus reproduction of the reference gate-1 / gate-2 numbers.

Gate 1 (double weight 2, run by default, about 15 s): 96 malignant pairs, accept-and-wrong mass
2.5461303839809965e-07 (reference value from the original per-pair enumeration 2.546130383980998e-07, relative
difference < 1e-12), 2 975 653 pairs bitwise identical, the reference's 96 hit pairs re-evaluated bitwise
identical.
Gate 2 (zflag first-stage weight 2, slow, about 25 s): 0 malignant pairs, 4 650 912 pairs bitwise identical.
"""
from __future__ import annotations

import json

import pytest

from conftest import FIX


def test_gate_double_w2(mf, fc_double, fk_double):
    import gate
    ref = json.loads((FIX / "enum_double_uniform_T.ref.json").read_text())
    r = gate.run_gate(fc_double, fk_double, ref=ref)
    assert r["has_batch"]
    assert r["n_singles"] == 2444
    assert r["vec"]["n_classes"] == 534
    assert r["vec"]["n_pairs"] == 2_975_653 == r["brute"]["n_pairs"]
    assert r["w1_n_malignant"] == 0
    assert r["vec"]["w2_n_malignant"] == 96 == r["brute"]["w2_n_malignant"] == r["loop"]["w2_n_malignant"]
    assert r["vec"]["w2_accept_wrong_mass"] == pytest.approx(2.5461303839809965e-07, rel=1e-12)
    assert r["brute"]["w2_accept_wrong_mass"] == pytest.approx(2.5461303839809965e-07, rel=1e-12)
    assert r["loop"]["w2_accept_wrong_mass"] == pytest.approx(2.5461303839809965e-07, rel=1e-12)
    assert r["singles_class_identical"]
    assert r["per_pair_identical"] and r["per_pair_mismatch"] == 0
    assert r["ref"]["n_ref_hits_checked"] == 96 and r["ref"]["ref_hits_reevaluated_identical"]
    assert r["gate_pass"]


@pytest.mark.slow
def test_gate_zflag_w2(mf):
    import gate
    fc = mf.FastCircuit(str(FIX / "enum_zflag_uniform_T.magna"), nobs=1)
    ref = json.loads((FIX / "enum_zflag_uniform_T.ref.json").read_text())
    r = gate.run_gate(fc, ref=ref, loop=False)
    assert r["n_singles"] == 3054 and r["vec"]["n_classes"] == 574
    assert r["vec"]["n_pairs"] == 4_650_912 == r["brute"]["n_pairs"]
    assert r["vec"]["w2_n_malignant"] == 0 == r["brute"]["w2_n_malignant"]
    assert r["per_pair_identical"]
    assert r["gate_pass"]
