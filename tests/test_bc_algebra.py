"""Smoke checks of the shared BC(l, m) algebra layer (bc_algebra/).

The module ships without its own test directory in the source layout; these
checks pin the structural invariants the circuit packages rely on. The heavier
enumeration ``bc_code.code_distance_certificate`` is not run here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bc_algebra"))

import bc_code  # noqa: E402
import gf2  # noqa: E402


def test_bc37_code_parameters():
    cc = bc_code.machine_check(3, 7)
    assert (cc.l, cc.m, cc.n, cc.k) == (3, 7, 42, 6)
    assert cc.checks_commute and cc.rings_commute and cc.rings_nontrivial and cc.rings_independent
    assert cc.all_rows_weight8
    H = bc_code.check_matrix(3, 7)
    assert H.shape == (21, 42) and H.dtype == np.uint8
    assert int(H.sum()) == 21 * 8


def test_bc37_rings_and_steane_blocks():
    rings = bc_code.rings(3)
    assert len(rings) == 6 and rings == [(b, i) for b in range(2) for i in range(3)]
    R = bc_code.ring_matrix(3, 7)
    assert R.shape == (6, 42)
    # every ring covers the 7 qubits of its Steane block exactly once
    for d in rings:
        assert sorted(bc_code.ring_qubits(d, 3, 7)) == [
            bc_code.qidx(d[0], d[1], j, 3, 7) for j in range(7)]
    g = bc_code.steane_generators()
    assert g.shape == (3, 7)
    assert all(int(row.sum()) == 4 for row in g)          # [7,3,4] simplex
    sv = bc_code.steane_stabilizer_vectors(3, 7)
    assert sv.shape == (3 * 6, 42)


def test_check_terms_are_tanner_colouring():
    terms = bc_code.check_terms(3, 7)
    assert len(terms) == 21 and all(len(t) == 8 for t in terms)
    # for a fixed term index t, row -> qubit is injective: the 21 values are
    # pairwise distinct, so "layer t = the t-th term of every row" is a valid
    # 8-colouring of the Tanner graph (8 CNOT layers per sub-round)
    for t in range(8):
        layer = [tt[t] for tt in terms]
        assert len(set(layer)) == 21
        assert set(layer) <= set(range(42))


def test_bc313_generalises():
    H = bc_code.check_matrix(3, 13)
    assert H.shape == (39, 78)
    cc = bc_code.machine_check(3, 13)
    assert (cc.n, cc.k) == (78, 6)
    assert cc.checks_commute and cc.rings_commute and cc.rings_nontrivial and cc.rings_independent


def test_gf2_helpers():
    M = np.array([[1, 0, 1], [0, 1, 1], [1, 1, 0]], np.uint8)  # singular mod 2 (rows sum to zero)
    R, piv = gf2.rref(M)
    assert piv == [0, 1] and gf2.rank(M) == 2
    M3 = np.array([[1, 0, 1], [0, 1, 1], [1, 1, 1]], np.uint8)  # det = 1 mod 2
    R3, piv3 = gf2.rref(M3)
    assert piv3 == [0, 1, 2] and gf2.rank(M3) == 3
    assert np.array_equal(R3, np.eye(3, dtype=np.uint8))
    N = gf2.nullspace(np.array([[1, 1, 0, 0], [0, 0, 1, 1]], np.uint8))
    assert N.shape == (2, 4)
    M2 = np.array([[1, 1, 0], [0, 1, 1]], np.uint8)
    y = gf2.solve_left(M2, np.array([1, 0, 1], np.uint8))   # [1,0,1] = row0 + row1
    assert y is not None and np.array_equal((y @ M2) % 2, np.array([1, 0, 1], np.uint8))
    assert gf2.solve_left(M2, np.array([1, 1, 1], np.uint8)) is None   # odd parity: outside the rowspace
    assert gf2.in_rowspace(M[0], M)
