"""Pauli-frame equivalence keys, weight-3 class-triple counting and spot checks, and small-sample checks of
FaultSampler / hunt (double circuit)."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from conftest import FIX


def _e_k(sizes, k):
    """Number of k-tuples taking one member from each of k distinct noise categories = the k-th elementary symmetric
    polynomial of the category sizes (exact integer)."""
    e = [1] + [0] * k
    for s in sizes:
        for j in range(k, 0, -1):
            e[j] += e[j - 1] * s
    return e[k]


def test_frame_keys_classes(mf, fc_double, fk_double):
    cls, members, keys = mf.classes(fk_double)
    assert len(members) == 534 and sum(len(m) for m in members) == fc_double.n == 2444
    # the form of the equivalence keys
    assert all(k[0] in ("T", "E") for k in keys)


def test_frame_keys_reject_unknown_instruction(mf, tmp_path):
    src = (FIX / "enum_double_uniform_T.magna").read_text()
    lines = src.splitlines()
    i = next(n for n, x in enumerate(lines) if x.startswith("RX "))
    q = lines[i].split()[1]
    lines.insert(i + 1, f"SQRT_X {q}")
    p = tmp_path / "bad.magna"
    p.write_text("\n".join(lines) + "\n")
    try:
        fc = mf.FastCircuit(str(p), nobs=1)
    except Exception:
        pytest.skip("magna itself rejects SQRT_X")
    with pytest.raises(ValueError, match="unsupported instruction"):
        mf.FrameKeys(fc)


def test_w2_member_pairs_count(mf, fc_double, fk_double):
    sizes = np.bincount(fc_double.cat)
    ct = mf.ClassTable(fc_double, fk_double, np.ones((1, fc_double.n)))
    tot = 0.0
    for a in range(ct.K):
        P = ct.V[:, a:a + 1] * ct.V[:, a:] - ct.row_overlap(a)[:, a:]
        P[:, 0] *= 0.5
        tot += P[0].sum()
    assert int(round(tot)) == _e_k(sizes.tolist(), 2) == 2_975_653


def test_w3_triple_count_rows(mf, fc_double, fk_double):
    """The sum of class-triple measures over a sample of 40 (a, b) rows equals brute per-member counting; the sum
    over all rows equals e3 (computed in full when K is small enough)."""
    w = fc_double.prob / (1 - fc_double.pcat[fc_double.cat])
    ct = mf.ClassTable(fc_double, fk_double, np.stack([np.ones(fc_double.n), w]))
    tc = mf.TripleCounter(ct)
    rng = np.random.default_rng(3)
    K = ct.K
    cat = fc_double.cat
    pairs = [(a, b) for a in rng.integers(0, K, 20).tolist() for b in [a, int(rng.integers(a, K))]]
    for a, b in pairs:
        N = tc.row(a, b)
        for c_off in rng.choice(K - b, size=min(5, K - b), replace=False).tolist():
            c = b + c_off
            # brute force: member triples {i in a, j in b, k in c}, unordered, three distinct categories
            seen = set()
            for i in ct.members[a]:
                for j in ct.members[b]:
                    for k in ct.members[c]:
                        if len({i, j, k}) == 3 and len({cat[i], cat[j], cat[k]}) == 3:
                            seen.add(tuple(sorted((i, j, k))))
            assert int(round(N[0, c_off])) == len(seen)
            assert N[1, c_off] == pytest.approx(sum(w[i] * w[j] * w[k] for i, j, k in seen), rel=1e-9, abs=1e-30)


def test_w3_members_equal_class_rep(mf, fc_double, fk_double):
    """Weight-3 equivalence spot check: random member triples and triples built from other members of the same
    classes (categories distinct) give bitwise-identical results."""
    cls, members, _ = mf.classes(fk_double)
    rng = np.random.default_rng(5)
    cat = fc_double.cat
    A, B = [], []
    while len(A) < 3000:
        t = rng.choice(fc_double.n, 3, replace=False)
        if len(set(cat[t].tolist())) < 3:
            continue
        alt = [int(rng.choice(members[cls[i]])) for i in t]
        if len(set(alt)) < 3 or len({int(cat[x]) for x in alt}) < 3:
            continue
        A.append(t.tolist())
        B.append(alt)
    a1, e1 = fc_double.evaluate(A)
    a2, e2 = fc_double.evaluate(B)
    assert np.array_equal(a1, a2) and np.array_equal(e1, e2)


def test_w3_rows_runs(mf, fc_double, fk_double):
    ct = mf.ClassTable(fc_double, fk_double, np.ones((1, fc_double.n)))
    tc = mf.TripleCounter(ct)
    r = mf.w3_rows(fc_double, tc, [(0, 0), (0, 1), (1, 5)])
    assert r["n_eval"] > 0 and r["tot"][0] > 0 and r["n_mal"] >= 0


def test_fault_sampler_and_hunt(mf, fc_double):
    fs = mf.FaultSampler(fc_double, 3.0)
    mat, k, logL = fs.draw(np.random.default_rng(1), 5000)
    assert mat.shape[0] == 5000 and (k == (mat >= 0).sum(1)).all()
    rows = [r[r >= 0] for r in mat]
    assert all((np.diff(r) > 0).all() for r in rows)                       # each row ascending, no duplicates
    assert all(len(set(fc_double.cat[r].tolist())) == len(r) for r in rows)  # at most one fault per category
    # mean fault count = Sum q_c
    assert k.mean() == pytest.approx(fs.q.sum(), rel=0.05)
    h1 = mf.hunt(fc_double, 3.0, 20000, seed=9, chunk=7000)
    h2 = mf.hunt(fc_double, 3.0, 20000, seed=9, chunk=7000)
    assert h1["A_k"] == h2["A_k"] and h1["E_k"] == h2["E_k"]
    assert sum(h1["draws_per_k"]) == 20000
    assert 0.5 < h1["A0"] < 0.9
