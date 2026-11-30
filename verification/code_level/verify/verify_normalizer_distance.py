# -*- coding: utf-8 -*-
"""verify_normalizer_distance.py -- window center and bare distance of the two switching windows.

For each window (App. C.1: W = rowspace(G) + rowspace(H), I = rowspace(G) ∩ rowspace(H), P the
span of the 2l ring operators), main() checks:
  1. Lemma 6 (ii): W^⊥ = I ⊕ P (as sets of supports);
  2. no support e of weight <= 2 with e ⊥ I and e ∉ W, i.e. no undetectable harmful error of
     weight <= 2 (consistent with d_switch = 3 of Theorem 3 and of Theorem 5(i) for l = 3, 4);
  3. d_C := min wt(W^⊥ \\ W) = min over nonzero p in P and i in I of wt(i + p), the minimum weight
     of an operator that commutes with the whole window group and is not in it (a bare logical
     operator in the sense of Vuillot et al.). The paper does not state d_C; it is a supplementary
     quantity, compared with the expected value printed on each line.
Windows and parameters (as in verify_normalizer_distance_output.txt):
  Window 1 (first switch, Steane blocks + BC(l,7) checks), l = 3, 4, 5: d_C = 7 = m, the bare
    ring operators.
  Window 2 (second switch, embedded BC(l,7) + Bell pairs + BC(l,13) checks), l = 3, 4: d_C = 10.
The script exits 1 if any check fails. Runtime about 26 s, peak memory about 4 GB.
"""
import itertools
import sys

def rowspace(rows):
    rows = [r[1] if isinstance(r, tuple) else r for r in rows]
    basis = []
    for r in rows:
        x = r
        for p, b in basis:
            if (x >> p) & 1:
                x ^= b
        if x:
            piv = x.bit_length() - 1
            basis = [(pp, bb ^ x if (bb >> piv) & 1 else bb) for pp, bb in basis]
            basis.append((piv, x))
            basis.sort(key=lambda t: -t[0])
    return basis

def in_space(basis, v):
    # dual_basis output is NOT staircase-sorted, so normalize first
    # (cheap at these dimensions; correctness over speed)
    basis = [b[1] if isinstance(b, tuple) else b for b in basis]
    for b in rowspace(basis):
        bb = b[1] if isinstance(b, tuple) else b
        piv = bb.bit_length() - 1
        if (v >> piv) & 1:
            v ^= bb
    return v == 0

def span_elements(basis):
    els = [0]
    for b in basis:
        if isinstance(b, tuple):
            b = b[1]
        els += [e ^ b for e in els]
    return els

def dual_basis(basis, n):
    """{v : v·r = 0 for all rows r} under standard dot product (RREF dual)."""
    basis = [b[1] if isinstance(b, tuple) else b for b in basis]
    work = []
    for r in basis:
        x = r
        for _p, (pp, bb) in enumerate(work):
            if (x >> pp) & 1:
                x ^= bb
        if x:
            piv = x.bit_length() - 1
            work = [(pp, bb ^ x if (bb >> piv) & 1 else bb) for pp, bb in work]
            work.append((piv, x))
            work.sort(key=lambda t: -t[0])
    pivots = [pp for pp, _ in work]
    free = [c for c in range(n) if c not in set(pivots)]
    dual = []
    for f in free:
        v = 1 << f
        for pp, bb in work:
            if (bb >> f) & 1:
                v |= 1 << pp
        dual.append(v)
    return dual

def orthocomplement_reflect(basis, l, m, idx, n):
    """W^⊥ under the pairing. [f h*]0 = sum_a f(a) h*(−a) = sum_a f(a) h(a):
    the reflection in h* cancels in the constant term, so the pairing is the
    PLAIN dot product of supports (consistent with X-vs-Z overlap parity)."""
    return dual_basis(basis, n)

def intersect(A, B, n):
    """rowspace(A) ∩ rowspace(B) = ((A^⊥ + B^⊥)^⊥) with dot-product duals."""
    Adual = dual_basis(rowspace(A), n)
    Bdual = dual_basis(rowspace(B), n)
    bothdual = rowspace(Adual + Bdual)
    return dual_basis(bothdual, n)

def wt(v):
    return bin(v).count("1")

def build_window1(l):
    m = 7
    idx = lambda b, i, j: b * (l * m) + (i % l) * m + (j % m)
    G, H = [], []
    for b in (0, 1):
        for r in range(l):
            for k in range(3):
                row = 0
                for j in (0, 2, 3, 4):
                    row |= 1 << idx(b, r, k + j)
                G.append(row)
    for r in range(l):
        for j in range(m):
            row = 0
            row |= 1 << idx(0, r, j)
            row |= 1 << idx(0, r, j + 3)
            row |= 1 << idx(0, r + 1, j + 2)
            row |= 1 << idx(0, r + 1, j + 4)
            row |= 1 << idx(1, r, j)
            row |= 1 << idx(1, r, j + 4)
            row |= 1 << idx(1, r - 1, j + 3)
            row |= 1 << idx(1, r - 1, j + 5)
            H.append(row)
    return G, H, idx, m

def build_window2(l):
    m = 13
    idx = lambda b, i, j: b * (l * m) + (i % l) * m + (j % m)
    G, H = [], []
    for r in range(l):
        for j in range(7):
            c = j % 7
            row = 0
            row |= 1 << idx(0, r, c)
            row |= 1 << idx(0, r, (c + 3) % 7)
            row |= 1 << idx(0, r + 1, (c + 2) % 7)
            row |= 1 << idx(0, r + 1, (c + 4) % 7)
            row |= 1 << idx(1, r, c + 6)
            row |= 1 << idx(1, r, ((c - 3) % 7) + 6)
            row |= 1 << idx(1, r - 1, ((c - 2) % 7) + 6)
            row |= 1 << idx(1, r - 1, ((c - 4) % 7) + 6)
            G.append(row)
    bell = {0: [(7, 8), (9, 12), (10, 11)], 1: [(0, 3), (1, 2), (4, 5)]}
    for b in (0, 1):
        for r in range(l):
            for (p, q) in bell[b]:
                G.append((1 << idx(b, r, p)) | (1 << idx(b, r, q)))
    for r in range(l):
        for j in range(m):
            row = 0
            row |= 1 << idx(0, r, j)
            row |= 1 << idx(0, r, j + 3)
            row |= 1 << idx(0, r + 1, j + 2)
            row |= 1 << idx(0, r + 1, j + 4)
            row |= 1 << idx(1, r, j)
            row |= 1 << idx(1, r, j - 3)
            row |= 1 << idx(1, r - 1, j - 2)
            row |= 1 << idx(1, r - 1, j - 4)
            H.append(row)
    return G, H, idx, m

def analyze(name, G, H, idx, m, l, expect):
    n = 2 * l * m
    Wb = rowspace(G + H)
    I = intersect(G, H, n)
    Iels = span_elements(I)
    # P: ring-parity rows
    Pgens = []
    for b in (0, 1):
        for r in range(l):
            Pgens.append(sum(1 << idx(b, r, j) for j in range(m)))
    # d_C = min_{p in P\0} min_{i in I} wt(i+p)
    dC = None
    for p in span_elements(Pgens):
        if not p:
            continue
        for i in Iels:
            w = wt(i ^ p)
            if dC is None or w < dC:
                dC = w
    # sanity: W^⊥ == I⊕P under reflected pairing (Lemma 6 (ii), odd m)
    Wperp = orthocomplement_reflect(G + H, l, m, idx, n)
    IP = rowspace(I + Pgens)
    same = sorted(span_elements(Wperp)) == sorted(span_elements(IP))
    # d_switch lower side: no wt<=2 with e⊥I, e∉W
    # e⊥I  <=>  reflect(e) ∈ dual of I
    Idual = dual_basis([i for i in I if i], n)
    small_bad = None
    for u in range(n):
        e = 1 << u
        if in_space(Idual, e) and not in_space(Wb, e):
            small_bad = 1
            break
    if small_bad is None:
        for u, v in itertools.combinations(range(n), 2):
            e = (1 << u) | (1 << v)
            if in_space(Idual, e) and not in_space(Wb, e):
                small_bad = 2
                break
    status = "OK" if (same and (expect is None or dC == expect) and small_bad is None) else "FAIL"
    print(f"[{name}] l={l} dimI={len(I)} Wperp==I+P:{same} dC={dC} "
          f"(expect {expect}) wt<=2 undet+harmful: {small_bad} -> {status}")
    return status == "OK"

def reflect_vec(v, l, m, idx):
    out = 0
    x = v
    pos = 0
    while x:
        if x & 1:
            bb = pos // (l * m)
            rem = pos % (l * m)
            out |= 1 << idx(bb, (l - rem // m) % l, (m - rem % m) % m)
        x >>= 1
        pos += 1
    return out

def main():
    ok = True
    print("== window 1 (BC(l,7)): expect dC = 7 = m (bare ring operators) ==")
    for l in (3, 4, 5):
        G, H, idx, m = build_window1(l)
        ok &= analyze("W1", G, H, idx, m, l, expect=7)
    print("== window 2 (BC(l,13)): expect dC = 10 (l=3,4) ==")
    for l in (3, 4):
        G, H, idx, m = build_window2(l)
        ok &= analyze("W2", G, H, idx, m, l, expect=10)
    print("ALL CHECKS PASS" if ok else "CHECKS FAILED")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
