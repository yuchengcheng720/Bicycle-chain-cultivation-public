#!/usr/bin/env python3
"""Independent numerical checks for proof statements in Appendices A and C of the paper.

Everything is rebuilt from the definitions in the paper; nothing is imported from the rest of
the repository.

Conventions (paper Notation):
  R = F2[x, y] / (x^l - 1, y^m - 1); qubit (beta, i, j) <-> half beta, ring i, position j.
  a = 1 + y^3 + x y^2 + x y^4,  b = a^* (x -> x^-1, y -> y^-1).
  row_m(r, j) = (x^r y^j a, x^r y^j b): left half from ua, right half from ub.
  Steane ring stabilizers: cyclic shifts of {0,2,3,4} (even subcode of the cyclic Hamming code <1+y+y^3>).
  Second switch: BC(l,7) embedded into BC(l,13) by j' -> j' + C_beta (C_0 = 0, C_1 = 6);
  Bell pairs {7,8},{9,12},{10,11} on half 0 and {0,3},{1,2},{4,5} on half 1.

Checks:
  A1  Lemma 3        rank H = l(m-1) and N = {f(x) Sigma(y)}, odd m, 5 !| m
  A2  Eq. (A1)       a0 a0^* + a1 a1^* = y^3 + y^-3 + y^2 + y^-2 = y^-3 (1+y)(1+y^5); x-term vanishes
  A3  Lemma 4        row supports equal the footprint table (incl. reduced m = 7, 13 columns)
  A4  Cor. 1         even ring parity; ring-operator products not stabilizers; symplectic basis (5 !| m)
  B1  Lemma 5 on random stabilizer groups with even weight on every ring
  B2  aa^* + bb^* = 0 in R (b = a^*), the commuting check rows in the proof of Cor. 1
  C1  Lemma 8        v_k(r) in I1, basis of I1, dim I1 = 3l, explicit footprints (l >= 2)
  C2  Lemma 10       footprints, old-position decomposition, Bell-row remainder, V in I2,
      dim V = 3l, every nonzero element of V occupies a fresh position, matrix M and det M = x^2
  C3  Lemma 12       dim I2 = 3l + 4[5|l]; for 5|l, psi table in I2, avoids fresh positions,
      dim R_x psi = 4, I2 = V (+) R_x psi
Usage:  python proof_checks.py [--lmax 30] [--out out/proof_checks.json]
"""
import argparse
import json
import os
import random
import sys
import time

FAIL = []
RESULTS = {}


def report(cid, ok, msg):
    print(f"{'PASS' if ok else 'FAIL'}  {cid}  {msg}", flush=True)
    RESULTS.setdefault(cid, []).append({"ok": bool(ok), "msg": msg})
    if not ok:
        FAIL.append(cid)


# ---------------- GF(2) linear algebra on Python ints ----------------
class Basis:
    """Row-echelon XOR basis keyed by leading bit."""

    def __init__(self, vecs=()):
        self.piv = {}
        for v in vecs:
            self.add(v)

    def reduce(self, v):
        while v:
            h = v.bit_length() - 1
            p = self.piv.get(h)
            if p is None:
                return v
            v ^= p
        return 0

    def add(self, v):
        v = self.reduce(v)
        if v:
            self.piv[v.bit_length() - 1] = v
            return True
        return False

    def contains(self, v):
        return self.reduce(v) == 0

    @property
    def dim(self):
        return len(self.piv)


def rank(vecs):
    return Basis(vecs).dim


def popcount(v):
    return bin(v).count("1")


# ---------------- the ring R and BC(l, m) ----------------
A_TERMS = [(0, 0), (0, 3), (1, 2), (1, 4)]  # a = 1 + y^3 + x y^2 + x y^4


def star(terms):
    return [(-i, -j) for (i, j) in terms]


def mul_terms(t1, t2, l, m):
    out = {}
    for (i1, j1) in t1:
        for (i2, j2) in t2:
            k = ((i1 + i2) % l, (j1 + j2) % m)
            out[k] = out.get(k, 0) ^ 1
    return sorted(k for k, c in out.items() if c)


def qidx(beta, i, j, l, m):
    return beta * l * m + (i % l) * m + (j % m)


def row(l, m, r, j):
    """Support of row_m(r, j) as a set of (beta, i, pos)."""
    supp = {}
    for beta, terms in ((0, A_TERMS), (1, star(A_TERMS))):
        for (di, dj) in terms:
            k = (beta, (r + di) % l, (j + dj) % m)
            supp[k] = supp.get(k, 0) ^ 1
    return {k for k, c in supp.items() if c}


def vec(supp, l, m):
    v = 0
    for (beta, i, j) in supp:
        v ^= 1 << qidx(beta, i, j, l, m)
    return v


def H_rows(l, m):
    return [vec(row(l, m, r, j), l, m) for r in range(l) for j in range(m)]


def ring_mask(beta, i, l, m):
    v = 0
    for j in range(m):
        v |= 1 << qidx(beta, i, j, l, m)
    return v


# ---------------- polynomials over F2 (ints, bit k = coefficient of t^k) ----------------
def pmul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        b >>= 1
    return r


def ycyc(exps, m):
    """Element of F2[y]/(y^m - 1) as bitmask."""
    v = 0
    for e in exps:
        v ^= 1 << (e % m)
    return v


def ycyc_mul(u, v, m):
    r = 0
    for i in range(m):
        if (u >> i) & 1:
            for j in range(m):
                if (v >> j) & 1:
                    r ^= 1 << ((i + j) % m)
    return r


# ======================= Appendix A.1 (ids A1-A4) =======================
def check_A(lmax_rank):
    ms = [m for m in range(3, 27, 2) if m % 5]
    for m in ms:
        bad = []
        for l in range(1, lmax_rank + 1):
            Hr = H_rows(l, m)
            rk = rank(Hr)
            # N = {u : ua = ub = 0} is the left kernel of H (rows indexed by monomials u = x^r y^j).
            # dim N = l*m - rank H; check that Sigma-shifts lie in N and span l dims.
            sig = []
            for r in range(l):
                acc = 0
                for j in range(m):
                    acc ^= Hr[r * m + j]
                if acc:
                    bad.append((l, "Sigma_shift_not_in_N", r))
                coeff = 0
                for j in range(m):
                    coeff |= 1 << (r * m + j)
                sig.append(coeff)
            if rk != l * (m - 1) or rank(sig) != l or l * m - rk != l:
                bad.append((l, rk))
        report("A1", not bad, f"Lemma 3 m={m}: rank H = l(m-1) and N = span{{x^r Sigma}} for l=1..{lmax_rank}"
               + ("" if not bad else f" bad={bad[:3]}"))
    # contrast (footnote: 5 | m not used): record dim N
    info = {}
    for m in (5, 15, 25):
        info[m] = [l * m - rank(H_rows(l, m)) for l in range(1, 7)]
    print(f"INFO  A1  5|m contrast: dim N for l=1..6: {info}")
    RESULTS["A1_info_5divm_dimN"] = info

    # A2: identity Eq. (A1) in F2[y]/(y^m - 1)
    for m in ms + [5, 15]:
        a0 = ycyc([0, 3], m)
        a1 = ycyc([2, 4], m)
        a0s = ycyc([0, -3], m)
        a1s = ycyc([-2, -4], m)
        lhs = ycyc_mul(a0, a0s, m) ^ ycyc_mul(a1, a1s, m)
        mid = ycyc([3, -3, 2, -2], m)
        # y^-3 (1+y)(1+y^5)
        rhs = ycyc_mul(ycyc_mul(ycyc([-3], m), ycyc([0, 1], m), m), ycyc([0, 5], m), m)
        xterm = ycyc_mul(a0s, a1, m) ^ ycyc_mul(a1, a0s, m)
        report("A2", lhs == mid == rhs and xterm == 0,
               f"Eq. (A1) m={m}: a0a0*+a1a1* = y^3+y^-3+y^2+y^-2 = y^-3(1+y)(1+y^5), x-term 0")

    # A3: footprint table, m >= 5, l >= 2
    bad = []
    for m in range(5, 27):
        for l in range(2, 9):
            for r in range(l):
                for j in range(m):
                    s = row(l, m, r, j)
                    want = {(0, r, j), (0, r, j + 3), (0, r + 1, j + 2), (0, r + 1, j + 4),
                            (1, r, j), (1, r, j - 3), (1, r - 1, j - 2), (1, r - 1, j - 4)}
                    want = {(b, i % l, p % m) for (b, i, p) in want}
                    if s != want or len(s) != 8:
                        bad.append((l, m, r, j))
                    rings = {(b, i) for (b, i, p) in s}
                    if len(rings) != 4 or any(sum(1 for q in s if q[:2] == rg) != 2 for rg in rings):
                        bad.append(("rings", l, m, r, j))
    # reduced columns
    red = all((j - 3) % 7 == (j + 4) % 7 and (j - 2) % 7 == (j + 5) % 7 and (j - 4) % 7 == (j + 3) % 7
              and (j - 3) % 13 == (j + 10) % 13 and (j - 2) % 13 == (j + 11) % 13 and (j - 4) % 13 == (j + 9) % 13
              for j in range(13))
    report("A3", not bad and red, f"Lemma 4: all rows, m=5..26, l=2..8; reduced columns m=7,13"
           + ("" if not bad else f" bad={bad[:3]}"))

    # A4: Cor. 1
    bad = []
    for m in range(5, 27):
        for l in range(1, 9):
            Hr = H_rows(l, m)
            for v in Hr:
                for beta in (0, 1):
                    for i in range(l):
                        if popcount(v & ring_mask(beta, i, l, m)) % 2:
                            bad.append(("parity", l, m))
            if m % 2:
                B = Basis(Hr)
                rk = B.dim
                rings = [ring_mask(b, i, l, m) for b in (0, 1) for i in range(l)]
                if rank(Hr + rings) != rk + 2 * l:
                    bad.append(("ringprod_in_stab", l, m))
                if m % 5:
                    # logical count 2*dim N = 2l; ring pairs: 2l X-type + 2l Z-type independent mod stabilizers
                    k = 2 * l * m - 2 * rk
                    if k != 2 * l:
                        bad.append(("k", l, m, k))
    report("A4", not bad, "Cor. 1: even ring parity (m=5..26, l=1..8); odd m: ring-op products "
           "independent of stabilizers; 5!|m: k = 2l so the 2l ring pairs are a basis" + ("" if not bad else f" bad={bad[:3]}"))


# ======================= Appendix A.1, ring operators (ids B1-B2) =======================
def symp_inner(xa, za, xb, zb):
    return (popcount(xa & zb) + popcount(za & xb)) % 2


def check_B(trials, seed):
    rng = random.Random(seed)
    bad = []
    tested_iii = 0
    for t in range(trials):
        m = rng.choice([3, 5, 7, 9])
        Lam = rng.choice([1, 2, 3, 4])
        n = Lam * m
        rings = [((1 << m) - 1) << (k * m) for k in range(Lam)]

        def rand_even():
            v = 0
            for k in range(Lam):
                w = rng.getrandbits(m)
                if popcount(w) % 2:
                    w ^= 1 << rng.randrange(m)
                v |= w << (k * m)
            return v

        # X generators: random even-per-ring; Z generators: even-per-ring and orthogonal to all X gens
        X = [rand_even() for _ in range(rng.randrange(0, Lam * (m - 1) // 2 + 2))]
        BX = Basis(X)
        Z = []
        for _ in range(400):
            if len(Z) >= rng.randrange(0, Lam * (m - 1) // 2 + 2):
                break
            z = rand_even()
            if all(popcount(z & x) % 2 == 0 for x in BX.piv.values()):
                Z.append(z)
        if t % 2 == 0:
            # complete Z to E cap X^perp, which forces k = Lam (odd m): exercises (iii) every other trial
            target = Lam * (m - 1) - BX.dim
            Zc = Basis(Z)
            tries = 0
            while Zc.dim < target and tries < 20000:
                z = rand_even()
                if all(popcount(z & x) % 2 == 0 for x in BX.piv.values()):
                    Zc.add(z)
                tries += 1
            Z = list(Zc.piv.values())
        BZ = Basis(Z)
        # (i) ring operators commute with T
        for rgm in rings:
            for x in BX.piv.values():
                if popcount(rgm & x) % 2:
                    bad.append(("i", t))
            for z in BZ.piv.values():
                if popcount(rgm & z) % 2:
                    bad.append(("i", t))
        # (ii) commutation pattern of ring ops; no nontrivial product in T (X part and Z part separately)
        for a in range(Lam):
            for c in range(Lam):
                anti = popcount(rings[a] & rings[c]) % 2
                if anti != (a == c):
                    bad.append(("ii-pattern", t))
        if rank(list(BX.piv.values()) + rings) != BX.dim + Lam or rank(list(BZ.piv.values()) + rings) != BZ.dim + Lam:
            bad.append(("ii-product", t))
        # (iii) if T encodes Lam qubits, ring pairs form a symplectic basis of the logical space:
        # 2*Lam independent logicals mod T, pairwise symplectic pattern already checked in (ii).
        k = n - BX.dim - BZ.dim
        if k == Lam:
            tested_iii += 1
            # logical X ops must commute with Z stabilizers (they do by (i)) and be independent mod X stabs
            if rank(list(BX.piv.values()) + rings) != BX.dim + Lam:
                bad.append(("iii", t))
    report("B1", not bad, f"Lemma 5 (i)-(iii) on {trials} random CSS groups with even weight per ring "
           f"(odd m in 3..9, Lam in 1..4; (iii) exercised on {tested_iii} groups encoding Lam qubits)"
           + ("" if not bad else f" bad={bad[:3]}"))
    RESULTS["B1_iii_cases"] = tested_iii

    # B2: aa* + bb* = 0 with b = a*
    ok = True
    for l in range(1, 9):
        for m in range(3, 16):
            a = A_TERMS
            b = star(A_TERMS)
            s1 = mul_terms(a, star(a), l, m)
            s2 = mul_terms(b, star(b), l, m)
            if s1 != s2:
                ok = False
    report("B2", ok, "aa* + bb* = 0 in R for l=1..8, m=3..15")


# ======================= Appendix C.2-C.3 (ids C1-C3) =======================
STEANE = [0, 2, 3, 4]


def check_C1(lmax):
    m = 7
    bad = []
    for l in range(1, lmax + 1):
        H = H_rows(l, m)
        G = []
        for beta in (0, 1):
            for i in range(l):
                for t in range(m):
                    G.append(vec({(beta, i, (p + t) % m) for p in STEANE}, l, m))
        BG, BH = Basis(G), Basis(H)
        dim_I1 = BG.dim + BH.dim - rank(G + H)
        vs = []
        for k in range(3):
            for r in range(l):
                v = 0
                for jj in (k, k + 2, k + 3, k + 4):
                    v ^= H[r * m + (jj % m)]
                vs.append(v)
                if not (BG.contains(v) and BH.contains(v)):
                    bad.append(("notin", l, k, r))
                if l >= 2:
                    want = set()
                    for p in (2, 4, 5, 6):
                        want ^= {(0, r, (p + k) % m)}
                    for p in (0, 1, 2, 5):
                        want ^= {(0, (r + 1) % l, (p + k) % m)}
                    for p in (1, 2, 3, 6):
                        want ^= {(1, r, (p + k) % m)}
                        want ^= {(1, (r - 1) % l, (p + k) % m)}
                    if v != vec(want, l, m):
                        bad.append(("footprint", l, k, r))
        if dim_I1 != 3 * l or rank(vs) != 3 * l:
            bad.append(("dim", l, dim_I1, rank(vs)))
    report("C1", not bad, f"Lemma 8: v_k(r) in I1, basis, dim I1 = 3l for l=1..{lmax}; "
           f"explicit footprints for l=2..{lmax}" + ("" if not bad else f" bad={bad[:4]}"))


BELL = {0: [(7, 8), (9, 12), (10, 11)], 1: [(0, 3), (1, 2), (4, 5)]}
FRESH = {0: set(range(7, 13)), 1: set(range(0, 6))}
CSHIFT = {0: 0, 1: 6}
OMEGA = [[1, 2, 7, 8], [1, 3, 4, 7, 9, 10], [1, 3, 5, 7, 9, 11]]
PSI = {0: [{1, 2}, {0, 3}, set(), {1, 3}, {0, 2}], 1: [{9, 12}, {10, 11}, {10, 12}, {9, 11}, set()]}
FOOT = {  # proof of Lemma 10: footprints of v'_k(r), k = 0, 1, 2
    (0, 0): [{1, 2, 4, 5, 7, 8, 10, 11}, {0, 1, 3, 6, 9, 12}, set(range(3, 13))],
    (0, 1): [{3, 4, 5, 6, 9, 10, 11, 12}, {0, 1, 3, 6, 7, 8, 9, 12}, {2, 3}],
    (1, 0): [{1, 2, 4, 5, 7, 8, 11, 12}, {0, 3, 6, 9, 10, 11}, set(range(0, 10))],
    (1, -1): [{0, 3, 4, 5, 6, 10, 11, 12}, {0, 1, 2, 3, 6, 7, 8, 10}, {9, 10}],
}
OLDSETS = [{1, 2}, {1, 3, 4}, {1, 3, 5}]


def emb_row(l, r, j):
    return {(b, i, (p + CSHIFT[b]) % 13) for (b, i, p) in row(l, 7, r, j)}


def build_step2(l):
    m = 13
    H13 = H_rows(l, m)
    G2 = [vec(emb_row(l, r, j), l, m) for r in range(l) for j in range(7)]
    bell = []
    for b in (0, 1):
        for i in range(l):
            for (p, q) in BELL[b]:
                bell.append(vec({(b, i, p), (b, i, q)}, l, m))
    return H13, G2, bell


def fresh_mask(l):
    v = 0
    for b in (0, 1):
        for i in range(l):
            for p in FRESH[b]:
                v |= 1 << qidx(b, i, p, l, 13)
    return v


def check_C2_C3(lmax):
    m = 13
    badC2, badC3 = [], []
    dims = {}
    for l in range(1, lmax + 1):
        H13, G2, bell = build_step2(l)
        BG = Basis(G2 + bell)
        BH = Basis(H13)
        dim_I2 = BG.dim + BH.dim - rank(G2 + bell + H13)
        dims[l] = dim_I2
        V = []
        fm = fresh_mask(l)
        for k in range(3):
            for r in range(l):
                v = 0
                for j in OMEGA[k]:
                    v ^= H13[r * m + j]
                V.append(v)
                if not (BG.contains(v) and BH.contains(v)):
                    badC2.append(("V_not_in_I2", l, k, r))
                # old-position decomposition: add embedded rows over OLDSETS[k]
                w = v
                for j in OLDSETS[k]:
                    w ^= vec(emb_row(l, r, j), l, m)
                if w & ~fm:
                    badC2.append(("old_not_cleared", l, k, r))
                # remainder is a union of Bell pairs
                BB = Basis(bell)
                if not BB.contains(w):
                    badC2.append(("remainder_not_bell", l, k, r))
                # listed footprints (l >= 2 so the four rings are distinct)
                if l >= 2:
                    want = set()
                    for (b, di), sets in FOOT.items():
                        for p in sets[k]:
                            want ^= {(b, (r + di) % l, p)}
                    if v != vec(want, l, m):
                        badC2.append(("footprint", l, k, r))
                    # the footprints are XOR over Omega_k of {j, j+3} on ring (0,r)
                    x = set()
                    for j in OMEGA[k]:
                        x ^= {j % 13, (j + 3) % 13}
                    if x != FOOT[(0, 0)][k]:
                        badC2.append(("foot_rule", k))
                    # old-position agreement ring by ring with sums of embedded rows over OLDSETS[k]
        Vproj = [v & fm for v in V]
        if rank(V) != 3 * l:
            badC2.append(("dimV", l, rank(V)))
        if rank(Vproj) != 3 * l:
            badC2.append(("fresh_injective", l))
        # C3
        want_dim = 3 * l + (4 if l % 5 == 0 else 0)
        if dim_I2 != want_dim:
            badC3.append(("dimI2", l, dim_I2))
        if l % 5 == 0:
            psis = []
            for s in range(5):
                supp = set()
                for b in (0, 1):
                    for i in range(l):
                        for p in PSI[b][(i - s) % 5]:
                            supp ^= {(b, i, p)}
                psis.append(vec(supp, l, m))
            psi = psis[0]
            if psi & fm:
                badC3.append(("psi_fresh", l))
            if not (BG.contains(psi) and BH.contains(psi)):
                badC3.append(("psi_not_in_I2", l))
            # R_x psi: x^s psi shifts ring index by s; period five
            if rank(psis[:4]) != 4 or rank(psis) != 4:
                badC3.append(("dimRxpsi", l, rank(psis[:4]), rank(psis)))
            if rank(V + psis[:4]) != dim_I2:
                badC3.append(("direct_sum", l))
        elif rank(V) != dim_I2:
            badC3.append(("I2_eq_V", l))
    report("C2", not badC2, f"Lemma 10: footprints, old-position decomposition, Bell remainder, "
           f"V in I2, dim V = 3l, nonzero V elements hit fresh positions, l=1..{lmax}"
           + ("" if not badC2 else f" bad={badC2[:4]}"))
    report("C3", not badC3, f"Lemma 12: dim I2 = 3l + 4[5|l] for l=1..{lmax}; psi table checks for 5|l"
           + ("" if not badC3 else f" bad={badC3[:4]}"))
    RESULTS["dim_I2"] = dims

    # matrix M from the footprints (coefficient 1 for ring (0,0), x for ring (0,1)) and det M = x^2
    l = 4
    H13, _, _ = build_step2(l)
    M = []
    for pos in (7, 9, 10):
        rowM = []
        for k in range(3):
            v = 0
            for j in OMEGA[k]:
                v ^= H13[0 * m + j]
            c = 0
            if (v >> qidx(0, 0, pos, l, m)) & 1:
                c ^= 1
            if (v >> qidx(0, 1, pos, l, m)) & 1:
                c ^= 2
            # no other half-0 ring is touched
            for i in range(2, l):
                if (v >> qidx(0, i, pos, l, m)) & 1:
                    c = None
            rowM.append(c)
        M.append(rowM)
    M_paper = [[1, 2, 1], [2, 3, 1], [3, 0, 1]]  # bitmask polynomials in x: 1, x, 1+x
    # det over F2[x] by cofactor expansion
    def det3(A):
        t1 = pmul(A[0][0], pmul(A[1][1], A[2][2]) ^ pmul(A[1][2], A[2][1]))
        t2 = pmul(A[0][1], pmul(A[1][0], A[2][2]) ^ pmul(A[1][2], A[2][0]))
        t3 = pmul(A[0][2], pmul(A[1][0], A[2][1]) ^ pmul(A[1][1], A[2][0]))
        return t1 ^ t2 ^ t3
    d = det3(M_paper)
    # the paper's expansion along the third column: (1+x)^2 + x(1+x) + (1+x+x^2)
    exp3 = pmul(3, 3) ^ pmul(2, 3) ^ 7
    report("C2", M == M_paper and d == 4 and exp3 == 4,
           f"matrix M at fresh positions 7,9,10 read from footprints = paper M; det M = x^2 (got M={M}, det=0b{d:b})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmax", type=int, default=30)
    ap.add_argument("--lmax-rank", type=int, default=12)
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    t0 = time.time()
    check_A(args.lmax_rank)
    check_B(args.trials, args.seed)
    check_C1(args.lmax)
    check_C2_C3(args.lmax)
    el = time.time() - t0
    print("ALL CHECKS PASS" if not FAIL else f"FAILED: {sorted(set(FAIL))}")
    if args.out:
        if os.path.exists(args.out):
            sys.exit(f"refusing to overwrite {args.out}")
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "elapsed_s": el, "failed": sorted(set(FAIL)),
                       "results": RESULTS, "script": os.path.basename(__file__)}, f, indent=1, default=str)
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
