"""Independent checks of Appendix A (code structure): Lemma 3 (rank H = l(m-1), N = span{x^r sigma(y)}),
the factor-five remark, Lemma 4 (ring footprints), Cor. 1 (even ring parity) and the BC(1,7)
identities of Theorem 1. Exits 1 if any check fails.

Self-contained: no arguments, the checked objects are constructed in code.
Elements of R = F2[x,y]/(x^l-1, y^m-1) are uint8 arrays of shape (l, m), index [i, j] = coeff of x^i y^j.
"""
import itertools
import sys

import numpy as np

FAIL = []


def check(name, ok):
    print(("PASS  " if ok else "FAIL  ") + name, flush=True)
    if not ok:
        FAIL.append(name)


# ---------- R arithmetic ----------
def mono(l, m, i, j):
    e = np.zeros((l, m), np.uint8)
    e[i % l, j % m] = 1
    return e


def poly(l, m, terms):
    e = np.zeros((l, m), np.uint8)
    for i, j in terms:
        e[i % l, j % m] ^= 1
    return e


def mul(u, v):
    l, m = u.shape
    out = np.zeros((l, m), np.uint8)
    for i, j in zip(*np.nonzero(u)):
        out ^= np.roll(np.roll(v, i, 0), j, 1)
    return out


def star(u):
    l, m = u.shape
    out = np.zeros_like(u)
    for i, j in zip(*np.nonzero(u)):
        out[(-i) % l, (-j) % m] ^= 1
    return out


def rank2(M):
    M = (M % 2).astype(np.uint8).copy()
    r = 0
    rows, cols = M.shape
    for c in range(cols):
        if r == rows:
            break
        p = np.nonzero(M[r:, c])[0]
        if len(p) == 0:
            continue
        p = p[0] + r
        M[[r, p]] = M[[p, r]]
        nz = np.nonzero(M[:, c])[0]
        nz = nz[nz != r]
        M[nz] ^= M[r]
        r += 1
    return r


def kernel2(M):
    """basis of {v : M v = 0} over F2"""
    M = (M % 2).astype(np.uint8).copy()
    rows, cols = M.shape
    piv = []
    r = 0
    for c in range(cols):
        if r == rows:
            break
        p = np.nonzero(M[r:, c])[0]
        if len(p) == 0:
            continue
        p = p[0] + r
        M[[r, p]] = M[[p, r]]
        nz = np.nonzero(M[:, c])[0]
        nz = nz[nz != r]
        M[nz] ^= M[r]
        piv.append(c)
        r += 1
    free = [c for c in range(cols) if c not in piv]
    basis = []
    for f in free:
        v = np.zeros(cols, np.uint8)
        v[f] = 1
        for k, c in enumerate(piv):
            v[c] = M[k, f]
        basis.append(v)
    return np.array(basis, np.uint8).reshape(len(basis), cols)


A_TERMS = [(0, 0), (0, 3), (1, 2), (1, 4)]


def a_of(l, m):
    return poly(l, m, A_TERMS)


def mult_matrix(c):
    """matrix of u -> u*c acting on flattened u (row vector convention: rows = images of monomials)"""
    l, m = c.shape
    return np.array([mul(mono(l, m, i, j), c).ravel() for i in range(l) for j in range(m)], np.uint8)


def H_of(l, m):
    a = a_of(l, m)
    b = star(a)
    return np.hstack([mult_matrix(a), mult_matrix(b)])


# ---------- univariate F2[y] polynomials as int bitmasks ----------
def pmod(a, b):
    db = b.bit_length() - 1
    while a and a.bit_length() - 1 >= db:
        a ^= b << (a.bit_length() - 1 - db)
    return a


def pgcd(a, b):
    while b:
        a, b = b, pmod(a, b)
    return a


def pmul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        b >>= 1
    return r


def from_set(s):
    return sum(1 << k for k in s)


def irreducible(p):
    d = p.bit_length() - 1
    for q in range(2, 1 << (d // 2 + 1)):
        if q.bit_length() - 1 >= 1 and q.bit_length() - 1 <= d // 2 and pmod(p, q) == 0:
            return False
    return True


Q5 = 0b11111  # 1+y+y^2+y^3+y^4


def ymonic_mod(p, m):
    """reduce bitmask polynomial modulo y^m - 1"""
    r = 0
    k = 0
    while p:
        if p & 1:
            r ^= 1 << (k % m)
        p >>= 1
        k += 1
    return r


# ========== Lemma rank: direct proof in R ==========
def lem_rank():
    ok_ab = ok_det = ok_detx = ok_a1 = True
    for l in range(1, 16):
        for m in range(1, 22):
            a = a_of(l, m)
            b = star(a)
            x = mono(l, m, 1, 0)
            mu = poly(l, m, [(0, 0), (0, 3)])
            nu = poly(l, m, [(0, 2), (0, 4)])
            ok_ab &= np.array_equal(a, mu ^ mul(nu, x))
            ok_ab &= np.array_equal(mul(x, b), star(nu) ^ mul(star(mu), x))
            D = mul(star(mu), a) ^ mul(nu, mul(x, b))
            # y^{-3}(1+y)^2 q(y)
            rhs = mul(mono(l, m, 0, -3), mul(poly(l, m, [(0, 0), (0, 2)]), poly(l, m, [(0, k) for k in range(5)])))
            rhs2 = mul(mono(l, m, 0, -3), mul(poly(l, m, [(0, 0), (0, 1)]), poly(l, m, [(0, 0), (0, 5)])))
            ok_det &= np.array_equal(D, mul(mu, star(mu)) ^ mul(nu, star(nu)))
            ok_det &= np.array_equal(D, poly(l, m, [(0, 3), (0, -3), (0, 2), (0, -2)]))
            ok_det &= np.array_equal(D, rhs) and np.array_equal(D, rhs2)
            ok_detx &= np.array_equal(mul(star(nu), a) ^ mul(mu, mul(x, b)), mul(D, x))
            # a(x,1) = b(x,1) = 0: each x-slice of a, b has even weight
            ok_a1 &= not (a.sum(1) % 2).any() and not (b.sum(1) % 2).any()
    check("Lemma 3   a = mu + nu x, xb = nu* + mu* x  (l<=15, m<=21)", ok_ab)
    check("Lemma 3   mu* a + nu xb = mu mu* + nu nu* = y^3+y^-3+y^2+y^-2 = y^-3 (1+y)(1+y^5) = y^-3 (1+y)^2 q  (l<=15, m<=21)", ok_det)
    check("remark    nu* a + mu xb = D x  (l<=15, m<=21)", ok_detx)
    check("Lemma 3   a(x,1) = b(x,1) = 0  (l<=15, m<=21)", ok_a1)
    # q coprime to y^m - 1 iff 5 does not divide m
    ok = all((pgcd((1 << m) | 1, Q5) == 1) == (m % 5 != 0) for m in range(1, 201))
    check("Lemma 3   gcd(q, y^m-1) = 1  iff  5 !| m  (m<=200)", ok)
    check("Lemma 3   roots of q: q | y^5-1, q irreducible over F2 (all roots order 5)",
          pmod((1 << 5) | 1, Q5) == 0 and irreducible(Q5))
    # gcd(1+y, sigma_m) = 1 for odd m  (sigma(1) = m mod 2)
    ok = all(pgcd(0b11, (1 << m) - 1) == 1 for m in range(1, 200, 2))
    check("Lemma 3   gcd(1+y, 1+...+y^{m-1}) = 1 for odd m  (m<=199)", ok)
    # N = span{x^r sigma(y)} and rank H = l(m-1), odd m, 5 !| m
    okN = okR = True
    for m in [1, 3, 7, 9, 11, 13, 17, 19, 21]:
        for l in range(1, 21 if m <= 13 else 9):
            a = a_of(l, m)
            b = star(a)
            Mab = np.hstack([mult_matrix(a), mult_matrix(b)])
            K = kernel2(Mab.T)  # u with u*a = u*b = 0 (u as row vector: u @ Mab = 0)
            okN &= K.shape[0] == l
            sig = [poly(l, m, [(r, j) for j in range(m)]).ravel() for r in range(l)]
            okN &= rank2(np.vstack([K, np.array(sig)])) == l and rank2(np.array(sig)) == l
            okR &= rank2(Mab) == l * (m - 1)
    check("Lemma 3   N = span{x^r sigma(y)}, dim l  (odd m in {1..21}\\5Z, l<=20 / 8)", okN)
    check("Lemma 3   rank H = l(m-1)", okR)
    # CRT sentence: sigma vanishes mod every irreducible factor of y^m-1 other than 1+y, sigma(1) = 1
    ok = True
    for m in [3, 7, 9, 11, 13, 15]:
        sigma = (1 << m) - 1
        f = (1 << m) | 1
        for p in range(5, 1 << (m + 1), 2):
            if pmod(f, p) == 0 and irreducible(p):
                ok &= pmod(sigma, p) == 0
        ok &= bin(sigma).count("1") % 2 == 1
    check("Lemma 3   CRT: sigma = 0 in every factor K_t with zeta != 1, sigma(1) = 1  (odd m <= 15)", ok)


# ========== Remark: the factor five ==========
def remark():
    ok = True
    # univariate: a(t,t) = 1 + t^3 + t^3 + t^5 = 1 + t^5 ; (x b)(t,t) = t^-4 (1 + t^5)
    a_tt = from_set([0]) ^ from_set([3]) ^ from_set([1 + 2]) ^ from_set([1 + 4])
    ok &= a_tt == (1 | (1 << 5))
    # x b(x,y) = x(1 + y^-3) + y^-2 + y^-4 ; times t^4 at x=y=t: t^5 + t^2 + t^2 + 1
    xb_tt_times_t4 = from_set([5]) ^ from_set([2]) ^ from_set([2]) ^ from_set([0])
    ok &= xb_tt_times_t4 == (1 | (1 << 5))
    check("remark    a(x,x) = 1 + x^5, (xb)(x,x) = x^-4 (1 + x^5)", ok)
    # mu = nu*zeta at primitive fifth root: mu + nu*y = 1 + y^5 = 0 mod q
    check("remark    mu + nu y = 1 + y^5 = 0 mod q;  nu(zeta) != 0 (nu = y^2 (1+y)^2)",
          pmod(from_set([0, 3]) ^ pmul(from_set([2, 4]), 0b10), Q5) == 0
          and pmod(from_set([2, 4]), Q5) != 0)
    # k = 2l + 8 [5 | gcd(l,m)] for odd m
    ok = True
    bad = []
    for m in range(1, 26, 2):
        for l in range(1, 21 if m <= 15 else 11):
            k = 2 * l * m - 2 * rank2(H_of(l, m))
            exp = 2 * l + 8 * (l % 5 == 0 and m % 5 == 0)
            if k != exp:
                ok = False
                bad.append((l, m, k))
    check(f"remark    k = 2l + 8[5 | gcd(l,m)] for odd m<=25, l<=20 (m<=15) / 10  bad={bad}", ok)
    check("remark    q irreducible of degree 4 (K = F_16, one Galois orbit of 4 roots)", irreducible(Q5))


# ========== Footprint lemma and corollary ==========
def footprint():
    ok = True
    for m in range(5, 16):
        for l in range(1, 9):
            a = a_of(l, m)
            b = star(a)
            for r in range(l):
                for j in range(m):
                    u = mono(l, m, r, j)
                    w0, w1 = mul(u, a), mul(u, b)
                    exp0 = poly(l, m, [(r, j), (r, j + 3), (r + 1, j + 2), (r + 1, j + 4)])
                    exp1 = poly(l, m, [(r, j), (r, j - 3), (r - 1, j - 2), (r - 1, j - 4)])
                    ok &= np.array_equal(w0, exp0) and np.array_equal(w1, exp1)
                    if l >= 2:
                        # four rings distinct, two qubits each
                        ok &= w0[r].sum() == 2 and w0[(r + 1) % l].sum() == 2
                        ok &= w1[r].sum() == 2 and w1[(r - 1) % l].sum() == 2
                        ok &= w0.sum() == 4 and w1.sum() == 4
    check("Lemma 4   rule (general m) and, for l>=2, m>=5: four distinct rings, two qubits each (m=5..15, l<=8)", ok)
    # m = 7 column
    ok = all({(j - 3) % 7, j % 7} == {j % 7, (j + 4) % 7} and {(j - 2) % 7, (j - 4) % 7} == {(j + 5) % 7, (j + 3) % 7}
             for j in range(7))
    check("Lemma 4   m=7 column: {j,j-3}={j,j+4}, {j-2,j-4}={j+3,j+5}", ok)
    # m in {1,2,3}: pairs degenerate (justifies the hypothesis m >= 4, stated as m >= 5)
    check("Lemma 4   pair offsets 3, 2 are nonzero mod m exactly for m >= 4",
          [m for m in range(1, 30) if 3 % m and 2 % m] == list(range(4, 30)))


def corollary():
    ok = True
    for m in list(range(1, 16)) + [21, 25]:
        for l in range(1, 13):
            Hm = H_of(l, m)
            n = l * m
            for beta in range(2):
                blk = Hm[:, beta * n:(beta + 1) * n].reshape(-1, l, m).sum(2) % 2
                ok &= not blk.any()
    check("Cor. 1    Eq. (A2) on every check row (hence the rowspace), all m<=15 and 21,25, l<=12", ok)
    ok = True
    for m in [3, 7, 9, 11, 13]:
        for l in range(1, 9):
            Hm = H_of(l, m)
            n = l * m
            rings = []
            for beta in range(2):
                for i in range(l):
                    v = np.zeros(2 * n, np.uint8)
                    v[beta * n + i * m: beta * n + (i + 1) * m] = 1
                    rings.append(v)
            ok &= rank2(np.vstack([Hm, np.array(rings)])) == rank2(Hm) + 2 * l
    check("Cor. 1    ring operators independent modulo stabilizers: rank[H; 2l rings] = rank H + 2l (odd m in 3..13, l<=8)", ok)


# ========== BC(1,7) ==========
def bc17():
    y7 = (1 << 7) | 1
    h1, h2, g, gs = from_set([0, 1, 3]), from_set([0, 2, 3]), from_set([0, 2, 3, 4]), from_set([0, 3, 4, 5])
    check("bc17  y^7-1 = (1+y) h1 h2, h1,h2 irreducible", pmul(pmul(0b11, h1), h2) == y7 and irreducible(h1) and irreducible(h2))
    check("bc17  g = (1+y) h1,  g* = y^3 (1+y) h2 (mod y^7-1)",
          pmul(0b11, h1) == g and ymonic_mod(pmul(1 << 3, pmul(0b11, h2)), 7) == gs)
    # g* is the mirror of g
    check("bc17  g* = g(y^-1)", from_set([(-k) % 7 for k in (0, 2, 3, 4)]) == gs)
    R = lambda p: ymonic_mod(p, 7)
    check("bc17  h1 g* = 0,  y^5 h2 g = 0", R(pmul(h1, gs)) == 0 and R(pmul(pmul(1 << 5, h2), g)) == 0)
    check("bc17  h1 g = y^6 g = U_6 = {1,2,3,6};  y^5 h2 g* = y^2 g* = V_2 = {0,2,5,6}",
          R(pmul(h1, g)) == R(pmul(1 << 6, g)) == from_set([1, 2, 3, 6])
          and R(pmul(pmul(1 << 5, h2), gs)) == R(pmul(1 << 2, gs)) == from_set([0, 2, 5, 6]))
    check("bc17  supp h1 = {0,1,3}, supp y^5 h2 = {0,1,5}", R(pmul(1 << 5, h2)) == from_set([0, 1, 5]))

    def ideal(p):
        words = set()
        for c in range(128):
            words.add(R(pmul(c, p)))
        return words

    Ig, Igs, Ih1 = ideal(g), ideal(gs), ideal(h1)
    check("bc17  dim (g) = dim (g*) = 3, dim (h1) = 4", len(Ig) == 8 and len(Igs) == 8 and len(Ih1) == 16)
    sh = lambda p, j: R(pmul(1 << j, p))
    check("bc17  (g) nonzero words = the 7 distinct shifts of g, weight 4; same for g*",
          Ig - {0} == {sh(g, j) for j in range(7)} and len({sh(g, j) for j in range(7)}) == 7
          and Igs - {0} == {sh(gs, j) for j in range(7)} and all(bin(w).count("1") == 4 for w in Ig - {0}))
    # g, yg, y^2 g independent; g*, y g*, y^2 g* independent
    def indep(ws):
        vals = set()
        for c in range(8):
            v = 0
            for k in range(3):
                if (c >> k) & 1:
                    v ^= ws[k]
            vals.add(v)
        return len(vals) == 8
    check("bc17  U_0,U_1,U_2 and V_0,V_1,V_2 independent (span (g), (g*))",
          indep([sh(g, j) for j in range(3)]) and indep([sh(gs, j) for j in range(3)]))
    dot = lambda u, v: bin(u & v).count("1") % 2
    perp = {v for v in range(128) if all(dot(v, w) == 0 for w in Ig)}
    check("bc17  (g)^perp = (h1)  [inner product = const. term of u v*; h1 g* = 0, dims 4 = 7-3]", perp == Ih1)
    check("bc17  (g) self-orthogonal; every word of (g) has even weight; (g) subset (h1)",
          Ig <= perp and all(bin(w).count("1") % 2 == 0 for w in Ig) and Ig <= Ih1)
    check("bc17  min weight of (h1) is 3, attained by h1 (odd weight, not in (g))",
          min(bin(w).count("1") for w in Ih1 - {0}) == 3 and h1 not in Ig)
    check("bc17  CSS((g),(g)) d = min wt (h1) \\ (g) = 3", min(bin(w).count("1") for w in Ih1 - Ig) == 3)
    perp_s = {v for v in range(128) if all(dot(v, w) == 0 for w in Igs)}
    check("bc17  (g*)^perp = (h2), min wt 3; y -> y^-1 maps (g) to (g*)",
          perp_s == ideal(h2) and min(bin(w).count("1") for w in perp_s - Igs) == 3
          and {from_set([(-k) % 7 for k in range(7) if (w >> k) & 1]) for w in Ig} == Igs)
    # rowspace of H_X = {(cg | cg*)} = (g) + (g*)
    rows = {(R(pmul(c, g)), R(pmul(c, gs))) for c in range(128)}
    check("bc17  rowspace H_X = {(cg|cg*)} = (g) (+) (g*)", rows == {(u, v) for u in Ig for v in Igs})
    # H_X rows = the shifts (cg | cg*); H_S rows = block-diagonal (U_j|0),(0|V_j), j=0,1,2
    vec = lambda u, v: np.array([(u >> k) & 1 for k in range(7)] + [(v >> k) & 1 for k in range(7)], np.uint8)
    HX = H_of(1, 7)
    HS = np.array([vec(sh(g, j), 0) for j in range(3)] + [vec(0, sh(gs, j)) for j in range(3)])
    check("bc17  rank H_X = rank H_S = rank[H_X;H_S] = 6",
          rank2(HX) == rank2(HS) == rank2(np.vstack([HX, HS])) == 6)
    # [[14,2,3]] brute force
    K = kernel2(HX)
    best = 99
    rs = rank2(HX)
    for w in range(1, 4):
        for S in itertools.combinations(range(14), w):
            v = np.zeros(14, np.uint8)
            v[list(S)] = 1
            if not (HX @ v % 2).any() and rank2(np.vstack([HX, v])) > rs:
                best = min(best, w)
        if best < 99:
            break
    check(f"bc17  BC(1,7) = [[14,{14 - 2 * rs},{best}]]", 14 - 2 * rs == 2 and best == 3)


if __name__ == "__main__":
    lem_rank()
    remark()
    footprint()
    corollary()
    bc17()
    print("\nALL PASS" if not FAIL else f"\n{len(FAIL)} FAIL")
    sys.exit(1 if FAIL else 0)
