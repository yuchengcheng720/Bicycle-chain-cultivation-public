#!/usr/bin/env python3
"""Numerical check of every intermediate claim of the hand proof of the upper bound
dim I_2 <= 3l + 4[5|l] in Lemma 12 (App. C.3).

The paper's proof counts dimensions in W_2^perp = I_2 + Pi (Lemma 6(ii)).
Part C below checks each step of that proof; Part B checks an alternative argument (the
split I_2 = V + K inside I_2), supplementary (not used in the paper's proof).

Part A (l-independent): the explicit polynomial identities over F2[x, x^-1][y].
Part C (l = 1..30, the paper's proof): W_2^perp = I_2 + Pi with dim Pi = 2l (Lemma 6(ii));
every element of W_2^perp is constant on each syndrome class of each ring; the subspace K of
W_2^perp vanishing at half-0 positions 0, 7, 9, 10 and half-1 position 4 has dim 4[5|l], and
dim W_2^perp <= 5l + dim K; on a basis of K, each step of the polynomial chain (deg U <= 3,
U y^4 b = V a, (x+y) U = (lambda_0 + lambda y) a_hat, lambda_0 = 0, Phi5*lambda = 0), with
z -> lambda injective; and V together with psi, x psi, x^2 psi, x^3 psi spans I_2.
Part B (l = 1..30, alternative argument): direct computation of I_2, S, K (elements of I_2 vanishing at the half-0
fresh positions), the space Kc cut out by the three necessary conditions (i)-(iii) used in the
proof, and, for every basis vector of Kc, each step of the chain down to Phi5*lambda = 0, the
reconstruction of z from lambda (injectivity), and lambda(psi) = (1+x^2) theta for 5 | l.
Single process; prints peak RSS at the end.
"""
try:
    import resource
except ImportError:               # no resource module on Windows
    resource = None
import sys

# ----------------------------------------------------------------------------------------------
# Part A: bivariate Laurent polynomials over F2 as frozensets of (i, j) = x^i y^j
# ----------------------------------------------------------------------------------------------
def L(*mons):
    s = set()
    for m in mons:
        s ^= {m}
    return frozenset(s)
def ladd(*ps):
    s = set()
    for p in ps:
        s ^= set(p)
    return frozenset(s)
def lmul(p, q):
    s = set()
    for (i, j) in p:
        for (k, l) in q:
            s ^= {(i + k, j + l)}
    return frozenset(s)
def lstar(p):  # f(x^-1, y^-1)
    return frozenset((-i, -j) for i, j in p)
def lsub_y_eq_x(p):  # y -> x
    s = set()
    for i, j in p:
        s ^= {(i + j, 0)}
    return frozenset(s)
def lsub_y_eq_1(p):
    s = set()
    for i, j in p:
        s ^= {(i, 0)}
    return frozenset(s)
def lmod_y(p, n):  # reduce y-exponents mod n (i.e. modulo y^n - 1)
    s = set()
    for i, j in p:
        s ^= {(i, j % n)}
    return frozenset(s)

ONE = L((0, 0)); X_ = L((1, 0)); Y_ = L((0, 1))
def ypoly(*js): return L(*[(0, j) for j in js])

a_L = L((0, 0), (0, 3), (1, 2), (1, 4))                     # a = 1 + y^3 + x y^2 + x y^4
b_L = lstar(a_L)                                            # b = a*
bhat_L = lmul(ypoly(4), b_L)                                # bhat = y^4 b
abar_L = L((0, 0), (0, 1), (0, 2), (1, 2), (1, 3))          # abar = 1 + y + (1+x) y^2 + x y^3
Phi5x = L(*[(i, 0) for i in range(5)])                      # Phi5(x)
q_L = L((0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (1, 1), (2, 1), (1, 2))  # q
xpy = L((1, 0), (0, 1))                                     # x + y
Sig = lambda n: ypoly(*range(n))

results = []
def check(name, ok):
    results.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name)

print("== Part A: l-independent identities over F2[x^{+-1}][y] ==")
check("A1  bhat := y^4 b = x^-1 + y + x^-1 y^2 + y^4 (monic in y, constant term x^-1)",
      bhat_L == L((-1, 0), (0, 1), (-1, 2), (0, 4)))
check("A2  a = (1+y) abar, abar = 1 + y + (1+x)y^2 + x y^3", a_L == lmul(ypoly(0, 1), abar_L))
check("A3  a + x bhat = y (1+y)(x+y)", ladd(a_L, lmul(X_, bhat_L)) == lmul(lmul(Y_, ypoly(0, 1)), xpy))
check("A4  abar(x,1) = 1", lsub_y_eq_1(abar_L) == ONE)
check("A5  abar(x,x) = Phi5(x)", lsub_y_eq_x(abar_L) == Phi5x)
check("A6  abar = Phi5(x) + (x+y) q, q = (1+x+x^2+x^3) + (1+x+x^2) y + x y^2",
      abar_L == ladd(Phi5x, lmul(xpy, q_L)))
check("A7  (1+y^3)(1+y+y^2) = Sigma_6", lmul(ypoly(0, 3), ypoly(0, 1, 2)) == Sig(6))
check("A8  (1+y) Sigma_7 = 1 + y^7", lmul(ypoly(0, 1), Sig(7)) == ypoly(0, 7))
check("A9  (1+y^3)^2 = 1 + y^6", lmul(ypoly(0, 3), ypoly(0, 3)) == ypoly(0, 6))
check("A10 (1+y)(1+y+y^2) = 1 + y^3", lmul(ypoly(0, 1), ypoly(0, 1, 2)) == ypoly(0, 3))
# reductions modulo 1 + y^3 (y^3 = 1): a == x(y+y^2), (y+y^2)^2 == y+y^2, y^4+y^5 == y+y^2
check("A11 a == x(y + y^2) mod (1+y^3)", lmod_y(a_L, 3) == lmul(X_, ypoly(1, 2)))
check("A12 (y+y^2)^2 == y + y^2 mod (1+y^3)", lmod_y(lmul(ypoly(1, 2), ypoly(1, 2)), 3) == ypoly(1, 2))
check("A13 y^4 + y^5 == y + y^2 mod (1+y^3)", lmod_y(ypoly(4, 5), 3) == ypoly(1, 2))
# the common polynomial F: b = y^3 bhat at m = 7, b = y^9 bhat at m = 13, y^16 = y^3 and y^13 = 1 at m = 13
# Identities of the rewritten proof (z_lambda parametrization).
bbar_L = L((-1, 0), (-1, 1), (0, 1), (0, 2), (0, 3))        # bbar = bhat / (1+y)
check("A13a bhat = (1+y) bbar", bhat_L == lmul(ypoly(0, 1), bbar_L))
check("A13b abar + x bbar = y (x+y)", ladd(abar_L, lmul(X_, bbar_L)) == lmul(Y_, L((1, 0), (0, 1))))
check("A13c abar == x y mod 1+y+y^2", lmod_y(lmul(ypoly(0, 1), ladd(abar_L, L((1, 1)))), 3) == frozenset())
check("A13d (1+y)(1+y+y^2)^2 = Sigma_6", lmul(ypoly(0, 1), lmul(ypoly(0, 1, 2), ypoly(0, 1, 2))) == Sig(6))
check("A14 b == y^3 bhat mod (y^7-1)", lmod_y(b_L, 7) == lmod_y(lmul(ypoly(3), bhat_L), 7))
check("A15 b == y^9 bhat mod (y^13-1), y^7 * y^9 == y^3, y^7 * y^6 == 1 mod (y^13-1)",
      lmod_y(b_L, 13) == lmod_y(lmul(ypoly(9), bhat_L), 13) and (7 + 9) % 13 == 3 and (7 + 6) % 13 == 0)

# ----------------------------------------------------------------------------------------------
# Part B: R_x = F2[x]/(x^l - 1) as int bitmasks; R_x[y] as lists of ints (index = y-degree)
# ----------------------------------------------------------------------------------------------
def rx_mul(p, q, l):
    mask = (1 << l) - 1; r = 0
    while q:
        if q & 1: r ^= p
        q >>= 1
        p = ((p << 1) | (p >> (l - 1))) & mask
    return r
def mono(i, l): return 1 << (i % l)
def P(coeffs): # trim
    c = list(coeffs)
    while c and c[-1] == 0: c.pop()
    return c
def padd(*ps):
    n = max((len(p) for p in ps), default=0); r = [0] * n
    for p in ps:
        for k, c in enumerate(p): r[k] ^= c
    return P(r)
def pmul(p, q, l):
    if not p or not q: return []
    r = [0] * (len(p) + len(q) - 1)
    for i, c in enumerate(p):
        if c:
            for j, d in enumerate(q):
                if d: r[i + j] ^= rx_mul(c, d, l)
    return P(r)
def pscale(p, c, l): return P([rx_mul(x, c, l) for x in p])
def pshift(p, k): return P([0] * k + list(p)) if p else []
def pdeg(p): return len(P(p)) - 1
def pdivmod(p, m, lead_inv, l):
    """Division by m whose leading coefficient has inverse lead_inv in R_x."""
    p = list(P(p)); m = P(m); dm = len(m) - 1; quo = [0] * max(len(p) - dm, 1)
    while len(P(p)) - 1 >= dm and P(p):
        p = P(p); k = len(p) - 1 - dm; c = rx_mul(p[-1], lead_inv, l); quo[k] ^= c
        for t, d in enumerate(m): p[t + k] ^= rx_mul(c, d, l)
    return P(quo), P(p)
def peval1(p):
    r = 0
    for c in p: r ^= c
    return r
def pmod_cyc(p, n):
    r = [0] * n
    for k, c in enumerate(p): r[k % n] ^= c
    return r

def setup(l):
    xi = lambda i: mono(i, l)
    a = P([1, 0, xi(1), 1, xi(1)])
    bhat = P([xi(-1), 1, xi(-1), 0, 1])
    abar = P([1, 1, 1 ^ xi(1), xi(1)])
    q = P([1 ^ xi(1) ^ xi(2) ^ xi(3), 1 ^ xi(1) ^ xi(2), xi(1)])
    Phi5 = 0
    for i in range(5): Phi5 ^= xi(i)
    return dict(a=a, bhat=bhat, abar=abar, q=q, Phi5=Phi5, xpy=P([xi(1), 1]), xinv=xi(-1), x=xi(1))

def build(l):
    m = 13; n = l * m
    idx = lambda beta, i, j: beta * n + (i % l) * m + (j % m)
    at = [(0, 0), (0, 3), (1, 2), (1, 4)]
    H = []
    for r in range(l):
        for k in range(13):
            v = 0
            for e, f in at: v ^= 1 << idx(0, r + e, k + f)
            for e, f in at: v ^= 1 << idx(1, r - e, k - f)
            H.append(v)
    G = []
    off = {0: 0, 1: 6}
    for r in range(l):
        for k in range(7):
            v = 0
            for e, f in at: v ^= 1 << idx(0, r + e, (k + f) % 7 + off[0])
            for e, f in at: v ^= 1 << idx(1, r - e, (k - f) % 7 + off[1])
            G.append(v)
    nbell = len(G)
    bell = {0: [(7, 8), (9, 12), (10, 11)], 1: [(0, 3), (1, 2), (4, 5)]}
    for beta in (0, 1):
        for i in range(l):
            for p, qq in bell[beta]: G.append((1 << idx(beta, i, p)) | (1 << idx(beta, i, qq)))
    return H, G, nbell, idx

def basis(vs):
    piv = {}
    for v in vs:
        while v:
            h = v.bit_length() - 1
            if h in piv: v ^= piv[h]
            else: piv[h] = v; break
    return piv
def rank(vs): return len(basis(vs))
def in_span(piv, v):
    while v:
        h = v.bit_length() - 1
        if h not in piv: return False
        v ^= piv[h]
    return True
def intersection(H, G):
    rows = [(h, 1 << k) for k, h in enumerate(H)] + [(g, 0) for g in G]
    piv = {}; out = []
    for v, c in rows:
        while v:
            h = v.bit_length() - 1
            if h in piv: pv, pc = piv[h]; v ^= pv; c ^= pc
            else: piv[h] = (v, c); break
        if not v: out.append(c)
    vecs = []
    for c in out:
        s = 0; k = 0
        while c:
            if c & 1: s ^= H[k]
            c >>= 1; k += 1
        vecs.append(s)
    return list(basis(vecs).values())
def kernel(cols, nvars):
    """cols[k] = image (int) of the k-th basis vector; returns a basis of the kernel (ints over vars)."""
    piv = {}; ker = []
    for k in range(nvars):
        v, c = cols[k], 1 << k
        while v:
            h = v.bit_length() - 1
            if h in piv: pv, pc = piv[h]; v ^= pv; c ^= pc
            else: piv[h] = (v, c); break
        if not v: ker.append(c)
    return ker

def coeff_poly(z, beta, l, idx, positions):
    """coefficient (element of R_x) of half beta at each ring position in `positions`."""
    out = []
    for j in positions:
        c = 0
        for i in range(l):
            if z >> idx(beta, i, j) & 1: c ^= 1 << i
        out.append(c)
    return out

def unpack(vec, l):
    """variables: A_0..A_6, B_0..B_6, d_0, d_1, d_2 (each l bits)."""
    mask = (1 << l) - 1
    vals = [(vec >> (l * k)) & mask for k in range(17)]
    return P(vals[0:7]), P(vals[7:14]), vals[14:17]

def conditions(A, B, d, l, c):
    """(i) F mod (1+y^7); (ii) (F + y^7 D a) mod (1+y^13); (iii) A(1), B(1). Packed as int."""
    a, bhat = c['a'], c['bhat']
    D = P([d[0], d[1], d[1], d[0], d[2], d[2]])
    F = padd(pshift(pmul(A, bhat, l), 3), pmul(B, a, l))
    c1 = pmod_cyc(F, 7)
    c2 = pmod_cyc(padd(F, pshift(pmul(D, a, l), 7)), 13)
    vals = c1 + c2 + [peval1(A), peval1(B)]
    out = 0
    for k, v in enumerate(vals): out |= v << (l * k)
    return out

def chain(A, B, d, l, c, log):
    """Every step of the proof for one solution (A, B, D) of (i)-(iii). Returns (ok, lambda)."""
    a, bhat, abar, q, Phi5, xpy = c['a'], c['bhat'], c['abar'], c['q'], c['Phi5'], c['xpy']
    ok = True
    def req(name, cond):
        nonlocal ok
        if not cond:
            ok = False; log.append(name)
    D = P([d[0], d[1], d[1], d[0], d[2], d[2]])
    F = padd(pshift(pmul(A, bhat, l), 3), pmul(B, a, l))
    req("deg F <= 13", pdeg(F) <= 13)
    Q, r = pdivmod(F, P([1] + [0] * 6 + [1]), 1, l)
    req("(i): (1+y^7) | F", r == [] and pdeg(Q) <= 6)
    S, r2 = pdivmod(padd(F, pshift(pmul(D, a, l), 7)), P([1] + [0] * 12 + [1]), 1, l)
    req("(ii): (1+y^13) | F + y^7 D a, deg S <= 3", r2 == [] and pdeg(S) <= 3)
    req("Q = S (coefficients of y^0..y^6)", Q == S and pdeg(Q) <= 3)
    req("(1+y^6) Q = D a", pmul(P([1, 0, 0, 0, 0, 0, 1]), Q, l) == pmul(D, a, l))
    req("d1 = d2", d[1] == d[2])
    req("d0 = d1 (so D = d0 Sigma_6)", d[0] == d[1] and D == P([d[0]] * 6))
    req("(1+y) Q = d0 a", pmul(P([1, 1]), Q, l) == pscale(a, d[0], l))
    req("F = d0 Sigma_7 a", F == pscale(pmul(P([1] * 7), a, l), d[0], l))
    Bh = padd(B, P([d[0]] * 7))
    req("y^3 A bhat = Bhat a", pshift(pmul(A, bhat, l), 3) == pmul(Bh, a, l))
    req("deg A <= 3", pdeg(A) <= 3)
    req("y^3 | Bhat", all(x == 0 for x in (Bh + [0, 0, 0])[:3]))
    Bp = P(Bh[3:]) if len(Bh) > 3 else []
    req("A bhat = B' a", pmul(A, bhat, l) == pmul(Bp, a, l))
    lhs = pshift(pmul(xpy, A, l), 1)
    AxB = padd(A, pscale(Bp, c['x'], l))
    req("y (x+y) A = (A + x B') abar", lhs == pmul(AxB, abar, l))
    req("y | A + x B'", (AxB + [0])[0] == 0)
    h = P(AxB[1:]) if len(AxB) > 1 else []
    req("(x+y) A = h abar, deg h <= 1", pmul(xpy, A, l) == pmul(h, abar, l) and pdeg(h) <= 1)
    req("h(x,1) = 0", peval1(h) == 0)
    hh = h + [0, 0]
    lam = hh[0]
    req("h = lambda (1+y)", hh[1] == lam and pdeg(h) <= 1)
    rho = padd(A, pmul(pscale(P([1, 1]), lam, l), q, l))
    req("rho := A + lambda(1+y) q is constant", pdeg(rho) <= 0)
    req("Phi5 lambda (1+y) = (x+y) rho", pscale(P([1, 1]), rx_mul(Phi5, lam, l), l) == pmul(xpy, rho, l))
    req("rho = A(x,1) = 0", (rho + [0])[0] == peval1(A) == 0)
    req("A = lambda (1+y) q", A == pmul(pscale(P([1, 1]), lam, l), q, l))
    req("Phi5 lambda = 0", rx_mul(Phi5, lam, l) == 0)
    return ok, lam

def reconstruct(lam, l, c):
    a, bhat, q = c['a'], c['bhat'], c['q']
    A = pmul(pscale(P([1, 1]), lam, l), q, l)
    Bp, r = pdivmod(pmul(A, bhat, l), a, c['xinv'], l)    # a has leading coefficient x
    Bh = pshift(Bp, 3)
    d0 = peval1(Bh)
    B = padd(Bh, P([d0] * 7))
    return A, B, [d0, d0, d0], r == []


def nullspace(vecs, n):
    """Basis of {z in F2^n : <v, z> = 0 for all v in vecs}."""
    piv = {}
    for v in vecs:
        for p, w in piv.items():
            if v >> p & 1: v ^= w
        if v:
            p = v.bit_length() - 1
            for q in list(piv):
                if piv[q] >> p & 1: piv[q] ^= v
            piv[p] = v
    out = []
    for f in range(n):
        if f in piv: continue
        z = 1 << f
        for p, w in piv.items():
            if w >> f & 1: z |= 1 << p
        out.append(z)
    return out

def partC():
    """The paper's proof: every step of the upper bound counted in W_2^perp."""
    print("\n== Part C: l = 1..30, the paper's proof (W_2^perp count) ==")
    classes = {0: [[4, 5, 10, 11], [6, 9, 12], [7, 8]], 1: [[0, 3, 6], [1, 2, 7, 8], [4, 5]]}
    coords = [(0, 0), (0, 7), (0, 9), (0, 10), (1, 4)]
    allok = True
    for l in range(1, 31):
        c = setup(l); x = c['x']; xi = lambda i: mono(i, l)
        H, G, nemb, idx = build(l)
        n = 2 * l * 13
        I = intersection(H, G); dimI = len(I)
        exp5 = 4 if l % 5 == 0 else 0
        Wp = nullspace(H + G, n)
        Wpiv = basis(Wp)
        # (1) W_2^perp = I_2 + Pi, dim Pi = 2l
        ring = [sum(1 << idx(beta, i, j) for j in range(13)) for beta in (0, 1) for i in range(l)]
        ok_split = (all(in_span(Wpiv, v) for v in I + ring) and rank(ring) == 2 * l
                    and rank(I + ring) == dimI + 2 * l == len(Wp))
        # (2) class-constant on every ring
        ok_cc = all(len({z >> idx(beta, i, j) & 1 for j in cl}) == 1
                    for z in Wp for beta in (0, 1) for i in range(l) for cl in classes[beta])
        # (3) K = kernel of reading the 5l positions; dim W^perp <= 5l + dim K; dim K = 4[5|l]
        sel = [1 << idx(beta, i, j) for beta, j in coords for i in range(l)]
        K = list(basis([z for z in nullspace(nullspace(Wp, n) + nullspace(nullspace(sel, n), n), n)]).values())
        K = [z for z in K]
        ok_K = len(Wp) <= 5 * l + len(K) and len(K) == exp5 and all(in_span(Wpiv, z) for z in K)
        # (4)-(6) the chain on a basis of K
        bhat_paper = P([xi(-1), xi(-1) ^ 1, 1, 1])        # y^4 b / (1+y)
        ok_chain = True; lams = []
        for z in K:
            U = P(coeff_poly(z, 0, l, idx, range(13)))
            Vt = coeff_poly(z, 1, l, idx, range(13))
            V = P(Vt[9:13])
            ok = pdeg(U) <= 3 and (not U or U[0] == 0) and all(v == 0 for v in Vt[:9])   # mu1 = mu2 = 0
            ok &= pmul(U, c['bhat'], l) == pmul(V, c['a'], l)                             # U y^4b = V a
            ok &= pmul(U, bhat_paper, l) == pmul(V, c['abar'], l)                         # U bhat = V ahat
            Pp = padd(U, pscale(V, x, l))
            ok &= pdeg(Pp) <= 2 and (not Pp or Pp[0] == 0)                                 # P = y(l0 + l y)
            Pp = Pp + [0] * (3 - len(Pp)); lam0, lam = Pp[1], Pp[2]
            ok &= pmul(c['xpy'], U, l) == pmul(P([lam0, lam]), c['abar'], l)              # (x+y)U = (l0+ly)ahat
            ok &= lam0 == 0 and rx_mul(c['Phi5'], lam, l) == 0
            ok_chain &= ok; lams.append(lam)
        ok_inj = rank(lams) == len(K)
        # conclusion: V + R_x psi = I_2
        J = [[1, 2, 7, 8], [1, 3, 4, 7, 9, 10], [1, 3, 5, 7, 9, 11]]
        Svec = []
        for k in range(3):
            for r in range(l):
                v = 0
                for j in J[k]: v ^= H[r * 13 + j]
                Svec.append(v)
        extra = []
        if exp5:
            t0 = [{1, 2}, {0, 3}, set(), {1, 3}, {0, 2}]; t1 = [{9, 12}, {10, 11}, {10, 12}, {9, 11}, set()]
            for s in range(4):
                z = 0
                for i in range(l):
                    for j in t0[(i - s) % 5]: z |= 1 << idx(0, i, j)
                    for j in t1[(i - s) % 5]: z |= 1 << idx(1, i, j)
                extra.append(z)
        Ipiv = basis(I)
        ok_concl = rank(Svec + extra) == dimI and all(in_span(Ipiv, v) for v in Svec + extra)
        okl = ok_split and ok_cc and ok_K and ok_chain and ok_inj and ok_concl
        allok &= okl
        print(f"l={l:2d}: dim I2={dimI:3d}  dim W2perp={len(Wp):3d}  dim K={len(K)}  "
              + ("ALL PASS" if okl else "FAIL " + str(dict(split=ok_split, cc=ok_cc, K=ok_K, chain=ok_chain,
                                                           inj=ok_inj, concl=ok_concl))))
    check("C   l = 1..30 (the paper's proof): W2perp = I2 + Pi with dim Pi = 2l; W2perp class-constant; "
          "K (zero at half-0 positions 0,7,9,10 and half-1 position 4) has dim 4[5|l] and dim W2perp <= 5l + dim K; "
          "on a basis of K: deg U <= 3, U(x,0) = 0, mu1 = mu2 = 0, U y^4b = V a, U bhat = V ahat, "
          "P = y(l0 + l y), (x+y)U = (l0 + l y) ahat, l0 = 0, Phi5 l = 0; z -> l injective; "
          "V + R_x psi = I2", allok)

def main():
    print("\n== Part B: l = 1..30 ==")
    allok = True
    summary = []
    for l in range(1, 31):
        c = setup(l)
        H, G, nemb, idx = build(l)
        I = intersection(H, G)
        dimI = len(I)
        exp5 = 4 if l % 5 == 0 else 0
        ok_dim = dimI == 3 * l + exp5
        Ipiv = basis(I)
        # S: v_k(r)
        J = [[1, 2, 7, 8], [1, 3, 4, 7, 9, 10], [1, 3, 5, 7, 9, 11]]
        Svec = []
        for k in range(3):
            for r in range(l):
                v = 0
                for j in J[k]: v ^= H[r * 13 + j]
                Svec.append(v)
        ok_S = rank(Svec) == 3 * l and all(in_span(Ipiv, v) for v in Svec)
        fresh0 = 0
        for i in range(l):
            for j in range(7, 13): fresh0 |= 1 << idx(0, i, j)
        fresh_s = 0
        for i in range(l):
            for j in (7, 9, 10): fresh_s |= 1 << idx(0, i, j)
        ok_phiS = rank([v & fresh_s for v in Svec]) == 3 * l       # phi restricted to S is bijective
        # Bell consistency of I_2 on the half-0 fresh pairs
        ok_bell = all(coeff_poly(z, 0, l, idx, [7])[0] == coeff_poly(z, 0, l, idx, [8])[0] and
                      coeff_poly(z, 0, l, idx, [9])[0] == coeff_poly(z, 0, l, idx, [12])[0] and
                      coeff_poly(z, 0, l, idx, [10])[0] == coeff_poly(z, 0, l, idx, [11])[0] for z in I)
        # K = elements of I_2 vanishing at the half-0 fresh positions (kernel of projection)
        cols = [z & fresh0 for z in I]
        kc = kernel(cols, len(I))
        K = []
        for comb in kc:
            s = 0; k = 0
            while comb:
                if comb & 1: s ^= I[k]
                comb >>= 1; k += 1
            K.append(s)
        ok_K = len(K) == dimI - 3 * l and rank(Svec + K) == dimI
        # Kc: solutions of the necessary conditions (i)-(iii)
        nv = 17 * l
        colsc = []
        for k in range(nv):
            A, B, d = unpack(1 << k, l)
            colsc.append(conditions(A, B, d, l, c))
        Kc = kernel(colsc, nv)
        ok_Kc_dim = len(Kc) == exp5
        # K maps into Kc: z = (A, y^6 B + D)
        H7rows = []
        for r in range(l):
            for k in range(7):
                v = 0
                for e, f in [(0, 0), (0, 3), (1, 2), (1, 4)]:
                    v ^= 1 << (0 * 7 * l + ((r + e) % l) * 7 + (k + f) % 7)
                    v ^= 1 << (7 * l + ((r - e) % l) * 7 + (k - f) % 7)
                H7rows.append(v)
        H7piv = basis(H7rows)
        Kvecs = []
        ok_KinKc = True
        for z in K:
            A = P(coeff_poly(z, 0, l, idx, range(7)))
            Bm = P(coeff_poly(z, 1, l, idx, range(6, 13)))
            Df = coeff_poly(z, 1, l, idx, range(6))
            d = [Df[0], Df[1], Df[4]]
            ok_KinKc &= (Df[0] == Df[3] and Df[1] == Df[2] and Df[4] == Df[5])
            # old part pulls back to rowspace(H_7)
            w = 0
            for jj, cc in enumerate(A + [0] * (7 - len(A))):
                for i in range(l):
                    if cc >> i & 1: w |= 1 << (i * 7 + jj)
            for jj, cc in enumerate(Bm + [0] * (7 - len(Bm))):
                for i in range(l):
                    if cc >> i & 1: w |= 1 << (7 * l + i * 7 + jj)
            ok_KinKc &= in_span(H7piv, w)
            ok_KinKc &= conditions(A, Bm, d, l, c) == 0
            vec = 0
            for k, v in enumerate((A + [0] * 7)[:7] + (Bm + [0] * 7)[:7] + d): vec |= v << (l * k)
            Kvecs.append(vec)
        ok_KeqKc = ok_KinKc and rank(Kvecs) == len(K) == len(Kc)
        # the chain on every basis vector of Kc, the map to lambda, and reconstruction
        log = []; lams = []; ok_chain = True; ok_rec = True
        for vec in Kc:
            A, B, d = unpack(vec, l)
            okc, lam = chain(A, B, d, l, c, log)
            ok_chain &= okc
            lams.append(lam)
            A2, B2, d2, divok = reconstruct(lam, l, c)
            ok_rec &= divok and A2 == A and B2 == B and d2 == d
        ok_inj = rank(lams) == len(Kc)
        # Ann(Phi5) in R_x has dimension 4[5|l]
        ann = kernel([rx_mul(c['Phi5'], 1 << i, l) for i in range(l)], l)
        ok_ann = len(ann) == exp5
        # psi for 5 | l: in K, lambda(psi) = (1+x^2) theta
        ok_psi = True
        if l % 5 == 0:
            TAU = {0: {0: [1, 2], 1: [0, 3], 3: [1, 3], 4: [0, 2]},
                   1: {0: [9, 12], 1: [10, 11], 2: [10, 12], 3: [9, 11]}}
            psi = 0
            for beta in (0, 1):
                for t, js in TAU[beta].items():
                    for kk in range(l // 5):
                        for j in js: psi ^= 1 << idx(beta, t + 5 * kk, j)
            ok_psi &= in_span(Ipiv, psi) and (psi & fresh0) == 0
            A = P(coeff_poly(psi, 0, l, idx, range(7)))
            Bm = P(coeff_poly(psi, 1, l, idx, range(6, 13)))
            Df = coeff_poly(psi, 1, l, idx, range(6))
            okc, lam = chain(A, Bm, [Df[0], Df[1], Df[4]], l, c, log)
            theta = 0
            for kk in range(l // 5): theta ^= 1 << (5 * kk)
            ok_psi &= okc and lam == rx_mul(1 ^ mono(2, l), theta, l)
        row = dict(l=l, dimI=dimI, dimK=len(K), dimKc=len(Kc), ok=all([ok_dim, ok_S, ok_phiS, ok_bell, ok_K,
                   ok_Kc_dim, ok_KeqKc, ok_chain, ok_rec, ok_inj, ok_ann, ok_psi]))
        allok &= row['ok']
        flags = dict(dim=ok_dim, S=ok_S, phiS=ok_phiS, bell=ok_bell, I_eq_SplusK=ok_K, Kc_dim=ok_Kc_dim,
                     K_eq_Kc=ok_KeqKc, chain=ok_chain, reconstruct=ok_rec, lambda_injective=ok_inj,
                     annPhi5=ok_ann, psi=ok_psi)
        print(f"l={l:2d}: dim I2={dimI:3d} (3l+4[5|l]={3*l+exp5:3d})  dim K={len(K)}  dim Kc={len(Kc)}  "
              + ("ALL PASS" if row['ok'] else "FAIL " + str([k for k, v in flags.items() if not v]) + str(log[:5])))
        summary.append(row)
    check("B   l = 1..30: dim I2 = 3l+4[5|l]; S in I2, dim 3l, phi|S bijective; I2 Bell-consistent on half 0; "
          "I2 = S + K directly; Kc (conditions (i)-(iii)) = K, dim 4[5|l]; every chain step on a basis of Kc; "
          "z -> lambda injective with reconstruction; Phi5 lambda = 0; dim Ann(Phi5) = 4[5|l]; "
          "psi in K with lambda(psi) = (1+x^2) theta", allok)
    partC()
    nfail = sum(1 for _, ok in results if not ok)
    print(f"\nRESULT: {len(results) - nfail} PASS, {nfail} FAIL")
    _rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else 0.0
    print("peak RSS (MB): %.1f" % _rss)
    return nfail

if __name__ == "__main__":
    sys.exit(1 if main() else 0)
