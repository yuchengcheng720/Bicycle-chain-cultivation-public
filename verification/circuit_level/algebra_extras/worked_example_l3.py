"""Worked example of the paper's algebra appendix: l = 3, m = 7, h = (1,1,0).

Notation as in the paper: R_m = F2[y]/(y^m - 1), f* the reciprocal f(y^-1),
a = 1 + y^3 + x y^2 + x y^4 = a_0 + x a_1 with a_0 = 1+y^3 and a_1 = y^2+y^4
(read from bc_code.A_MONOMIALS), Sigma = 1 + y + ... + y^(m-1), and
theta = a_0 a_0* + a_1 a_1* = y^2+y^3+y^4+y^5 = y^-3 (1+y)(1+y^5).

The check row gamma_i has entries a_1* on ring (1,i-1), a_0 on ring (0,i), a_0* on
ring (1,i) and a_1 on ring (0,i+1); iota_3 is the 6x3 matrix (gamma_0 gamma_1 gamma_2)
with rows ordered (0,0),(1,0),(0,1),(1,1),(0,2),(1,2). For h = (1,1,0) the support
c = gamma_0 + gamma_1 has, on the two rings of interface 1,
    c_(0,1) = a_1 + a_0   = 1 + y^2 + y^3 + y^4,
    c_(1,0) = a_0* + a_1* = 1 + y^3 + y^4 + y^5,
and the read-back products are
    a_0* c_(0,1) = y + y^2 + y^3 + y^6,
    a_1  c_(1,0) = y + y^4 + y^5 + y^6,
whose sum is y^2 + y^3 + y^4 + y^5 = theta = theta h_1: the two rings of interface 1
alone give back h_1 = 1 (or h_1 + Sigma, which gives the same support because
Sigma gamma_i = 0).

The script recomputes every displayed polynomial with bit-level arithmetic, checks
the gamma_i against the rows of bc_code.check_matrix(3, 7), applies the paper's
iota_3^+ = theta^+ (...) with theta^+ = y^2+y^5 (so iota_3^+ iota_3 h = (1+Sigma) h),
and asserts each identity.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BC_ALG = ROOT / "bc_algebra"
if str(BC_ALG) not in sys.path:
    sys.path.insert(0, str(BC_ALG))
import bc_code as bc  # noqa: E402

L, M = 3, 7
FULL = (1 << M) - 1


def mulm(a, b):                                # multiply in F2[y]/(y^7-1), bit j = y^j
    r = 0
    for j in range(M):
        if b >> j & 1:
            r ^= ((a << j) & FULL) | (a >> (M - j))
    return r


def conj(a):                                   # reciprocal f* = f(y^-1)
    return sum(1 << ((M - j) % M) for j in range(M) if a >> j & 1)


def poly(*exps):
    return sum(1 << (e % M) for e in exps)


def pstr(a):
    return " + ".join(f"y^{j}" for j in range(M) if a >> j & 1) or "0"


def supp(a):
    return sorted(j for j in range(M) if a >> j & 1)


# ---- ring polynomials
a0 = sum(1 << (f % M) for e, f in bc.A_MONOMIALS if e == 0)
a1 = sum(1 << (f % M) for e, f in bc.A_MONOMIALS if e == 1)
assert (a0, a1) == (poly(0, 3), poly(2, 4))    # a_0 = 1+y^3, a_1 = y^2+y^4
a0s, a1s = conj(a0), conj(a1)
assert a0s == poly(0, 4)                       # a_0* = 1+y^4 (as displayed)
sigma = FULL
theta = mulm(a0, a0s) ^ mulm(a1, a1s)
assert theta == poly(2, 3, 4, 5)
assert mulm(poly(3), theta) == mulm(poly(0, 1), poly(0, 5))      # y^3 theta = (1+y)(1+y^5)
theta_plus = poly(2, 5)
assert mulm(theta, theta_plus) == 1 ^ sigma                      # theta theta^+ = 1 + Sigma
print(f"a_0 = {pstr(a0)}, a_1 = {pstr(a1)}, a_0* = {pstr(a0s)}, a_1* = {pstr(a1s)}")
print(f"theta = a_0 a_0* + a_1 a_1* = {pstr(theta)}, theta^+ = {pstr(theta_plus)}")

# ---- iota_3: rows (0,0),(1,0),(0,1),(1,1),(0,2),(1,2); columns gamma_0, gamma_1, gamma_2
ROWS = [(beta, i) for i in range(L) for beta in range(2)]


def gamma(i):
    g = {r: 0 for r in ROWS}
    g[(1, (i - 1) % L)] ^= a1s
    g[(0, i)] ^= a0
    g[(1, i)] ^= a0s
    g[(0, (i + 1) % L)] ^= a1
    return g


iota = [[gamma(i)[r] for i in range(L)] for r in ROWS]
assert iota == [[a0, 0, a1], [a0s, a1s, 0], [a1, a0, 0],
                [0, a0s, a1s], [0, a1, a0], [a1s, 0, a0s]]          # the displayed matrix

# gamma_i is check row (i0 = i, j0 = 0) of H = [A | A^T] for BC(3, 7)
H = bc.check_matrix(L, M)
for i in range(L):
    row = H[i * M]
    for (beta, k), f in gamma(i).items():
        ring_bits = row[bc.qidx(beta, k, 0, L, M):bc.qidx(beta, k, 0, L, M) + M]
        assert supp(f) == [j for j in range(M) if ring_bits[j]], (i, beta, k)


def apply_iota(h):
    return {r: mulm(iota[n][0], h[0]) ^ mulm(iota[n][1], h[1]) ^ mulm(iota[n][2], h[2])
            for n, r in enumerate(ROWS)}


def apply_iota_plus(c):
    # (iota^+ c)_i = theta^+ (a_0* c_(0,i) + a_1 c_(1,i-1))
    return [mulm(theta_plus, mulm(a0s, c[(0, i)]) ^ mulm(a1, c[(1, (i - 1) % L)]))
            for i in range(L)]


# ---- the example h = (1,1,0)
h = [1, 1, 0]
c = apply_iota(h)
assert c == {r: gamma(0)[r] ^ gamma(1)[r] for r in ROWS}         # c = gamma_0 + gamma_1
c01, c10 = c[(0, 1)], c[(1, 0)]
print(f"c_(0,1) = a_1 + a_0 = {pstr(c01)}")
print(f"c_(1,0) = a_0* + a_1* = {pstr(c10)}")
assert c01 == a1 ^ a0 == poly(0, 2, 3, 4)
assert c10 == a0s ^ a1s == poly(0, 3, 4, 5)
assert supp(c01) == list(bc.STEANE_SUPPORT)                       # g = a(1, y), support {0,2,3,4}

p0 = mulm(a0s, c01)
p1 = mulm(a1, c10)
print(f"a_0* c_(0,1) = {pstr(p0)}")
print(f"a_1 c_(1,0) = {pstr(p1)}")
assert p0 == poly(1, 2, 3, 6)
assert p1 == poly(1, 4, 5, 6)
print(f"sum = {pstr(p0 ^ p1)} = theta = theta h_1: {p0 ^ p1 == mulm(theta, h[1])}")
assert p0 ^ p1 == theta == mulm(theta, h[1])                     # interface 1 alone gives h_1

# read-back of every coefficient: a_0* c_(0,i) + a_1 c_(1,i-1) = theta h_i, and
# iota^+ iota h = (1+Sigma) h, i.e. h_1 = 1 comes back as 1 + Sigma = h_1 + Sigma
for i in range(L):
    assert mulm(a0s, c[(0, i)]) ^ mulm(a1, c[(1, (i - 1) % L)]) == mulm(theta, h[i]), i
hb = apply_iota_plus(c)
assert hb == [mulm(1 ^ sigma, x) for x in h] == [1 ^ sigma, 1 ^ sigma, 0]
assert apply_iota(hb) == c                                       # h_1 + Sigma: same support
assert all(mulm(sigma, f) == 0 for f in (a0, a1, a0s, a1s))      # Sigma gamma_i = 0
print("iota^+ c = (1+Sigma) h; iota(iota^+ c) = c")
print("PASS c_(0,1) = 1+y^2+y^3+y^4, c_(1,0) = 1+y^3+y^4+y^5, "
      "a_0* c_(0,1) + a_1 c_(1,0) = y^2+y^3+y^4+y^5 = theta h_1")
