"""Machine check of a kernel identity over F8[x]/(x^l - 1) for the first switch (Steane blocks
to BC(l,7)), from an algebraic treatment of the first-switch harmful errors in a sector
decomposition. The paper's proof of Theorem 3 (App. C.2) argues through the syndromes of
Lemma 9 and does not use this identity; the check is a supplementary algebraic fact.

Parametrizing the kernel via the invertibility of alpha*x + beta in F8[x]/(x^l - 1) fails when
7 | l (Freshman's dream (x+1)^l = x^l - 1 is false in char 2, and beta/alpha in F8^x has order 7,
so alpha*x+beta shares a root with x^l - 1 exactly when 7 | l).  The identity checked here uses
instead:

  A := alpha + beta x^-1, B := c(1+x);  gcd(alpha*x + beta, 1+x) = 1 over F8[x]
  (roots beta/alpha and 1 differ since alpha != beta), so r'A + s'B = 1 for some r', s',
  and every kernel element of (f0,f1) -> f0*A + f1*B equals (u*B, u*A) with u := r'f1 + s'f0.

Equivalently:  ker(phi) = im(psi),  phi(f0,f1) = f0 A + f1 B,  psi(u) = (u B, u A),
as GF(2)-linear maps on F8[x]/(x^l-1) x F8[x]/(x^l-1) -> F8[x]/(x^l-1).
This script verifies, for l = 1..8 and l = 14 (the 7 | l case):
  CHECK-1  alpha, beta, c nonzero and alpha + beta != 0 (= g(zeta^-1))
  CHECK-2  gcd(alpha*x+beta, 1+x) = 1 over F8[x]  (Euclid; also for the mirror polynomial
           x*alpha + beta)
  CHECK-3  phi . psi = 0  (im(psi) subseteq ker(phi))
  CHECK-4  dim ker(phi) == dim im(psi) over GF(2), hence ker(phi) = im(psi)
  CHECK-5  g(zeta1) = 0 and g(zeta1^-1) != 0 (sector bookkeeping of fact (2))
"""
from __future__ import annotations

import sys

# ---- GF(8) = F2[zeta]/(zeta^3 + zeta + 1); elements as 3-bit ints (bit b = coeff of zeta^b) --

POLY = 0b1011  # zeta^3 + zeta + 1


def gmul(a: int, b: int) -> int:
    r = 0
    for _ in range(3):
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a & 0b1000:
            a ^= POLY
    return r & 0b111


def gpow(a: int, k: int) -> int:
    r = 1
    for _ in range(k):
        r = gmul(r, a)
    return r


ZETA = 0b010  # generator; order 7 (primitive polynomial above)
assert gpow(ZETA, 7) == 1 and all(gpow(ZETA, k) != 1 for k in range(1, 7))

# zeta^k table (k mod 7)
ZP = [gpow(ZETA, k) for k in range(7)]

# ---- step-1 constants (paper fact (2)): zeta = zeta_1 root of h1 = 1+y+y^3 ------------------
# a(x, zeta) = c(1+x), c = 1 + zeta^3;  b(x, zeta) = alpha + beta x^-1,
# alpha = 1 + zeta^-3, beta = zeta^-2 + zeta^-4.
C = 1 ^ ZP[3]
ALPHA = 1 ^ ZP[7 - 3]
BETA = ZP[7 - 2] ^ ZP[7 - 4]
# g(y) = 1 + y^2 + y^3 + y^4 = (1+y) h1
G_AT_ZETA = 1 ^ ZP[2] ^ ZP[3] ^ ZP[4]
G_AT_ZETA_INV = 1 ^ ZP[7 - 2] ^ ZP[7 - 3] ^ ZP[7 - 4]


def poly_mul_mod(f: list[int], g: list[int], l: int) -> list[int]:
    """Cyclic convolution in F8[x]/(x^l - 1)."""
    out = [0] * l
    for i, fi in enumerate(f):
        if fi == 0:
            continue
        for j, gj in enumerate(g):
            if gj == 0:
                continue
            out[(i + j) % l] ^= gmul(fi, gj)
    return out


def poly_add(f: list[int], g: list[int]) -> list[int]:
    return [a ^ b for a, b in zip(f, g)]


def poly_bezout_gcd(p: list[int], q: list[int]) -> list[int]:
    """Monic gcd over F8[x] (lists of F8 coeffs, index = degree)."""
    def trim(f):
        while f and f[-1] == 0:
            f = f[:-1]
        return f

    def monic(f):
        f = trim(f)
        if not f:
            return f
        inv = 1
        # inverse of leading coeff in GF(8): leading is ZP[k] -> inverse ZP[(7-k)%7]
        for k in range(7):
            if f[-1] == ZP[k]:
                inv = ZP[(7 - k) % 7]
                break
        return [gmul(c, inv) for c in f]

    p, q = monic(p), monic(q)
    while q:
        # p = m*q + r, m found by cancellation
        m = [0] * max(1, len(p) - len(q) + 1)
        while True:
            p = trim(p)
            if len(p) < len(q) or not p:
                break
            shift = len(p) - len(q)
            # cancel leading term
            lead = p[-1]
            for k in range(7):
                if lead == ZP[k]:
                    factor = ZP[(7 - k) % 7]
                    break
            m[shift] ^= factor
            p = poly_add(p, [0] * shift + [gmul(factor, c) for c in q])
        p, q = q, monic(p)
    return monic(p)


# ---- GF(2) matrix machinery: F8 element -> 3 bits; poly of length l -> 3l bits --------------

def poly_to_bits(f: list[int]) -> int:
    r = 0
    for j, c in enumerate(f):
        for b in range(3):
            if (c >> b) & 1:
                r |= 1 << (3 * j + b)
    return r


def bits_to_poly(r: int, l: int) -> list[int]:
    f = []
    for j in range(l):
        c = 0
        for b in range(3):
            if (r >> (3 * j + b)) & 1:
                c |= 1 << b
        f.append(c)
    return f


def gf2_rank(rows: list[int]) -> int:
    basis: list[int] = []
    for r in rows:
        cur = r
        for b in basis:
            if (cur >> (b.bit_length() - 1)) & 1:
                cur ^= b
        if cur:
            p = cur.bit_length() - 1
            for idx, b in enumerate(basis):
                if (b >> p) & 1:
                    basis[idx] ^= cur
            basis.append(cur)
    return len(basis)


def build_phi_psi(l: int):
    """phi: (f0,f1) -> f0*A + f1*B ; psi: u -> (u*B, u*A).  GF(2) columns as int rows."""
    A = [0] * l
    A[0] = ALPHA
    A[l - 1] ^= BETA  # x^-1 = x^(l-1)
    B = [0] * l
    B[0] = C
    B[1 % l] ^= C
    n = 3 * l

    phi_cols: list[int] = []  # bitmasks over 3l output bits, one per input basis vector
    for half in (0, 1):
        for idx in range(n):
            e = 1 << idx
            f0, f1 = (e, 0) if half == 0 else (0, e)
            out = poly_add(poly_mul_mod(bits_to_poly(f0, l), A, l),
                           poly_mul_mod(bits_to_poly(f1, l), B, l))
            phi_cols.append(poly_to_bits(out))
    psi_cols: list[int] = []
    for idx in range(n):
        e = 1 << idx
        u = bits_to_poly(e, l)
        # pack f0 = u*B in the HIGH n bits, f1 = u*A in the LOW n bits
        out = (poly_to_bits(poly_mul_mod(u, B, l)) << n) | poly_to_bits(poly_mul_mod(u, A, l))
        psi_cols.append(out)
    return phi_cols, psi_cols, n, A, B


def check_l(l: int) -> bool:
    print(f"\n=== l = {l} {'(7 | l)' if l % 7 == 0 else ''} ===")
    phi_cols, psi_cols, n, A, B = build_phi_psi(l)
    # CHECK-3: phi . psi = 0 -> image of psi subset of kernel of phi
    ok3 = True
    for col in psi_cols:
        f0 = col >> n          # u*B
        f1 = col & ((1 << n) - 1)  # u*A
        out = poly_add(poly_mul_mod(bits_to_poly(f0, l), A, l),
                       poly_mul_mod(bits_to_poly(f1, l), B, l))
        if poly_to_bits(out) != 0:
            ok3 = False
            break
    print(f"CHECK-3  phi(psi(u)) = 0 for all basis u (im psi subseteq ker phi): {ok3}")
    # CHECK-4: dim ker phi == dim im psi  (=> equality by CHECK-3)
    # rank phi from its columns
    rank_phi = gf2_rank(phi_cols)
    rank_psi = gf2_rank(psi_cols)
    dim_ker = 2 * n - rank_phi
    print(f"CHECK-4  dim ker(phi) = {2*n} - {rank_phi} = {dim_ker};  dim im(psi) = rank = {rank_psi};"
          f"  equal: {dim_ker == rank_psi}")
    return ok3 and dim_ker == rank_psi


def main() -> int:
    print("verify_step1_kernel.py — first-switch kernel identity over F8[x]/(x^l-1) (Bezout form)")
    print(f"zeta = {ZETA:03b} (order 7);  c = 1+zeta^3 = {C:03b};  alpha = 1+zeta^-3 = {ALPHA:03b};"
          f"  beta = zeta^-2+zeta^-4 = {BETA:03b}")
    ok1 = all(v != 0 for v in (C, ALPHA, BETA)) and (ALPHA ^ BETA) != 0
    print(f"CHECK-1  c, alpha, beta nonzero and alpha+beta = g(zeta^-1) = "
          f"{ALPHA ^ BETA:03b} != 0: {ok1}")
    ok5 = (G_AT_ZETA == 0) and (G_AT_ZETA_INV != 0)
    print(f"CHECK-5  g(zeta) = {G_AT_ZETA:03b} = 0 and g(zeta^-1) = {G_AT_ZETA_INV:03b} != 0: {ok5}")
    # CHECK-2: gcds over F8[x]
    gx = poly_bezout_gcd([BETA, ALPHA], [1, 1])            # alpha*x + beta  vs  1 + x
    gxA = poly_bezout_gcd([ALPHA, BETA], [1, 1])           # beta*x + alpha (= x*A) vs 1+x
    ok2 = gx == [1] and gxA == [1]
    print(f"CHECK-2  gcd(alpha*x+beta, 1+x) = {gx} and gcd(x*A, 1+x) = {gxA}: both unit -> {ok2}")
    all_ok = ok1 and ok2 and ok5
    for l in [1, 2, 3, 4, 5, 6, 7, 8, 14]:
        all_ok &= check_l(l)
    print(f"\nALL CHECKS PASS: {all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
