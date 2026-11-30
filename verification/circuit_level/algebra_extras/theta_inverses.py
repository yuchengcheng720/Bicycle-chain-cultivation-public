"""Theta inverses in R = F2[y]/(y^m-1) for m = 7 and m = 13.

mu = 1+y^3 and nu = y^2+y^4 are read from bc_code.A_MONOMIALS (the check window of
a = 1 + y^3 + x y^2 + x y^4), and theta = mu*mu_bar + nu*nu_bar. The script searches
all supports of weight <= 8 for solutions u of theta*u = 1+sigma
(sigma = 1+y+...+y^(m-1)), reports the minimum weight and the number of solutions,
verifies the paper's theta^+ = y^2+y^5 (m = 7) and
theta^+ = y^2+y^3+y^4+y^6+y^7+y^9+y^10+y^11 (m = 13) among them, and prints the
products.

Exactness note: theta and theta^+ are both even-weight, hence zero divisors in R,
so theta*theta^+ = 1 is impossible in R itself; the exact identity is
theta*theta^+ = 1+sigma, i.e. theta*theta^+ = 1 in R/(sigma) (the K component of
the CRT split R = F2 (+) K). The even parity of theta*(anything) is the F2
component and cannot be 1.
"""
import sys
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BC_ALG = ROOT / "bc_algebra"
if str(BC_ALG) not in sys.path:
    sys.path.insert(0, str(BC_ALG))
import bc_code as bc  # noqa: E402


def mulm(a, b, m):                            # multiply in F2[y]/(y^m-1), bit j = y^j
    r = 0
    for j in range(m):
        if b >> j & 1:
            r ^= ((a << j) & ((1 << m) - 1)) | (a >> (m - j))
    return r


def conj(a, m):                               # reciprocal y -> y^-1
    return sum(1 << ((m - j) % m) for j in range(m) if a >> j & 1)


def pstr(a, m):
    return " + ".join(f"y^{j}" for j in range(m) if a >> j & 1) or "0"


MU_NU = {}
for m in (7, 13):
    mu = sum(1 << (f % m) for e, f in bc.A_MONOMIALS if e == 0)
    nu = sum(1 << (f % m) for e, f in bc.A_MONOMIALS if e == 1)
    MU_NU[m] = (mu, nu)

CLAIMED = {7: (1 << 2) | (1 << 5),
           13: (1 << 2) | (1 << 3) | (1 << 4) | (1 << 6) | (1 << 7) | (1 << 9) | (1 << 10) | (1 << 11)}

for m in (7, 13):
    mu, nu = MU_NU[m]
    mub, nub = conj(mu, m), conj(nu, m)
    sigma = (1 << m) - 1
    theta = mulm(mu, mub, m) ^ mulm(nu, nub, m)
    print(f"m = {m}: mu = {pstr(mu, m)}, nu = {pstr(nu, m)}, "
          f"mu*mu_bar = {pstr(mulm(mu, mub, m), m)}, nu*nu_bar = {pstr(mulm(nu, nub, m), m)}")
    print(f"  theta = mu*mu_bar + nu*nu_bar = {pstr(theta, m)} (weight {bin(theta).count('1')}, even: "
          f"{bin(theta).count('1') % 2 == 0})")

    sols = []
    per_weight = {}
    for w in range(1, 9):
        n_w = 0
        for supp in combinations(range(m), w):
            u = sum(1 << j for j in supp)
            if mulm(theta, u, m) == 1 ^ sigma:
                sols.append(u)
                n_w += 1
        if n_w:
            per_weight[w] = n_w
    wmin = min(per_weight)
    print(f"  solutions of theta*u = 1+sigma, weight <= 8: {len(sols)}; per weight: {per_weight}")

    tp = CLAIMED[m]
    assert tp in sols, "claimed theta^+ is not a solution"
    prod = mulm(theta, tp, m)
    print(f"  theta^+ = {pstr(tp, m)} (weight {bin(tp).count('1')}; minimal solution weight is {wmin})")
    print(f"  theta * theta^+ = {pstr(prod, m)} = 1 + sigma: {prod == 1 ^ sigma}")
    assert prod == 1 ^ sigma
    assert mulm(theta, sigma, m) == 0 and mulm(tp, sigma, m) == 0   # sigma annihilates both
    print(f"  note: theta*theta^+ != 1 in R (both even-weight zero divisors); the identity is in R/(sigma)")
    print()

print("PASS m=7: theta^+ = y^2 + y^5; m=13: theta^+ = y^2 + y^3 + y^4 + y^6 + y^7 + y^9 + y^10 + y^11; "
      "theta*theta^+ = 1+sigma in both cases")
