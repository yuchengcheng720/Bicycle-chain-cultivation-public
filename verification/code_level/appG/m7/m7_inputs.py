"""Finite inputs for the m = 7 generalisation (paper App. G.4, "The case m = 7"):
(1) the all-ring-flat logical u of BC(l,7) (exactly 1 bit per ring, H u = 0, pi(u) all ones), l = 3..8; a backtracking search produces one explicit solution and verifies H u = 0 row by row;
(2) the gcd of alpha = 1+y^3, beta = y^2+y^4, N = alpha*alpha-bar + beta*beta-bar with y^m - 1 (m = 7, 13), confirming that alpha, beta, N are nonzero on every nontrivial component.
Usage: python m7_inputs.py; writes out/m7_inputs.json (refuses if the file already exists)."""
import sys, json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "bc_algebra"))
import bc_code as bc
out = HERE / "out" / "m7_inputs.json"
if out.exists(): sys.exit(f"exists: {out}")

def flat_logical(l, m):
    rows = bc.check_terms(l, m)
    order = [(b, i) for i in range(l) for b in (0, 1)]          # a0 b0 a1 b1 ...
    pos = {r: k for k, r in enumerate(order)}
    ring_of = lambda x: (x // (l * m), (x % (l * m)) // m)
    # each check is verified at the last ring it assigns
    last = {}
    for t in rows:
        k = max(pos[ring_of(x)] for x in t); last.setdefault(k, []).append(t)
    val = {}
    def ok(k):
        for t in last.get(k, []):
            s = 0
            for x in t:
                b, i = ring_of(x); s ^= (x % m == val[(b, i)])
            if s: return False
        return True
    def rec(k):
        if k == len(order): return True
        for j in range(m):
            val[order[k]] = j
            if ok(k) and rec(k + 1): return True
        del val[order[k]]; return False
    if not rec(0): return None
    u = np.zeros(2 * l * m, np.uint8)
    for (b, i), j in val.items(): u[bc.qidx(b, i, j, l, m)] = 1
    assert not (bc.check_matrix(l, m).astype(int) @ u % 2).any()
    return {("a" if b == 0 else "b") + str(i): j for (b, i), j in sorted(val.items())}

def pmul(a, b):
    r = 0
    while b:
        if b & 1: r ^= a
        a <<= 1; b >>= 1
    return r
def pmod(a, b):
    while a.bit_length() >= b.bit_length(): a ^= b << (a.bit_length() - b.bit_length())
    return a
def pgcd(a, b):
    while b: a, b = b, pmod(a, b)
    return a
def poly(m, exps):   # polynomial with exponents taken mod m (element of R, stored bitwise)
    r = 0
    for e in exps: r ^= 1 << (e % m)
    return r

res = {"script": "m7/m7_inputs.py", "flat_u": {}, "gcd": {}}
for l in range(3, 9):
    u = flat_logical(l, 7); res["flat_u"][f"BC({l},7)"] = u; print(l, u, flush=True)
for m in (7, 13):
    ym = (1 << m) | 1
    al, be = poly(m, [0, 3]), poly(m, [2, 4])
    alb, beb = poly(m, [0, -3]), poly(m, [-2, -4])
    def rmul(a, b):
        p = pmul(a, b); r = 0
        for e in range(p.bit_length()):
            if p >> e & 1: r ^= 1 << (e % m)
        return r
    N = rmul(al, alb) ^ rmul(be, beb)
    res["gcd"][str(m)] = {k: bin(pgcd(ym, v)) for k, v in (("alpha", al), ("beta", be), ("N", N))}
print(res["gcd"])
assert all(v == "0b11" for d in res["gcd"].values() for v in d.values())   # gcd = 1+y: vanishes only on the trivial component
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
