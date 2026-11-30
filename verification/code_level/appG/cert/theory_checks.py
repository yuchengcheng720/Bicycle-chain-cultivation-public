"""Numerical checks of the algebraic facts used in the proof of Theorem 8 (switching distance
of the batched switch for m = 13, App. G.3), plus supplementary computations that the paper's
proof does not use. The script records values; tests/test_code_level.py compares the output
with the shipped out/theory_checks.json.

Notation of the script and of App. G (paper notation on the right):
  K, ev(a)        R_ev, the even part of R_13 (a field of 4096 elements with identity 1 + Sigma);
                  ev(a) = (1 + Sigma) a, the even part of a
  zeta^k = z(k)   y^k (1 + Sigma), the translates of the identity; mu = {zeta^k}
  [x]             the class of x in K*/mu: [x] = [x'] iff x and x' have the same gaps (x ~ x');
                  classes are recorded as multiples of B1 := [1 + y] (mod 63, the order of B1)
  al, be, alb, beb   a_0, a_1, a_0^*, a_1^* (read from bc_algebra.bc_code.check_terms and
                  asserted equal to 1 + y^3, y^2 + y^4, 1 + y^-3, y^-2 + y^-4)
  N               theta = a_0 a_0^* + a_1 a_1^*
  rho, tau        rho_0 = a_1 a_0^-1 and rho_1 = a_0^* (a_1^*)^-1 of the proof of Lemma 16
  rings(x', x)    the two rings of interface i, c_(0,i) = x' a_1 + x a_0 and
                  c_(1,i-1) = x' a_0^* + x a_1^*, with x' = h_{i-1}, x = h_i

Checks used in the proof of Theorem 8:
 cls      Lemma 15(ii): [a_0] - [a_1] = D = 14 has order 9 in Z/63, so a_0^n ~ a_1^n only for 9 | n,
          in particular not for n = 1..4; rho_0 rho_1 = zeta^3, the relation rho_1 = y^3 a_0 a_1^-1
          used in the proof of Lemma 16(i). [theta] = 9 is recorded as a supporting detail.
 ell3     Lemma 16(iv): for each (psi_1, psi_2) in {rho_0, rho_1}^2 and h = (1 + Sigma, psi_1,
          psi_1 psi_2) on BC(3,13), the classes of the four occupied rings; at least three are
          distinct (the table in the proof of Lemma 16)
 u        the weight-10 vector u of App. G.3 lies in C_5 of BC(5,13): H u = 0, one qubit on each ring
Supplementary (not used in the paper's proof):
 bnd      minimum total weight of the two rings of an end interface (one nonzero coefficient f),
          by number of odd rings (each ring weight minimised over the parity choice)
 seg      single runs of L = 1..7 nonzero coefficients, ring operators added freely: minimum
          weight with an odd ring, and with odd parity on one of the two alternating ring chains
 iso      interface costs with one coefficient fixed at a_0 theta^-1 or a_1^* theta^-1
          (classes 7 and 56)
 close    ring weights of the closing interface of wrap-around runs for l = 5, 6
 witness  a weight-10 vector of C_l with nonzero ring parities for l = 3..12 (an upper bound
          d(l,13) <= 10 for these l)
 cyc      minimum weight with an odd ring when all coefficients are nonzero, l = 3..10
Usage: python theory_checks.py; writes out/theory_checks.json (refuses if the file already exists).
Runtime about 5 min."""
import sys, json, time, functools
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")   # Windows pipes default to the ANSI code page
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "bc_algebra"))
import bc_code as bc
out = HERE / "out" / "theory_checks.json"
if out.exists(): sys.exit(f"exists: {out}")
m = 13; FULL = (1 << m) - 1; t0 = time.time()
def poly(exps):
    a = 0
    for e in exps: a ^= 1 << (e % m)
    return a
def mulc(a, b):
    r = 0
    for j in range(m):
        if b >> j & 1: r ^= ((a << j) | (a >> (m - j))) & FULL
    return r
pc = lambda v: bin(v).count("1")
exps = lambda v: [j for j in range(m) if v >> j & 1]
ev = lambda a: a if pc(a) % 2 == 0 else a ^ FULL          # even-weight representative of an element of K
kmul = lambda a, b: ev(mulc(a, b)); one = ev(1)
def kpow(a, n):
    r = one
    while n:
        if n & 1: r = kmul(r, a)
        a = kmul(a, a); n >>= 1
    return r
kinv = lambda a: kpow(a, 4094); kdiv = lambda a, b: kmul(a, kinv(b))
z = lambda k: ev(1 << (k % m))
# coefficients are read from bc_algebra.bc_code.check_terms (not transcribed by hand)
L0 = 5; row = bc.check_terms(L0, m)[0]; gco = {}
for x in row:
    b, rest = divmod(x, L0 * m); i, j = divmod(rest, m); gco.setdefault((b, i), []).append(j)
al, be, alb, beb = poly(gco[(0, 0)]), poly(gco[(0, 1)]), poly(gco[(1, 0)]), poly(gco[(1, L0 - 1)])
assert al == poly([0, 3]) and be == poly([2, 4]) and alb == poly([0, -3]) and beb == poly([-2, -4])
A_, B_, Ab, Bb = ev(al), ev(be), ev(alb), ev(beb)
N = ev(mulc(al, alb) ^ mulc(be, beb))
# discrete log -> class
g = next(ev(c) for c in range(2, 1 << m) if ev(c) and all(kpow(ev(c), 4095 // p) != one for p in (3, 5, 7, 13)))
log = {}; x = one
for k in range(4095): log[x] = k; x = kmul(x, g)
cl = lambda a: log[ev(a)] % 315
B1 = cl(poly([0, 1]))
def inB(c):
    for k in range(63):
        if k * B1 % 315 == c: return k
    return None
cname = lambda v: "0" if v == 0 else (str(inB(cl(v))) if inB(cl(v)) is not None else f"c{cl(v)}")
rho, tau = kdiv(B_, A_), kdiv(Ab, Bb)
R = {}
ordB1 = next(k for k in range(1, 316) if k * B1 % 315 == 0)
R["cls"] = dict(alpha=inB(cl(A_)), beta=inB(cl(B_)), N=inB(cl(N)), N_poly=exps(N), ord_B1=ordB1,
                D=(inB(cl(A_)) - inB(cl(B_))) % 63, ord_D=63 // np.gcd(63, 14), rho_tau_is_zeta3=kmul(rho, tau) == z(3),
                rho=inB(cl(rho)), tau=inB(cl(tau)))
def rings(xp, x): return kmul(xp, B_) ^ kmul(x, A_), kmul(xp, Ab) ^ kmul(x, Bb)
def cost(xp, x):
    A, B = rings(xp, x); wa, wb = pc(A), pc(B)
    return min(wa, 13 - wa) + min(wb, 13 - wb)
def pcost(wA, wB, pa, pb): return (13 - wA if pa else wA) + (13 - wB if pb else wB)
# bnd
bnd = {}
for nm, (c1, c2) in {"left(f·α, f·β̄)": (al, beb), "right(f·β, f·ᾱ)": (be, alb)}.items():
    best = {}
    for f in range(1, 1 << m):
        f = ev(f)
        if not f: continue
        wA, wB = pc(mulc(f, c1)), pc(mulc(f, c2))
        for pa in (0, 1):
            for pb in (0, 1):
                k = pa + pb; best[k] = min(best.get(k, 99), pcost(wA, wB, pa, pb))
    bnd[nm] = {f"odd={k}": v for k, v in sorted(best.items())}
R["bnd"] = bnd
# seg / cyc: 4096-state transition matrices
E = np.array([f for f in range(1 << m) if pc(f) % 2 == 0]); S = len(E)
pcv = np.array([pc(v) for v in range(1 << m)], np.int32)
tab = lambda c: np.array([mulc(int(f), c) for f in E])
fb, fa, fab, fbb = tab(be), tab(al), tab(alb), tab(beb)
wa = pcv[fb[:, None] ^ fa[None, :]]; wb = pcv[fab[:, None] ^ fbb[None, :]]
W = {(pa, pb): ((13 - wa) if pa else wa) + ((13 - wb) if pb else wb) for pa in (0, 1) for pb in (0, 1)}
INF = 10 ** 6; nz = np.arange(S) != 0
seg = {}
for L in range(1, 8):
    # state: (chain parities q0,q1, any odd ring present). Interfaces j=0..L: ring a goes to chain j%2, ring b to chain (j+1)%2
    V = {}
    def push(D, key, vec):
        D[key] = np.minimum(D.get(key, np.full(S, INF)), vec)
    for (pa, pb), M in W.items():
        q = [0, 0]; q[0] ^= pa; q[1] ^= pb
        push(V, (q[0], q[1], int(pa or pb)), np.where(nz, M[0], INF))
    for j in range(1, L):
        NV = {}
        for (q0, q1, h), v in V.items():
            for (pa, pb), M in W.items():
                q = [q0, q1]; q[j % 2] ^= pa; q[(j + 1) % 2] ^= pb
                push(NV, (q[0], q[1], int(h or pa or pb)), np.where(nz, (v[:, None] + M).min(0), INF))
        V = NV
    res = {}
    for (q0, q1, h), v in V.items():
        for (pa, pb), M in W.items():
            q = [q0, q1]; q[L % 2] ^= pa; q[(L + 1) % 2] ^= pb
            key = (q[0], q[1], int(h or pa or pb)); res[key] = min(res.get(key, INF), int((v + M[:, 0]).min()))
    seg[L] = dict(min_with_odd=min(v for k, v in res.items() if k[2]),
                  min_odd_chain_parity=min(v for k, v in res.items() if k[0] or k[1]))
R["seg"] = seg
# iso
P7, P56 = kdiv(A_, N), kdiv(Bb, N)
iso = {}
for nm, fixed, side in [("start7", P7, 0), ("start56", P56, 0), ("end7", P7, 1), ("end56", P56, 1)]:
    costs, c3 = set(), set()
    for v in range(1, 1 << m):
        v = ev(v)
        if not v: continue
        xp, x = (fixed, v) if side == 0 else (v, fixed)
        c = cost(xp, x); costs.add(c)
        if c == 3: c3.add((tuple(exps(kmul(v, N))), cname(v)))
    iso[nm] = dict(has_cost2=2 in costs, min_cost_not1=min(c for c in costs if c != 1),
                   cost3_other_end=sorted([list(p), c] for p, c in c3),
                   cost3_other_end_class_in_7_56=any(c in ("7", "56") for _, c in c3))
R["iso"] = iso
# close
Rm = lambda *rs: functools.reduce(kmul, rs, one)
cl5 = {nm: cost(xp, kmul(z(7), xp)) for nm, xp in [("from7", P7), ("from56", P56)]}
cl6 = {}
for nm, run, xs in [("rho..rho:56->7", (rho, tau, rho, tau, rho), P7), ("tau..tau:7->56", (tau, rho, tau, rho, tau), P56)]:
    xe = Rm(*run, xs); r = kinv(Rm(*run)); assert kmul(r, xe) == xs
    A, B = rings(xe, xs); cl6[nm] = dict(cost=cost(xe, xs), A=exps(A), B=exps(B))
R["close"] = dict(l5_r_zeta7=cl5, l5_rings={nm: [exps(v) for v in rings(xp, kmul(z(7), xp))] for nm, xp in [("from7", P7), ("from56", P56)]},
                  l6=cl6, l6_needs_end_classes_differ=True)
# ell3
e3 = {}
for n1, r1 in [("rho", rho), ("tau", tau)]:
    for n2, r2 in [("rho", rho), ("tau", tau)]:
        xs = [one, r1, kmul(r1, r2)]; rg = {}
        for i in range(3):
            xp, xc = xs[(i - 1) % 3], xs[i]; A, B = rings(xp, xc); rg[f"a{i}"] = A; rg[f"b{(i - 1) % 3}"] = B
        nzr = {k: cname(v) for k, v in rg.items() if v}
        e3[f"{n1},{n2}"] = dict(classes=nzr, n_distinct=len(set(nzr.values())), support=len(nzr))
R["ell3"] = e3
# u
U = {("a", 0): 0, ("a", 1): 1, ("a", 2): 0, ("a", 3): 12, ("a", 4): 11, ("b", 0): 10, ("b", 1): 9, ("b", 2): 8, ("b", 3): 7, ("b", 4): 8}
uv = np.zeros(2 * 5 * m, np.uint8)
for (t, i), s in U.items(): uv[bc.qidx(0 if t == "a" else 1, i, s, 5, m)] = 1
R["u"] = dict(Hu_zero=bool(not (bc.check_matrix(5, m).astype(int) @ uv % 2).any()), weight=int(uv.sum()))
# witness: L=1, f chosen so the ring weights are (2,10,2,10), flipping the two weight-10 rings
wit = {}
fbest = None
for f in range(1, 1 << m):
    f = ev(f)
    if f and [pc(mulc(f, c)) for c in (al, be, alb, beb)] == [2, 10, 2, 10]: fbest = f; break
for l in range(3, 13):
    c = np.zeros(2 * l * m, np.uint8)
    vals = {(0, 0): mulc(fbest, al), (0, 1): mulc(fbest, be) ^ FULL, (1, 0): mulc(fbest, alb), (1, l - 1): mulc(fbest, beb) ^ FULL}
    for (b, i), v in vals.items():
        for j in range(m):
            if v >> j & 1: c[bc.qidx(b, i, j, l, m)] = 1
    wit[l] = dict(weight=int(c.sum()), Hc_zero=bool(not (bc.check_matrix(l, m).astype(int) @ c % 2).any()),
                  pi_nonzero=bool((bc.ring_matrix(l, m).astype(int) @ c % 2).any()))
R["witness"] = dict(f=exps(fbest), per_l=wit)
# cyc (reference only)
sub = np.arange(1, S); A00 = W[(0, 0)][np.ix_(sub, sub)]
A01 = np.minimum(np.minimum(W[(1, 0)], W[(0, 1)]), W[(1, 1)])[np.ix_(sub, sub)]; Ax = np.minimum(A00, A01)
seen, reps = set(), []
for k in range(S - 1):
    f = int(E[k + 1])
    if f in seen: continue
    reps.append(k); h = f
    for _ in range(m): seen.add(h); h = mulc(h, 2)
cyc = {l: INF for l in range(3, 11)}
for k in reps:
    V0 = np.full(S - 1, INF); V1 = V0.copy(); V0[k] = 0
    for step in range(1, 11):
        n0 = (V0[:, None] + A00).min(0); n1 = np.minimum((V1[:, None] + Ax).min(0), (V0[:, None] + A01).min(0))
        V0, V1 = np.minimum(n0, INF), np.minimum(n1, INF)
        if step >= 3: cyc[step] = min(cyc[step], int(V1[k]))
R["cyc_min_with_odd_reference"] = cyc
R["sec"] = round(time.time() - t0, 1); R["script"] = "cert/theory_checks.py"
with open(out, "w", encoding="utf-8", newline="\n") as fh:
    json.dump(R, fh, ensure_ascii=False, indent=1,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps({k: v for k, v in R.items() if k not in ("seg", "iso")}, ensure_ascii=False, default=str)[:3000])
print("seg", seg); print("iso", {k: (v["has_cost2"], v["min_cost_not1"], v["cost3_other_end_class_in_7_56"]) for k, v in iso.items()})
