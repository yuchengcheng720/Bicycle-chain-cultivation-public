"""Finite-field inputs of the proof of Theorem 8 (switching distance of the batched switch for
m = 13, l_1 = 5, App. G.3), computed independently of theory_checks.py: pure-Python arithmetic in
K = F2[y]/Phi13 (Phi13 = Sigma = 1 + y + ... + y^12), which is isomorphic to the field R_ev of
App. G.3; mu = {y^j} are the translates, so x/x' in mu means x ~ x' (same gaps). The ring
polynomials are read from bc_algebra.bc_code.check_terms (not transcribed by hand). sigma_t is the
realignment sigma = 2^t, i.e. f -> f^(2^t).
  1. ord_2_mod_13 = 12: Phi13 is irreducible, so R_ev is a field (App. G.3, ring size thirteen),
     and sigma = 2^t runs over every sigma coprime to 13
  2. a_0^*/a_0 and a_1^*/a_1 in mu (Lemma 15(i)); a_0/a_1 not in mu and its class has order 9 in
     K*/mu (Lemma 15(ii))
  3. wrap4: no product rho_0^k rho_1^(4-k), k = 0..4, equals 1 (the case l = 4 in the proof of
     Lemma 16(i)); also for every sigma_t (supporting detail)
  4. class equation of step (iii) of the proof of Theorem 8, a_P sigma_t(a_T) ~ a_P' sigma_t(a_T'),
     solved for every t: no solution for t = 1 (sigma = 2); solutions for t = 0 (sigma = 1, the
     weight-8 case of the paragraph "Without realignment") and for t = 3, 6, 9
  5. the weight-10 vector u of App. G.3: H u = 0 and all ten ring parities are 1
  6. rank H(5,13) = l(m - 1) (Lemma 3), so gamma_0, ..., gamma_4 are a basis of M_5 over R_ev
Writes out/ff_inputs.json (refuses if the file already exists)."""
import sys, json, itertools
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "bc_algebra"))
import bc_code as bc
out = HERE / "out" / "ff_inputs.json"
if out.exists(): sys.exit(f"exists: {out}")
m = 13; PHI = (1 << 13) - 1          # Phi13 = 1+y+...+y^12 (bit i <-> y^i)
def red(a):                            # mod Phi13
    for d in range(a.bit_length() - 1, 11, -1):
        if a >> d & 1: a ^= PHI << (d - 12)
    return a
def mul(a, b):
    r = 0
    while b:
        if b & 1: r ^= a
        a <<= 1; b >>= 1
    return red(r)
def pw(a, e):
    r = 1
    while e:
        if e & 1: r = mul(r, a)
        a = mul(a, a); e >>= 1
    return r
inv = lambda a: pw(a, 4094)
ev = lambda exps: red(sum(1 << (e % m) for e in exps) if False else _ev(exps))
def _ev(exps):
    a = 0
    for e in exps: a ^= 1 << (e % m)
    return red(a)
rep = {}
# 1. 2 is a primitive root mod 13 <=> Phi13 is irreducible over F2
rep["ord_2_mod_13"] = next(d for d in range(1, 13) if pow(2, d, 13) == 1)
zeta = 2; mu = {pw(zeta, j) for j in range(m)}
rep["mu_size"] = len(mu)
# 2. read the row-0 generators of BC(5,13) from check_terms: one polynomial per ring (ring -> exponent set)
l = 5; row = bc.check_terms(l, m)[0]
g = {}
for x in row:
    b, rest = divmod(x, l * m); i, j = divmod(rest, m)
    g.setdefault((b, i), []).append(j)
rep["g0_support_rings"] = {f"{'ab'[b]}{i}": sorted(js) for (b, i), js in sorted(g.items())}
# expected window W0 = {b_{-1}=b4, a0, b0, a1}, coefficients beta-bar, alpha, alpha-bar, beta
alpha, alphab = _ev(g[(0, 0)]), _ev(g[(1, 0)]); beta, betab = _ev(g[(0, 1)]), _ev(g[(1, l - 1)])
rep["alpha_is_1+y3"] = alpha == _ev([0, 3]); rep["beta_is_y2+y4"] = beta == _ev([2, 4])
rep["alphab_is_conj"] = alphab == _ev([0, -3]); rep["betab_is_conj"] = betab == _ev([-2, -4])
rep["all_nonzero"] = all(v != 0 for v in (alpha, alphab, beta, betab))
rep["alpha*alphab != beta*betab"] = mul(alpha, alphab) != mul(beta, betab)
inmu = lambda a: a in mu
rep["alpha/alphab in mu"] = inmu(mul(alpha, inv(alphab))); rep["beta/betab in mu"] = inmu(mul(beta, inv(betab)))
rho = mul(alpha, inv(beta)); rep["alpha/beta in mu"] = inmu(rho)
rep["order_of_[alpha/beta]_in_K*/mu"] = next(d for d in range(1, 316) if 315 % d == 0 and inmu(pw(rho, d)))
# 3. l=4 full wrap: each interface cancels exactly one ring => the ratio f_i/f_{i-1} is x=beta/alpha (cancels a_i) or y=alpha-bar/beta-bar (cancels b_{i-1}); the wrap product must be 1
xr, yr = mul(beta, inv(alpha)), mul(alphab, inv(betab))
rep["wrap4_products_equal_1"] = [pw(xr, a) == inv(pw(yr, 4 - a)) for a in range(5)]
# the same for the sigma_t images (Frobenius is an automorphism; each t is checked directly)
rep["wrap4_any_t"] = any(pw(pw(xr, 1 << t), a) == inv(pw(pw(yr, 1 << t), 4 - a)) for t in range(12) for a in range(5))
# 4. class equation: P in {Qa,Qb}, T in {sigma_t Qa, sigma_t Qb} (T' the other class) -- a lambda exists <=> h_P g_T / (h_P' g_T') in mu
cls = {"Qa": alpha, "Qb": beta}
sol = {}
for t in range(12):
    fr = lambda a: pw(a, 1 << t)
    ok = []
    for P, Pp in (("Qa", "Qb"), ("Qb", "Qa")):
        for T, Tp in (("Qa", "Qb"), ("Qb", "Qa")):
            if inmu(mul(mul(cls[P], fr(cls[T])), inv(mul(cls[Pp], fr(cls[Tp]))))): ok.append(f"P={P},T=σ{T}")
    sol[t] = ok
rep["class_eq_solutions_by_t"] = sol
rep["t_with_solution"] = [t for t in range(12) if sol[t]]
# 5. the all-ring-flat logical u (1 bit per ring) in BC(5,13): the one used in App. G.3, binary H kernel
u_exp = {(0, 0): 0, (0, 1): 1, (0, 2): 0, (0, 3): 12, (0, 4): 11, (1, 0): 10, (1, 1): 9, (1, 2): 8, (1, 3): 7, (1, 4): 8}
H = bc.check_matrix(l, m); u = np.zeros(H.shape[1], np.uint8)
for (b, i), j in u_exp.items(): u[bc.qidx(b, i, j, l, m)] = 1
rep["flat_u_Hu=0"] = not (H.astype(int) @ u % 2).any()
rep["flat_u_ring_parities"] = (bc.ring_matrix(l, m).astype(int) @ u % 2).tolist()
# 6. K-linear independence of the window generators (dim_K U = l) via the binary rank l(m-1)
import gf2
rep["rank_H(5,13)"] = int(gf2.rank(H)); rep["expected_l(m-1)"] = l * (m - 1)
for k_, v in rep.items(): print(k_, v)
with open(out, "w", encoding="utf-8", newline="\n") as fh:
    json.dump(dict(script="cert/ff_inputs.py", **{k_: v for k_, v in rep.items()}), fh,
              ensure_ascii=False, indent=1, default=str)
