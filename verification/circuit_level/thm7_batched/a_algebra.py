"""(a) Algebra checks of Theorem 7: for the transposed-grid pair (C1, C2) with realignment
sigma (the script's k), the ring logicals are a complete logical basis and commute with
both codes' checks; rank of S1 cap S2 by two constructions, equal to (m-1)*l1*l2; rank
of the center Z(G); S1 cap S2 = Z(G).
Exits 1 if any check fails. Usage: python a_algebra.py m l1 l2 sigma"""
import sys
import numpy as np
import gridlib as gl

m, l1, l2, k = map(int, sys.argv[1:5])
gf2 = gl.gf2
G = gl.build(m, l1, l2, k)
H1, H2, R, S, n = G["H1"], G["H2"], G["R"], G["S"], G["n"]
out = dict(m=m, l1=l1, l2=l2, k=k, n=n)
for nm, Hh in (("C1", H1), ("C2", H2)):
    rk = gf2.rank(Hh)
    out[nm] = dict(rank=rk, k=n - 2 * rk, rings_commute=not (Hh.astype(int) @ R.T % 2).any(),
                   rings_indep_mod_stab=gf2.rank(np.vstack([Hh, R])) - rk)
out["ring_symplectic_identity"] = bool(((R.astype(int) @ R.T % 2) == np.eye(len(R), dtype=int)).all())
out["n_rings"] = len(R)
# S1 cap S2 by two constructions
r1, r2, r12 = gf2.rank(H1), gf2.rank(H2), gf2.rank(np.vstack([H1, H2]))
SB = gl.intersection_dual(H1, H2)
out["rank_S_leftnull"] = len(S)
out["rank_S_dimformula"] = r1 + r2 - r12
out["rank_S_dual"] = len(SB)
out["S_leftnull_eq_S_dual"] = gl.same_rowspace(S, SB)
out["S_in_S1"] = gf2.rank(np.vstack([H1, S])) == r1
out["S_in_S2"] = gf2.rank(np.vstack([H2, S])) == r2
# center
rV, Zc = gl.center(H1, H2)
Vp_rank = n - rV
out["rank_V"] = rV
out["rank_Z"] = len(Zc)
out["rank_Z_dimformula"] = rV + Vp_rank - gf2.rank(np.vstack([gf2.rref(np.vstack([H1, H2]))[0], gf2.nullspace(np.vstack([H1, H2]))]))
out["S_eq_Z"] = gl.same_rowspace(S, Zc)
out["S_commutes_R"] = not (S.astype(int) @ R.T % 2).any()
print(out, flush=True)
print(gl.dump(f"a_algebra_m{m}_l{l1}{l2}_k{k}.json", out))
ok = (all(out[c]["rings_commute"] and out[c]["k"] == out["n_rings"] == out[c]["rings_indep_mod_stab"]
          for c in ("C1", "C2"))
      and out["ring_symplectic_identity"] and out["S_leftnull_eq_S_dual"] and out["S_in_S1"]
      and out["S_in_S2"] and out["S_eq_Z"] and out["S_commutes_R"]
      and out["rank_S_leftnull"] == out["rank_S_dimformula"] == out["rank_S_dual"]
      == out["rank_Z"] == (m - 1) * l1 * l2)
if not ok:
    sys.exit("a_algebra: FAIL")
