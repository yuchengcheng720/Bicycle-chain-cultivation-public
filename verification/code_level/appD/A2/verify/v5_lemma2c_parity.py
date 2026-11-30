"""V5: ring-parity read-out of the logical action (the logical component of a normalizer element on
each ring is its weight parity there; a consequence of Cor. 1 and Lemma 5, App. A.1), l = 1..6, m in {7, 13}.

For each code: ker H (Pauli parts commuting with the stabilizer group) has dimension l(m-1) + 2l, i.e.
ker H = rowspace(H) (+) span(rings) (checked). Draw 3000 uniformly random normalizer elements
E ~ X(e_X) Z(e_Z), e_X, e_Z uniform in ker H, and
  P1 decompose e_X = s H + a R by linear algebra (independent of any parity argument) and check
     a_{beta i} = wt(e_X on ring (beta,i)) mod 2 on every ring; same for e_Z (Zbar components);
  P2 for the pure-Z part: #(rings with a Zbar component) = wt(e_Z) (mod 2).
"""
import numpy as np
from common import check_matrix, ring_matrix, rank, nullspace, solve_combo

rng = np.random.default_rng(31)
allok = True


def report(tag, cond):
    global allok
    print(("PASS " if cond else "FAIL ") + tag)
    allok &= bool(cond)


for m in (7, 13):
    for l in range(1, 7):
        Hm = check_matrix(l, m)
        R = ring_matrix(l, m)
        Kb = nullspace(Hm)
        dimok = Kb.shape[0] == l * (m - 1) + 2 * l and rank(np.vstack([Hm, R])) == Kb.shape[0]
        B = np.vstack([Hm, R])
        nr = Hm.shape[0]
        ok1 = ok2 = True
        nonzero_logical = 0
        for _ in range(3000):
            ex = (rng.integers(0, 2, Kb.shape[0]) @ Kb) % 2
            ez = (rng.integers(0, 2, Kb.shape[0]) @ Kb) % 2
            for e in (ex, ez):
                c = solve_combo(B, e)
                if c is None:
                    ok1 = False
                    continue
                a = c[nr:]
                par = (R.astype(int) @ e.astype(int)) % 2
                if not np.array_equal(a, par):
                    ok1 = False
            az = (R.astype(int) @ ez.astype(int)) % 2
            if int(az.sum()) % 2 != int(ez.sum()) % 2:
                ok2 = False
            nonzero_logical += int(az.any() or ((R.astype(int) @ ex.astype(int)) % 2).any())
        report(f"l={l} m={m:2d}: dim ker H = {Kb.shape[0]} = rank[H;R] {dimok}; 3000 random normalizer Paulis "
               f"({nonzero_logical} logically nontrivial): ring components = ring parities {ok1}; "
               f"#Zbar-flipped rings = wt(e_Z) mod 2 {ok2}", dimok and ok1 and ok2)
print("V5 ALL PASS" if allok else "V5 SOME FAIL")
if not allok:
    raise SystemExit(1)
