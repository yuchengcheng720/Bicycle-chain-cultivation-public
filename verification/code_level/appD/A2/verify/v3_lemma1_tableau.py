"""V3: Lemma 1 in the Heisenberg picture with stim tableaux, l = 1..6, m in {7, 13} (Lemma 1 is stated for
BC(l,7); the m = 13 cases are a supplementary extension).

For U in {S, H_{X,-Y}, H_{X,+Y}} (tableaux built from the unitary matrices, so no reliance on stim gate names):
  T1 every signed generator +X(row), +Z(row) is mapped to an element of the stabilizer group WITH sign +:
     the image's binary vector is decomposed over the generators and the product of those generators
     (computed by stim, signs included) must equal the image exactly.
  T2 every ring operator is mapped exactly (sign included) to the predicted logical operator, where
     Ybar_{beta i} := i Xbar_{beta i} Zbar_{beta i}:
       S:        Xbar -> i^{m-1} Ybar  (m=7: -Ybar, i.e. logical S^dag;  m=13: +Ybar, logical S),  Zbar -> Zbar
       H_{X,-Y}: Xbar -> cos(m pi/2) Xbar - sin(m pi/2) Ybar... evaluated as the reflection by U(-m pi/4):
                 m=7: Xbar -> +Ybar, Zbar -> -Zbar (logical H_{X,+Y});  m=13: Xbar -> -Ybar, Zbar -> -Zbar (H_{X,-Y})
       H_{X,+Y}: m=7: Xbar -> -Ybar (H_{X,-Y});  m=13: Xbar -> +Ybar (H_{X,+Y});  Zbar -> -Zbar
"""
import numpy as np
import stim
from common import check_matrix, ring_matrix, solve_combo, S, HXmY, HXpY

allok = True


def report(tag, cond):
    global allok
    print(("PASS " if cond else "FAIL ") + tag)
    allok &= bool(cond)


def ps_from(n, xs=(), zs=(), sign=1):
    p = stim.PauliString(n)
    for q in xs:
        p[q] = "X"
    for q in zs:
        p[q] = "Z" if p[q] == 0 else "Y"  # X then Z on same qubit -> Y (we never mix here)
    return p * sign if sign != 1 else p


def transversal(G, n):
    t1 = stim.Tableau.from_unitary_matrix(G, endian="little")
    t = stim.Tableau(n)
    for q in range(n):
        t.append(t1, [q])
    return t


def bin_of(p, n):
    xs, zs = p.to_numpy()
    return np.concatenate([xs.astype(np.uint8), zs.astype(np.uint8)])


EXPECT = {  # (gate, m mod 8) -> (sign of Ybar in image of Xbar, sign of Zbar in image of Zbar)
    ("S", 7): (-1, +1), ("S", 5): (+1, +1),
    ("HXmY", 7): (+1, -1), ("HXmY", 5): (-1, -1),
    ("HXpY", 7): (-1, -1), ("HXpY", 5): (+1, -1),
}
GATES = {"S": S, "HXmY": HXmY, "HXpY": HXpY}

for m in (7, 13):
    for l in range(1, 7):
        n = 2 * l * m
        Hm = check_matrix(l, m)
        R = ring_matrix(l, m)
        gens = []
        for row in Hm:
            supp = list(np.nonzero(row)[0])
            gens.append(ps_from(n, xs=supp))
        for row in Hm:
            supp = list(np.nonzero(row)[0])
            gens.append(ps_from(n, zs=supp))
        Gbin = np.array([bin_of(g, n) for g in gens])
        for gname, G in GATES.items():
            t = transversal(G, n)
            ok1 = True
            for g in gens:
                img = t(g)
                c = solve_combo(Gbin, bin_of(img, n))
                if c is None:
                    ok1 = False
                    break
                prod = stim.PauliString(n)
                for k, ck in enumerate(c):
                    if ck:
                        prod = prod * gens[k]
                if prod != img:
                    ok1 = False
                    break
            ok2 = True
            sy, sz = EXPECT[(gname, m % 8)]
            for row in R:
                supp = list(np.nonzero(row)[0])
                Xb = ps_from(n, xs=supp)
                Zb = ps_from(n, zs=supp)
                Yb = 1j * (Xb * Zb)  # Ybar := i Xbar Zbar
                if t(Xb) != sy * Yb or t(Zb) != sz * Zb:
                    ok2 = False
            report(f"l={l} m={m:2d} {gname:5s}: stabilizer group preserved with signs = {ok1}; "
                   f"ring ops: Xbar -> {'+' if sy>0 else '-'}Ybar, Zbar -> {'+' if sz>0 else '-'}Zbar on all {2*l} rings = {ok2}",
                   ok1 and ok2)

print("V3 ALL PASS" if allok else "V3 SOME FAIL")
if not allok:
    raise SystemExit(1)
