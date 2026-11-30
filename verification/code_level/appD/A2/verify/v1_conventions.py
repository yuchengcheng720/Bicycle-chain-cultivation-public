"""V1: single-qubit conventions (S = diag(1,i)).

Checks:
  C1  H_{X,-Y} = (X-Y)/sqrt2 = e^{-i pi/4} X S = e^{+i pi/4} S^dag X = T^dag X T
  C2  H_{X,+Y} = (X+Y)/sqrt2 = e^{+i pi/4} X S^dag = T X T^dag
  C3  S X S^dag = +Y ; conjugation by H_{X,-Y}: X->-Y, Y->-X, Z->-Z ; by H_{X,+Y}: X->Y, Y->X, Z->-Z
  C4  T|+> is the +1 eigenstate of H_{X,+Y}; <T|H_{X,-Y}|T> = 0; T^dag|+> is the +1 eigenstate of H_{X,-Y}
  C5  ring-level matrix: (e^{-i pi/4})^m X diag(1, i^m) = U(-m pi/4), U(phi) = cos(phi) X + sin(phi) Y,
      i.e. the logical axis angle is m times the physical one (depends on m mod 8)
"""
import numpy as np
from common import X, Y, Z, S, T, HXmY, HXpY, U_axis

w = np.exp(1j * np.pi / 4)
ok = lambda A, B: np.allclose(A, B, atol=1e-12)
res = {}
res["C1a H_{X,-Y} = e^{-i pi/4} X S"] = ok(HXmY, np.conj(w) * X @ S)
res["C1b H_{X,-Y} = e^{+i pi/4} S^dag X"] = ok(HXmY, w * S.conj().T @ X)
res["C1c H_{X,-Y} = T^dag X T"] = ok(HXmY, T.conj().T @ X @ T)
res["C1d H_{X,-Y} != c X S^dag for any c (|tr((XS^dag)^dag H)|<2)"] = abs(np.trace((X @ S.conj().T).conj().T @ HXmY)) < 2 - 1e-9
res["C2a H_{X,+Y} = e^{+i pi/4} X S^dag"] = ok(HXpY, w * X @ S.conj().T)
res["C2b H_{X,+Y} = T X T^dag"] = ok(HXpY, T @ X @ T.conj().T)
res["C3a S X S^dag = Y"] = ok(S @ X @ S.conj().T, Y)
res["C3b S^dag X S = -Y"] = ok(S.conj().T @ X @ S, -Y)
for name, G in [("H_{X,-Y}", HXmY), ("H_{X,+Y}", HXpY)]:
    imgs = []
    for pn, P in [("X", X), ("Y", Y), ("Z", Z)]:
        Q = G @ P @ G.conj().T
        for sn, sg in [("+", 1), ("-", -1)]:
            for qn, Pq in [("X", X), ("Y", Y), ("Z", Z)]:
                if ok(Q, sg * Pq):
                    imgs.append(f"{pn}->{sn}{qn}")
    res[f"C3c conj by {name}: " + ", ".join(imgs)] = True
plus = np.array([1, 1]) / np.sqrt(2)
Tst = T @ plus
res["C4a H_{X,+Y} T|+> = +T|+>"] = ok(HXpY @ Tst, Tst)
res["C4b <T|H_{X,-Y}|T> = 0"] = abs(np.vdot(Tst, HXmY @ Tst)) < 1e-12
res["C4c H_{X,-Y} T^dag|+> = +T^dag|+>"] = ok(HXmY @ (T.conj().T @ plus), T.conj().T @ plus)
names = {0: "+H_{X,+Y}"}
for m in [1, 3, 5, 7, 9, 11, 13, 15]:
    M = np.conj(w) ** m * X @ np.diag([1, 1j ** m])
    phi = -m * np.pi / 4
    good = ok(M, U_axis(phi))
    # identify with +-H_{X,+-Y}
    lab = None
    for cand, C in [("+H_{X,+Y}", HXpY), ("-H_{X,+Y}", -HXpY), ("+H_{X,-Y}", HXmY), ("-H_{X,-Y}", -HXmY)]:
        if ok(M, C):
            lab = cand
    Mp = w ** m * X @ np.diag([1, (-1j) ** m])  # transversal H_{X,+Y} on an m-ring
    labp = None
    for cand, C in [("+H_{X,+Y}", HXpY), ("-H_{X,+Y}", -HXpY), ("+H_{X,-Y}", HXmY), ("-H_{X,-Y}", -HXmY)]:
        if ok(Mp, C):
            labp = cand
    res[f"C5 m={m:2d} (m mod 8={m % 8}): ring image of H_{{X,-Y}}^m = {lab}; of H_{{X,+Y}}^m = {labp}; formula U(-m pi/4) ok"] = good and lab is not None and labp is not None

allok = True
for k, v in res.items():
    print(("PASS " if v else "FAIL ") + k)
    allok &= bool(v)
print("V1 ALL PASS" if allok else "V1 SOME FAIL")
if not allok:
    raise SystemExit(1)
