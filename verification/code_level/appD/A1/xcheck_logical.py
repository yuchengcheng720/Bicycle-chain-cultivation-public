"""Logical-level check of the kept-wrong criterion for an ideal 𝒜 = ⊗_r H_{X,-Y} projection.
For k rings (k<=5), every logical Pauli pattern P in {I,X,Y,Z}^k and every input-wrong set B,
compute P_keep_wrong = || Π_wrong Π_+ P |ψ_B> ||^2  (Π_+ = (1+𝒜)/2, Π_wrong = 1 - |T..T><T..T|),
and compare with enum_switch1.kept_wrong.  Prints mismatches (expect none)."""
import itertools
import numpy as np
from enum_switch1 import kept_wrong

I2 = np.eye(2); X = np.array([[0, 1], [1, 0]]); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1])
Hxy = (X - Y) / np.sqrt(2)
w, V = np.linalg.eigh(Hxy)
Tp = V[:, np.argmax(w)]; Tm = V[:, np.argmin(w)]
assert np.allclose(Hxy @ Tp, Tp)
T = np.diag([1, np.exp(1j * np.pi / 4)]); plus = np.array([1, 1]) / np.sqrt(2)
# Single-qubit model of one ring's logical check operator.  Physical H_{X,-Y}^{x7} acts on the Steane code as the
# logical (X̄+Ȳ)/sqrt2 (Ȳ = iX̄Z̄ = -Y^{x7}), whose +1 eigenstate is T̄|+̄> (paper l.330-331, repo double_check.py doc);
# here we model it by (X-Y)/sqrt2 with eigenstates T^dag|±>.  The criterion only uses <T|X|T>^2=<T|Y|T>^2=1/2 and ZHZ=-H,
# which hold for either sign convention.
assert abs(abs(np.vdot(T.conj().T @ plus, Tp)) - 1) < 1e-12
assert abs(np.vdot(T @ plus, Hxy @ (T @ plus))) < 1e-12  # T|+> is NOT an eigenstate of (X-Y)/sqrt2
P = {"I": I2, "X": X, "Y": Y, "Z": Z}


def kron(ms):
    out = np.array([[1.0]])
    for m in ms:
        out = np.kron(out, m)
    return out


mism = 0; tot = 0
for k in range(1, 6):
    A = kron([Hxy] * k)
    Pp = (np.eye(2 ** k) + A) / 2
    target = kron([Tp.reshape(2, 1)] * k).ravel()
    for B in itertools.chain.from_iterable(itertools.combinations(range(k), b) for b in range(0, 3)):
        psi = kron([(Tm if r in B else Tp).reshape(2, 1) for r in range(k)]).ravel()
        for pat in itertools.product("IXYZ", repeat=k):
            phi = Pp @ (kron([P[c] for c in pat]) @ psi)
            wrong = phi - np.vdot(target, phi) * target
            pkw = np.vdot(wrong, wrong).real
            Rx = frozenset(r for r, c in enumerate(pat) if c in "XY")
            Rz = frozenset(r for r, c in enumerate(pat) if c in "YZ")
            pred = kept_wrong(Rx, Rz, frozenset(B))
            tot += 1
            if (pkw > 1e-12) != pred:
                mism += 1
                print("MISMATCH", k, B, pat, pkw, pred)
print(f"logical-level patterns checked: {tot}, mismatches: {mism}")
