"""V6: comparison codes (our own mathematics, no literature claims).

Part H6, [[6,2,2]] with stabilizers XXXXII, IIXXXX, ZZZZII, IIZZZZ (qubits 0..5):
  H1 list all symplectic bases {X(u_j), Z(u_j)} with u_0, u_1 odd weight in C^perp, u_i.u_j = delta_ij; in such a
     basis H^{(x)6} maps X(u_j) -> Z(u_j), i.e. acts as Hbar_0 Hbar_1; verify densely (64-dim) that H^{(x)6}
     restricted to the code space EQUALS Hbar_0 (x) Hbar_1 (phase included) for the basis u_0={0,2,4}, u_1={1,3,5}.
  H2 even "ring" parity: every stabilizer meets {0,2,4} and {1,3,5} evenly (so the ring-parity read-out checked in v5 holds verbatim).
  H3 enumerate all 135 weight-2 Paulis; keep those commuting with the stabilizers and not in the stabilizer group;
     give the logical action, and densely compute p_acc and F for the ideal check A = H^{(x)6} on the target
     |H>|H> (|H> = +1 eigenstate of H); list those acting on both logical qubits that keep a wrong state.
Part ICE, iceberg [[k+2,k,2]], stabilizers X^{(x)n}, Z^{(x)n}, n = k+2, k = 2, 4:
  I1 for each of the 24 single-qubit Cliffords C (stim.Tableau.iter_all(1)), does C^{(x)n} preserve the signed
     stabilizer group?  For those that do: is there any logical Pauli P (normalizer, not stabilizer) whose image
     anticommutes with P?  (A logical product of H-type gates H_1 (x) ... in any basis would need one.)  Only
     involutive C (C^2 a Pauli, i.e. C Hermitian up to phase) give an observable that can be measured as a check.
  I2 the weight-2 operators X_a X_b, Z_a Z_b, Y_a Y_b (a,b data qubits) are logical and act on two logical qubits
     in the basis Xbar_j = X_0 X_j, Zbar_j = Z_j Z_{n-1}, j = 1..k.
  I3 logical supports overlap: no two logical qubits j != j' admit CSS representatives (X(u_j), Z(w_j)) and
     (X(u_j'), Z(w_j')) with disjoint total supports (checked exhaustively for k = 2, 4 via the bound 3k <= n).
"""
import itertools
import numpy as np
import stim
from common import H as Hgate, X, Y, Z, I2, kron_all, rank, nullspace

allok = True


def report(tag, cond):
    global allok
    print(("PASS " if cond else "FAIL ") + tag)
    allok &= bool(cond)


def pauli_mat(s):
    return kron_all([{"I": I2, "X": X, "Y": Y, "Z": Z}[c] for c in s])


def symp(s):
    x = np.array([c in "XY" for c in s], np.uint8)
    z = np.array([c in "ZY" for c in s], np.uint8)
    return x, z


def anticomm(a, b):
    xa, za = symp(a)
    xb, zb = symp(b)
    return int(xa @ zb + za @ xb) % 2


# ---------------- H6 ----------------
n = 6
stabs = ["XXXXII", "IIXXXX", "ZZZZII", "IIZZZZ"]
Csupp = np.array([[1, 1, 1, 1, 0, 0], [0, 0, 1, 1, 1, 1]], np.uint8)
Cperp = [np.array(v, np.uint8) for v in itertools.product((0, 1), repeat=6)
         if all(int(np.dot(v, c)) % 2 == 0 for c in Csupp)]
odd = [v for v in Cperp if v.sum() % 2 == 1]
bases = []
for u0, u1 in itertools.combinations(odd, 2):
    if int(u0 @ u1) % 2 == 0:
        bases.append((tuple(np.nonzero(u0)[0]), tuple(np.nonzero(u1)[0])))
print(f"   H6: {len(odd)} odd-weight vectors in C^perp; {len(bases)} unordered orthonormal pairs, e.g. {bases[:4]}")
report("H1 H6: an orthonormal odd pair exists (so H^6 acts as Hbar_0 Hbar_1 in that CSS basis)", (( (0, 2, 4), (1, 3, 5)) in bases) or (((1, 3, 5), (0, 2, 4)) in bases))

# dense code space with basis u0={0,2,4}, u1={1,3,5}
def strP(letter, supp):
    return "".join(letter if q in supp else "I" for q in range(n))

u = [(0, 2, 4), (1, 3, 5)]
Xb = [strP("X", s) for s in u]
Zb = [strP("Z", s) for s in u]
Pstab = np.eye(64, dtype=complex)
for s in stabs:
    Pstab = Pstab @ (np.eye(64) + pauli_mat(s)) / 2
P00 = Pstab @ (np.eye(64) + pauli_mat(Zb[0])) / 2 @ (np.eye(64) + pauli_mat(Zb[1])) / 2
w, V = np.linalg.eigh(P00)
v00 = V[:, np.argmax(w)]
basis = {}
for a, b in itertools.product((0, 1), repeat=2):
    v = v00.copy()
    if a:
        v = pauli_mat(Xb[0]) @ v
    if b:
        v = pauli_mat(Xb[1]) @ v
    basis[(a, b)] = v
B = np.array([basis[k] for k in [(0, 0), (0, 1), (1, 0), (1, 1)]]).T
Ht = kron_all([Hgate] * 6)
Mlog = B.conj().T @ Ht @ B
leak = np.linalg.norm(Ht @ B - B @ Mlog)
report(f"H1 H6 dense: H^6 leaks {leak:.1e}; restricted to code = Hbar(x)Hbar exactly "
       f"(max dev {np.abs(Mlog - np.kron(Hgate, Hgate)).max():.1e})",
       leak < 1e-10 and np.allclose(Mlog, np.kron(Hgate, Hgate), atol=1e-10))
report("H2 H6: every stabilizer meets {0,2,4} and {1,3,5} in an even number of qubits",
       all(int(c[list(s)].sum()) % 2 == 0 for c in Csupp for s in u))

hvec = np.linalg.eigh(Hgate)[1][:, 1]  # +1 eigenvector of H
assert np.allclose(Hgate @ hvec, hvec)
target = B @ np.kron(hvec, hvec)
Pi = (np.eye(64) + Ht) / 2
stab_group = set()
for bits in itertools.product((0, 1), repeat=4):
    p = stim.PauliString("IIIIII")
    for b, s in zip(bits, stabs):
        if b:
            p = p * stim.PauliString(s)
    stab_group.add(str(p)[1:])
found = []
for (q1, q2) in itertools.combinations(range(6), 2):
    for a, b in itertools.product("XYZ", repeat=2):
        s = ["I"] * 6
        s[q1], s[q2] = a, b
        s = "".join(s)
        if any(anticomm(s, t) for t in stabs) or s in stab_group:
            continue
        lx = [anticomm(s, Zb[j]) for j in range(2)]
        lz = [anticomm(s, Xb[j]) for j in range(2)]
        lab = "".join({(0, 0): "I", (1, 0): "X", (0, 1): "Z", (1, 1): "Y"}[(lx[j], lz[j])] for j in range(2))
        psi = pauli_mat(s) @ target
        kept = Pi @ psi
        pacc = float(np.vdot(kept, kept).real)
        F = abs(np.vdot(target, kept / np.sqrt(pacc))) ** 2 if pacc > 1e-12 else None
        found.append((s, lab, round(pacc, 6), None if F is None else round(F, 6)))
both_wrong = [f for f in found if "I" not in f[1] and f[3] is not None and f[2] * (1 - f[3]) > 1e-9]
print(f"   H6: {len(found)} undetectable weight-2 logical Paulis; acting on both logical qubits and keeping a wrong "
      f"state: {len(both_wrong)}")
for f in found:
    print("     ", f[0], "logical", f[1], "p_acc", f[2], "F", f[3])
report("H3 H6: a weight-2 undetectable Pauli acts on both logical qubits and survives the ideal check A=H^6 wrongly",
       len(both_wrong) > 0)
yy = [f for f in found if f[1] == "YY"]
report(f"H3 H6: e.g. {[f[0] for f in yy]} act as Ybar_0 Ybar_1 and pass with p_acc=1, F=0",
       len(yy) > 0 and all(f[2] == 1.0 and f[3] == 0.0 for f in yy))

# ---------------- iceberg ----------------
for k in (2, 4):
    n = k + 2
    st = [stim.PauliString("X" * n), stim.PauliString("Z" * n)]
    group = {str(stim.PauliString("I" * n)), str(st[0]), str(st[1]), str(st[0] * st[1])}
    allP = []
    for s in itertools.product("IXYZ", repeat=n):
        s = "".join(s)
        if any(anticomm(s, str(t)[1:]) for t in st):
            continue
        p = stim.PauliString(s)
        if str(p) in group or str(-p) in group or str(1j * p) in group or str(-1j * p) in group:
            continue
        allP.append(p)
    pres = []
    for C in stim.Tableau.iter_all(1):
        T = stim.Tableau(n)
        for q in range(n):
            T.append(C, [q])
        imgs = [T(s) for s in st]
        ok = all(str(i) in group for i in imgs)
        if not ok:
            continue
        CC = C * C
        invol = str(CC.x_output(0))[1:] == "X" and str(CC.z_output(0))[1:] == "Z"  # C^2 is a Pauli: C Hermitian up to phase
        anti = any(not T(p).commutes(p) for p in allP)
        pres.append((str(C.x_output(0)), str(C.z_output(0)), "involutive" if invol else "order 3", anti))
    print(f"   iceberg k={k} n={n}: {len(allP)} logical Paulis; transversal C^n preserving the signed stabilizer group "
          f"(C: X->, Z->, symplectic order, some logical anticommutes with its image):")
    for r in pres:
        print("      ", r)
    report(f"I1 iceberg k={k}: no code-preserving transversal Hermitian (involutive) single-qubit Clifford maps any "
           f"logical Pauli to an anticommuting one; anticommuting images occur only for the order-3 Cliffords",
           not any(r[3] for r in pres if r[2] == "involutive") and all(r[2] == "order 3" for r in pres if r[3]))
    # I2
    Xb = ["X" + "".join("X" if q == j else "I" for q in range(1, n - 1)) + "I" for j in range(1, k + 1)]
    Zb = ["I" + "".join("Z" if q == j else "I" for q in range(1, n - 1)) + "Z" for j in range(1, k + 1)]
    basis_ok = all(anticomm(Xb[i], Zb[j]) == (i == j) for i in range(k) for j in range(k)) and \
        all(not anticomm(b, str(t)[1:]) for b in Xb + Zb for t in st)
    labs = {}
    for a in "XYZ":
        s = "I" + a + a + "I" * (n - 3)
        lx = [anticomm(s, Zb[j]) for j in range(k)]
        lz = [anticomm(s, Xb[j]) for j in range(k)]
        labs[s] = "".join({(0, 0): "I", (1, 0): "X", (0, 1): "Z", (1, 1): "Y"}[(lx[j], lz[j])] for j in range(k))
    print(f"   iceberg k={k}: basis Xbar_j = {Xb}, Zbar_j = {Zb}; weight-2 logical actions {labs}")
    report(f"I2 iceberg k={k}: X1X2, Y1Y2, Z1Z2 are undetectable and act on logical qubits 1 and 2",
           basis_ok and all(v[:2] == a * 2 and set(v[2:]) <= {"I"} for a, v in zip("XYZ", labs.values())))
    # I3: CSS rep of one logical qubit needs |supp| >= 3 (even |u|,|w| >= 2 with odd overlap)
    min_supp = None
    evens = [np.array(v, np.uint8) for v in itertools.product((0, 1), repeat=n) if sum(v) % 2 == 0 and sum(v) > 0]
    for u_ in evens:
        for w_ in evens:
            if int(u_ @ w_) % 2 == 1:
                sz = int(((u_ | w_) > 0).sum())
                min_supp = sz if min_supp is None else min(min_supp, sz)
    report(f"I3 iceberg k={k}: every anticommuting CSS logical pair (X(u),Z(w)) occupies >= {min_supp} qubits, so "
           f"k={k} disjoint pairs need {min_supp*k} > n={n} qubits: logical supports must overlap",
           min_supp == 3 and 3 * k > n)

print("V6 ALL PASS" if allok else "V6 SOME FAIL")
if not allok:
    raise SystemExit(1)
