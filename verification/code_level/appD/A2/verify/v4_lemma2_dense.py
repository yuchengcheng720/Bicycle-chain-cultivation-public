"""V4: Lemma 2 (i), (ii) (acceptance by an ideal check) and the repeated measurement, dense.

Part A, K = 1..4 logical qubits: input |T>^{(x)K}, |T> = T|+> (+1 eigenstate of H_{X,+Y}); apply every
  L in {I,X,Y,Z}^K; measure the ideal projector Pi = (I + A)/2 with A = H_{X,+Y}^{(x)K} (Lemma 1: on the
  code space of BC(l,7), A = H_{X,-Y}^{(x)n} acts as the product of the ring gates H_{X,+Y}).
  For every L record p_acc = ||Pi L|T..T>||^2, the kept-state fidelity F with |T..T>, and p_wrong = p_acc (1 - F).
  (i) |R| <= 1  =>  p_wrong = 0;  (ii) |R| >= 2  =>  p_wrong > 0, except R all-Z with |R| odd  =>  p_acc = 0.
  Also: the closed form p_acc = 1/2 if some ring of R carries X or Y, p_acc = [|R| even] if R is all-Z; and
  F = 2^{1-|R_XY|} when R_Z is empty, F = 0 when R_Z is nonempty (R_XY = rings with X or Y, R_Z = rings with Z).
  Repeat: a second ideal measurement of A on the kept state returns +1 with probability 1.
Part B, physical BC(1,7) (n = 14, two rings), dense 2^14: physical check A_phys = H_{X,-Y}^{(x)14},
  physical input = code state |T>|T> (ring basis), physical Paulis = ring-operator products and also
  random representatives (ring-operator product times random stabilizers); the
  measured p_acc and F must equal the logical prediction of Part A for the induced logical Pauli.
"""
import itertools
import numpy as np
from common import X, Y, Z, I2, T, HXpY, HXmY, kron_all, check_matrix, ring_matrix

allok = True


def report(tag, cond):
    global allok
    print(("PASS " if cond else "FAIL ") + tag)
    allok &= bool(cond)


P1 = {"I": I2, "X": X, "Y": Y, "Z": Z}
plus = np.array([1, 1], complex) / np.sqrt(2)
tvec = T @ plus


def measure(psi, A, target):
    Pi = (np.eye(len(psi)) + A) / 2
    kept = Pi @ psi
    pacc = float(np.vdot(kept, kept).real)
    if pacc < 1e-14:
        return 0.0, None, None
    kept = kept / np.sqrt(pacc)
    F = abs(np.vdot(target, kept)) ** 2
    p2 = float(np.vdot(Pi @ kept, Pi @ kept).real)
    return pacc, F, p2


summary = {}
for K in range(1, 5):
    A = kron_all([HXpY] * K)
    target = kron_all([tvec.reshape(2, 1)] * K).reshape(-1)
    cnt = {"a_ok": 0, "a_tot": 0, "b_keepwrong": 0, "b_reject_oddZ": 0, "b_tot": 0, "bad": 0}
    for L in itertools.product("IXYZ", repeat=K):
        psi = kron_all([P1[c] for c in L]) @ target
        pacc, F, p2 = measure(psi, A, target)
        R = [k for k, c in enumerate(L) if c != "I"]
        RZ = [k for k in R if L[k] == "Z"]
        RXY = [k for k in R if L[k] in "XY"]
        # closed forms
        if R == []:
            pacc_pred, F_pred = 1.0, 1.0
        elif RXY:
            pacc_pred = 0.5
            F_pred = 2.0 ** (1 - len(RXY)) if not RZ else 0.0
        else:
            pacc_pred = 1.0 if len(RZ) % 2 == 0 else 0.0
            F_pred = 0.0 if pacc_pred > 0 else None
        closed_ok = abs(pacc - pacc_pred) < 1e-12 and (F is None or abs(F - F_pred) < 1e-12)
        repeat_ok = (p2 is None) or abs(p2 - 1) < 1e-12
        pwrong = 0.0 if F is None else pacc * (1 - F)
        if len(R) <= 1:
            cnt["a_tot"] += 1
            ok = pwrong < 1e-12
            cnt["a_ok"] += ok
        else:
            cnt["b_tot"] += 1
            if RZ and not RXY and len(RZ) % 2 == 1:
                ok = pacc < 1e-12
                cnt["b_reject_oddZ"] += ok
            else:
                ok = pwrong > 1e-12
                cnt["b_keepwrong"] += ok
        if not (ok and closed_ok and repeat_ok):
            cnt["bad"] += 1
            print("   counterexample", K, "".join(L), pacc, F, p2)
    report(f"A K={K}: {4**K} logical Paulis; (i) |R|<=1: {cnt['a_ok']}/{cnt['a_tot']} never keep a wrong state; "
           f"(ii) |R|>=2: {cnt['b_keepwrong']} keep a wrong state w.p.>0, {cnt['b_reject_oddZ']} all-Z odd rejected surely "
           f"(of {cnt['b_tot']}); closed forms and repeat-measurement +1 hold; failures {cnt['bad']}", cnt["bad"] == 0)

# ---------------- Part B: physical BC(1,7) ----------------
from v2_helpers import code_basis_bc17, apply_1q, apply_pauli
l, m, n = 1, 7, 14
Hm = check_matrix(l, m)
R = ring_matrix(l, m)
basis = code_basis_bc17()                       # |x0 x1>, ring 0 = first tensor factor
Bm = np.array(basis).T
target = Bm @ np.kron(tvec, tvec)               # |T>|T> in the ring basis
Aphys_target = target.copy()
for q in range(n):
    Aphys_target = apply_1q(Aphys_target, HXmY, q)
report("B BC(1,7): physical H_{X,-Y}^14 |T>|T> = +|T>|T>", np.allclose(Aphys_target, target))
rng = np.random.default_rng(7)


def phys_measure(psi):
    Apsi = psi.copy()
    for q in range(n):
        Apsi = apply_1q(Apsi, HXmY, q)
    kept = (psi + Apsi) / 2
    pacc = float(np.vdot(kept, kept).real)
    if pacc < 1e-14:
        return 0.0, None
    kept /= np.sqrt(pacc)
    return pacc, abs(np.vdot(target, kept)) ** 2


def logical_of(xv, zv):
    """logical Pauli letter per ring from commutation with ring operators (Cor. 1)."""
    out = []
    for row in R:
        a = int(xv @ row) % 2  # anticommutes with Zbar_r  <=> Xbar component
        b = int(zv @ row) % 2  # anticommutes with Xbar_r  <=> Zbar component
        out.append({(0, 0): "I", (1, 0): "X", (0, 1): "Z", (1, 1): "Y"}[(a, b)])
    return "".join(out)


A2 = kron_all([HXpY] * 2)
tgt2 = np.kron(tvec, tvec)
okB = True
ntest = 0
for trial in range(200):
    # random normalizer element: ring-operator part + random stabilizer part
    lx = rng.integers(0, 2, 2)
    lz = rng.integers(0, 2, 2)
    sx = rng.integers(0, 2, Hm.shape[0])
    sz = rng.integers(0, 2, Hm.shape[0])
    xv = (lx @ R + sx @ Hm) % 2
    zv = (lz @ R + sz @ Hm) % 2
    psi = apply_pauli(target, xv, zv)
    pacc, F = phys_measure(psi)
    L = logical_of(xv, zv)
    pl, Fl, _ = measure(kron_all([P1[c] for c in L]) @ tgt2, A2, tgt2)
    good = abs(pacc - pl) < 1e-10 and ((F is None and Fl is None) or (F is not None and Fl is not None and abs(F - Fl) < 1e-10))
    okB &= good
    ntest += 1
report(f"B BC(1,7): {ntest} random physical normalizer Paulis give the same (p_acc, F) as the logical model", okB)
print("V4 ALL PASS" if allok else "V4 SOME FAIL")
if not allok:
    raise SystemExit(1)
