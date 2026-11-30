"""V2: Lemma 1 at the level of code properties and full code-state vectors (Lemma 1 is stated for BC(l,7);
the m = 13 cases are a supplementary extension).

Part A (l = 1..6, m in {7, 13}), exhaustive over generators:
  A1 every check row has weight 8 (= 0 mod 4)
  A2 every pair of rows overlaps evenly (self-orthogonality, CSS condition for H_X = H_Z)
  A3 every row meets every ring in an even number of qubits (Eq. (A2); 0 or 2 for l >= 2, 0 or 4 for l = 1)
  A4 rank H = l(m-1); rank [H; R] = l(m-1) + 2l (ring operators independent of stabilizers); k = n - 2 rank H = 2l
  A5 hence (quadratic form) wt(c + r_x) = m|x| (mod 4) for every c in rowspace(H), x in F_2^{2l}
      -- implied by A1-A3 and wt(ring)=m via wt(sum v_i) = sum wt(v_i) - 2 sum_{i<j} |v_i & v_j| (mod 4);
      cross-checked on 4000 random (c, x) per code.
Part B, full code-state vectors |x> = sum_{c in rowspace H} |c + r_x>, enumerated exactly as integer bitmasks for
  (l,m) in {(1,7),(2,7),(3,7),(1,13),(2,13)}: for U in {S^n, H_{X,-Y}^n, H_{X,+Y}^n}, U|x> = lambda_x |x'>, with
  lambda_x computed amplitude by amplitude (all 2^{rank} amplitudes) and compared with the predicted
  tensor product of ring factors: S^n -> prod diag(1, i^m); H_{X,-Y}^n -> prod U(-m pi/4); H_{X,+Y}^n -> prod U(+m pi/4).
Part C, dense 2^14 state vector for BC(1,7): builds the four code states, checks they are stabilized (+1) by every
  check, applies the dense transversal operators qubit by qubit, and compares the 4x4 logical matrix (and leakage).
"""
import itertools
import numpy as np
from common import check_matrix, ring_matrix, rank, U_axis, X, Y, Z, S, HXmY, HXpY

rng = np.random.default_rng(20261019)
allok = True


def report(tag, cond):
    global allok
    print(("PASS " if cond else "FAIL ") + tag)
    allok &= bool(cond)


# ---------------- Part A ----------------
for m in (7, 13):
    for l in range(1, 7):
        Hm = check_matrix(l, m).astype(np.int64)
        R = ring_matrix(l, m).astype(np.int64)
        n = 2 * l * m
        w = Hm.sum(1)
        ov = Hm @ Hm.T
        rv = Hm @ R.T
        rH = rank(Hm)
        rHR = rank(np.vstack([Hm, R]))
        A1 = np.all(w == 8)
        A2 = np.all(ov % 2 == 0)
        A3 = np.all(rv % 2 == 0)
        vals = sorted(set(rv.flatten().tolist()))
        A4 = rH == l * (m - 1) and rHR == l * (m - 1) + 2 * l and n - 2 * rH == 2 * l
        # random cross-check of A5
        Hb = Hm.astype(np.uint8)
        Rb = R.astype(np.uint8)
        good = True
        for _ in range(4000):
            u = rng.integers(0, 2, l * m).astype(np.uint8)
            c = (u @ Hb) % 2
            x = rng.integers(0, 2, 2 * l).astype(np.uint8)
            v = (c + x @ Rb) % 2
            if int(v.sum()) % 4 != (m * int(x.sum())) % 4:
                good = False
                break
        report(f"A l={l} m={m:2d} n={n:3d}: wt8={A1} pair-even={A2} ring-even={A3} (ring overlaps {vals}) "
               f"rank={rH} rank[H;R]={rHR} k={n-2*rH}; random wt(c+r_x)=m|x| mod 4: {good}",
               A1 and A2 and A3 and A4 and good)


# ---------------- Part B ----------------
def popcount(a):
    a = a.copy()
    cnt = np.zeros_like(a)
    while np.any(a):
        cnt += a & 1
        a >>= 1
    return cnt


def rowspace_ints(B):
    """All elements of the rowspace of reduced basis B (rows as python ints)."""
    from common import row_basis
    Bb = row_basis(B)
    ints = [int("".join(str(int(b)) for b in row[::-1]), 2) for row in Bb]
    arr = np.zeros(1, dtype=np.int64)
    for g in ints:
        arr = np.concatenate([arr, arr ^ np.int64(g)])
    return arr


def ring_factor(kind, m):
    w8 = np.exp(1j * np.pi / 4)
    if kind == "S":
        return np.diag([1, 1j ** m])
    if kind == "HXmY":
        return U_axis(-m * np.pi / 4)
    if kind == "HXpY":
        return U_axis(m * np.pi / 4)


for (l, m) in [(1, 7), (2, 7), (3, 7), (1, 13), (2, 13)]:
    n = 2 * l * m
    Hm = check_matrix(l, m)
    R = ring_matrix(l, m)
    C = rowspace_ints(Hm)               # all 2^{l(m-1)} stabilizer X-supports
    ring_int = [int("".join(str(int(b)) for b in row[::-1]), 2) for row in R]
    ALL = (1 << n) - 1
    K = 2 * l
    for kind in ("S", "HXmY", "HXpY"):
        # predicted logical matrix = tensor product of ring factors (ring order = rows of R)
        F = ring_factor(kind, m)
        Mpred = np.array([[1.0 + 0j]])
        for _ in range(K):
            Mpred = np.kron(Mpred, F)
        ok_all = True
        for xbits in itertools.product((0, 1), repeat=K):
            rx = 0
            for k_, b in enumerate(xbits):
                if b:
                    rx ^= ring_int[k_]
            states = C ^ np.int64(rx)
            wts = popcount(states) % 4
            if kind == "S":
                # S^n |s> = i^{wt s} |s>
                if not np.all(wts == wts[0]):
                    ok_all = False
                    break
                lam = 1j ** int(wts[0])
                xprime = xbits
            else:
                # H_{X,-Y} = e^{-i pi/4} X S ; H_{X,+Y} = e^{+i pi/4} X S^dag (V1)
                if not np.all(wts == wts[0]):
                    ok_all = False
                    break
                if kind == "HXmY":
                    lam = np.exp(-1j * np.pi * n / 4) * 1j ** int(wts[0])
                else:
                    lam = np.exp(1j * np.pi * n / 4) * (-1j) ** int(wts[0])
                xprime = tuple(1 - b for b in xbits)  # X^n maps c+r_x -> c+r_x+ALL, ALL = sum of rings
                # the image set must be exactly the code-state support of |x'>
                rxp = 0
                for k_, b in enumerate(xprime):
                    if b:
                        rxp ^= ring_int[k_]
                img = np.sort(states ^ np.int64(ALL))
                if not np.array_equal(img, np.sort(C ^ np.int64(rxp))):
                    ok_all = False
                    break
            # compare with predicted matrix element <x'| M |x>; basis index: ring 0 is most significant
            idx = lambda bits: int("".join(map(str, bits)), 2)
            col = Mpred[:, idx(xbits)]
            exp = np.zeros_like(col)
            exp[idx(xprime)] = lam
            if not np.allclose(col, exp, atol=1e-12):
                ok_all = False
                break
        report(f"B l={l} m={m:2d}: {kind}^n on all {2**K} code states x {len(C)} amplitudes equals "
               f"tensor product of ring factor {np.round(F,3).tolist()}", ok_all)


# ---------------- Part C: dense BC(1,7) ----------------
l, m = 1, 7
n = 14
Hm = check_matrix(l, m)
R = ring_matrix(l, m)
C = rowspace_ints(Hm)
ring_int = [int("".join(str(int(b)) for b in row[::-1]), 2) for row in R]
N = 1 << n


def code_state(xbits):
    v = np.zeros(N, complex)
    rx = 0
    for k_, b in enumerate(xbits):
        if b:
            rx ^= ring_int[k_]
    v[C ^ np.int64(rx)] = 1.0
    return v / np.linalg.norm(v)


def apply_1q(v, G, q):
    # qubit q <-> bit q of the integer index
    t = v.reshape([2] * n)  # axis 0 = bit n-1 (most significant)
    ax = n - 1 - q
    t = np.moveaxis(np.tensordot(G, t, axes=([1], [ax])), 0, ax)
    return t.reshape(N)


def apply_pauli_support(v, P, supp):
    for q in supp:
        v = apply_1q(v, P, q)
    return v


basis = [code_state(b) for b in itertools.product((0, 1), repeat=2)]
stab_ok = True
for row in Hm:
    supp = np.nonzero(row)[0]
    for b in basis:
        for P in (X, Z):
            if not np.allclose(apply_pauli_support(b, P, supp), b):
                stab_ok = False
# ring operators act as logical X, Z on these states
ringop_ok = True
for k_, row in enumerate(R):
    supp = np.nonzero(row)[0]
    for xi, b in zip(itertools.product((0, 1), repeat=2), basis):
        zb = apply_pauli_support(b, Z, supp)
        if not np.allclose(zb, (-1) ** xi[k_] * b):
            ringop_ok = False
        xb = apply_pauli_support(b, X, supp)
        xf = list(xi)
        xf[k_] ^= 1
        if not np.allclose(xb, basis[int("".join(map(str, xf)), 2)]):
            ringop_ok = False
report("C BC(1,7) dense: four code states stabilized (+1) by all 14 checks", stab_ok)
report("C BC(1,7) dense: ring operators act as Z-bar (diag) and X-bar (flip) on the code basis", ringop_ok)
B = np.array(basis).T
for name, G, F in [("S", S, np.diag([1, 1j ** 7])), ("H_{X,-Y}", HXmY, U_axis(-7 * np.pi / 4)),
                   ("H_{X,+Y}", HXpY, U_axis(7 * np.pi / 4))]:
    imgs = []
    for b in basis:
        v = b
        for q in range(n):
            v = apply_1q(v, G, q)
        imgs.append(v)
    Img = np.array(imgs).T
    Mlog = B.conj().T @ Img
    leak = np.linalg.norm(Img - B @ Mlog)
    Mpred = np.kron(F, F)
    report(f"C BC(1,7) dense {name}^14: leakage {leak:.1e}, logical matrix = ring factor (x) ring factor exactly "
           f"[max dev {np.abs(Mlog-Mpred).max():.1e}]", leak < 1e-10 and np.allclose(Mlog, Mpred, atol=1e-10))

print("V2 ALL PASS" if allok else "V2 SOME FAIL")
if not allok:
    raise SystemExit(1)
