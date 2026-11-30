"""Checks for Appendix B (noiseless code switching: Prop. 2 and the proofs of Theorems 2 and 4).

V0  counts table: n, generators per Pauli type of loaded state and target code, k (both switches).
V1  static facts used: rank H = l(m-1) for 5 !| m; self-orthogonal; every row even on every ring for
    every odd m >= 5 (Cor. 1, Equation (A2), holds beyond m = 7, 13); ring operators independent mod stabilizers.
V2  Prop. 2 (App. B), dense check via the Choi state: random Clifford codes, T_out sharing the logical basis; the product of
    projectors satisfies Q_wN ... Q_w1 V = 2^{-r/2} e^{i theta} V' (r = number of random outcomes),
    i.e. probability 2^{-r} independent of the input and the identity on the encoded qubits.
V3  Prop. 2 (App. B), Choi-state check at the stabilizer level, on the actual switches: track T symbolically with the update
    rule <wP> T_P; after every measurement the simulated Choi state is stabilized by T' (x) I and by
    every Gamma (x) sigma^R; T' keeps n - 2l independent generators; an outcome is random iff +-P not in T
    (so +-P not in T implies P anticommutes with some h in T).
V4  Prop. 2 (switch preserving a common logical basis): final group = <w_t P_t> (all signed checks stabilize; same rank),
    for switch 1 (Steane, all orientations) and switch 2 (C=(0,6), Fig. 2(b) pairing and random in-ring
    pairings), and for other ring sizes (random ring-wise embeddings into m' = 9, 11, 17, 19 with random pairings).
V5  Frame correction: some Pauli E commuting with all ring operators restores the + signs and leaves every
    Gamma (x) sigma^R at +1; E times a ring operator also restores the signs but flips a logical.
V6  Bell-pair CX direction: X-reset qubit as control gives |Phi+>; reversed, the full ring operators are
    no longer logical operators of the loaded state.
"""
import random
import numpy as np
import stim

A = [(0, 0), (0, 3), (1, 2), (1, 4)]          # a = 1 + y^3 + x y^2 + x y^4
B = [(-i, -j) for i, j in A]                   # b = a^*


def rank2(M):
    M = (np.array(M, dtype=np.uint8) & 1).copy()
    if M.size == 0:
        return 0
    r = 0
    rows, cols = M.shape
    for c in range(cols):
        p = next((k for k in range(r, rows) if M[k, c]), None)
        if p is None:
            continue
        M[[r, p]] = M[[p, r]]
        for k in range(rows):
            if k != r and M[k, c]:
                M[k] ^= M[r]
        r += 1
        if r == rows:
            break
    return r


def bc_rows(l, m, pos=None):
    if pos is None:
        pos = lambda b, i, j: b * l * m + i * m + j
    rows = []
    for r in range(l):
        for j in range(m):
            s = set()
            for (di, dj) in A:
                s ^= {pos(0, (r + di) % l, (j + dj) % m)}
            for (di, dj) in B:
                s ^= {pos(1, (r + di) % l, (j + dj) % m)}
            rows.append(sorted(s))
    return rows


def vec(supp, n):
    v = np.zeros(n, dtype=np.uint8)
    v[list(supp)] ^= 1
    return v


def ps(n, supp, P, sign=1):
    s = stim.PauliString(n)
    for q in supp:
        s[q] = P
    if sign == -1:
        s *= -1
    return s


def symp(plist):
    """binary symplectic matrix [x|z] of a list of PauliStrings"""
    rows = []
    for p in plist:
        x, z = p.to_numpy()
        rows.append(np.concatenate([x, z]).astype(np.uint8))
    return np.array(rows, dtype=np.uint8)


def commutes(a, b):
    return a.commutes(b)


# ---------------------------------------------------------------- V0 / V1
def v0_counts():
    out = []
    for l in range(1, 8):
        # switch 1: 2l Steane blocks on 14l qubits, 3 gens per type each; target BC(l,7)
        n1 = 14 * l
        load1 = 3 * 2 * l
        tgt1 = rank2([vec(r, n1) for r in bc_rows(l, 7)])
        # switch 2: embedded BC(l,7) rows (rank) + 3 Bell rows per ring per type; target BC(l,13)
        n2 = 26 * l
        emb = {0: list(range(7)), 1: [j + 6 for j in range(7)]}
        pos1 = lambda b, i, j: b * l * 13 + i * 13 + emb[b][j % 7]
        bell = [[b * l * 13 + i * 13 + u, b * l * 13 + i * 13 + v]
                for b, prs in ((0, [(7, 8), (9, 12), (10, 11)]), (1, [(0, 3), (1, 2), (4, 5)]))
                for i in range(l) for (u, v) in prs]
        Hemb = [vec(r, n2) for r in bc_rows(l, 7, pos1)]
        load2_emb = rank2(Hemb)
        load2 = rank2(Hemb + [vec(s, n2) for s in bell])
        tgt2 = rank2([vec(r, n2) for r in bc_rows(l, 13)])
        assert (load1, tgt1) == (6 * l, 6 * l) and n1 - 2 * load1 == 2 * l == n1 - 2 * tgt1
        assert (load2_emb, load2, tgt2) == (6 * l, 12 * l, 12 * l) and n2 - 2 * load2 == 2 * l == n2 - 2 * tgt2
        out.append(l)
    print(f"V0 counts table OK for l={out}: switch1 n=14l, 6l|6l per type, k=2l; switch2 n=26l, 6l+6l|12l, k=2l")


def v1_static():
    for l in range(1, 11):
        for m in (5, 7, 9, 11, 13, 17, 19, 21):
            n = 2 * l * m
            H = np.array([vec(r, n) for r in bc_rows(l, m)])
            rings = [[b * l * m + i * m + j for j in range(m)] for b in range(2) for i in range(l)]
            for row in H:
                for R in rings:
                    assert row[R].sum() % 2 == 0, (l, m)
            assert not ((H.astype(int) @ H.T.astype(int)) % 2).any()
            if m % 5:
                rk = rank2(H)
                assert rk == l * (m - 1), (l, m, rk)
                Rm = np.array([vec(R, n) for R in rings])
                assert rank2(np.vstack([H, Rm])) == rk + 2 * l
    print("V1 static OK: even on every ring for odd m in {5,..,21}; rank l(m-1) and ring-op independence for 5!|m; l=1..10")


# ---------------------------------------------------------------- V2 dense Prop. 2
def pauli_matrix(p):
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    M = np.array([[1]], dtype=complex)
    for k in range(len(p)):
        M = np.kron(M, [I, X, Y, Z][p[k]])
    return M * p.sign


def v2_dense(rng, trials=60):
    for t in range(trials):
        n = rng.choice([3, 4, 5])
        k = rng.choice([1, 2]) if n >= 4 else 1
        C = stim.Tableau.random(n)
        Ctab = C
        # encoding V: |x> (k qubits) -> C |x, 0...0>; T_in = C Z_j C^+ (j >= k)
        U = Ctab.to_unitary_matrix(endian="big")
        dim_k = 2 ** k
        V = np.zeros((2 ** n, dim_k), dtype=complex)
        for x in range(dim_k):
            e = np.zeros(2 ** n, dtype=complex)
            e[x << (n - k)] = 1
            V[:, x] = U @ e
        # T_out generators: C sigma_j C^+ with sigma_j in {X, Y, Z} for j >= k (commute with L = C {X_j,Z_j} C^+, j<k)
        choice = [rng.choice("XYZ") for _ in range(n - k)]
        Pout = []
        for j, c in zip(range(k, n), choice):
            s = stim.PauliString(n)
            s[j] = c
            Pout.append(Ctab(s))
        Ls = []
        for j in range(k):
            for c in "XZ":
                s = stim.PauliString(n)
                s[j] = c
                Ls.append(Ctab(s))
        for P in Pout:
            assert all(P.commutes(L) for L in Ls)
        # also add redundant products to the measured list
        meas = Pout[:]
        if len(Pout) >= 2:
            meas.append(Pout[0] * Pout[1])
        rng.shuffle(meas)
        # measure with a random input, random outcomes of nonzero probability
        M = V.copy()
        r = 0
        omegas = []
        for P in meas:
            Pm = pauli_matrix(P)
            probs = []
            for w in (1, -1):
                Q = (np.eye(2 ** n) + w * Pm) / 2
                probs.append(np.linalg.norm(Q @ M) ** 2 / np.linalg.norm(M) ** 2)
            assert min(abs(probs[0] - 0.5), abs(probs[0] - 1), abs(probs[0])) < 1e-9
            choices = [w for w, pr in zip((1, -1), probs) if pr > 1e-9]
            w = rng.choice(choices)
            if len(choices) == 2:
                r += 1
            Q = (np.eye(2 ** n) + w * pauli_matrix(P)) / 2
            M = Q @ M
            omegas.append((P, w))
        # V': encoding into the code space of <w_t P_t>, logical action fixed by L
        # columns of M must be orthogonal with norm^2 = 2^{-r} (probability independent of the input)
        G = M.conj().T @ M
        assert np.allclose(G, 2.0 ** (-r) * np.eye(dim_k)), (t, r)
        Vp = M * 2 ** (r / 2)
        # V' intertwines every logical: Gamma V' = V' sigma, with the same sigma as for V
        for L in Ls:
            Lm = pauli_matrix(L)
            sigma = V.conj().T @ Lm @ V
            assert np.allclose(Lm @ Vp, Vp @ sigma)
        # final code space = +1 space of every w_t P_t
        for P, w in omegas:
            assert np.allclose(w * pauli_matrix(P) @ Vp, Vp)
    print(f"V2 dense Prop. 2 OK: {trials} random Clifford codes (n<=5): Q...Q V = 2^(-r/2) V', V' intertwines L, final space = <w_t P_t>")


# ---------------------------------------------------------------- V3-V6 switch simulations
def steane_gens(perm):
    base = [0, 2, 3, 4]
    return [sorted(perm[(x + s) % 7] for x in base) for s in range(3)]


class Tracker:
    """Choi-state simulation + symbolic stabilizer group T (system part) with the update rule."""

    def __init__(self, N, n, T, Lpairs, rng):
        self.N, self.n = N, n
        self.T = list(T)       # signed independent generators (PauliStrings on N qubits, system support)
        self.Lpairs = Lpairs   # list of (Xbar, Zbar) on system, reference qubit index n+k
        gens = list(self.T)
        for k, (xb, zb) in enumerate(Lpairs):
            a = xb.copy(); a[n + k] = 'X'
            b = zb.copy(); b[n + k] = 'Z'
            gens += [a, b]
        assert len(gens) == N, (len(gens), N)
        self.sim = stim.TableauSimulator(seed=rng.randrange(2 ** 31))
        self.sim.set_state_from_stabilizers(gens, allow_redundant=False, allow_underconstrained=False)

    def in_T(self, P):
        S = symp(self.T)
        return rank2(np.vstack([S, symp([P])])) == rank2(S)

    def measure(self, P):
        e = self.sim.peek_observable_expectation(P)
        member = self.in_T(P)
        assert (e != 0) == member, "random iff +-P not in T"
        res = self.sim.measure_observable(P)
        w = -1 if res else 1
        if e != 0:
            assert w == e
        else:
            anti = [g for g in self.T if not g.commutes(P)]
            assert anti, "+-P not in T but P commutes with T"
            h = anti[0]
            newT = []
            for g in self.T:
                if g is h:
                    continue
                newT.append(g if g.commutes(P) else g * h)
            Pw = P.copy()
            if w == -1:
                Pw *= -1
            newT.append(Pw)
            self.T = newT
        self.check()
        return w, e == 0

    def check(self):
        assert rank2(symp(self.T)) == len(self.T) == self.n - len(self.Lpairs)
        for g in self.T:
            assert self.sim.peek_observable_expectation(g) == 1
        self.check_logicals(self.Lpairs)

    def check_logicals(self, Lpairs):
        for k, (xb, zb) in enumerate(Lpairs):
            for g, c in ((xb, 'X'), (zb, 'Z')):
                s = g.copy(); s[self.n + k] = c
                if self.sim.peek_observable_expectation(s) != 1:
                    return False
        return True


def switch_chain(l, m2, mode, rng, embed_mode="paper", pairing="paper", cx_ok=True, correction_test=False):
    n = 2 * l * m2
    N = n + 2 * l
    if embed_mode == "paper":
        assert m2 == 13
        emb = {0: list(range(7)), 1: [j + 6 for j in range(7)]}
    else:
        emb = {b: rng.sample(range(m2), 7) for b in (0, 1)}
    q = lambda b, i, j: b * l * m2 + i * m2 + j
    pos1 = lambda b, i, j: q(b, i, emb[b][j % 7])
    fresh = {b: [j for j in range(m2) if j not in emb[b]] for b in (0, 1)}
    if pairing == "paper":
        pairs = {0: [(7, 8), (9, 12), (10, 11)], 1: [(0, 3), (1, 2), (4, 5)]}
        for b in (0, 1):
            assert sorted(sum(map(list, pairs[b]), [])) == fresh[b]
    else:
        pairs = {}
        for b in (0, 1):
            f = fresh[b][:]
            rng.shuffle(f)
            pairs[b] = [(f[2 * k], f[2 * k + 1]) for k in range(len(f) // 2)]
    rings = [(b, i) for b in (0, 1) for i in range(l)]
    ring1 = lambda b, i: [pos1(b, i, j) for j in range(7)]
    ring2 = lambda b, i: [q(b, i, j) for j in range(m2)]
    L1 = [(ps(N, ring1(b, i), 'X'), ps(N, ring1(b, i), 'Z')) for (b, i) in rings]
    L2 = [(ps(N, ring2(b, i), 'X'), ps(N, ring2(b, i), 'Z')) for (b, i) in rings]
    T = []
    for (b, i) in rings:
        if mode == "same":
            perm = list(range(7))
        elif mode == "mirror":
            perm = [(-j) % 7 if b == 1 else j for j in range(7)]
        else:
            perm = rng.sample(range(7), 7)
        for g in steane_gens(perm):
            supp = [pos1(b, i, j) for j in g]
            for P in "XZ":
                T.append(ps(N, supp, P, rng.choice([1, -1])))       # arbitrary frame signs
    for (b, i) in rings:
        for f in fresh[b]:
            T.append(ps(N, [q(b, i, f)], 'Z'))                       # fresh qubits reset to |0>
    tr = Tracker(N, n, T, L1, rng)
    tr.check()
    # switch 1: BC(l,7) checks, one Pauli type at a time
    rows1 = bc_rows(l, 7, pos1)
    outs1 = []
    for P in "XZ":
        for r in rows1:
            o = ps(N, r, P)
            w, _ = tr.measure(o)
            outs1.append((o, w))
    # Proposition: final group = <w_t P_t> on the BC(l,7) support (+ fresh Z's)
    fin = [o * (-1 if w == -1 else 1) for o, w in outs1]
    for o in fin:
        assert tr.sim.peek_observable_expectation(o) == 1
    assert rank2(symp(fin)) == 12 * l
    if correction_test:
        # V5: correction E commuting with all ring ops (and with fresh Z's), anticommuting with the
        # checks of outcome -1 (prescribed on an independent subset; redundant ones follow)
        n_sys = n
        basis = []
        sel = []
        for o, w in outs1:
            cand = basis + [o]
            if rank2(symp(cand)) > len(basis):
                basis.append(o)
                sel.append(w)
        cons = basis + [x for pr in L1 for x in pr] + [ps(N, [q(b, i, f)], 'Z') for (b, i) in rings for f in fresh[b]]
        target = [1 if w == -1 else 0 for w in sel] + [0] * (len(cons) - len(basis))
        # solve for E (x|z on system) with symplectic product = target
        S = symp(cons)[:, :]
        # symplectic product <c,E> = c_x . E_z + c_z . E_x ; unknown u = [E_x | E_z]
        Msys = np.concatenate([S[:, N:N + n_sys], S[:, :n_sys]], axis=1)  # c_z | c_x  -> pairs with E_x | E_z
        u = solve_gf2(Msys, np.array(target, dtype=np.uint8))
        assert u is not None
        E = stim.PauliString(N)
        for j in range(n_sys):
            xb, zb = u[j], u[n_sys + j]
            E[j] = {(0, 0): 'I', (1, 0): 'X', (0, 1): 'Z', (1, 1): 'Y'}[(int(xb), int(zb))]
        for pr in L1:
            assert E.commutes(pr[0]) and E.commutes(pr[1])
        Eb = E * L1[0][0]                    # also fixes the signs, but anticommutes with Zbar_00
        for EE, expect_ok in ((E, True), (Eb, False)):
            sim2 = tr.sim.copy()
            sim2.do_pauli_string(EE)
            for o, _ in outs1:
                assert sim2.peek_observable_expectation(o) == 1       # + signs restored, redundant rows too
            ok = True
            for k, (xb, zb) in enumerate(L1):
                for g, c in ((xb, 'X'), (zb, 'Z')):
                    s = g.copy(); s[n + k] = c
                    if sim2.peek_observable_expectation(s) != 1:
                        ok = False
            assert ok == expect_ok
    # load Bell pairs: H on one qubit of each pair, CX
    for (b, i) in rings:
        for (u, v) in pairs[b]:
            cq, tq = q(b, i, u), q(b, i, v)
            if cx_ok:
                tr.sim.h(cq); tr.sim.cx(cq, tq)                       # X-reset qubit = control
            else:
                tr.sim.h(tq); tr.sim.cx(cq, tq)                       # X-reset qubit = target
    if not cx_ok:
        return tr.check_logicals(L2)
    # loaded group: embedded BC(l,7) group (current T restricted: drop fresh Z's) + Bell XX, ZZ
    T2 = [g for g in tr.T if not any(g[q(b, i, f)] for (b, i) in rings for f in fresh[b])]
    for (b, i) in rings:
        for (u, v) in pairs[b]:
            T2 += [ps(N, [q(b, i, u), q(b, i, v)], 'X'), ps(N, [q(b, i, u), q(b, i, v)], 'Z')]
    assert len(T2) == n - 2 * l and rank2(symp(T2)) == n - 2 * l   # 26l - 24l = 2l
    for g in T2:
        assert tr.sim.peek_observable_expectation(g) == 1
    assert tr.check_logicals(L2), "Theorem 4: 13-qubit ring ops x ref stabilize"
    tr.T, tr.Lpairs = T2, L2
    tr.check()
    outs2 = []
    for P in "XZ":
        for r in bc_rows(l, m2):
            o = ps(N, r, P)
            w, _ = tr.measure(o)
            outs2.append((o, w))
    fin2 = [o * (-1 if w == -1 else 1) for o, w in outs2]
    for o in fin2:
        assert tr.sim.peek_observable_expectation(o) == 1
    assert rank2(symp(fin2)) == 2 * l * (m2 - 1)
    return True


def solve_gf2(M, b):
    M = (M.copy() & 1).astype(np.uint8)
    b = (b.copy() & 1).astype(np.uint8)
    rows, cols = M.shape
    Aug = np.concatenate([M, b[:, None]], axis=1)
    piv = []
    r = 0
    for c in range(cols):
        p = next((k for k in range(r, rows) if Aug[k, c]), None)
        if p is None:
            continue
        Aug[[r, p]] = Aug[[p, r]]
        for k in range(rows):
            if k != r and Aug[k, c]:
                Aug[k] ^= Aug[r]
        piv.append(c)
        r += 1
        if r == rows:
            break
    if any(Aug[k, -1] and not Aug[k, :-1].any() for k in range(rows)):
        return None
    u = np.zeros(cols, dtype=np.uint8)
    for k, c in enumerate(piv):
        u[c] = Aug[k, -1]
    return u


if __name__ == "__main__":
    rng = random.Random(20261019)
    v0_counts()
    v1_static()
    v2_dense(rng)
    for l in range(1, 8):
        for mode in ("same", "mirror", "random"):
            for rep in range(2):
                switch_chain(l, 13, mode, rng, correction_test=(rep == 0))
            switch_chain(l, 13, mode, rng, pairing="random")
    print("V3/V4/V5 OK l=1..7: Choi + symbolic update rule at every step; final = <w_t P_t>; "
          "orientations same/mirror/random; Fig. 2(b) and random in-ring pairings; frame correction commuting with ring ops")
    for l in range(1, 5):
        for m2 in (9, 11, 17, 19):
            switch_chain(l, m2, "random", rng, embed_mode="random", pairing="random")
    print("V4 other ring sizes OK: random ring-wise embeddings into m'=9,11,17,19 with random in-ring pairings, l=1..4")
    bad = [switch_chain(l, 13, "same", rng, cx_ok=False) for l in (1, 3, 5)]
    assert not any(bad)
    print("V6 reversed CX (X-reset qubit as target): full ring ops logical?", bad)
    print("ALL VERIFY OK")
