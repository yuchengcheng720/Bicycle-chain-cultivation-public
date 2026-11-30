# Linear "T-branch" model (necessary-condition filter) for exact weight-3 evaluation, plus
# bit-parallel Pauli-frame sweeping; imported by w3x_all.py.
"""Linear "T-branch" model used as a necessary-condition filter for exact weight-3 evaluation,
plus bit-parallel Pauli-frame sweeping.

Idea (pruning only; the final malignant verdict always goes to magna's exact evaluation):
  a frame carrying an X component X_q in front of a T/T_DAG satisfies T X_q = ((X_q + Y_q)/sqrt(2)) T
  (phase dropped), i.e. after the T it is the two branches X_q and X_q*Z_q. Record every qubit of
  every T/T_DAG line as a "position" pos=(line, q). If the circuit never turns Z into X after all
  T lines (no H, no record-controlled feedforward), a Z branch propagates to the end only flipping
  detectors/observables and never hits another T; then for a fault set F all leaf branches'
  (postselected detectors, observable) flips equal
    s_F XOR span{ z_pos : pos in supp(c_F) },
  where
    s_f = linear propagation signature of f with every T treated as the identity,
    c_f = the X components picked up at the T-line qubits in that same propagation ("contacts"),
    s_F, c_F are linear in F (per-fault XOR), z_pos = signature of propagating Z_q from after pos.
  If some z_pos itself creates contacts (the premise above fails), take the contact closure (a
  superset of the leaf set, still only a necessary condition).
  "accepted and wrong > 0" implies a leaf branch with postselected detectors all 0 and observable
  != 0 (branches with different measurement outcomes do not interfere; interference of
  same-outcome branches only lowers the probability).
  Hence (detectors only): malignant => s_F,det in span{ z_pos,det : pos in closure(supp c_F) }.
Frame propagation rules as in magna_fast.FrameKeys (CX/CZ/H/S conjugation, R/RX zeroing, drop Z
after M, drop X after MX, MPP, feedforward CX/CZ on rec), except T/T_DAG lines are not stopped:
contacts are recorded and propagation continues as the identity.
"""
from __future__ import annotations

import numpy as np


def _set(arr, row, i):
    arr[row, i >> 6] ^= np.uint64(1) << np.uint64(i & 63)


def bits_to_rows(B: np.ndarray, n: int) -> np.ndarray:
    """B: (nbits, W) uint64 bitset (column i = object i) -> (n, ceil(nbits/64)) uint64, one packed
    bit vector per row/object."""
    nb = B.shape[0]
    if nb == 0:
        return np.zeros((n, 1), np.uint64)
    u = np.unpackbits(B.view(np.uint8), axis=1, bitorder="little")[:, :n]       # (nb, n) 0/1
    nw = (nb + 63) // 64
    pad = np.zeros((nw * 64 - nb, n), np.uint8)
    p = np.packbits(np.concatenate([u, pad]).T, axis=1, bitorder="little")      # (n, nw*8)
    return np.ascontiguousarray(p).view(np.uint64)


class LinearModel:
    """One bit-parallel linear frame sweep over all single faults of fc (and the Z branch of every
    position).

    Attributes: det[n+P, nwd], obs[n+P] (int, <= 64 observables), ct[n+P, nwc] (contacts); the
    first n rows are single faults, the last P rows are the z_pos.
    """

    def __init__(self, fc, fk):
        self.fc, self.fk = fc, fk
        ops = fk.ops
        self.tlines = [li for li, p in enumerate(ops) if p is not None and p[0] in ("T", "T_DAG")]
        self.pos = []
        self.pos_of = {}
        for li in self.tlines:
            for q in ops[li][1]:
                self.pos_of[(li, q)] = len(self.pos)
                self.pos.append((li, q))
        P = len(self.pos)
        n = fc.n
        N = n + P
        self.n, self.P, self.N = n, P, N
        W = (N + 63) // 64
        nq = 1 + max(max((q for p in ops if p is not None and p[0] in ("H", "S", "S_DAG", "R", "RX", "T", "T_DAG", "M", "MX", "MY")
                          for q in p[1]), default=0),
                     max((q for p in ops if p is not None and p[0] in ("CX", "CZ") for ab in p[1] for q in ab if not isinstance(q, str)),
                         default=0),
                     max(((m.bit_length() - 1) for p in ops if p is not None and p[0] == "MPP" for pr in p[1] for m in pr if m),
                         default=0))
        X = np.zeros((nq, W), np.uint64)
        Z = np.zeros((nq, W), np.uint64)
        RF = np.zeros((fk.nrec, W), np.uint64)
        CT = np.zeros((P, W), np.uint64)
        inj: dict[int, list] = {}
        for i in range(n):
            if fc.report[i] is not None:
                r = int(fc.report[i][1:])
                inj.setdefault(fk.rec_line[r] + 1, []).append((i, (), r))
            else:
                inj.setdefault(int(fc.op[i]) + 1, []).append((i, fc.paulis[i], None))
        for k, (li, q) in enumerate(self.pos):
            inj.setdefault(li + 1, []).append((n + k, (("Z", q),), None))
        one = np.uint64(1)
        for li in range(len(ops) + 1):
            for i, paulis, r in inj.get(li, ()):
                w, b = i >> 6, one << np.uint64(i & 63)
                if r is not None:
                    RF[r, w] ^= b
                for kind, q in paulis:
                    if kind in "XY":
                        X[q, w] ^= b
                    if kind in "ZY":
                        Z[q, w] ^= b
            if li == len(ops):
                break
            p = ops[li]
            if p is None:
                continue
            name, tg = p[0], p[1]
            if name == "CX":
                for a, b2 in tg:
                    if isinstance(a, str):
                        X[b2] ^= RF[p[2] + int(a[4:-1])]
                    else:
                        X[b2] ^= X[a]
                        Z[a] ^= Z[b2]
            elif name == "CZ":
                for a, b2 in tg:
                    if isinstance(a, str):
                        Z[b2] ^= RF[p[2] + int(a[4:-1])]
                    elif isinstance(b2, str):
                        Z[a] ^= RF[p[2] + int(b2[4:-1])]
                    else:
                        Z[b2] ^= X[a]
                        Z[a] ^= X[b2]
            elif name == "H":
                for q in tg:
                    t = X[q].copy()
                    X[q] = Z[q]
                    Z[q] = t
            elif name in ("S", "S_DAG"):
                for q in tg:
                    Z[q] ^= X[q]
            elif name in ("R", "RX"):
                for q in tg:
                    X[q] = 0
                    Z[q] = 0
            elif name in ("X", "Y", "Z"):
                pass
            elif name in ("T", "T_DAG"):
                for q in tg:
                    CT[self.pos_of[(li, q)]] = X[q]
            elif name == "M":
                for q, r in zip(tg, p[2]):
                    RF[r] ^= X[q]
                    Z[q] = 0
            elif name == "MX":
                for q, r in zip(tg, p[2]):
                    RF[r] ^= Z[q]
                    X[q] = 0
            elif name == "MY":
                for q, r in zip(tg, p[2]):
                    RF[r] ^= X[q] ^ Z[q]
            elif name == "MPP":
                for (px, pz), r in zip(tg, p[2]):
                    acc = np.zeros(W, np.uint64)
                    q = 0
                    m = pz
                    while m:
                        if m & 1:
                            acc ^= X[q]
                        m >>= 1
                        q += 1
                    q = 0
                    m = px
                    while m:
                        if m & 1:
                            acc ^= Z[q]
                        m >>= 1
                        q += 1
                    RF[r] ^= acc
            else:
                raise ValueError(f"LinearModel: unhandled instruction {name!r}")
        # postselected detectors and observables
        D = np.zeros((len(fk.post), W), np.uint64)
        for b, j in enumerate(fk.post):
            m, r = fk.det[j], 0
            while m:
                if m & 1:
                    D[b] ^= RF[r]
                m >>= 1
                r += 1
        O = np.zeros((len(fk.obs), W), np.uint64)
        for b, mm in enumerate(fk.obs):
            m, r = mm, 0
            while m:
                if m & 1:
                    O[b] ^= RF[r]
                m >>= 1
                r += 1
        self.ndet, self.nobs = len(fk.post), len(fk.obs)
        self.det = bits_to_rows(D, N)
        ob = bits_to_rows(O, N)
        self.obs = ob[:, 0].astype(np.uint64)
        self.ct = bits_to_rows(CT, N)
        # contacts of z_pos itself (premise check) and the closure
        zc = self.ct[n:]
        self.z_has_contacts = bool((zc != 0).any())
        self.zdet = self.det[n:]
        self.zobs = self.obs[n:]
        self.det_relevant = (self.zdet != 0).any(1)                     # detector part of z_pos nonzero
        clos = [self._row_int(zc[k]) | (1 << k) for k in range(P)]
        changed = True
        while changed:                                                  # closure: pos -> pos ∪ contacts of z_pos ∪ ...
            changed = False
            for k in range(P):
                m, acc, j = clos[k], clos[k], 0
                while m:
                    if m & 1:
                        acc |= clos[j]
                    m >>= 1
                    j += 1
                if acc != clos[k]:
                    clos[k] = acc
                    changed = True
        self.clos = clos
        self.relmask = sum(1 << k for k in range(P) if self.det_relevant[k])

    @staticmethod
    def _row_int(row) -> int:
        return int.from_bytes(np.ascontiguousarray(row).tobytes(), "little")

    def contacts_int(self, i: int) -> int:
        return self._row_int(self.ct[i])

    def closure(self, m: int) -> int:
        acc, j = 0, 0
        while m:
            if m & 1:
                acc |= self.clos[j]
            m >>= 1
            j += 1
        return acc

    def det_int(self, i: int) -> int:
        return self._row_int(self.det[i])


class Echelon:
    """GF(2) row-echelon basis (Python ints), packable into arrays for vectorized reduction."""

    def __init__(self, vecs=()):
        self.piv: dict[int, int] = {}
        for v in vecs:
            self.add(v)

    def reduce(self, v: int) -> int:
        while v:
            h = v.bit_length() - 1
            b = self.piv.get(h)
            if b is None:
                return v
            v ^= b
        return 0

    def add(self, v: int) -> bool:
        v = self.reduce(v)
        if v:
            self.piv[v.bit_length() - 1] = v
            return True
        return False

    def packed(self, nw: int):
        """Pivots high to low: returns (pivot_word, pivot_mask, rows[k, nw])."""
        ks = sorted(self.piv, reverse=True)
        rows = np.zeros((len(ks), nw), np.uint64)
        for t, k in enumerate(ks):
            rows[t] = np.frombuffer(self.piv[k].to_bytes(nw * 8, "little"), np.uint64)
        return np.array([k >> 6 for k in ks], np.int64), np.array([np.uint64(1) << np.uint64(k & 63) for k in ks], np.uint64), rows


def reduce_rows(V: np.ndarray, H: np.ndarray, ech_packed, hb: np.ndarray):
    """Row-reduce V (packed rows) against the basis complement, updating the linear hash H in step
    (hb = the basis vectors' hashes). Works on copies in place and returns them."""
    pw, pm, rows = ech_packed
    V = V.copy()
    H = H.copy()
    for t in range(len(pw)):
        sel = (V[:, pw[t]] & pm[t]) != 0
        if sel.any():
            V[sel] ^= rows[t]
            H[sel] ^= hb[t]
    return V, H


def lin_hash(V: np.ndarray, R: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Linear hash: h(v) = XOR_{bit i in v} R[i] (GF(2)-linear, v XOR w -> h(v) XOR h(w)).
    V: (m, nw) uint64."""
    m, nw = V.shape
    out = np.zeros(m, np.uint64)
    nb = R.shape[0]
    for s in range(0, m, chunk):
        u = np.unpackbits(np.ascontiguousarray(V[s:s + chunk]).view(np.uint8), axis=1, bitorder="little")[:, :nb].astype(bool)
        acc = np.zeros(u.shape[0], np.uint64)
        for i in np.nonzero(u.any(0))[0]:
            acc[u[:, i]] ^= R[i]
        out[s:s + chunk] = acc
    return out
