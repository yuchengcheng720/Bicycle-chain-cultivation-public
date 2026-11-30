"""Shared machinery for the exact weight-4 decision (w4x.py, zbar123b.py, zbar4.py), built on the
repository modules: the linear "T-branch" model comes from the switching module's
checks/catm3z/w3lin.py and magna_fast from magna_accel.

The linear model gives "malignant => necessary condition" for the T branches; this file tightens
the weight-3 conditions into an exact, vectorizable linear form valid for any weight k (premise:
z_pos itself has no contacts, LM.z_has_contacts = False, in which case the closure is the identity
and c_F is linear):

  Let W_glob = span{z_pos,det : pos relevant} (global, dim ~ 20). For each linear class a:
    G_a  = the linear hash (64-bit) of s_a,det reduced out of W_glob's complement;
    y_a  = (the coordinates of s_a,det in the W_glob basis, shifted << nobs) | s_a,obs
           (with G_a = 0, y exactly characterizes the (det, obs) signature);
    C_a  = the contact bits (only the positions where y(z_pos) != 0 are kept).
  F malignant => there is a leaf branch: postselected detectors all 0 and observable != 0. The
  leaf's (det, obs) = s_F XOR span{(z_det, z_obs)_pos : pos in supp C_F}.
  <=> (necessary condition, exact linear form): G_F = 0, and reducing y_F modulo
     M_F = span{y(z_pos) : pos in supp C_F} (detector bits high in the staircase basis) gives r
     with r's detector part = 0 and (r != 0 or M_F contains a nonzero vector with zero detector
     part).
  The hash only adds candidates (collisions), never misses any; every malignant verdict is handed
  to magna's exact evaluation.
"""
from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]                   # repository root
for _p in (str(REPO_ROOT / "switching"), str(REPO_ROOT / "magna_accel")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import magna_fast as mf  # noqa: E402

assert Path(mf.__file__).resolve().parent == (REPO_ROOT / "magna_accel").resolve(), \
    f"magna_fast must come from magna_accel, got {mf.__file__}"
from checks.catm3z.w3lin import Echelon, LinearModel, lin_hash  # noqa: E402


class Model:
    """The linear classes, each class's (G, y, C) triple, and the exact linear filter."""

    def __init__(self, magna_path: str, nobs: int, seed: int = 11):
        self.fc = fc = mf.FastCircuit(magna_path, nobs=nobs)
        self.fk = fk = mf.FrameKeys(fc)
        self.LM = LM = LinearModel(fc, fk)
        assert not LM.z_has_contacts, "z_pos itself has contacts: the closure is not the identity," \
                                      " the linear form of this filter does not hold"
        n, P = LM.n, LM.P
        nwd = LM.det.shape[1]
        sig = np.concatenate([LM.det[:n], LM.obs[:n, None], LM.ct[:n]], 1)
        u, lcls = np.unique(sig, axis=0, return_inverse=True)
        self.lcls = lcls = lcls.ravel()
        self.K = K = len(u)
        self.members = [[] for _ in range(K)]
        for i, c in enumerate(lcls):
            self.members[c].append(i)
        self.harmless = [k for k in range(K) if not u[k].any()]
        Dc = u[:, :nwd]
        Oc = u[:, nwd].astype(np.uint64)
        Cc = u[:, nwd + 1:]
        # the global W: the detector parts of the relevant z_pos
        eg = Echelon()
        for k in range(P):
            if LM.det_relevant[k]:
                eg.add(LM._row_int(LM.zdet[k]))
        pw, pm, rows = eg.packed(nwd)
        self.dimW = len(pw)
        nob = LM.nobs
        assert self.dimW + nob <= 63
        assert (Oc < (1 << nob)).all() and (LM.zobs < (1 << nob)).all()

        def proj(V):
            V = V.copy()
            X = np.zeros(len(V), np.uint64)
            for t in range(len(pw)):
                sel = (V[:, pw[t]] & pm[t]) != 0
                V[sel] ^= rows[t]
                X[sel] ^= np.uint64(1) << np.uint64(t)
            return V, X

        rng = np.random.default_rng(seed)
        Rh = rng.integers(0, 2 ** 63, LM.ndet, dtype=np.int64).astype(np.uint64) | (
            rng.integers(0, 2, LM.ndet).astype(np.uint64) << np.uint64(63))
        Vr, Xc = proj(Dc)
        self.G = lin_hash(Vr, Rh)
        self.Gexact0 = ~Vr.any(1)                   # the class's own det lies in W_glob (debugging)
        Vz, Xz = proj(LM.zdet)
        assert not Vz.any(), "the detector parts of z_pos should all lie in W_glob"
        self.nob = nob
        self.y = (Xc << np.uint64(nob)) | Oc
        yz = (Xz << np.uint64(nob)) | LM.zobs.astype(np.uint64)
        U = np.nonzero(yz != 0)[0]
        self.U = U
        bits = np.unpackbits(np.ascontiguousarray(Cc).view(np.uint8), axis=1, bitorder="little")[:, :P][:, U]
        nu = max(1, (len(U) + 63) // 64)
        pad = np.zeros((K, nu * 64 - len(U)), np.uint8)
        self.C = np.ascontiguousarray(np.packbits(np.concatenate([bits, pad], 1), axis=1,
                                                 bitorder="little")).view(np.uint64)
        self.nu = nu
        self.Yu = [int(v) for v in yz[U]]           # y(z_pos) of the j-th useful position
        self.J = len(set(self.Yu))
        self._cache: dict[int, tuple] = {}
        clos_nonempty = np.array([bool(self.C[k].any()) for k in range(K)])
        self.n_nonharmless = K - len(self.harmless)
        self.stats = dict(n_singles=n, n_positions=P, n_useful_positions=int(len(U)), n_distinct_zy=self.J,
                          dim_W_global=self.dimW,
                          n_linear_classes=K, n_harmless_classes=len(self.harmless),
                          n_harmless_members=int(sum(len(self.members[k]) for k in self.harmless)),
                          n_classes_with_contacts=int(clos_nonempty.sum()), z_has_contacts=bool(LM.z_has_contacts))

    # ---- exact linear filter -------------------------------------------------------------------
    def _basis(self, pres: int):
        r = self._cache.get(pres)
        if r is None:
            e = Echelon()
            m, j = pres, 0
            while m:
                if m & 1:
                    e.add(self.Yu[j])
                m >>= 1
                j += 1
            low = any(k < self.nob for k in e.piv)
            r = (e, low)
            if len(self._cache) < 2_000_000:
                self._cache[pres] = r
        return r

    def passes(self, G: np.ndarray, y: np.ndarray, CF: np.ndarray) -> np.ndarray:
        """G, y: (N,) uint64; CF: (N, nu) uint64. Returns (N,) bool (True = the necessary condition
        holds, hand to magna)."""
        ok = G == 0
        idx = np.nonzero(ok)[0]
        if len(idx) == 0:
            return ok
        key = np.concatenate([CF[idx], y[idx, None]], 1)
        uk, inv = np.unique(key, axis=0, return_inverse=True)
        nu = self.nu
        inv = inv.ravel()
        res = np.zeros(len(uk), bool)
        nob = self.nob
        lowmask = (1 << nob) - 1
        for t in range(len(uk)):
            p = int.from_bytes(np.ascontiguousarray(uk[t, :nu]).tobytes(), "little")
            v = int(uk[t, nu])
            e, low = self._basis(p)
            r = e.reduce(v)
            res[t] = (r >> nob) == 0 and ((r & lowmask) != 0 or low)
        ok[idx] = res[inv]
        return ok

    def set_sig(self, cls):
        """A combination of classes ((N, k) class numbers) -> (G, y, C)."""
        cls = np.asarray(cls)
        G = np.bitwise_xor.reduce(self.G[cls], axis=1)
        y = np.bitwise_xor.reduce(self.y[cls], axis=1)
        C = np.bitwise_xor.reduce(self.C[cls], axis=1)
        return G, y, C

    # ---- representatives and measures ----------------------------------------------------------
    def reps(self, cand: np.ndarray):
        """A k-tuple of classes -> member representatives with pairwise distinct noise categories;
        when none exists, valid = False."""
        fc, members = self.fc, self.members
        rep = np.array([m[0] for m in members], np.int64)
        R = rep[cand]
        cats = fc.cat[R]
        k = cand.shape[1]
        bad = np.zeros(len(cand), bool)
        for i in range(k):
            for j in range(i + 1, k):
                bad |= cats[:, i] == cats[:, j]
        valid = np.ones(len(cand), bool)
        for t in np.nonzero(bad)[0]:
            r = find_rep(fc, members, cand[t])
            if r is None:
                valid[t] = False
            else:
                R[t] = r
        return R, valid

    def cat_tables(self):
        fc = self.fc
        w = fc.prob / (1 - fc.pcat[fc.cat])
        cats = []
        for k in range(self.K):
            d = {}
            for i in self.members[k]:
                d[int(fc.cat[i])] = d.get(int(fc.cat[i]), np.zeros(2)) + np.array([1.0, w[i]])
            cats.append(d)
        return cats


def find_rep(fc, members, cl, cap: int = 200000):
    """Search member by member for a set of representatives with pairwise distinct categories
    (depth-first, at most cap nodes tried)."""
    cl = [int(c) for c in cl]
    seen = 0

    def rec(i, used, acc):
        nonlocal seen
        if i == len(cl):
            return list(acc)
        for x in members[cl[i]]:
            seen += 1
            if seen > cap:
                return None
            c = int(fc.cat[x])
            if c in used:
                continue
            r = rec(i + 1, used | {c}, acc + [x])
            if r is not None:
                return r
        return None

    return rec(0, frozenset(), [])


def set_partitions(items):
    items = list(items)
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for p in set_partitions(rest):
        yield [[first]] + p
        for i in range(len(p)):
            yield p[:i] + [[first] + p[i]] + p[i + 1:]


_PARTS: dict[int, list] = {}


def measure(cats, cl):
    """Sum over {i_1 in cl_1, ..., i_k in cl_k, the k noise categories pairwise distinct} of the
    products of v (cl of distinct classes; v = (1, w)) — Mobius inversion on the set partitions."""
    k = len(cl)
    if k not in _PARTS:
        _PARTS[k] = [(math.prod((-1) ** (len(B) - 1) * math.factorial(len(B) - 1) for B in p), p)
                     for p in set_partitions(range(k))]
    d = [cats[c] for c in cl]
    tot = np.zeros(2)
    for coef, p in _PARTS[k]:
        term = np.ones(2)
        for B in p:
            keys = set(d[B[0]].keys())
            for x in B[1:]:
                keys &= d[x].keys()
            s = np.zeros(2)
            for t in keys:
                v = np.ones(2)
                for x in B:
                    v = v * d[x][t]
                s += v
            term = term * s
            if not term.any():
                break
        tot += coef * term
    return tot


def measure_brute(fc, members, cl, w):
    """Direct member-by-member sum of measure (gates only)."""
    tot = np.zeros(2)
    for combo in itertools.product(*[members[c] for c in cl]):
        cs = [int(fc.cat[x]) for x in combo]
        if len(set(cs)) == len(cs):
            tot += np.array([1.0, float(np.prod([w[x] for x in combo]))])
    return tot


def chk_singles(fc, magna_path: Path, meta: dict) -> np.ndarray:
    """Among the full-circuit single faults, those belonging to the check segment: the step label
    of the fault's operation starts with check:; or the fault sits on another step while its noise
    channel (category) acts on a flag qubit. (Used only by w4x --scope touch; the check-segment
    filter checks/catm3z/mk_checkonly_acc.py widens the flag set to the accumulator roles.)"""
    step = op_steps(magna_path, meta, set(int(x) for x in fc.op if x >= 0))
    flags = {int(q) for q, r in meta["roles"].items() if r == "zflag"}
    catq: dict[int, set] = {}
    for i in range(fc.n):
        catq.setdefault(int(fc.cat[i]), set()).update(q for _, q in fc.paulis[i])
    out = np.zeros(fc.n, bool)
    lab_i = []
    for i in range(fc.n):
        o = int(fc.op[i])
        assert o >= 0, "there are report-type single faults; chk_singles does not handle them"
        s = step[o]
        lab_i.append(s)
        out[i] = s.startswith("check:") or bool(catq[int(fc.cat[i])] & flags)
    return out, lab_i


def op_steps(magna_path: Path, meta: dict, ops) -> dict:
    """magna instruction index (the load_circuit instruction subscript) -> step label (as in the
    acceptance pipeline's step_of_ops)."""
    import magna
    ins = magna.load_circuit(str(magna_path)).instructions
    lines = Path(magna_path).read_text().splitlines()
    tick_before = [0] * (len(lines) + 1)
    c = 0
    for i, ln in enumerate(lines):
        tick_before[i + 1] = c + (ln.strip() == "TICK")
        c = tick_before[i + 1]
    lab, off = meta["step_labels"], meta["tick_offset"]
    step = {}
    for o in ops:
        ln = int(str(ins[o].source).rsplit(":", 2)[-2])
        k = tick_before[ln - 1] - off
        step[o] = lab[k] if 0 <= k < len(lab) else ("input" if k < 0 else "tail")
    return step
