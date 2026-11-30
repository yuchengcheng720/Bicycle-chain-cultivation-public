"""Fast-call layer over magna (exact evaluation for true-T circuits).

Compile once, evaluate arbitrary combinations of single faults exactly via batched native calls,
and deduplicate combinations by Pauli-frame equivalence class. All exhaustive enumeration and
sampling of true-T (non-Clifford) circuits goes through this module.

Usage (a Python environment with the vendored patched magna installed; see this directory's README):

    import magna_fast as mf                              # sys.path includes magna_accel
    fc = mf.FastCircuit("X.magna", nobs=1)               # compile once; singles table = all noise categories x alternatives
    acc, err = fc.evaluate([[i], [i, j], ...])           # any combination (lists of single-fault indices) -> exact
                                                          # "accepted" / "accepted and wrong" (numpy)
    fk = mf.FrameKeys(fc)                                 # Pauli-frame equivalence key per single fault (propagated to
                                                          # the first row where an X meets a T, or to the circuit end)
    res = mf.exhaustive_w2(fc, fk)                        # full weight-2 enumeration (equivalence-class dedup +
                                                          # memoization), item-by-item identical to per-pair enumeration

"Importing this module is the fast path": FastCircuit requires magna with the native batch entry
`_native.sample_selected_many` (vendored patch magna-5684747-bc.selmany1). When it is missing, the
default is to raise MagnaBatchUnavailable with installation instructions; only an explicit
`allow_slow=True` falls back to per-combo native calls (2-3x slower) with a RuntimeWarning.
For a natively built variant use `use_variant(<output dir of build_native.sh>)`, called before
the first use of magna.

Three speedup layers:
  1. bypass the Python outer layer: each call no longer builds a NoiseDraw, assembles a result
     dict, or reads back execution state (the _history_result / _sync_execution of
     CompiledCircuit.sample); the native entry is called directly;
  2. native batch patch (sample_selected_many.hpp, shipped at vendor/magna/): an int64 index
     matrix is passed in once, the C++ inner loop runs run.sample(noise_actions(...)), and a
     float64 array is returned (vectorized read-back); no Python objects are created;
  3. equivalence-class dedup: two faults that leave the same Pauli frame at the first
     non-commuting T row and flipped the same measurement records before it give the same result
     in any combination (frame propagation inside a Clifford stretch is the identity
     transformation); combinations are merged by row (frames multiply, records XOR) into a
     canonical key looked up in a memo table, and magna is called only for keys not seen before.
     Faults that propagate to the end keep only (postselected detector flips, observable flips).

Correctness: equivalence-class dedup has been verified exhaustively against the brute gate
(direct per-pair evaluation) for weight 2 (double and zflag first stage); weight 3 was only spot
checked. Run a new circuit through the brute gate before using dedup on it for the first time
(the procedure in tests/test_gate.py, or the gate.py CLI).
"""
from __future__ import annotations

import os
import random
import re
import sys
import time
import warnings
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

OPTS = {"max_path_bits": 65536, "max_doubled_path_bits": 131072, "max_quotient_rank": 12, "max_terms": 4096}
PATCH_TAG = "bc.selmany1"
BATCH_ENTRY = "sample_selected_many"
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent                  # release repo root; the wheels and patch chain live at _ROOT/vendor/magna/
_magna = None
_variant: str | None = None


class MagnaBatchUnavailable(ImportError):
    """The installed (or use_variant-selected) magna lacks the native batch entry sample_selected_many."""


def _install_hint() -> str:
    if sys.platform == "win32":      # Windows build (win_amd64; cp313 is the shipped one, see vendor/magna/PROVENANCE.md)
        tag = f"cp{sys.version_info[0]}{sys.version_info[1]}"
        pat, pip = f"magna_quantum-*-{tag}-{tag}-win_amd64.whl", "python -m pip"
    else:
        pat, pip = "magna_quantum-*manylinux*.whl", "python -m pip"
    wheels = sorted((_ROOT / "vendor" / "magna" / "wheels").glob(pat))
    whl = str(wheels[-1]) if wheels else str(_ROOT / "vendor" / "magna" / "wheels" / "magna_quantum-0.1.0+bc.selmany1-<tag>-win_amd64.whl")
    return ("install the vendored patched build: " + pip + " install --no-deps --force-reinstall " + whl +
            "; or build in place with bash " + str(_ROOT / "vendor" / "magna" / "build_native.sh") +
            " <dir> and call magna_fast.use_variant(<dir>) before the first use of magna; pass allow_slow=True only "
            "if falling back to per-combo native calls (2-3x slower) is acceptable.")


def use_variant(path: str | None) -> None:
    """Call before importing magna: puts an alternatively built variant directory (containing the magna/ package,
    e.g. the output of build_native.sh) at the front of sys.path.

    With path=None nothing happens (the installed magna keeps being used). Calling after magna has been imported
    raises (two native cores must not be mixed within one process).
    """
    global _variant
    if not path:
        return
    if _magna is not None or "magna" in sys.modules:
        raise RuntimeError("magna is already imported; use_variant must be called before the first use")
    p = Path(path).resolve()
    if not (p / "magna" / "__init__.py").is_file():
        raise FileNotFoundError(f"use_variant: no magna/ package under {p} (expected the output directory of build_native.sh)")
    sys.path.insert(0, str(p))
    _variant = str(p)


def _m():
    """Import magna (once); when use_variant is in effect, verify that the package from that directory was imported."""
    global _magna
    if _magna is None:
        try:
            import magna
        except ImportError as e:
            raise MagnaBatchUnavailable("cannot import magna. " + _install_hint()) from e
        if _variant is not None and not str(Path(magna.__file__).resolve()).startswith(_variant + os.sep):
            raise RuntimeError(f"use_variant({_variant}) did not take effect: actually imported {magna.__file__}")
        _magna = magna
    return _magna


def batch_available() -> bool:
    """Whether the current magna native core has the batch entry (triggers import magna)."""
    _m()
    from magna import _native
    return hasattr(_native, BATCH_ENTRY)


def magna_info() -> dict:
    """Source of the imported magna: file, distribution version, whether the batch entry is present, the use_variant
    directory and its BUILD_INFO."""
    magna = _m()
    from importlib import metadata
    try:
        ver = metadata.version("magna-quantum")
    except metadata.PackageNotFoundError:
        ver = None
    info = dict(file=magna.__file__, distribution_version=ver if _variant is None else None, variant=_variant,
                has_batch=batch_available())
    if _variant is not None:
        bi = Path(_variant) / "magna" / "BUILD_INFO.txt"
        info["build_info"] = bi.read_text() if bi.is_file() else None
    return info


def require_batch(allow_slow: bool = False) -> bool:
    """Confirm the batch entry is available; by default raise MagnaBatchUnavailable when it is not; with
    allow_slow=True warn and return False."""
    magna = _m()
    if batch_available():
        return True
    msg = f"the magna native core has no batch entry {BATCH_ENTRY} ({magna.__file__})."
    if not allow_slow:
        raise MagnaBatchUnavailable(msg + _install_hint())
    warnings.warn(msg + "allow_slow=True: falling back to per-combo native calls, 2-3x slower.",
                  RuntimeWarning, stacklevel=3)
    return False


class FastCircuit:
    """A .magna circuit compiled once + the single-fault table + batched exact evaluation."""

    def __init__(self, magna_path: str, nobs: int | None = None, task: dict | None = None, options: dict | None = None,
                 allow_slow: bool = False):
        """magna_path: a .magna file; nobs: error_observables = 0..nobs-1 (or pass task directly); options default to OPTS.
        allow_slow: whether falling back to per-combo native calls is allowed when the batch entry is missing
        (default False = raise MagnaBatchUnavailable)."""
        if task is None and nobs is None:
            raise ValueError("FastCircuit: give at least one of nobs and task")
        self.has_batch = require_batch(allow_slow)
        self.allow_slow = allow_slow
        magna = _m()
        from magna import _native
        self._native = _native
        self.path = str(magna_path)
        self.text = Path(magna_path).read_text()
        self.options = options or OPTS
        t0 = time.perf_counter()
        task = task or {"schema_version": 1, "error_observables": list(range(nobs))}
        self.comp = magna.compile_circuit(magna.load_circuit(self.path), task=task, options=self.options)
        self.compile_s = time.perf_counter() - t0
        self.handle = self.comp._execution.handle
        ns = self.comp.noise_schedule
        acts, probs = ns.actions, ns.probabilities
        cat, prob, gidx, oid, op, paulis, report, native = [], [], [], [], [], [], [], []
        off = 0
        for c, (pc, ac) in enumerate(zip(probs, acts)):
            for k, (pk, (o, g)) in enumerate(zip(pc, ac)):
                cat.append(c)
                prob.append(float(Fraction(*pk)))
                gidx.append(off + k)
                oid.append(o)
                if o == "report":
                    op.append(-1)
                    paulis.append(())
                    report.append(g)
                    native.append(None)
                else:
                    op.append(int(o[2:]))
                    paulis.append(tuple((x["kind"], x["qubits"][0]) for x in g))
                    report.append(None)
                    native.append((o, paulis[-1]))
            off += len(ac)
        self.n = len(cat)
        self.cat = np.array(cat, np.int64)
        self.prob = np.array(prob)
        self.gidx = np.array(gidx, np.int64)
        self.oid, self.op, self.paulis, self.report, self._nat = oid, np.array(op), paulis, report, native
        self.ncat = len(probs)
        self.pcat = np.zeros(self.ncat)
        np.add.at(self.pcat, self.cat, self.prob)
        self.p_none = float(np.prod(1 - self.pcat))
        self.rng = random.Random(1)
        self.calls = 0

    # ---- exact evaluation -----------------------------------------------------------------------------------
    def _data(self, idx):
        gates, flips = {}, []
        for i in idx:
            if self.report[i] is not None:
                flips.append(self.report[i])
            else:
                o, g = self._nat[i]
                gates[o] = gates.get(o, ()) + g
        return tuple(gates.items()), tuple(flips), (1, 1)

    def evaluate(self, combos, chunk: int = 65536, force_python: bool = False):
        """combos: a list of single-fault index lists (variable length) or an int matrix (-1 padded). Returns two
        float64 arrays (acc, err).

        force_python=True forces per-combo native calls (used only for cross-checks: the batch entry and the
        per-combo calls are bitwise identical)."""
        if isinstance(combos, np.ndarray) and combos.ndim == 2:
            mat = combos.astype(np.int64)
        else:
            combos = list(combos)
            w = max((len(c) for c in combos), default=1)
            mat = np.full((len(combos), max(w, 1)), -1, np.int64)
            for r, c in enumerate(combos):
                mat[r, : len(c)] = c
        n = mat.shape[0]
        out = np.empty((n, 2))
        self.calls += n
        if self.has_batch and not force_python:
            g = np.where(mat >= 0, self.gidx[np.maximum(mat, 0)], -1)
            for s in range(0, n, chunk):
                buf = np.ascontiguousarray(g[s:s + chunk])
                out[s:s + chunk] = np.frombuffer(
                    self._native.sample_selected_many(self.handle, self.rng, buf.tobytes(), buf.shape[1]), np.float64
                ).reshape(-1, 2)
        else:
            f = self._native.sample_file_execution
            h, rng = self.handle, self.rng
            for r in range(n):
                s = f(h, rng, self._data([int(i) for i in mat[r] if i >= 0]))["statistics"]
                out[r, 0] = s["acceptance"]
                out[r, 1] = s["error"]
        return out[:, 0], out[:, 1]


# ---- Pauli-frame equivalence keys --------------------------------------------------------------------------------
_SKIP = {"TICK", "QUBIT_COORDS", "SHIFT_COORDS", "DETECTOR", "OBSERVABLE_INCLUDE", "POSTSELECT",
         "DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "Y_ERROR", "Z_ERROR", "PAULI_CHANNEL_1", "PAULI_CHANNEL_2", "E",
         "ELSE_CORRELATED_ERROR", "CORRELATED_ERROR", "I"}


class FrameKeys:
    """Maps each single fault to an equivalence key; the canonical key of a combination = frames multiplied per
    row, records XORed, propagated further when necessary.

    Key forms: ('T', row, x bits, z bits, record-flip bits) -- the frame first has an X component on a qubit acted
               on by that T/T_DAG row, right before it;
               ('E', postselected-detector flip bits, observable flip bits) -- propagated to the end (only
               classical postselection and readout remain afterwards).
    Propagation rules (exact for Pauli frames within Clifford stretches): CX/CZ/H/S conjugation; R/RX zero the
    frame; M/MX/MPP flip the records of anticommuting results, dropping the qubit's Z after M and X after MX
    (branch phases on the post-measurement eigenstate); feed-forward CX/CZ rec[-k] q: if record k is flipped,
    multiply the frame by the controlled Pauli. An unrecognized instruction raises immediately (no guessing).
    """

    def __init__(self, fc: FastCircuit):
        self.fc = fc
        lines = [x.strip() for x in fc.text.splitlines() if x.strip()]
        self.lines = lines
        self.ops = []                # parsed result per row: (name, targets, ...)
        rec = 0
        self.rec_line = []           # the row that record k lives on
        dets, obs = [], defaultdict(int)
        post = None
        for li, s in enumerate(lines):
            mm = re.match(r"^([A-Za-z_0-9]+)(\(([^)]*)\))?\s*(.*)$", s)
            name, arg, body = mm.group(1), mm.group(3), mm.group(4)
            if name == "POSTSELECT":
                post = [int(t[4:-1]) for t in body.split() if t.startswith("det[")]
            toks = body.split()
            parsed = None
            if name in ("M", "MX", "MY"):
                qs = [int(t.lstrip("!")) for t in toks]
                parsed = (name, qs, list(range(rec, rec + len(qs))))
                self.rec_line += [li] * len(qs)
                rec += len(qs)
            elif name == "MPP":
                prods = []
                for t in toks:
                    px, pz = 0, 0
                    for u in t.lstrip("!").split("*"):
                        u = u.lstrip("!")
                        q = int(u[1:])
                        if u[0] in "XY":
                            px |= 1 << q
                        if u[0] in "ZY":
                            pz |= 1 << q
                    prods.append((px, pz))
                parsed = (name, prods, list(range(rec, rec + len(prods))))
                self.rec_line += [li] * len(prods)
                rec += len(prods)
            elif name == "DETECTOR":
                m = 0
                for t in toks:
                    m |= 1 << (rec + int(t[4:-1]))
                dets.append(m)
            elif name == "OBSERVABLE_INCLUDE":
                k = int(arg)
                for t in toks:
                    obs[k] ^= 1 << (rec + int(t[4:-1]))
            elif name in ("CX", "CZ", "CNOT"):
                pairs = list(zip(toks[0::2], toks[1::2]))
                parsed = (name if name != "CNOT" else "CX", [(a if a.startswith("rec[") else int(a),
                                                               b if b.startswith("rec[") else int(b)) for a, b in pairs], rec)
            elif name in ("H", "S", "S_DAG", "R", "RX", "T", "T_DAG", "X", "Y", "Z"):
                parsed = (name, [int(t) for t in toks], rec)
            elif name not in _SKIP:
                raise ValueError(f"FrameKeys: unsupported instruction {name!r} (line {li})")
            self.ops.append(parsed)
        self.nrec = rec
        self.det = dets
        self.post = list(range(len(dets))) if post is None else post
        self.obs = [obs[k] for k in sorted(obs)]
        self._cache = {}
        self.keys = [self.single_key(i) for i in range(fc.n)]

    # record-flip bits -> end key
    def _end(self, recflip):
        d = 0
        for b, j in enumerate(self.post):
            if bin(self.det[j] & recflip).count("1") & 1:
                d |= 1 << b
        o = 0
        for b, m in enumerate(self.obs):
            if bin(m & recflip).count("1") & 1:
                o |= 1 << b
        return ("E", d, o)

    def propagate(self, start: int, x: int, z: int, rf: int):
        """Propagate the frame (x, z) and record flips rf starting at row start (inclusive); return the key."""
        for li in range(start, len(self.ops)):
            p = self.ops[li]
            if p is None:
                continue
            name, tg = p[0], p[1]
            if name == "CX":
                for a, b in tg:
                    if isinstance(a, str):          # feed-forward CX rec[-k] q
                        if rf >> (p[2] + int(a[4:-1])) & 1:
                            x ^= 1 << b
                    else:
                        if x >> a & 1:
                            x ^= 1 << b
                        if z >> b & 1:
                            z ^= 1 << a
            elif name == "CZ":
                for a, b in tg:
                    if isinstance(a, str):
                        if rf >> (p[2] + int(a[4:-1])) & 1:
                            z ^= 1 << b
                    elif isinstance(b, str):
                        if rf >> (p[2] + int(b[4:-1])) & 1:
                            z ^= 1 << a
                    else:
                        if x >> a & 1:
                            z ^= 1 << b
                        if x >> b & 1:
                            z ^= 1 << a
            elif name == "H":
                for q in tg:
                    bx, bz = x >> q & 1, z >> q & 1
                    if bx != bz:
                        x ^= 1 << q
                        z ^= 1 << q
            elif name in ("S", "S_DAG"):
                for q in tg:
                    if x >> q & 1:
                        z ^= 1 << q
            elif name in ("R", "RX"):
                for q in tg:
                    x &= ~(1 << q)
                    z &= ~(1 << q)
            elif name in ("X", "Y", "Z"):
                pass                                 # noiseless Pauli gate: commutes with the frame (phase irrelevant)
            elif name in ("T", "T_DAG"):
                m = 0
                for q in tg:
                    m |= 1 << q
                if x & m:
                    return ("T", li, x, z, rf)
            elif name == "M":
                for q, r in zip(tg, p[2]):
                    if x >> q & 1:
                        rf ^= 1 << r
                    z &= ~(1 << q)
            elif name == "MX":
                for q, r in zip(tg, p[2]):
                    if z >> q & 1:
                        rf ^= 1 << r
                    x &= ~(1 << q)
            elif name == "MY":
                for q, r in zip(tg, p[2]):
                    if (x >> q & 1) ^ (z >> q & 1):
                        rf ^= 1 << r
            elif name == "MPP":
                for (px, pz), r in zip(tg, p[2]):
                    if (bin(x & pz).count("1") + bin(z & px).count("1")) & 1:
                        rf ^= 1 << r
        return self._end(rf)

    def single_key(self, i: int):
        fc = self.fc
        if fc.report[i] is not None:
            r = int(fc.report[i][1:])
            return self.propagate(self.rec_line[r] + 1, 0, 0, 1 << r)
        x = z = 0
        for kind, q in fc.paulis[i]:
            if kind in "XY":
                x ^= 1 << q
            if kind in "ZY":
                z ^= 1 << q
        return self.propagate(int(fc.op[i]) + 1, x, z, 0)

    def merge(self, keys):
        """Canonical key of a combination: merge by row; if the merged frame no longer meets a T at that row, keep
        propagating. Returns a hashable tuple."""
        ts = defaultdict(lambda: [0, 0, 0])
        ed, eo = 0, 0
        for k in keys:
            if k[0] == "E":
                ed ^= k[1]
                eo ^= k[2]
            else:
                a = ts[k[1]]
                a[0] ^= k[2]
                a[1] ^= k[3]
                a[2] ^= k[4]
        out = []
        changed = True
        while changed:
            changed = False
            for li in sorted(ts):
                x, z, rf = ts[li]
                if x == 0 and z == 0 and rf == 0:
                    del ts[li]
                    changed = True
                    break
                p = self.ops[li]
                m = 0
                for q in p[1]:
                    m |= 1 << q
                if not (x & m):                       # after merging it commutes with that T row: keep propagating
                    del ts[li]
                    k = self.propagate(li, x, z, rf)
                    if k[0] == "E":
                        ed ^= k[1]
                        eo ^= k[2]
                    else:
                        a = ts[k[1]]
                        a[0] ^= k[2]
                        a[1] ^= k[3]
                        a[2] ^= k[4]
                    changed = True
                    break
        for li in sorted(ts):
            out.append((li, *ts[li]))
        return (tuple(out), ed, eo)


def classes(fk: FrameKeys):
    """Group the single faults by equivalence key: returns (class_of[n], member-index list per class, the per-class keys)."""
    ids = {}
    cls = np.empty(fk.fc.n, np.int64)
    members = []
    for i, k in enumerate(fk.keys):
        c = ids.setdefault(k, len(ids))
        if c == len(members):
            members.append([])
        members[c].append(i)
        cls[i] = c
    return cls, members, list(ids)


def exhaustive_w2(fc: FastCircuit, fk: FrameKeys | None = None, a0: float | None = None, return_pairs: bool = False):
    """Full exact weight-2 enumeration (all unordered pairs from different noise categories), with
    equivalence-class dedup + canonical-key memoization.

    Returns a dict: w1 / w2 malignant counts, accept-and-wrong mass, Delta(1-F), plus the number of magna calls
    and the timings.
    Conventions as in the reference per-pair enumeration: the weight-2 mass is
    Sum p_i p_j err_ij p_none / ((1-P_ci)(1-P_cj)), and Delta = mass / A with A by default the first-order
    approximation p_none * (1 + Sum_i p_i/(1-P_ci) * acc_i).
    """
    t0 = time.perf_counter()
    calls0 = fc.calls
    if fk is None:
        fk = FrameKeys(fc)
    t_keys = time.perf_counter() - t0
    cls, members, keys = classes(fk)
    K = len(members)
    w = fc.prob / (1 - fc.pcat[fc.cat])
    # single faults: one representative per class (item-by-item equality is guaranteed by the equivalence;
    # verified in full by the gate)
    rep = [m[0] for m in members]
    acc_c, err_c = fc.evaluate([[r] for r in rep])
    acc1, err1 = acc_c[cls], err_c[cls]
    a0_first = fc.p_none * (1 + float(np.sum(w * acc1)))
    A = a0 if a0 is not None else a0_first
    w1_mask = err1 > 0
    w1_mass = float(np.sum(w[w1_mask] * err1[w1_mask])) * fc.p_none
    # per-class category distribution (sparse)
    by_cat = []
    for m in members:
        d = defaultdict(lambda: [0, 0.0])
        for i in m:
            e = d[int(fc.cat[i])]
            e[0] += 1
            e[1] += w[i]
        by_cat.append(dict(d))
    nK = np.array([len(m) for m in members])
    WK = np.array([sum(e[1] for e in d.values()) for d in by_cat])
    memo = {}
    todo_keys, todo_rep = [], []
    pair_key = {}
    t1 = time.perf_counter()
    for a in range(K):
        da = by_cat[a]
        for b in range(a, K):
            db = by_cat[b]
            if len(da) < len(db):
                ov = [(c, e, db[c]) for c, e in da.items() if c in db]
            else:
                ov = [(c, da[c], e) for c, e in db.items() if c in da]
            if a == b:
                n_ab = (nK[a] * nK[a] - sum(e[0] * f[0] for _, e, f in ov)) // 2
            else:
                n_ab = nK[a] * nK[b] - sum(e[0] * f[0] for _, e, f in ov)
            if n_ab == 0:
                continue
            mk = fk.merge([keys[a], keys[b]])
            pair_key[(a, b)] = mk
            if mk not in memo:
                memo[mk] = None
                # representative: two members of class a and class b from different categories
                found = None
                for i in members[a]:
                    for j in members[b]:
                        if i != j and fc.cat[i] != fc.cat[j]:
                            found = (i, j)
                            break
                    if found:
                        break
                todo_keys.append(mk)
                todo_rep.append(found)
    t2 = time.perf_counter()
    acc2, err2 = fc.evaluate(todo_rep) if todo_rep else (np.zeros(0), np.zeros(0))
    for k, x, y in zip(todo_keys, acc2, err2):
        memo[k] = (float(x), float(y))
    t3 = time.perf_counter()
    n_pairs = 0
    n_mal = 0
    mass = 0.0
    hits = []
    for (a, b), mk in pair_key.items():
        acc, err = memo[mk]
        da, db = by_cat[a], by_cat[b]
        ov = [(e, db[c]) for c, e in da.items() if c in db]
        if a == b:
            n_ab = (nK[a] * nK[a] - sum(e[0] * f[0] for e, f in ov)) // 2
            w_ab = (WK[a] * WK[a] - sum(e[1] * f[1] for e, f in ov)) / 2
        else:
            n_ab = nK[a] * nK[b] - sum(e[0] * f[0] for e, f in ov)
            w_ab = WK[a] * WK[b] - sum(e[1] * f[1] for e, f in ov)
        n_pairs += int(n_ab)
        if err > 0:
            n_mal += int(n_ab)
            mass += w_ab * err * fc.p_none
            hits.append(dict(classes=(a, b), n_pairs=int(n_ab), acceptance=acc, accept_and_wrong=err,
                             mass=w_ab * err * fc.p_none, example=_rep_pair(fc, members, a, b)))
    t4 = time.perf_counter()
    out = dict(n_singles=fc.n, n_classes=K, n_pairs=n_pairs, n_class_pairs=len(pair_key), n_magna_calls=fc.calls - calls0,
               w1_n_malignant=int(w1_mask.sum()), w1_accept_wrong_mass=w1_mass, w1_delta_1mF=w1_mass / A,
               w2_n_malignant=n_mal, w2_accept_wrong_mass=mass, w2_delta_1mF=mass / A, a0_first_order=a0_first, a0_used=A,
               p_none=fc.p_none, hits=sorted(hits, key=lambda h: -h["mass"]),
               seconds=dict(keys=t_keys, class_pairs=t2 - t1, magna=t3 - t2, tally=t4 - t3, total=t4 - t0))
    if return_pairs:
        out["_memo"], out["_pair_key"], out["_cls"], out["_acc1"], out["_err1"] = memo, pair_key, cls, acc1, err1
    return out


def _rep_pair(fc, members, a, b):
    for i in members[a]:
        for j in members[b]:
            if i != j and fc.cat[i] != fc.cat[j]:
                return [_desc(fc, i), _desc(fc, j)]
    return None


def _desc(fc, i):
    if fc.report[i] is not None:
        return "flip" + fc.report[i]
    return fc.oid[i] + ":" + "*".join(k + str(q) for k, q in fc.paulis[i])


def brute_w2(fc: FastCircuit, chunk: int = 200000):
    """Full weight-2 enumeration calling magna directly per pair (via the batch entry): returns (i, j, acc, err)
    arrays, for use as a correctness reference."""
    n = fc.n
    I, J = np.triu_indices(n, 1)
    keep = fc.cat[I] != fc.cat[J]
    I, J = I[keep], J[keep]
    acc = np.empty(len(I))
    err = np.empty(len(I))
    for s in range(0, len(I), chunk):
        a, e = fc.evaluate(np.stack([I[s:s + chunk], J[s:s + chunk]], 1))
        acc[s:s + chunk] = a
        err[s:s + chunk] = e
    return I, J, acc, err


# ---- vectorized + multiprocess full weight-2 enumeration (large circuits; no combination merging, each class pair
# evaluated once, exact) ---------------------------------------------------------------------------------------------
_G = {}


class ClassTable:
    """Equivalence-class table + per-class measures over the noise categories (for counting/weighting combinations
    under the "different categories" constraint).

    measures: an m x n matrix, one row per measure vector v over single faults (e.g. all ones, w = p/(1-P_c), p,
    a mask times p);
    the measure of a class pair (a, b) = Sum_{i in a, j in b, cat_i != cat_j} v_i v_j = V_a V_b - Sum_c v_ac v_bc
    (for a = b, unordered: (V_a^2 - Sum_c v_ac^2) / 2).
    """

    def __init__(self, fc: FastCircuit, fk: FrameKeys, measures: np.ndarray):
        cls, members, keys = classes(fk)
        self.cls, self.members, self.keys = cls, members, keys
        self.K = K = len(members)
        self.m = measures.shape[0]
        self.V = np.zeros((self.m, K))
        for r in range(self.m):
            np.add.at(self.V[r], cls, measures[r])
        # class x category sparse aggregation
        key = cls * fc.ncat + fc.cat
        uk, inv = np.unique(key, return_inverse=True)
        agg = np.zeros((self.m, len(uk)))
        for r in range(self.m):
            np.add.at(agg[r], inv, measures[r])
        ucls, ucat = uk // fc.ncat, uk % fc.ncat
        order = np.argsort(ucat, kind="stable")
        self.cat_ptr = np.searchsorted(ucat[order], np.arange(fc.ncat + 1))
        self.cat_cls = ucls[order]
        self.cat_val = agg[:, order]
        self.cls_ptr = np.searchsorted(ucls, np.arange(K + 1))       # uk is already sorted by cls
        self.cls_cat = ucat
        self.cls_val = agg
        self.rep = np.array([m[0] for m in members], np.int64)

    def row_overlap(self, a: int) -> np.ndarray:
        """O[r, b] = Sum_c v_ac v_bc (over all b)."""
        O = np.zeros((self.m, self.K))
        for t in range(self.cls_ptr[a], self.cls_ptr[a + 1]):
            c = self.cls_cat[t]
            s, e = self.cat_ptr[c], self.cat_ptr[c + 1]
            O[:, self.cat_cls[s:e]] += self.cls_val[:, t:t + 1] * self.cat_val[:, s:e]
        return O


def _find_rep(fc, members, a, b):
    ma, mb = members[a], members[b]
    for i in ma:
        for j in mb:
            if i != j and fc.cat[i] != fc.cat[j]:
                return i, j
    return None


def _w2_rows(rows):
    fc, ct, A_cls, store = _G["fc"], _G["ct"], _G["A_cls"], _G["store"]
    K, m = ct.K, ct.m
    tot = np.zeros(m)
    mass = np.zeros(m)
    massA = np.zeros(m)
    n_mal = 0
    n_eval = 0
    hits = []
    allrec = []
    for a in rows:
        b = np.arange(a, K)
        O = ct.row_overlap(a)[:, a:]
        P = ct.V[:, a:a + 1] * ct.V[:, a:]
        P -= O
        P[:, 0] *= 0.5                                   # a = b: unordered
        cnt = np.rint(P[0]).astype(np.int64)             # measure row 0 must be all ones (combination counts)
        ok = cnt > 0
        if not ok.any():
            continue
        bb = b[ok]
        ra = np.full(len(bb), ct.rep[a])
        rb = ct.rep[bb]
        bad = (fc.cat[ra] == fc.cat[rb]) | (ra == rb)
        for t in np.nonzero(bad)[0]:
            ra[t], rb[t] = _find_rep(fc, ct.members, a, int(bb[t]))
        acc, err = fc.evaluate(np.stack([ra, rb], 1))
        n_eval += len(bb)
        Pk = P[:, ok]
        tot += Pk.sum(1)
        e = err > 0
        if e.any():
            n_mal += int(cnt[ok][e].sum())
            mass += (Pk[:, e] * err[e]).sum(1)
            inA = A_cls[a] | A_cls[bb[e]]
            massA += (Pk[:, e][:, inA] * err[e][inA]).sum(1)
            for t in np.nonzero(e)[0]:
                hits.append((int(a), int(bb[t]), float(acc[t]), float(err[t]), Pk[:, t].tolist(),
                             _desc(fc, int(ra[t])), _desc(fc, int(rb[t]))))
        if store:
            allrec.append(np.stack([np.full(len(bb), a), bb, acc, err], 1))
    return dict(tot=tot, mass=mass, massA=massA, n_mal=n_mal, n_eval=n_eval, hits=hits,
                allrec=np.concatenate(allrec) if allrec else None)


def exhaustive_w2_vec(fc: FastCircuit, fk: FrameKeys, measures: np.ndarray, workers: int = 1,
                      store: bool = False, rows_per_task: int = 64, variant: str | None = None, cpus=None):
    """Full exact weight-2 enumeration (all unordered pairs from different noise categories), calling magna once per
    equivalence-class pair.

    Measure row 0 must be all ones (combination counts); returns, per measure row: tot (all combinations), mass
    (Sum measure*err), massA (counting only combinations where at least one side is individually acceptable), plus
    the number of malignant combinations, the number of magna calls, and the hit class pairs.
    workers>1 forks child processes, each compiling its own copy (child processes do not share a CompiledCircuit;
    fork inherits the sys.path set by use_variant).
    The variant parameter is accepted but unused (the variant is chosen by use_variant).
    """
    import multiprocessing as mp
    t0 = time.perf_counter()
    ct = ClassTable(fc, fk, measures)
    acc_c, err_c = fc.evaluate([[r] for r in ct.rep])
    A_cls = acc_c > 0
    t1 = time.perf_counter()
    rows = list(range(ct.K))
    # interleaved blocking: row a carries K-a class pairs; interleaving keeps the blocks' workloads similar
    tasks = [rows[s::max(1, ct.K // rows_per_task)] for s in range(max(1, ct.K // rows_per_task))]
    _G.update(fc=fc, ct=ct, A_cls=A_cls, store=store)
    if workers <= 1:
        parts = [_w2_rows(t) for t in tasks]
    else:
        path = fc.path
        nobs_task = fc.comp.task["raw"]
        opts, slow = fc.options, fc.allow_slow

        def init(cpu_list):
            if cpu_list is not None:
                import os
                os.sched_setaffinity(0, cpu_list)
            _G["fc"] = FastCircuit(path, task=nobs_task, options=opts, allow_slow=slow)   # each child compiles its own
        ctx = mp.get_context("fork")
        with ctx.Pool(workers, initializer=init, initargs=(cpus,)) as pool:
            parts = pool.map(_w2_rows, tasks, chunksize=1)
    t2 = time.perf_counter()
    out = dict(n_singles=fc.n, n_classes=ct.K, n_A_classes=int(A_cls.sum()),
               n_class_pairs_evaluated=sum(p["n_eval"] for p in parts),
               tot=sum(p["tot"] for p in parts).tolist(), mass=sum(p["mass"] for p in parts).tolist(),
               massA=sum(p["massA"] for p in parts).tolist(), n_malignant=sum(p["n_mal"] for p in parts),
               hits=sorted([h for p in parts for h in p["hits"]], key=lambda h: -h[4][1] * h[3] if len(h[4]) > 1 else 0),
               acc_class=acc_c, err_class=err_c, class_table=ct,
               seconds=dict(classes_singles=t1 - t0, pairs=t2 - t1), workers=workers)
    if store:
        out["allrec"] = np.concatenate([p["allrec"] for p in parts if p["allrec"] is not None])
    return out


# ---- weight 3: equivalence-class triples (small circuits; dense overlap matrix) ------------------------------------
class TripleCounter:
    """Measures over class triples {a<=b<=c} of members from three distinct noise categories (including the
    unordered cases a=b, b=c, a=b=c), by exact inclusion-exclusion."""

    def __init__(self, ct: ClassTable):
        self.ct = ct
        K, m = ct.K, ct.m
        self.O = np.zeros((m, K, K))
        for a in range(K):
            self.O[:, a, :] = ct.row_overlap(a)
        # per-class p2, p3 (power sums over category-aggregated values)
        self.p2 = np.zeros((m, K))
        self.p3 = np.zeros((m, K))
        for a in range(K):
            s, e = ct.cls_ptr[a], ct.cls_ptr[a + 1]
            v = ct.cls_val[:, s:e]
            self.p2[:, a] = (v * v).sum(1)
            self.p3[:, a] = (v * v * v).sum(1)
        self._cats = [dict(zip(ct.cls_cat[ct.cls_ptr[a]:ct.cls_ptr[a + 1]].tolist(),
                               ct.cls_val[:, ct.cls_ptr[a]:ct.cls_ptr[a + 1]].T)) for a in range(K)]

    def _T(self, a, b, c0, power_a=1, power_b=1):
        """T[r, c] = Sum_cat v_a^pa v_b^pb v_c (c >= c0), walking only the categories shared by a and b."""
        ct = self.ct
        T = np.zeros((ct.m, ct.K - c0))
        da, db = self._cats[a], self._cats[b]
        for cat in (da.keys() & db.keys()):
            s, e = ct.cat_ptr[cat], ct.cat_ptr[cat + 1]
            cl = ct.cat_cls[s:e]
            sel = cl >= c0
            T[:, cl[sel] - c0] += (da[cat] ** power_a * db[cat] ** power_b)[:, None] * ct.cat_val[:, s:e][:, sel]
        return T

    def row(self, a, b):
        """Returns the measure matrix [m, K-b] for c = b..K-1."""
        V, O = self.ct.V, self.O
        c = slice(b, self.ct.K)
        if a < b:
            N = V[:, a:a + 1] * V[:, b:b + 1] * V[:, c] - O[:, a, b][:, None] * V[:, c] - O[:, a, c] * V[:, b:b + 1] \
                - O[:, b, c] * V[:, a:a + 1] + 2 * self._T(a, b, b)
            # c = b: a < b = c
            Vb, Va = V[:, b], V[:, a]
            N[:, 0] = 0.5 * ((Vb * Vb - self.p2[:, b]) * Va - 2 * (Vb * O[:, a, b] - self._T(a, b, b)[:, 0]))
        else:
            Va = V[:, a:a + 1]
            Taac = self._T(a, a, b)            # Sum_cat v_a^2 v_c
            N = 0.5 * ((Va * Va - self.p2[:, a:a + 1]) * V[:, c] - 2 * (Va * O[:, a, c] - Taac))
            p1, p2, p3 = V[:, a], self.p2[:, a], self.p3[:, a]
            N[:, 0] = (p1 ** 3 - 3 * p1 * p2 + 2 * p3) / 6
        return N


def _find_rep3(fc, members, a, b, c):
    for i in members[a]:
        for j in members[b]:
            if j == i or fc.cat[j] == fc.cat[i]:
                continue
            for k in members[c]:
                if k != i and k != j and fc.cat[k] != fc.cat[i] and fc.cat[k] != fc.cat[j]:
                    return i, j, k
    return None


def w3_rows(fc, tc: TripleCounter, ab_pairs, evaluate=True):
    """For the given (a, b) rows (a <= b), enumerate c >= b: returns measure sums, malignant mass, hits, and the
    magna call count."""
    ct = tc.ct
    m = ct.m
    tot, mass = np.zeros(m), np.zeros(m)
    n_mal = n_eval = 0
    hits = []
    for a, b in ab_pairs:
        N = tc.row(a, b)
        cnt = np.rint(N[0]).astype(np.int64)
        ok = cnt > 0
        if not ok.any():
            continue
        cc = np.arange(b, ct.K)[ok]
        tot += N[:, ok].sum(1)
        if not evaluate:
            n_eval += len(cc)
            continue
        ra = np.full(len(cc), ct.rep[a])
        rb = np.full(len(cc), ct.rep[b])
        rc = ct.rep[cc]
        bad = (ra == rb) | (rb == rc) | (ra == rc) | (fc.cat[ra] == fc.cat[rb]) | (fc.cat[rb] == fc.cat[rc]) | \
              (fc.cat[ra] == fc.cat[rc])
        for t in np.nonzero(bad)[0]:
            ra[t], rb[t], rc[t] = _find_rep3(fc, ct.members, a, b, int(cc[t]))
        acc, err = fc.evaluate(np.stack([ra, rb, rc], 1))
        n_eval += len(cc)
        e = err > 0
        if e.any():
            Nk = N[:, ok]
            n_mal += int(cnt[ok][e].sum())
            mass += (Nk[:, e] * err[e]).sum(1)
            for t in np.nonzero(e)[0]:
                hits.append((int(a), int(b), int(cc[t]), float(acc[t]), float(err[t]), Nk[:, t].tolist()))
    return dict(tot=tot, mass=mass, n_mal=n_mal, n_eval=n_eval, hits=hits)


# ---- sampling: vectorized fault drawing + batched evaluation (a fast replacement for physical magna.run sampling) --
class FaultSampler:
    """Each noise category fires independently with q_c = min(scale*P_c, 0.5); when it fires, one alternative is
    chosen by relative weight (the sampling distribution of the scaled hunt; scale=1 is the physical noise). One
    call draws b shots, all with numpy:
      per-category fire counts n_c ~ Binomial(b, q_c); which draws they land on = n_c positions drawn uniformly
      without replacement from {0..b-1} (batched rejection of duplicates, exact);
      the alternatives are chosen in one searchsorted over the flat "category number + within-category cumulative
      weight" table.
    Returns (mat, k, logL): mat is the single-fault index matrix (each row ascending, -1 padded, the same ordering
    convention as the native draw_noise), k the fault count per draw, and logL the log likelihood ratio
    log Prod_{fired}(P_c/q_c) * Prod_{not fired}((1-P_c)/(1-q_c)).
    """

    def __init__(self, fc: FastCircuit, scale: float = 1.0):
        self.fc = fc
        self.scale = scale
        P = fc.pcat
        self.q = np.minimum(P * scale, 0.5)
        self.log_none = float(np.sum(np.log1p(-P) - np.log1p(-self.q)))
        self.lr_hit = np.log(P) - np.log(self.q) - (np.log1p(-P) - np.log1p(-self.q))
        within = fc.prob / P[fc.cat]
        if not np.all(np.diff(fc.cat) >= 0):         # the within-category cumulative table needs the singles sorted by category
            raise ValueError("the single-fault table must list each noise category contiguously")
        start = np.r_[0, np.nonzero(np.diff(fc.cat))[0] + 1]
        cs = np.cumsum(within)
        base = np.repeat(np.r_[0.0, cs[start[1:] - 1]], np.diff(np.r_[start, fc.n]))
        cum = cs - base
        last = np.r_[start[1:] - 1, fc.n - 1]
        cum[last] = 1.0                               # the last within-category entry is exactly 1, guarding against float overshoot
        self.key = fc.cat + cum

    def draw(self, rng: np.random.Generator, b: int):
        fc = self.fc
        n_c = rng.binomial(b, self.q)
        cats = np.repeat(np.arange(fc.ncat), n_c)
        pos = rng.integers(0, b, size=len(cats))
        while True:                                  # duplicates of one category landing on the same draw: redraw only the duplicates (rejection sampling, exact distribution)
            code = cats * b + pos
            o = np.argsort(code, kind="stable")
            dup = np.zeros(len(code), bool)
            dup[o[1:]] = code[o[1:]] == code[o[:-1]]
            nd = int(dup.sum())
            if nd == 0:
                break
            pos[dup] = rng.integers(0, b, size=nd)
        single = np.searchsorted(self.key, cats + rng.random(len(cats)), side="right")
        logL = self.log_none + np.bincount(pos, weights=self.lr_hit[cats], minlength=b)
        k = np.bincount(pos, minlength=b)
        o = np.lexsort((single, pos))
        pos_s, sing_s = pos[o], single[o]
        width = max(1, int(k.max()) if b else 1)
        rank = np.arange(len(pos_s)) - np.repeat(np.cumsum(k) - k, k)
        mat = np.full((b, width), -1, np.int64)
        mat[pos_s, rank] = sing_s
        return mat, k, logL


def hunt(fc: FastCircuit, scale: float, shots: int, seed: int, chunk: int = 50000, kmax: int = 8, keep_k: int = 4):
    """Importance-sampling hunt at scaled noise: draws faults from FaultSampler(fc, scale), reweights each draw by
    its likelihood ratio, and returns stratified outputs by fault count k (A_k, E_k with standard errors)."""
    fs = FaultSampler(fc, scale)
    rng = np.random.default_rng(seed)
    Kb = kmax + 1
    Es, Es2, As, As2, nk = (np.zeros(Kb) for _ in range(5))
    hits = []
    t_draw = t_eval = 0.0
    done = 0
    while done < shots:
        b = min(chunk, shots - done)
        t0 = time.perf_counter()
        mat, k, logL = fs.draw(rng, b)
        t1 = time.perf_counter()
        acc, err = fc.evaluate(mat)
        t2 = time.perf_counter()
        t_draw += t1 - t0
        t_eval += t2 - t1
        L = np.exp(logL)
        kb = np.minimum(k, kmax)
        nk += np.bincount(kb, minlength=Kb)
        As += np.bincount(kb, weights=acc * L, minlength=Kb)
        As2 += np.bincount(kb, weights=(acc * L) ** 2, minlength=Kb)
        Es += np.bincount(kb, weights=err * L, minlength=Kb)
        Es2 += np.bincount(kb, weights=(err * L) ** 2, minlength=Kb)
        for t in np.nonzero((err > 0) & (k <= keep_k))[0]:
            hits.append(dict(draw=done + int(t), k=int(k[t]), acceptance=float(acc[t]), error=float(err[t]),
                             mass=float(err[t] * L[t]), faults=[_desc(fc, int(i)) for i in mat[t] if i >= 0]))
        done += b
    n = shots
    E, A = Es / n, As / n
    Ese = np.sqrt(np.maximum(Es2 / n - E ** 2, 0) / n)
    Ase = np.sqrt(np.maximum(As2 / n - A ** 2, 0) / n)
    A0 = float(A.sum())
    return dict(shots=n, seed=seed, scale=scale, draws_per_k=nk.astype(int).tolist(), A_k=A.tolist(), A_k_se=Ase.tolist(),
                A0=A0, E_k=E.tolist(), E_k_se=Ese.tolist(),
                delta_1mF_total=float(E.sum() / A0) if A0 else None,
                delta_1mF_total_se=float(np.sqrt(np.maximum((Es2.sum() / n - E.sum() ** 2), 0) / n) / A0) if A0 else None,
                n_hits_kept=len(hits), hits=sorted(hits, key=lambda h: (h["k"], -h["mass"]))[:500],
                seconds=dict(draw=t_draw, evaluate=t_eval), us_per_draw=1e6 * (t_draw + t_eval) / n)
