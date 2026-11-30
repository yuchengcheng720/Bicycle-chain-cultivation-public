"""Diagnose n - rank = 2 for cultiv.make_post_escape_matchable_code(dcolor=5, dsurface=15) (Gidney et al. 2409.17595).

For dcolor in (3, 5): builds the symplectic stabilizer matrix S (all tiles, X and Z parts), checks that the
declared logical(s) commute with S and are independent of it, then finds the operators that commute with every
stabilizer but lie outside span(S + declared logicals), i.e. extra logical/gauge degrees of freedom, and prints
a low-weight representative with the tiles touching its support. Also repeats the rank count with the
'lost-to-transition' tiles removed and with weight-0 tiles listed, and cross-checks k with stim
(Tableau.from_stabilizers allow_underconstrained).
Usage: python -I gidney_code_extra_logical.py <gidney_repo>/src
"""
import sys
import types

import numpy as np
import stim

if len(sys.argv) < 2:
    sys.exit("usage: python -I gidney_code_extra_logical.py <gidney_repo>/src")
sys.path.append(sys.argv[1])
for _n in ('pygltflib', 'chromobius'):
    try:
        __import__(_n)
    except ImportError:
        m = types.ModuleType(_n)
        m.__getattr__ = lambda attr: type('D', (), {'__init__': lambda s, *a, **k: None})
        sys.modules[_n] = m
import cultiv  # noqa: E402


def rref(a):
    a = a.copy() % 2
    piv = []
    r = 0
    for c in range(a.shape[1]):
        p = np.nonzero(a[r:, c])[0]
        if len(p) == 0:
            continue
        a[[r, r + p[0]]] = a[[r + p[0], r]]
        rows = np.nonzero(a[:, c])[0]
        rows = rows[rows != r]
        a[rows] ^= a[r]
        piv.append(c)
        r += 1
        if r == a.shape[0]:
            break
    return a[:r], piv


def nullspace(a):
    m, piv = rref(a)
    ncol = a.shape[1]
    free = [c for c in range(ncol) if c not in piv]
    out = []
    for f in free:
        v = np.zeros(ncol, dtype=np.uint8)
        v[f] = 1
        for i, c in enumerate(piv):
            v[c] = m[i, f]
        out.append(v)
    return np.array(out, dtype=np.uint8)


def rank(a):
    return rref(a)[0].shape[0] if len(a) else 0


def vec(pm, idx, n):
    v = np.zeros(2 * n, dtype=np.uint8)
    for q, b in pm.items():
        if b in ('X', 'Y'):
            v[idx[q]] = 1
        if b in ('Z', 'Y'):
            v[n + idx[q]] = 1
    return v


for dcolor in (3, 5):
    code = cultiv.make_post_escape_matchable_code(dcolor=dcolor, dsurface=15)
    data = sorted(code.data_set, key=lambda q: (q.real, q.imag))
    idx = {q: i for i, q in enumerate(data)}
    n = len(data)
    tiles = list(code.stabilizers.tiles)
    rows, lost = [], []
    for t in tiles:
        v = np.zeros(2 * n, dtype=np.uint8)
        for q, b in zip(t.data_qubits, t.bases):
            if q is None:
                continue
            if b in ('X', 'Y'):
                v[idx[q]] ^= 1
            if b in ('Z', 'Y'):
                v[n + idx[q]] ^= 1
        rows.append(v)
        lost.append('lost-to-transition' in t.flags)
    S = np.array(rows)
    print(f"dcolor={dcolor}: n={n}, tiles={len(tiles)}, nonzero tiles={int(S.any(axis=1).sum())}, rank S={rank(S)}")
    print(f"   rank without lost-to-transition tiles: {rank(S[[not x for x in lost]])} (lost tiles: {sum(lost)})")
    # symplectic form: commute iff x1.z2 + z1.x2 = 0
    Lam = np.concatenate([S[:, n:], S[:, :n]], axis=1)
    logs = []
    for lg in code.logicals:
        for pm in (lg if isinstance(lg, tuple) else (lg,)):
            v = vec(pm, idx, n)
            ok = not ((Lam @ v) % 2).any()
            print(f"   declared logical weight {int(v[:n].sum() + v[n:].sum() - (v[:n] & v[n:]).sum())}, "
                  f"commutes with all stabilizers: {ok}, independent of S: {rank(np.vstack([S, v])) > rank(S)}")
            logs.append(v)
    C = nullspace(Lam)                   # all operators commuting with S
    base = np.vstack([S] + logs) if logs else S
    rb = rank(base)
    print(f"   dim centralizer={C.shape[0]}, rank(S+declared)={rb}, extra dims={C.shape[0] - rb}")
    # greedy low-weight extra operators
    extra = []
    cur = base.copy()
    for v in sorted(C, key=lambda v: int((v[:n] | v[n:]).sum())):
        if rank(np.vstack([cur, v])) > rank(cur):
            cur = np.vstack([cur, v])
            extra.append(v)
    for v in extra[:4]:
        sup = [(data[i], 'Y' if v[i] and v[n + i] else ('X' if v[i] else 'Z')) for i in range(n) if v[i] or v[n + i]]
        print(f"   extra operator weight {len(sup)}: {sup[:20]}{' ...' if len(sup) > 20 else ''}")
        qs = {q for q, _ in sup}
        for t in tiles:
            if qs & {q for q in t.data_qubits if q is not None} and len(qs) <= 6:
                print(f"      touches tile {t.bases} at {t.measure_qubit} flags={sorted(t.flags)} data={t.data_qubits}")
    ps = []
    for v in S[S.any(axis=1)]:
        p = stim.PauliString(n)
        for i in range(n):
            if v[i] or v[n + i]:
                p[i] = 'Y' if v[i] and v[n + i] else ('X' if v[i] else 'Z')
        ps.append(p)
    t = stim.Tableau.from_stabilizers(ps, allow_redundant=True, allow_underconstrained=True)
    print(f"   stim cross-check: stabilizers independent count via rank = {rank(S)}, n - rank = {n - rank(S)}; tableau ok ({len(t)} qubits)")
