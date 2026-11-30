"""[[n, k, d]] of the code Gidney et al. (arXiv:2409.17595) escape into: cultiv.make_post_escape_matchable_code.

Its end-to-end volume curves use dsurface = 15 with dcolor = 3 (megaquop) and dcolor = 5 (gigaquop), as in
tools/write_historical_data_csv.py of its repo. Prints the number of data qubits n, the number of stabilizers,
k = n - rank(stabilizers) over GF(2) (symplectic), and the graphlike distance of the X-only and Z-only
code-capacity circuits (stim shortest_graphlike_error; an upper bound if some error is not graphlike).
Usage: python -I gidney_code_params.py <gidney_repo>/src
"""
import sys
import types

import numpy as np
import stim

if len(sys.argv) < 2:
    sys.exit("usage: python -I gidney_code_params.py <gidney_repo>/src")
sys.path.append(sys.argv[1])
for _n in ('pygltflib', 'chromobius'):          # unused optional imports of the package
    try:
        __import__(_n)
    except ImportError:
        m = types.ModuleType(_n)
        m.__getattr__ = lambda attr: type('D', (), {'__init__': lambda s, *a, **k: None})
        sys.modules[_n] = m
import cultiv  # noqa: E402
from gen import NoiseRule  # noqa: E402


def gf2_rank(a):
    a = a.copy() % 2
    r = 0
    for c in range(a.shape[1]):
        p = np.nonzero(a[r:, c])[0]
        if len(p) == 0:
            continue
        a[[r, r + p[0]]] = a[[r + p[0], r]]
        rows = np.nonzero(a[:, c])[0]
        rows = rows[rows != r]
        a[rows] ^= a[r]
        r += 1
        if r == a.shape[0]:
            break
    return r


for dcolor in (3, 5):
    code = cultiv.make_post_escape_matchable_code(dcolor=dcolor, dsurface=15)
    data = sorted(code.data_set, key=lambda q: (q.real, q.imag))
    idx = {q: i for i, q in enumerate(data)}
    n = len(data)
    rows = []
    for tile in code.stabilizers.tiles:
        v = np.zeros(2 * n, dtype=np.uint8)
        for q, b in zip(tile.data_qubits, tile.bases if hasattr(tile, 'bases') else [tile.basis] * len(tile.data_qubits)):
            if q is None:
                continue
            if b in ('X', 'Y'):
                v[idx[q]] = 1
            if b in ('Z', 'Y'):
                v[n + idx[q]] = 1
        rows.append(v)
    rank = gf2_rank(np.array(rows))
    out = f"dcolor={dcolor} dsurface=15: n = {n}, stabilizers = {len(rows)}, rank = {rank}, k = {n - rank}"
    for err in ('X_ERROR', 'Z_ERROR'):
        try:
            c = code.make_code_capacity_circuit(noise=NoiseRule(after={err: 1e-3}))
            dist = len(c.shortest_graphlike_error())
            out += f", graphlike d({err[0]}) = {dist}"
        except Exception as e:  # noqa: BLE001
            out += f", d({err[0]}) failed: {type(e).__name__}: {e}"
    print(out)
    a = np.array(rows)
    free = [data[i] for i in range(n) if not a[:, i].any() and not a[:, n + i].any()]
    print(f"   declared logicals: {len(code.logicals)}; data qubits in no stabilizer: {free}")
    for t in code.stabilizers.tiles:
        if any(q is None for q in t.data_qubits) or len(t.data_qubits) not in (4, 6):
            print(f"   tile basis={t.bases} weight={sum(q is not None for q in t.data_qubits)} "
                  f"measure={t.measure_qubit} flags={sorted(t.flags)}")
