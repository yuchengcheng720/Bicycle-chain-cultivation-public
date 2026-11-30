"""Lightest first-switch error on BC(l,7) that passes the first switch and an ideal double check
(Prop. 1: weight 4; App. D).

For each l: build I1 generically (rowspace(G1) ∩ rowspace(H)), verify dim, the v_k(r) basis and
I1^perp = W1 ⊕ Π; compute d_switch; enumerate ALL Pauli errors E = X(u)Z(v), |u ∪ v| <= WMAX,
with u ⊥ I1 and v ⊥ I1 (undetectable at the hard-postselected switching round), compute the
logical action L(E) from ring parities and the kept-wrong criterion of the ideal 𝒜 check.

usage: python enum_switch1.py L1 [L2 ...] [--wmax 4] [--examples 6]
"""
from __future__ import annotations
import sys, itertools, json, time
try:
    import resource
except ImportError:               # no resource module on Windows
    resource = None
from collections import Counter, defaultdict
import numpy as np
from common import (check_matrix, steane_G1, ring_matrix, rank, intersect_rowspaces,
                    syndrome_ints, q)

M = 7


def kept_wrong(Rx, Rz, B=frozenset()):
    """Rx: rings with X̄ component, Rz: rings with Z̄ component, B: rings whose input is wrong.
    Free rings (50/50) = Rx (X̄ or Ȳ).  Forced-wrong = (B Δ Zonly) minus free rings.
    Ideal 𝒜 projection keeps even #wrong; kept-wrong iff exists W, F ⊆ W ⊆ F ∪ free, W != ∅, |W| even."""
    free = set(Rx)
    zonly = set(Rz) - free
    F = (set(B) ^ zonly) - free
    nf, nfree = len(F), len(free)
    if nfree == 0:
        return nf >= 2 and nf % 2 == 0
    return nf + nfree >= 2


def vk_basis(l):
    """v_k(r) = (u a, u b), u = x^r y^k g (Lemma 8) = rows (r,k),(r,k+2),(r,k+3),(r,k+4)."""
    H = check_matrix(l, M)
    V = []
    for r in range(l):
        for k in range(3):
            v = np.zeros(H.shape[1], np.uint8)
            for s in (0, 2, 3, 4):
                v ^= H[r * M + (k + s) % M]
            V.append(v)
    return np.array(V, np.uint8)


def zero_syndrome_sets(sy, n, wmax):
    """all subsets (as sorted tuples) of size 1..wmax with XOR of syndromes = 0."""
    out = {w: [] for w in range(1, wmax + 1)}
    sy = np.asarray(sy, dtype=np.int64)
    for w in range(1, wmax + 1):
        if w == 1:
            out[1] = [(a,) for a in range(n) if sy[a] == 0]
            continue
        for a in range(n):
            rest = np.arange(a + 1, n)
            if len(rest) < w - 1:
                break
            C = np.array(list(itertools.combinations(rest, w - 1)), dtype=np.int64)
            s = np.full(len(C), sy[a])
            for c in range(w - 1):
                s ^= sy[C[:, c]]
            for row in C[s == 0]:
                out[w].append((a,) + tuple(int(x) for x in row))
    return out


def ring_parity(sub, l):
    cnt = Counter(x // M for x in sub)
    return frozenset(r for r, c in cnt.items() if c % 2)


def ring_name(r, l):
    return f"({r // l},{r % l})"


def analyse(l, wmax=4, nex=6):
    t0 = time.time()
    n = 14 * l
    H = check_matrix(l, M)
    G1 = steane_G1(l)
    I1 = intersect_rowspaces(G1, H)
    V = vk_basis(l)
    W1 = np.vstack([G1, H])
    Pi = ring_matrix(l, M)
    info = dict(l=l, n=n, dimI1=int(I1.shape[0]), rankG1=rank(G1), rankH=rank(H),
                rank_vk=rank(V), vk_span_I1=bool(rank(np.vstack([I1, V])) == I1.shape[0] == rank(V)))
    rW = rank(W1)
    # I1^perp = W1 ⊕ Π : W1, Π ⊥ I1 ; Π ∩ W1 = 0 ; dims add up
    perp_ok = (not ((W1.astype(int) @ I1.T.astype(int)) % 2).any()) and \
              (not ((Pi.astype(int) @ I1.T.astype(int)) % 2).any()) and \
              rank(np.vstack([W1, Pi])) == rW + 2 * l and rW + 2 * l == n - I1.shape[0]
    info["I1perp_eq_W1_plus_Pi"] = bool(perp_ok)
    # self-orthogonality of G1 and H (window lemma hyp. ii)
    info["G1_selforth"] = not ((G1.astype(int) @ G1.T.astype(int)) % 2).any()
    info["H_selforth"] = not ((H.astype(int) @ H.T.astype(int)) % 2).any()
    sy = syndrome_ints(I1)
    info["single_qubit_syndromes_nonzero"] = bool((sy != 0).all())
    info["single_qubit_syndromes_distinct"] = len(set(sy.tolist())) == n
    Z = zero_syndrome_sets(sy, n, wmax)
    info["n_zero_syndrome_sets"] = {w: len(Z[w]) for w in Z}
    # d_switch: min weight of zero-syndrome set with odd parity on some ring (harmful ⇔ ∉ W1 ⇔ odd ring parity,
    # by I1^perp = W1 ⊕ Π); pure-error reduction (App. C) => attained by a pure error.
    dsw = None
    for w in range(1, wmax + 1):
        if any(ring_parity(s, l) for s in Z[w]):
            dsw = w
            break
    info["d_switch"] = dsw
    # ---- all undetectable Paulis E=X(u)Z(v), |u∪v| <= wmax
    Zset = set()
    for w in Z:
        Zset.update(Z[w])
    Zlist = sorted(Zset, key=len)
    errors = set()
    for u in Zlist:
        errors.add((u, ()))
        errors.add(((), u))
    Zs = [(u, frozenset(u)) for u in Zlist]
    for u, su in Zs:            # mixed errors: both parts nonempty, |u ∪ v| <= wmax (direct pair loop)
        for v, sv in Zs:
            if len(su | sv) <= wmax:
                errors.add((u, v))
    stats = defaultdict(Counter)   # weight -> Counter(class)
    allstats = defaultdict(Counter)
    examples = defaultdict(list)
    combo_best = None
    rings_all = list(range(2 * l))
    for (u, v) in errors:
        w = len(set(u) | set(v))
        Rx, Rz = ring_parity(u, l), ring_parity(v, l)
        R = Rx | Rz
        kw = kept_wrong(Rx, Rz)
        free = len(Rx)
        zonly = len(Rz - Rx)
        typ = ("pureZbar" if free == 0 else ("pureXbar" if not Rz else
               ("X/Y-mixed")))
        key = f"|R|={len(R)},free(X/Y)={free},Zonly={zonly}"
        allstats[w][key] += 1
        if kw:
            cls = f"|R|={len(R)}," + ("Z-only-even" if free == 0 else "X/Y-involved")
            stats[w][cls] += 1
            if len(examples[w]) < nex:
                ex = []
                for x in sorted(set(u) | set(v)):
                    p = "Y" if (x in u and x in v) else ("X" if x in u else "Z")
                    beta, i, j = x // (l * M), (x % (l * M)) // M, x % M
                    ex.append(f"{p}(β={beta},i={i},j={j})")
                tr = {ring_name(r, l): ("Y" if r in Rx and r in Rz else ("X" if r in Rx else "Z")) for r in sorted(R)}
                examples[w].append({"paulis": ex, "logical": tr})
        # combination with b wrong input blocks (each costs 3); b in {1,2}
        for b in (1, 2):
            if combo_best is not None and 3 * b + w >= combo_best[0]:
                continue
            for B in itertools.combinations(rings_all, b):
                if kept_wrong(Rx, Rz, frozenset(B)):
                    combo_best = (3 * b + w, b, w, (u, v), B)
                    break
    # identity error with b = 1, 2
    for b in (1, 2):
        for B in itertools.combinations(rings_all, b):
            if kept_wrong(frozenset(), frozenset(), frozenset(B)):
                if combo_best is None or 3 * b < combo_best[0]:
                    combo_best = (3 * b, b, 0, ((), ()), B)
                break
    minkw = min([w for w in stats if stats[w]], default=None)
    info["n_undetectable_errors_by_weight"] = {w: sum(allstats[w].values()) for w in sorted(allstats)}
    info["undetectable_by_class"] = {w: dict(allstats[w]) for w in sorted(allstats)}
    info["kept_wrong_by_weight"] = {w: dict(stats[w]) for w in sorted(stats)}
    info["kept_wrong_counts"] = {w: sum(stats[w].values()) for w in sorted(stats)}
    info["min_kept_wrong_weight(<=wmax)"] = minkw
    info["examples"] = {w: examples[w] for w in sorted(examples)}
    if combo_best:
        cb = combo_best
        info["combo_min_3b_plus_wt"] = dict(total=cb[0], b=cb[1], wtE=cb[2], E=[list(cb[3][0]), list(cb[3][1])],
                                            wrong_input_rings=[ring_name(r, l) for r in cb[4]])
    info["seconds"] = round(time.time() - t0, 2)
    return info


if __name__ == "__main__":
    args = sys.argv[1:]
    wmax, nex = 4, 6
    if "--wmax" in args:
        k = args.index("--wmax"); wmax = int(args[k + 1]); del args[k:k + 2]
    if "--examples" in args:
        k = args.index("--examples"); nex = int(args[k + 1]); del args[k:k + 2]
    res = []
    for L in map(int, args):
        info = analyse(L, wmax, nex)
        res.append(info)
        print(json.dumps(info, ensure_ascii=False, default=str))
        sys.stdout.flush()
    _rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else 0.0
    print("peak_RSS_MB", _rss)
