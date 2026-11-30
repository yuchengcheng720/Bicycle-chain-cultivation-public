r"""Exhaustive embedding search behind the Choice-of-embedding paragraph of
App. C.4 ("Bell-pair faults and choice of embedding").

Assertion checked (App. C.4, paraphrased): the embedding and Bell pairing of
Fig. 2(b) come from an exhaustive search at l = 3 over the embeddings
j' -> +-j' + C_beta (sign chosen per half, C_0 = 0) into BC(l,13), with the fresh
positions of each half paired in any way, the same on every ring; it is the only
one with d_switch >= 3.

Additional check (not stated in the paper): the same search run for m' = 9 and 11
finds no embedding with d_switch >= 3 (E1, E2 below).

Search family (l = 3, BC(3,7) + Bell pairs -> BC(3,m')):
  signs (s_0, s_1) in {+1,-1}^2, shift C = (0, c_1), c_1 in Z_{m'}, and a perfect
  pairing of the m' - 7 fresh positions of each half (the same pairing on every
  ring of that half): 4 * m' * P(m'-7)^2 embeddings, P(2k) = (2k-1)!!:
  m' = 9: 4*9*1 = 36;  m' = 11: 4*11*3^2 = 396;  m' = 13: 4*13*15^2 = 11700.

Distance test (static code-capacity switching distance, one Pauli type; CSS with
X/Z equal supports, so the other type is identical):
  G = embedded BC(3,7) rows + Bell rows, H = BC(3,m') check rows,
  I = rowspace(G) cap rowspace(H) (the deterministic first-round combinations),
  W = rowspace(G) + rowspace(H) (the window), K = basis of W^perp.
  An error e is undetectable iff I e = 0, harmful iff e not in W iff K e != 0.
  d_switch >= 3 iff no weight-1 or weight-2 error is undetectable and harmful:
    weight 1: for every qubit p, I e_p = 0 implies K e_p = 0;
    weight 2: qubits p != q with I e_p = I e_q (pair undetectable) have
              K e_p = K e_q (pair in W).
  Every embedding of the family is tested to d >= 3, not only those with the
  largest dim I.

Implementation: rref / nullspace / intersection / bc_H (the BC(l,m) check matrix)
and pairings / embed (with module globals l = 3, mo = 7, H7 = bc_H(3,7,7)) are
self-contained helpers implemented from the definitions above; bc_H is
cross-checked against build_HX of verify_bb_codes.py (E0).

Checks (PASS/FAIL per line; machine-readable "Ex|..." lines follow):
  E0  vendored bc_H(l,m,m) equals verify_bb_codes.build_HX(l,m) bit for bit,
      l = 3, m = 7, 9, 11, 13; the paper's embedding (s = (+1,+1), C = (0,6),
      Bell pairs (7,8),(9,12),(10,11) / (0,3),(1,2),(4,5)) is a member of the
      m' = 13 family under the pairing encoding of embed().
  E1  m' = 9:  36 embeddings, 0 with d_switch >= 3.
  E2  m' = 11: 396 embeddings, 0 with d_switch >= 3.
  E3  m' = 13: 11700 embeddings, exactly 1 with d_switch >= 3, and it is the
      paper's embedding.

Output: written to verify_embedding_search_output.txt next to this script and
echoed to stdout.  Run (about 25 s):
  python verify_embedding_search.py
"""
from __future__ import annotations

import itertools
import os
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from verify_bb_codes import build_HX  # noqa: E402

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if not ok:
        failures.append(name)
    return ok


# ------- GF(2) linear algebra and the BC(l,m) check matrix ------------------------

def rref(M):
    M = (M.copy() % 2).astype(np.uint8)
    piv, r = [], 0
    for c in range(M.shape[1]):
        p = np.nonzero(M[r:, c])[0]
        if len(p) == 0:
            continue
        M[[r, r + p[0]]] = M[[r + p[0], r]]
        for i in np.nonzero(M[:, c])[0]:
            if i != r:
                M[i] ^= M[r]
        piv.append(c)
        r += 1
        if r == M.shape[0]:
            break
    return M[:r], piv


def nullspace(M, n):
    R, piv = rref(M)
    free = [c for c in range(n) if c not in piv]
    out = []
    for f in free:
        v = np.zeros(n, np.uint8)
        v[f] = 1
        for i, c in enumerate(piv):
            v[c] = R[i, f]
        out.append(v)
    return np.array(out, np.uint8).reshape(-1, n)


def intersection(A, B, n):
    # vectors in rowspace(A) ∩ rowspace(B): solve xA = yB
    K = nullspace(np.vstack([A, B]).T, len(A) + len(B))
    V = (K[:, :len(A)].astype(int) @ A.astype(int)) % 2
    return rref(V)[0] if len(V) else np.zeros((0, n), np.uint8)


def bc_H(l, m, n_chain, sup=((0, 0), (0, 3), (1, 2), (1, 4))):
    """[A | A^T] of BC(l,m) embedded on chains of length n_chain (positions j<m used)."""
    rows = []
    for which in (0, 1):  # row index (i,j) of A ; stabiliser = row of [A | A^T]
        pass
    A = np.zeros((l * m, l * m), np.uint8)
    for i in range(l):
        for j in range(m):
            for dx, dy in sup:
                A[i * m + j, ((i + dx) % l) * m + (j + dy) % m] = 1
    H = np.hstack([A, A.T])
    out = np.zeros((H.shape[0], 2 * l * n_chain), np.uint8)
    for b in range(2):
        for i in range(l):
            for j in range(m):
                out[:, b * l * n_chain + i * n_chain + j] = H[:, b * l * m + i * m + j]
    return out


# ------- the embedding family: Bell pairings and ring-wise embeddings ---------------

l, mo = 3, 7
H7 = bc_H(l, mo, mo)


def pairings(k):
    if k == 0:
        yield (); return
    for j in range(1, k):
        rest = [x for x in range(1, k) if x != j]
        for p in pairings(len(rest)):
            yield ((0, j),) + tuple((rest[a], rest[b]) for a, b in p)


def embed(mn, s, c, pairing):
    n = 2 * l * mn
    cols = np.zeros(2 * l * mo, int); rows = []
    for b in range(2):
        for i in range(l):
            used = [(s[b] * j + c[b]) % mn for j in range(mo)]
            for j, site in enumerate(used):
                cols[b * l * mo + i * mo + j] = b * l * mn + i * mn + site
            free = sorted(set(range(mn)) - set(used))
            for u, v in pairing[b]:
                r = np.zeros(n, np.uint8); r[b * l * mn + i * mn + free[u]] = r[b * l * mn + i * mn + free[v]] = 1
                rows.append(r)
    G = np.zeros((H7.shape[0], n), np.uint8); G[:, cols] = H7
    return np.vstack([G] + rows)


# ------- the exhaustive d_switch >= 3 test -------------------------------------------

def search(mn: int) -> tuple[int, list[tuple], float]:
    Hn = bc_H(l, mn, mn); n = 2 * l * mn
    P = list(pairings(mn - 7))
    good = []; tot = 0; t0 = time.time()
    for s0, s1 in itertools.product((1, -1), repeat=2):
        for c1 in range(mn):
            for p0, p1 in itertools.product(P, repeat=2):
                tot += 1
                G = embed(mn, (s0, s1), (0, c1), (p0, p1))
                I = intersection(G, Hn, n)
                W = np.vstack([G, Hn])
                K = nullspace(W, n)   # basis of W^perp (rows)
                K = np.array(K, dtype=np.uint8).reshape(-1, n)
                # columns: Ke_p for each qubit p; syndrome = I e_p
                Ii = np.array(I, dtype=np.uint8).reshape(-1, n)
                syn = [tuple(Ii[:, p]) for p in range(n)]
                kc = [tuple(K[:, p]) for p in range(n)]
                ok = True
                for p in range(n):
                    if not any(syn[p]) and any(kc[p]): ok = False; break
                if ok:
                    groups = {}
                    for p in range(n): groups.setdefault(syn[p], set()).add(kc[p])
                    ok = all(len(v) == 1 for v in groups.values())
                if ok: good.append((len(I), s0, s1, c1, p0, p1))
    return tot, good, time.time() - t0


# ------- paper configuration and tex anchor ------------------------------------------

PAPER_C1 = 6
PAPER_SIGNS = (1, 1)
PAPER_BELL = {0: ((7, 8), (9, 12), (10, 11)), 1: ((0, 3), (1, 2), (4, 5))}


def paper_pairing(mn: int = 13) -> tuple:
    """The paper's Bell pairs in embed()'s encoding (indices into sorted fresh sites)."""
    out = []
    for b in (0, 1):
        used = {(PAPER_SIGNS[b] * j + (0, PAPER_C1)[b]) % mn for j in range(mo)}
        free = sorted(set(range(mn)) - used)
        out.append(tuple((free.index(p), free.index(q)) for p, q in PAPER_BELL[b]))
    return tuple(out)




def main() -> int:
    print("verify_embedding_search: exhaustive d_switch >= 3 search over the embedding "
          "family of the C.4 Choice-of-embedding paragraph, l = 3")
    print()

    # E0: vendored code vs repo build_HX, and paper embedding in the family
    eq = {}
    for m in (7, 9, 11, 13):
        a = bc_H(3, m, m)
        b = np.asarray(build_HX(3, m), dtype=np.uint8) % 2
        eq[m] = a.shape == b.shape and bool((a == b).all())
    check("E0 vendored bc_H(3,m,m) == verify_bb_codes.build_HX(3,m) bit for bit, "
          "m = 7, 9, 11, 13", all(eq.values()), f"equal={eq}")
    pp = paper_pairing()
    P13 = list(pairings(6))
    in_fam = pp[0] in P13 and pp[1] in P13
    check("E0 paper embedding s = (+1,+1), C = (0,6), Bell pairs (7,8),(9,12),(10,11) / "
          "(0,3),(1,2),(4,5) is a member of the m' = 13 family", in_fam,
          f"pairing_encoded={pp}, pairings_per_half={len(P13)}")
    print(f"E0|paper_pairing={pp}|in_family={in_fam}")

    print()

    expect = {9: (36, 0), 11: (396, 0), 13: (11700, 1)}
    for tag, mn in (("E1", 9), ("E2", 11), ("E3", 13)):
        tot, good, dt = search(mn)
        exp_tot, exp_good = expect[mn]
        ok = (tot == exp_tot and len(good) == exp_good)
        detail = f"embeddings={tot}, d>=3: {len(good)}, good={good}, {dt:.0f}s"
        if mn == 13:
            is_paper = (len(good) == 1
                        and good[0][1:4] == (PAPER_SIGNS[0], PAPER_SIGNS[1], PAPER_C1)
                        and tuple(good[0][4:6]) == pp)
            ok &= is_paper
            check(f"{tag} m'={mn}: {exp_tot} embeddings, exactly 1 with d_switch >= 3, and it "
                  f"is the paper's embedding (s = (+1,+1), C = (0,6), the paper's Bell "
                  f"pairing)", ok, detail + f", unique_is_paper={is_paper}")
        else:
            check(f"{tag} m'={mn}: {exp_tot} embeddings, none with d_switch >= 3", ok, detail)
        print(f"{tag}|m'={mn}|embeddings={tot}|d_ge_3={len(good)}|good={good}|ok={ok}")
        sys.stdout.flush()

    print()
    if failures:
        print("FAILURES: " + ", ".join(failures))
        return 1
    print("ALL CHECKS PASS")
    return 0


if __name__ == "__main__":
    out = os.path.join(SCRIPT_DIR, "verify_embedding_search_output.txt")
    with open(out, "w", encoding="utf-8") as f:
        sys_stdout = sys.stdout
        sys.stdout = f  # type: ignore[assignment]
        try:
            code = main()
        finally:
            sys.stdout = sys_stdout
    print(open(out, encoding="utf-8").read(), end="")
    sys.exit(code)
