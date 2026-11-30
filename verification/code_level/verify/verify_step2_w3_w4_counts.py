r"""Exact low-weight counts for the second switch (App. C.3).

Counts, per Pauli type and for l = 3..30 (plus l = 1, 2), the undetectable and
the undetectable harmful errors of weight 3 and 4 in the second-switch window,
together with the switching distance they imply: d_switch = 3 for 5 not dividing
l and 4 for 5 | l (Theorem 5). The paper states the distances, not the counts;
the counts are a machine cross-check. The script is self-contained: it rebuilds
the window from the paper's definitions and recounts everything.
The pinned counts of K3, K5 and K7 (W3_PINNED, W4_TOTAL_PINNED, W4_PINNED) are
results of this enumeration written into the script, so that any change in the
recomputed counts shows up as a FAIL; the paper does not quote them.

Window (Notation section + App. C.3 opening; one Pauli type, the
other side carries the same supports since H_X = H_Z and Bell rows come as
XX/ZZ on the same pairs):
  qubit (beta,i,j) <-> bit beta*13l + 13i + j  (n = 26l bits);
  H13 = rows of build_HX(l, 13)  (verify_bb_codes.py, imported);
  G2  = the 7l embedded BC(l,7) rows (positions mod 7, then + C_beta, C = (0,6))
        + the 6l Bell rows  (verify_switch_loading.py embedded_row_int /
        bell_row_int, imported; pairs (7,8),(9,12),(10,11) on half 0 and
        (0,3),(1,2),(4,5) on half 1);
  W2  = rowspace(G2) + rowspace(H13)          (gauge rowspace),
  I2  = rowspace(G2) cap rowspace(H13)        (common stabilizer; Zassenhaus),
  S   = span{ v_k(r) }, v_k(r) = XOR_{j in J_k} row13(r,j),
        J_0 = {1,2,7,8}, J_1 = {1,3,4,7,9,10}, J_2 = {1,3,5,7,9,11}
        (Lemma 10).
  undetectable: e perp I2 (zero syndrome against a basis of I2);
  harmful:      e notin W2, tested exactly as <e, w> != 0 for some w in a
                basis of W2^perp (computed as a kernel, no lemma used);
  d_switch = min{ wt(e) : e perp I2, e notin W2 }  (Equation (4); a pure
  Pauli type suffices, App. C.1 / verify_window_center_reading.py R3).

Counting conventions:
  weight-w counts are counts of DISTINCT supports (w-subsets of the 26l qubits)
  per Pauli type.  Enumeration is exact, by syndrome hashing rather than
  brute force over C(26l, w):
    w <= 2  direct (qubit syndromes, equal-syndrome pairs);
    w = 3   for every pair {a<b} look up the qubits c > b with s(c) = s(a)^s(b);
    w = 4   bucket all pairs by s(a)^s(b); two DISJOINT pairs in one bucket give a
            zero-syndrome 4-set, and every zero-syndrome 4-set arises from exactly
            its 3 pairings (each pairing splits it into two equal-key pairs), so
            raw = 3 x distinct (asserted); distinct supports are also collected
            explicitly as sorted tuples.
  Translation covariance (slice shift i -> i+1 on both halves) is used only as
  a structural check on the result: the harmful weight-4 supports at 5 | l are
  closed under the shift and split into orbits of size l.

Checks (PASS/FAIL per line; l = 3..30 unless stated):
  K0  construction: rank G2 = rank H13 = 12l; dim W2 = 24l - dim I2;
      dim W2^perp = 2l + dim I2; S subset I2 with dim S = 3l;
      dim I2 = 3l (5 nmid l) / 3l + 4 (5 | l); the l = 3..8 values 9,12,19,18,21,24.
  K1  weights 1, 2: no undetectable harmful error (zero-syndrome qubits: none;
      equal-syndrome pairs: 20l, all in W2).
  K2  single-ring triples T0 = {1,4,6} on every half-0 ring and T1 = {0,1,11} on
      every half-1 ring: zero syndrome against S for every l; odd ring weight and
      notin W2 (harmful) for every l; zero syndrome against I2 iff 5 nmid l
      (at 5 | l they are detected by I2, i.e. by the elements of I2 outside S).
  K3  5 nmid l: I2 = S, the triples of K2 are undetectable harmful errors, and with
      K1 d_switch = 3.  The full weight-3 undetectable count is recorded and
      compared with the pinned counts (224, 232 at l = 3, 4; 58l for l >= 6), all
      harmful.
  K4  5 | l (l = 5,10,...,30): no weight-3 error commutes with I2 (count 0,
      harmful or not), so d_switch >= 4.
  K5  5 | l: harmful weight-4 undetectable errors: exactly 10l distinct supports
      per Pauli type, raw pairing count = 3 x distinct, every one of odd weight on
      some ring, closed under slice translation in 10 orbits of size l; hence
      d_switch = 4.  The total weight-4 undetectable count is compared with
      the pinned totals (5210, 20420, 45630, 80840, 126050, 181260).
  K6  l = 5: I2 is spanned by S and four further elements each touching at least
      8 of the 10 rings (existence, found by exhaustive scan of the 2^19 - 2^15
      elements of I2 outside S).  The scan also records that the property is NOT
      basis-invariant: some elements outside S touch only 6 rings.
  K7  l = 3..8: weight-4 counts compared with pinned values:
      undetectable 3846/4996/5210/8688/11536/14784,
      harmful 1791/1456/50/978/1141/1304; harmful <=> odd weight on some ring for
      every undetectable support of weight <= 4.
  K8  l = 1, 2: d_switch(1) = 1, d_switch(2) = 2 by exhaustive enumeration
      (weights 1 and 2).

Output: the console text is also written to verify_step2_w3_w4_counts_output.txt
alongside this script.  Exit 0 iff every check passes, else 1.

Run:  python verify_step2_w3_w4_counts.py        (about a minute; l up to 30)
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict
from itertools import combinations

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from verify_bb_codes import build_HX, gf2_rref, rows_to_ints  # noqa: E402
from verify_switch_loading import bell_row_int, embedded_row_int  # noqa: E402

OUT_PATH = os.path.join(SCRIPT_DIR, "verify_step2_w3_w4_counts_output.txt")

M13 = 13
C_SHIFT = (0, 6)
BELL_PAIRS = {0: ((7, 8), (9, 12), (10, 11)), 1: ((0, 3), (1, 2), (4, 5))}
J_SETS = ((1, 2, 7, 8), (1, 3, 4, 7, 9, 10), (1, 3, 5, 7, 9, 11))
TRIPLE = {0: (1, 4, 6), 1: (0, 1, 11)}
L_RANGE = list(range(3, 31))
DIM_I2_SMALL = {3: 9, 4: 12, 5: 19, 6: 18, 7: 21, 8: 24}
W3_PINNED = {3: 224, 4: 232}                # 5 nmid l, l >= 6: 58 l
W4_TOTAL_PINNED = {5: 5210, 10: 20420, 15: 45630, 20: 80840, 25: 126050, 30: 181260}
W4_PINNED = {3: (3846, 1791), 4: (4996, 1456), 5: (5210, 50),
            6: (8688, 978), 7: (11536, 1141), 8: (14784, 1304)}

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if not ok:
        failures.append(name)
    return ok


# ---------------- GF(2) helpers on python-int rows (bit i = column i) -------------------

def rank(rows: list[int], ncols: int) -> int:
    return len(gf2_rref(rows, ncols)[0])


def reduce(v: int, basis: list[int], pivots: list[int]) -> int:
    for p, b in zip(pivots, basis):
        if (v >> p) & 1:
            v ^= b
    return v


def intersection(A: list[int], B: list[int], n: int) -> list[int]:
    """Zassenhaus: RREF of [(a | a)] + [(b | 0)] with pivots taken at the highest bit;
    the rows whose left half vanishes span rowspace(A) cap rowspace(B)."""
    stacked = [(a << n) | a for a in A] + [b << n for b in B]
    rref, piv = gf2_rref(stacked, 2 * n)
    return [r for r, p in zip(rref, piv) if p < n]


def ortho_complement(rows: list[int], n: int) -> list[int]:
    rref, piv = gf2_rref(rows, n)
    pset = set(piv)
    out = []
    for f in range(n):
        if f in pset:
            continue
        v = 1 << f
        for r, p in zip(rref, piv):
            if (r >> f) & 1:
                v ^= 1 << p
        out.append(v)
    return out


def syndromes(basis: list[int], n: int) -> list[int]:
    """s[p] = bitmask over the basis: bit t set iff qubit p lies in basis[t]."""
    s = [0] * n
    for t, b in enumerate(basis):
        v = b
        while v:
            low = v & -v
            s[low.bit_length() - 1] |= 1 << t
            v ^= low
    return s


# ---------------- the second-switch window --------------------------------------------

class Window:
    def __init__(self, l: int):
        self.l = l
        n = self.n = 2 * l * M13
        self.H13 = rows_to_ints(build_HX(l, M13))
        self.G2 = [embedded_row_int(l, x, j, C_SHIFT) for x in range(l) for j in range(7)]
        self.G2 += [bell_row_int(l, beta, x, pr)
                    for beta in (0, 1) for x in range(l) for pr in BELL_PAIRS[beta]]
        self.rank_G2 = rank(self.G2, n)
        self.rank_H13 = rank(self.H13, n)
        Wb, _ = gf2_rref(self.G2 + self.H13, n)
        self.dim_W = len(Wb)
        self.I2 = intersection(self.G2, self.H13, n)
        self.Wperp = ortho_complement(Wb, n)
        self.S_rows = [self.v(k, r) for k in range(3) for r in range(l)]
        self.sI = syndromes(self.I2, n)       # undetectable <=> XOR of sI = 0
        self.sP = syndromes(self.Wperp, n)    # in W2 <=> XOR of sP = 0
        self.sS = syndromes(self.S_rows, n)   # syndrome against the 3l products
        self.ring = [p // M13 for p in range(n)]   # ring id 0..2l-1 (beta*l + i)

    def q(self, beta: int, i: int, j: int) -> int:
        return beta * self.l * M13 + (i % self.l) * M13 + (j % M13)

    def v(self, k: int, r: int) -> int:
        out = 0
        for j in J_SETS[k]:
            out ^= self.H13[(r % self.l) * M13 + j]
        return out

    def shift(self, p: int) -> int:
        """Slice translation i -> i+1 on both halves."""
        beta, rem = divmod(p, self.l * M13)
        i, j = divmod(rem, M13)
        return self.q(beta, i + 1, j)

    def harmful(self, sup) -> bool:
        acc = 0
        for p in sup:
            acc ^= self.sP[p]
        return acc != 0

    def odd_ring(self, sup) -> bool:
        cnt: dict[int, int] = defaultdict(int)
        for p in sup:
            cnt[self.ring[p]] ^= 1
        return any(cnt.values())

    # ---- exact low-weight enumeration (distinct supports) ----
    def weight12(self):
        sI = self.sI
        w1 = [(p,) for p in range(self.n) if sI[p] == 0]
        by: dict[int, list[int]] = defaultdict(list)
        for p in range(self.n):
            by[sI[p]].append(p)
        w2 = [pr for grp in by.values() for pr in combinations(grp, 2)]
        return w1, w2, by

    def weight3(self, by):
        sI = self.sI
        out = []
        for a in range(self.n):
            sa = sI[a]
            for b in range(a + 1, self.n):
                for c in by.get(sa ^ sI[b], ()):
                    if c > b:
                        out.append((a, b, c))
        return out

    def weight4(self):
        sI = self.sI
        buckets: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for a in range(self.n):
            sa = sI[a]
            for b in range(a + 1, self.n):
                buckets[sa ^ sI[b]].append((a, b))
        raw = 0
        distinct: set[tuple[int, int, int, int]] = set()
        for grp in buckets.values():
            if len(grp) < 2:
                continue
            for (a, b), (c, d) in combinations(grp, 2):
                if a == c or a == d or b == c or b == d:
                    continue
                raw += 1
                distinct.add(tuple(sorted((a, b, c, d))))
        return raw, distinct


def fmt_sup(W: Window, sup) -> str:
    parts = []
    for p in sup:
        beta, rem = divmod(p, W.l * M13)
        i, j = divmod(rem, M13)
        parts.append(f"({beta},{i},{j})")
    return "{" + ",".join(parts) + "}"


# ---------------- per-l checks ----------------------------------------------------------

def run_l(l: int, summary: list[str]) -> None:
    W = Window(l)
    n = W.n
    five = l % 5 == 0
    dI = len(W.I2)
    dS = rank(W.S_rows, n)
    I_rref, I_piv = gf2_rref(W.I2, n)
    S_in_I = all(reduce(v, I_rref, I_piv) == 0 for v in W.S_rows)
    exp_dI = 3 * l + 4 if five else 3 * l
    ok0 = (W.rank_G2 == 12 * l and W.rank_H13 == 12 * l and W.dim_W == 24 * l - dI
           and len(W.Wperp) == 2 * l + dI and dS == 3 * l and S_in_I and dI == exp_dI
           and DIM_I2_SMALL.get(l, dI) == dI
           and dI == W.rank_G2 + W.rank_H13 - W.dim_W)
    check(f"K0 l={l} construction", ok0,
          f"rank G2={W.rank_G2}, rank H13={W.rank_H13} (12l={12 * l}); dim W2={W.dim_W}"
          f" = 24l-dim I2; dim W2^perp={len(W.Wperp)} = 2l+dim I2; dim S={dS}, S in I2={S_in_I};"
          f" dim I2={dI} (expected {exp_dI}{'' if l not in DIM_I2_SMALL else ', table ' + str(DIM_I2_SMALL[l])})")

    w1, w2, by = W.weight12()
    h1 = sum(W.harmful(s) for s in w1)
    h2 = sum(W.harmful(s) for s in w2)
    check(f"K1 l={l} weights 1-2", len(w1) == 0 and h2 == 0 and len(w2) == 20 * l,
          f"undetectable w1={len(w1)} (harmful {h1}); undetectable w2={len(w2)} (20l={20 * l}),"
          f" harmful {h2}")

    # single-ring triples of item (a)
    tri = [tuple(W.q(beta, i, j) for j in TRIPLE[beta]) for beta in (0, 1) for i in range(l)]

    def xor_of(sym, sup):
        acc = 0
        for p in sup:
            acc ^= sym[p]
        return acc
    zS = all(xor_of(W.sS, t) == 0 for t in tri)
    harm = all(W.harmful(t) and W.odd_ring(t) for t in tri)
    zI_all = all(xor_of(W.sI, t) == 0 for t in tri)
    zI_none = all(xor_of(W.sI, t) != 0 for t in tri)
    ok2 = zS and harm and (zI_none if five else zI_all)
    check(f"K2 l={l} single-ring triples {{1,4,6}}@(0,i), {{0,1,11}}@(1,i)", ok2,
          f"{len(tri)} triples; zero syndrome vs S: {zS}; odd ring weight and notin W2: {harm};"
          f" zero syndrome vs I2: all={zI_all}, none={zI_none} (expected {'none' if five else 'all'})")

    w3 = W.weight3(by)
    h3 = sum(W.harmful(s) for s in w3)
    w3_rings = sum(1 for s in w3 if len({W.ring[p] for p in s}) == 1)
    if not five:
        exp3 = W3_PINNED.get(l, 58 * l)
        dsw = 3 if (h3 > 0 and len(w1) == 0 and h2 == 0) else None
        ok3 = (dI == 3 * l and h3 == len(w3) and len(w3) == exp3 and dsw == 3
               and set(tri) <= set(w3))
        check(f"K3 l={l} 5 nmid l: d_switch = 3", ok3,
              f"I2 = S: {dI == 3 * l}; undetectable w3 = {len(w3)} (pinned {exp3}), all harmful:"
              f" {h3 == len(w3)}; single-ring among them {w3_rings} (>= the {len(tri)} triples of K2:"
              f" {set(tri) <= set(w3)}); d_switch = {dsw}")
        summary.append(f"SUM|l={l}|dimI2={dI}|w1={len(w1)}|w2={len(w2)}|w2_harmful={h2}"
                       f"|w3={len(w3)}|w3_harmful={h3}|w3_single_ring={w3_rings}|d_switch={dsw}")
    else:
        check(f"K4 l={l} 5 | l: no weight-3 error commutes with I2", len(w3) == 0,
              f"undetectable w3 = {len(w3)} (harmful {h3}); d_switch >= 4")
        raw, dist = W.weight4()
        harm4 = sorted(s for s in dist if W.harmful(s))
        odd4 = all(W.odd_ring(s) for s in harm4)
        hset = set(harm4)
        closed = all(tuple(sorted(W.shift(p) for p in s)) in hset for s in harm4)
        orbits = []
        seen: set = set()
        for s in harm4:
            if s in seen:
                continue
            orb = []
            cur = s
            while cur not in seen:
                seen.add(cur)
                orb.append(cur)
                cur = tuple(sorted(W.shift(p) for p in cur))
            orbits.append(orb)
        orb_sizes = sorted({len(o) for o in orbits})
        ok5 = (len(harm4) == 10 * l and raw == 3 * len(dist) and odd4 and closed
               and len(orbits) == 10 and orb_sizes == [l] and len(dist) == W4_TOTAL_PINNED[l])
        check(f"K5 l={l} 5 | l: harmful weight-4 = 10l, d_switch = 4", ok5,
              f"undetectable w4 distinct = {len(dist)} (pinned {W4_TOTAL_PINNED[l]}), raw pairings {raw}"
              f" = 3 x distinct: {raw == 3 * len(dist)}; harmful distinct = {len(harm4)}"
              f" (10l = {10 * l}); all odd on some ring: {odd4}; shift-closed: {closed};"
              f" orbits {len(orbits)} of sizes {orb_sizes}; d_switch = {4 if ok5 else None}")
        if l == 5:
            for o in orbits:
                print(f"REP|l=5|{fmt_sup(W, min(o))}")
        summary.append(f"SUM|l={l}|dimI2={dI}|w1={len(w1)}|w2={len(w2)}|w2_harmful={h2}"
                       f"|w3={len(w3)}|w4={len(dist)}|w4_harmful={len(harm4)}"
                       f"|w4_raw={raw}|d_switch={4 if ok5 else None}")

    if l in W4_PINNED:
        raw, dist = W.weight4()
        harm4 = [s for s in dist if W.harmful(s)]
        eq = all(W.harmful(s) == W.odd_ring(s)
                 for s in list(dist) + w3 + w2 + w1)
        et, eh = W4_PINNED[l]
        check(f"K7 l={l} weight-4 pinned counts", len(dist) == et and len(harm4) == eh and eq,
              f"undetectable w4 = {len(dist)} (pinned {et}), harmful {len(harm4)} (pinned {eh});"
              f" harmful <=> odd on some ring for all undetectable w <= 4: {eq}")

    if l == 5:
        # K6: four further elements touching >= 8 rings complete S to I2 (exhaustive scan)
        S_rref, S_piv = gf2_rref(W.S_rows, n)
        comp = []
        for v in I_rref:
            r_ = reduce(v, S_rref, S_piv)
            if r_ and rank(S_rref + comp + [r_], n) > len(S_rref) + len(comp):
                comp.append(r_)
        S_elems = [0]
        for b in S_rref:
            S_elems += [x ^ b for x in S_elems]
        ringmask = [sum(1 << p for p in range(rg * M13, rg * M13 + M13)) for rg in range(2 * l)]

        def rings_touched(v: int) -> int:
            return sum(1 for m in ringmask if v & m)
        min_r = 10 ** 9
        count = 0
        hist: dict[int, int] = defaultdict(int)
        chosen: list[int] = []
        ch_rref, ch_piv = gf2_rref(list(S_rref), n)
        for mask in range(1, 1 << len(comp)):
            c = 0
            for t in range(len(comp)):
                if (mask >> t) & 1:
                    c ^= comp[t]
            for s in S_elems:
                e = c ^ s
                rt = rings_touched(e)
                hist[rt] += 1
                min_r = min(min_r, rt)
                count += 1
                if rt >= 8 and len(chosen) < 4 and reduce(e, ch_rref, ch_piv):
                    chosen.append(e)
                    ch_rref, ch_piv = gf2_rref(list(S_rref) + chosen, n)
        spans = rank(list(S_rref) + chosen, n) == dI
        check("K6 l=5 four further elements touching >= 8 rings complete S to I2",
              len(comp) == 4 and count == (1 << 19) - (1 << 15) and len(chosen) == 4 and spans,
              f"dim I2/S = {len(comp)}; elements of I2 outside S enumerated: {count} = 2^19 - 2^15;"
              f" four of them touching >= 8 rings span I2 with S: {spans}"
              f" (their ring counts {[rings_touched(e) for e in chosen]}, weights"
              f" {[bin(e).count('1') for e in chosen]}); NOTE not every element outside S does:"
              f" min rings touched {min_r} of {2 * l}, histogram"
              f" {dict(sorted(hist.items()))}")


def run_small(l: int) -> None:
    W = Window(l)
    w1, w2, _ = W.weight12()
    h1 = [s for s in w1 if W.harmful(s)]
    h2 = [s for s in w2 if W.harmful(s)]
    d = 1 if h1 else (2 if h2 else None)
    check(f"K8 l={l} d_switch({l}) = {l}", d == l,
          f"dim I2 = {len(W.I2)}; harmful undetectable w1 = {len(h1)}, w2 = {len(h2)}; d_switch = {d}")


def main() -> int:
    print("verify_step2_w3_w4_counts.py -- exact low-weight counts for the second switch "
          "(App. C.3, weights 3 and 4); l = 3..30, plus l = 1, 2")
    print("window: G2 = 7l embedded BC(l,7) rows (C = (0,6)) + 6l Bell rows; H13 = build_HX(l,13); "
          "I2 = rowspace(G2) cap rowspace(H13); W2 = rowspace(G2) + rowspace(H13); "
          "S = span v_k(r), J_0={1,2,7,8}, J_1={1,3,4,7,9,10}, J_2={1,3,5,7,9,11}")
    print("counts = distinct supports per Pauli type; undetectable = perp I2; harmful = notin W2 "
          "(exact, via a basis of W2^perp)")
    print()
    summary: list[str] = []
    for l in (1, 2):
        run_small(l)
    for l in L_RANGE:
        run_l(l, summary)
    print()
    print("=== summary (machine-readable) ===")
    for line in summary:
        print(line)
    print()
    if failures:
        print("FAILURES: " + ", ".join(failures))
        return 1
    print("ALL CHECKS PASS")
    return 0


if __name__ == "__main__":
    _code = 1
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        _stdout = sys.stdout
        sys.stdout = f  # type: ignore[assignment]
        try:
            _code = main()
        finally:
            sys.stdout = _stdout
    print(open(OUT_PATH, encoding="utf-8").read(), end="")
    sys.exit(_code)
