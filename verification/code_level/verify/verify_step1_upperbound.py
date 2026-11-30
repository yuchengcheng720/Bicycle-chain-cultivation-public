r"""Machine check of the first-switch upper bound d_switch <= 3 (App. C.2, proof of
Theorem 3).

The proof gives one general upper-bound argument:

  d_old = 3; a minimum-weight representative L of the old logical group has
  every non-identity ring factor a Steane-normalizer word of weight >= 3, so
  wt(L) = 3 forces L onto a single ring, where L = full ring word oplus old
  stabilizer word; hence L has odd ring weight (so L notin W1, whose elements
  are even per ring) and commutes with the old stabilizer group, of which
  I1 = rowspace(G1) cap rowspace(H) is a subgroup (so L perp I1): L is
  undetectable and harmful of weight 3, giving d_switch(l) <= d_old = 3.

Probes (pure standard library; reuses Code from verify_step1_syndromes.py):

  U1  per-ring Steane normalizer (one ring, 7 bits, generators = cyclic shifts
      of {0,2,3,4}): dimension 4; word census 1 x wt0, 7 x wt3, 7 x wt4,
      1 x wt7; the seven wt4 words are the stabilizer (generator-translate)
      words; every wt3 word is full-ring oplus a stabilizer word; wt7 = full
      ring.  So every non-identity normalizer word has weight >= 3, and the
      weight-3 normalizer words are exactly ring-complement words.
  U2  old-code normalizer N(G1) = direct sum over the 2l rings of the per-ring
      normalizers: dim N(G1) = 8l and the single-ring wt3/wt4/wt7 normalizer
      words span it.
  U3  minimum-weight old logicals: N(G1) \ rowspace(G1) contains no word of
      weight 1 or 2, and its weight-3 words number exactly 14l, each supported
      on a single ring as full-ring oplus stabilizer word (odd ring weight).
  U4  each of these 14l witnesses w: w notin W1 = rowspace(G1)+rowspace(H)
      (harmful), <w, v_k(r)> = 0 for all generators (zero syndrome), and w is
      the complement of a stabilizer word, i.e. the translate of the weight-3
      word {0,1,3} of the h1 family machine-checked as S6-w1 in
      verify_step1_syndromes.py -- the general-route L and the h1 witness are
      the same operators.

Exit 0 iff no probe fails; output appended to verify_step1_upperbound_output.txt.
l = 3..6 (U3's exhaustive weight<=2 sweep is C(14l,1)+C(14l,2), the weight-3
sweep C(14l,3), all cheap).
"""
from __future__ import annotations

import os
import sys
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_step1_syndromes import M, Code, bit_index, gf2_rref, in_span  # noqa: E402

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if not ok:
        failures.append(name)
    return ok


def popcount(v: int) -> int:
    return v.bit_count()


def basis_of(rows: list[int], ncols: int) -> tuple[list[int], list[int]]:
    return gf2_rref(rows, ncols)


def probe_u1() -> bool:
    """Per-ring Steane normalizer census (7-bit brute force)."""
    gens = [sum(1 << (s + t) % M for t in (0, 2, 3, 4)) for s in range(M)]
    full = (1 << M) - 1
    norm = [w for w in range(1 << M) if all(popcount(w & g) % 2 == 0 for g in gens)]
    _b, _p = basis_of(norm, M)
    ok = len(_p) == 4
    census: dict[int, int] = {}
    for w in norm:
        census[popcount(w)] = census.get(popcount(w), 0) + 1
    ok &= census == {0: 1, 3: 7, 4: 7, 7: 1}
    stab = set(gens)
    ok &= all((full ^ w) in stab for w in norm if popcount(w) == 3)
    ok &= set(w for w in norm if popcount(w) == 4) == stab
    ok &= full in norm
    check("U1  per-ring Steane normalizer: dim 4; census wt0/wt3/wt4/wt7 = 1/7/7/1; "
          "wt3 = full-ring oplus stabilizer word; wt4 = the seven stabilizer words; "
          "wt7 = full ring (non-identity normalizer words have weight >= 3)", ok,
          f"census={dict(sorted(census.items()))}")
    return ok


def ring_words(code: Code, l: int, beta: int, i: int, wt: int) -> list[int]:
    """All weight-wt normalizer words supported on ring (beta,i), as full masks."""
    gens = [sum(1 << ((s + t) % M) for t in (0, 2, 3, 4)) for s in range(M)]  # 7-bit
    full = sum(1 << bit_index(l, beta, i, j) for j in range(M))
    out = []
    for w in range(1 << M):
        if popcount(w) != wt or any(popcount(w & g) % 2 for g in gens):
            continue
        mask = 0
        for j in range(M):
            if (w >> j) & 1:
                mask |= 1 << bit_index(l, beta, i, j)
        out.append(mask)
    if wt == 7:
        out.append(full)
    return out


def probe_u2_u3_u4(l: int) -> bool:
    code = Code(l)
    n = code.n
    g1 = code.g1_rows
    ok = True

    # U2: dim N(G1) = 8l, spanned by the single-ring normalizer words
    norm_rows: list[int] = []
    for beta in (0, 1):
        for i in range(l):
            for wt in (3, 4):
                norm_rows += ring_words(code, l, beta, i, wt)
            norm_rows += ring_words(code, l, beta, i, 7)
    in_norm = all(all(popcount(w & row) % 2 == 0 for row in g1) for w in norm_rows)
    nb, npiv = basis_of(norm_rows, n)
    ok &= in_norm and len(npiv) == 8 * l
    check(f"U2  N(G1) = direct sum of per-ring Steane normalizers, l={l}: "
          f"dim = 8l = {8 * l}, single-ring wt3/wt4/wt7 words span it and all lie "
          f"in N(G1)", ok, f"span_dim={len(npiv)}, inside_normalizer={in_norm}")

    # U3: no weight-1/2 word outside rowspace(G1); weight-3 words outside
    # rowspace(G1) number exactly 14l, single-ring, odd ring weight
    g1_basis, g1_piv = basis_of(g1, n)
    w12_bad = 0
    for a in range(n):
        w = 1 << a
        if all(popcount(w & row) % 2 == 0 for row in g1) and not in_span(w, g1_basis, g1_piv):
            w12_bad += 1
        for b in range(a + 1, n):
            w = (1 << a) | (1 << b)
            if all(popcount(w & row) % 2 == 0 for row in g1) and not in_span(w, g1_basis, g1_piv):
                w12_bad += 1
    ok &= w12_bad == 0

    logicals3: list[int] = []
    for combo in combinations(range(n), 3):
        w = (1 << combo[0]) | (1 << combo[1]) | (1 << combo[2])
        if all(popcount(w & row) % 2 == 0 for row in g1) and \
                not in_span(w, g1_basis, g1_piv):
            logicals3.append(w)
    # single-ring full-oplus-stabilizer census: 2l rings x 7 shifts = 14l
    expect: list[int] = []
    for beta in (0, 1):
        for i in range(l):
            full = sum(1 << bit_index(l, beta, i, j) for j in range(M))
            for s in range(M):
                stab = sum(1 << bit_index(l, beta, i, (s + t) % M) for t in (0, 2, 3, 4))
                expect.append(full ^ stab)
    got_set, expect_set = set(logicals3), set(expect)
    single_ring = all(_ring_spans(l, w) == 1 for w in logicals3)
    u3 = (w12_bad == 0 and len(logicals3) == 14 * l and got_set == expect_set
          and single_ring)
    check(f"U3  minimum-weight old logicals, l={l}: none of weight <= 2 outside "
          f"rowspace(G1); the weight-3 old logicals are exactly the 14l = {14 * l} "
          f"single-ring complement words full-ring oplus stabilizer word (odd ring "
          f"weight)", u3,
          f"wt<=2 outside={w12_bad}, wt3 old logicals={len(logicals3)}, "
          f"=complement set={got_set == expect_set}, single-ring={single_ring}")

    # U4: each witness harmful (notin W1), zero syndrome, and the complement word
    # is the translate of {0,1,3} (the h1 family of S6-w1)
    n_out = n_zero = n_h1 = 0
    for w in logicals3:
        if not in_span(w, code.w1_basis, code.w1_piv):
            n_out += 1
        if all(popcount(w & v) % 2 == 0 for v in code.v_rows):
            n_zero += 1
        supp = [j for j in range(M)
                if (w >> bit_index(l, _ring_of(l, w)[0], _ring_of(l, w)[1], j)) & 1]
        if any(tuple(sorted((t - s) % M for t in supp)) == (0, 1, 3) for s in supp):
            n_h1 += 1
    u4 = (n_out == 14 * l and n_zero == 14 * l and n_h1 == 14 * l)
    check(f"U4  general-route witnesses = h1 family, l={l}: all 14l witnesses lie "
          f"outside W1 (harmful), have zero syndrome <w, v_k(r)> = 0, and are "
          f"translates of the weight-3 word {{0,1,3}} (S6-w1 family)", u4,
          f"notin_W1={n_out}/{14 * l}, zero_syndrome={n_zero}/{14 * l}, "
          f"h1_translates={n_h1}/{14 * l}")
    return ok


def _ring_of(l: int, w: int) -> tuple[int, int]:
    for beta in (0, 1):
        for i in range(l):
            if any((w >> bit_index(l, beta, i, j)) & 1 for j in range(M)):
                return beta, i
    raise AssertionError


def _ring_spans(l: int, w: int) -> int:
    return sum(1 for beta in (0, 1) for i in range(l)
               if any((w >> bit_index(l, beta, i, j)) & 1 for j in range(M)))


def main() -> int:
    print("verify_step1_upperbound.py — machine check for the upper-bound argument "
          "(general d_old route)")
    print("conventions follow verify_step1_syndromes.py (a=1+y^3+xy^2+xy^4; G1 rows: "
          "shifts r={0,1,2} of {0,2,3,4} per ring; script generator index a = paper "
          "k, both 0-based -- no 1-off mapping needed)")
    print()
    u1 = probe_u1()
    ok = u1
    for l in (3, 4, 5, 6):
        ok &= probe_u2_u3_u4(l)
    print()
    if failures:
        print("FAILURES: " + ", ".join(failures))
        return 1
    print("ALL CHECKS PASS")
    return 0


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "verify_step1_upperbound_output.txt")
    with open(out, "w", encoding="utf-8") as f:
        sys_stdout = sys.stdout
        sys.stdout = f  # type: ignore[assignment]
        try:
            code = main()
        finally:
            sys.stdout = sys_stdout
    print(open(out, encoding="utf-8").read(), end="")
    sys.exit(code)
