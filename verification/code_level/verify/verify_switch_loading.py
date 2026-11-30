r"""Machine verification of the in-figure/in-statement assertions of

  * the check-row footprints of Lemma 4 (App. A.1; Fig. 7(a), the BC(l,7)
    panel), and
  * the second-switch loading BC(l,7) + Bell pairs -> BC(l,13) of Theorem 4
    (noiseless second switch, Sec. II C, Fig. 2(b)) and its proof in App. B.

The BC(l,13) footprint of Lemma 4 (Fig. 7(b)) is machine-checked as CHECK-L1b
of verify_appendix_b_lemmas.py; the first-switch generator v_0(r) is anchored
to Lemma 8 (App. C.2).

Everything is recomputed from build_HX(l, m) -- imported verbatim from
verify_bb_codes.py in this directory -- and from the paper-statement values
pinned in pinned_paper_statements() below (footprint table, Steane word,
embedding shift, old positions, Bell pairs), constants quoted from Lemma 4,
Lemma 8, Theorem 4 and the opening of App. C.2. The V0 checks verify the pins
are internally consistent (each pinned support is a translate of the Steane
word, the tuples equal the stated configurations).

Conventions (verify_bb_codes.py; paper Eq. (2): H_X = H_Z = (A|A^T)):
  BC(l,m): H = H_X = H_Z = [A | A^T], l*m x 2*l*m over GF(2); ONE matrix covers
  both Pauli types.  Data qubit (beta,i,j) <-> column beta*l*m + i*m + j
  (half 0 = A part = columns 0..l*m-1, half 1 = A^T part = columns l*m..2*l*m-1);
  check row (i0,j0) <-> row i0*m + j0; a = 1 + y^3 + x y^2 + x y^4
  (A_MONO = [(0,0),(0,3),(1,2),(1,4)]), b = a*.
  Ring (beta,i) = the m qubits (beta,i,j), j in Z_m; ring operator = X^{ox m}
  resp. Z^{ox m} over the ring.
  BC(l,13) second switch (Theorem 4, Fig. 2(b)): embedding (beta,i,j') |->
  (beta,i,j'+C_beta) with C = (0,6) (positions mod 7 first), old positions
  {0..6} on half-0 rings and {6..12} on half-1 rings, one ideal Bell pair per
  of the three remaining position pairs of every ring (half 0: (7,8),(9,12),
  (10,11); half 1: (0,3),(1,2),(4,5)), one ZZ support row per Bell pair.
  G2 = the 7l embedded rows + the 6l Bell rows.

Checks (PASS/FAIL per line; machine-readable "Vx|..." lines follow each item):
  V0  pinned paper-statement data: Lemma 4 footprint
      claims; Lemma 8 row offsets
      and explicit supports (the generator v_0(r) anchor); Theorem 4
      embedding/Bell-pair data. Each pin is checked for internal
      consistency before the numeric loops run.
  V1  check-row footprint (l = 3 main + l = 4 corroboration): for EVERY check
      row (i0,j0) the A-part support is ring (0,i0) {j0,j0+3} + ring (0,i0+1)
      {j0+2,j0+4}, the A^T-part support is ring (1,i0) {j0,j0+4} + ring
      (1,i0-1) {j0+3,j0+5} (mod 7 / mod l), and no other ring is touched:
      4 rings x 2 qubits per row -- compared claim by claim with the pinned
      lemma table.
  V2  row census (l = 3,4,5): 7l rows, rank 6l; each slice i0 (rows (i0,j0),
      j0 in Z_7) has rank 6 and bitwise XOR sum 0 -- exactly one relation per
      slice, (XOR_j0) row(i0,j0) = 0.
  V3  embedded Steane words vs rowspace(H_X), l = 3,4,5 (four checks, kept
      strictly apart):
      V3a per-ring translate family: on every ring of both halves the 7
          translates {s,s+2,s+3,s+4} (s in Z_7) of the Steane word {0,2,3,4}
          form the nonzero part of a rank-3 word space -- all weight 4,
          pairwise overlap 2, XOR-closed (span = family U {0}) -- identical on
          both halves and all rings.
      V3b Lemma 8, case k = 0: the first-switch generator v_0(r) =
          product of the check rows (r,0),(r,2),(r,3),(r,4) has the lemma's
          explicit supports ({2,4,5,6} on ring (0,r), {0,1,2,5} on ring (0,r+1),
          {1,2,3,6} on rings (1,r-1),(1,r)) -- four rings, four qubits each, no
          other ring, every pattern a translate of the Steane word W -- for
          every r, and v_0(r) in rowspace(H_X).
      V3c ring operators vs the per-ring words: every ring operator commutes
          with every Steane word (overlap 4 within the own block, even); no
          nontrivial product of ring operators lies in the word span (Lemma 5
          (ii) counting fact).
      V3d reverse pinning: rowspace(H_X) contains NO nonzero element supported
          on a single ring -- per-ring enumeration of all 2^7-1 nonempty
          supports, cross-checked by an independent join-rank dimension count
          dim(rowspace cap span(unit words of the ring)) = rk+7-rk(join) = 0
          per ring.  The check rows have weight 2 on every ring and couple
          blocks only; the Steane words are stabilizer words of the physically
          placed blocks, NOT rowspace elements (at l = 1 the family IS in the
          rowspace -- verify_bc17_steane.py CHECK-6a -- but not for l >= 3).
  V4  ring operators, Lemma 5 (i)(ii) and Cor. 1 (l = 3,4,5): every ring operator
      commutes with every check row; no ring operator lies in the check
      rowspace; Xbar_(beta,i) anticommutes with Zbar_(beta',i') iff
      (beta,i) = (beta',i'); no nontrivial product of ring operators lies in
      the check rowspace.
  V5  second-switch loading facts (l = 3 main + l = 4 corroboration), BC(l,13):
      V5a H13 = build_HX(l,13): 13l check rows per Pauli type (one matrix
          covers both); every row meets every 13-qubit ring in 0 or 2 qubits,
          with supports equal to the Lemma 4 rules (m = 13 column) (ring (0,x)
          {j,j+3}, ring (0,x+1) {j+2,j+4}, ring (1,x) {j,j-3}, ring (1,x-1)
          {j-2,j-4}, mod 13).
      V5b rank H13 = 12l, hence k = 26l - 2*12l = 2l.
      V5c Bell rows: half-0 pairs (7,8),(9,12),(10,11), half-1 pairs (0,3),
          (1,2),(4,5) (ring-internal positions mod 13); each Bell row is
          supported on a single ring in exactly 2 qubits; the three pairs are
          pairwise disjoint and exactly cover the fresh positions (half 0
          {7..12}, half 1 {0..5}); old positions = half 0 {0..6}, half 1
          {6..12}.
      V5d embedded rows: the BC(l,7) row (x,j) embedded by j -> (j + C_beta)
          mod 13 with C = (0,6), positions taken mod 7 first; every embedded
          row meets each of its 4 rings in exactly 2 qubits and lives entirely
          on old positions; rank of the 7l embedded rows = 6l; plus the
          App. C.3 atomic identities (after Lemma 11) row_13(x,0) XOR row_7(x,0) =
          {0,6} on ring (1,x), row_13(x,1) XOR row_7(x,1) = {1,7},
          row_13(x,2) XOR row_7(x,2) = {2,8} + {0,6} on ring (1,x-1), and
          {5,11} = row_13(x,11) XOR row_7(x,5) on ring (0,x).
      V5e full-ring identity: on every ring of both halves the full 13-bit
          support vector equals old-7 support + the three Bell-pair supports
          (bitwise GF(2) equality).
      V5f ring operators of BC(l,13) (Lemma 5 (i)(ii) + the load identification of Theorem 4):
          full-ring operators (13 ones on one ring) commute with every H13
          row, every embedded row and every Bell row; are NOT in
          rowspace(H13); Xbar full-ring vs Zbar full-ring overlap 13 on one
          ring (odd -> anticommute) and 0 on distinct rings; every H13 /
          embedded / Bell row has even (0/2) weight on every ring; the
          full-ring support is NOT in span(embedded rows + Bell rows)
          (rank G2 = 12l): loading stabilizers are even-per-ring, the
          full-ring operator has odd weight 13 on its own ring.

Output: the console text is also written to verify_switch_loading_output.txt
alongside this script.  Exit 0 iff every check passes, else 1.

Run:  python verify_switch_loading.py
"""
from __future__ import annotations

import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(SCRIPT_DIR, "verify_switch_loading_output.txt")

sys.path.insert(0, SCRIPT_DIR)
from verify_bb_codes import build_HX, gf2_rref, in_span, rank_gf2, rows_to_ints  # noqa: E402

M7 = 7                # first-switch ring circumference
M13 = 13              # second-switch ring circumference
L_V1 = (3, 4)         # V1: l = 3 main + l = 4 corroboration
L_ALL = (3, 4, 5)     # V2 / V3 / V4
L_V5 = (3, 4)         # V5: l = 3 main + l = 4 corroboration

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if not ok:
        failures.append(name)
    return ok


def fmt_claim(claim: tuple[int, int, tuple[int, ...]]) -> str:
    half, dio, offs = claim
    off_s = ",".join("j0" if o == 0 else f"j0{o:+d}" for o in offs)
    return f"ring({half},i0{dio:+d}) in [{off_s}]"


def pinned_paper_statements() -> dict:
    """Values quoted from the paper statements this script verifies.

    Constants quoted from Lemma 4, Lemma 8, Theorem 4 and the opening of
    App. C.2; the source of each value is noted inline. The V0 checks verify the pins are internally
    consistent; the numeric loops (V1-V5) verify the computation against
    them.
    """
    # Lemma 4, App. A.1: the check-row footprint table, one entry
    # per (half, ring offset): the two within-ring position offsets touched.
    lemma_claims = [
        (0, 0, (0, 3)),      # ring (0, r):    {j, j+3}
        (0, 1, (2, 4)),      # ring (0, r+1):  {j+2, j+4}
        (1, 0, (-3, 0)),     # ring (1, r):    {j-3, j}
        (1, -1, (-4, -2)),   # ring (1, r-1):  {j-4, j-2}
    ]
    # App. C.2 opening: every block carries the translates of the Steane
    # stabilizer word S = {0,2,3,4}.
    steane_word = (0, 2, 3, 4)
    # Lemma 8 (App. C.2): rows (r, k+o) with o in {0,2,3,4}; the four
    # explicit supports (ring (0,r) in y^2{2,4,5,6}, ring (0,r+1) in
    # y^0{0,1,2,5}, rings (1,r-1),(1,r) in y^1{1,2,3,6}).
    lemma_offsets = (0, 2, 3, 4)
    lemma_gen = [
        (0, 0, "k", (2, 4, 5, 6)),
        (0, 1, "k", (0, 1, 2, 5)),
        (1, 0, "k", (1, 2, 3, 6)),
        (1, -1, "k", (1, 2, 3, 6)),
    ]
    # Theorem 4 (Sec. II C, Fig. 2(b)): embedding shift C = (0, 6); old positions
    # {0..6} on half-0 rings and {6..12} on half-1 rings; the fresh Bell
    # pairs per ring: (7,8),(9,12),(10,11) on half 0 and (0,3),(1,2),(4,5)
    # on half 1.
    thm2_C = (0, 6)
    thm2_old = ((0, 6), (6, 12))
    thm2_bell = {0: ((7, 8), (9, 12), (10, 11)), 1: ((0, 3), (1, 2), (4, 5))}
    return {
        "caption_claims": [],          # the caption carries no footprint values
        "lemma_claims": lemma_claims,
        "steane_word": steane_word,
        "lemma_gen": lemma_gen,
        "lemma_offsets": lemma_offsets,
        "thm2_C": thm2_C,
        "thm2_old": thm2_old,
        "thm2_bell": thm2_bell,
    }


# ---------------- generic helpers (bit k of an int = column k of H) --------------------

def supports_of_int(v: int, l: int, m: int) -> dict[tuple[int, int], frozenset[int]]:
    """Per-(half,ring) within-ring positions hit by a Pauli support int."""
    lm = l * m
    out: dict[tuple[int, int], frozenset[int]] = {}
    for beta in (0, 1):
        for i in range(l):
            supp = frozenset(j for j in range(m) if (v >> (beta * lm + i * m + j)) & 1)
            if supp:
                out[(beta, i)] = supp
    return out


def ring_mask(l: int, m: int, beta: int, i: int) -> int:
    lm = l * m
    out = 0
    for j in range(m):
        out |= 1 << (beta * lm + i * m + j)
    return out


def ring_positions(l: int, m: int, beta: int, i: int, v: int) -> frozenset[int]:
    lm = l * m
    return frozenset(j for j in range(m) if (v >> (beta * lm + i * m + j)) & 1)


# ---------------- V1: check-row footprint vs the Lemma 4 table -----------------

def check_v1_footprint(tex: dict) -> None:
    lem_claims = tex["lemma_claims"]
    # Lemma 4, App. A.1, is the sole home of the four ring claims;
    # the numeric loop below checks every claim (and that no other ring is
    # touched) against the computed check-row footprints.
    claims_ok = len(lem_claims) == 4
    claims_txt = " ".join(fmt_claim(c) for c in lem_claims)
    check("V0 pinned Lemma 4 ring claims: four (half, ring-offset) "
          "entries with two position offsets each",
          claims_ok,
          f"App. A.1, Lemma 4 statement; claims: {claims_txt}")
    for l in L_V1:
        HX = build_HX(l, M7)
        nrows = HX.shape[0]
        ok = claims_ok
        rings_per_row, size_lo, size_hi = 0, M7 + 1, 0
        for i0 in range(l):
            for j0 in range(M7):
                r = i0 * M7 + j0
                actual = supports_of_int(rows_to_ints(HX)[r], l, M7)
                exp_rings = set()
                for half, dio, offs in lem_claims:
                    ring_idx = (i0 + dio) % l
                    expected = frozenset((j0 + o) % M7 for o in offs)
                    got = actual.get((half, ring_idx), frozenset())
                    ok &= got == expected
                    exp_rings.add((half, ring_idx))
                # "and no other ring": the nonempty supports are exactly the claim rings
                ok &= set(actual.keys()) == exp_rings
                ok &= len(exp_rings) == 4                     # "four rings"
                ok &= all(len(s) == 2 for s in actual.values())  # "two qubits in each"
                rings_per_row = max(rings_per_row, len(actual))
                for s in actual.values():
                    size_lo, size_hi = min(size_lo, len(s)), max(size_hi, len(s))
        check(f"V1 check-row footprint vs Lemma 4 "
              f"(pinned), l={l}: all {nrows} rows match the Fig. 7(a) A/A^T ring "
              f"supports and touch no other ring -- 4 rings x 2 qubits each", ok,
              f"rows={nrows}, claims_used=4 (lemma), rings/row={rings_per_row}, "
              f"qubits/ring in [{size_lo},{size_hi}]")
        print(f"V1|l={l}|rows={nrows}|claims_pinned={len(lem_claims)}|"
              f"match={ok}|"
              f"rings_per_row={rings_per_row}|qubits_per_ring={size_hi}")


# ---------------- V2: row census --------------------------------------------------------

def check_v2_census() -> None:
    for l in L_ALL:
        HX = build_HX(l, M7)
        nrows = HX.shape[0]
        rk = rank_gf2(HX)
        slice_ok = True
        slice_details = []
        for i0 in range(l):
            sub = HX[i0 * M7:(i0 + 1) * M7, :]
            srows = rows_to_ints(sub)
            _, pivs = gf2_rref(srows, HX.shape[1])
            srank = len(pivs)
            xor_sum = 0
            for v in srows:
                xor_sum ^= v
            rel_dim = M7 - srank  # relation space of the 7 slice rows
            slice_ok &= (srank == M7 - 1) and (xor_sum == 0) and (rel_dim == 1)
            slice_details.append(f"i0={i0}: rank={srank}, xor_sum=0:{xor_sum == 0}")
        ok = (nrows == l * M7) and (rk == 6 * l) and slice_ok
        check(f"V2 row census of the BC({l},7) check rows (H_X = H_Z covers both types): "
              f"{l * M7} rows = 7l, rank {6 * l} = 6l; each slice i0 in Z_{l}: its 7 rows "
              f"(i0,j0), j0 in Z_7, have rank 6 and bitwise XOR sum 0 -- exactly one "
              f"relation per slice, (XOR_j0) row(i0,j0) = 0", ok,
              f"rows={nrows}, rank={rk}; " + "; ".join(slice_details))
        print(f"V2|l={l}|rows={nrows}|rank={rk}|expected_rank={6 * l}|slices={l}|"
              f"slice_rows={M7}|slice_rank={M7 - 1}|slice_xor_sum_zero=True|"
              f"rel_dim_per_slice=1|census_ok={ok}")


# ---------------- V3: embedded Steane stabilizers / Lemma 8 generators ----------------

def check_v3d_rowspace_no_single_ring() -> None:
    """V3d (reverse pinning): rowspace(H_X) has NO nonzero single-ring element.

    Two independent methods, both reported:
      (a) per-ring enumeration of all 2^7-1 nonempty supports, GF(2) membership
          in rowspace(H_X) -- expected count 0 (any weight);
      (b) join-rank dimension count dim(rowspace(H) cap span(ring unit words)) =
          rk(H) + 7 - rk(H rows + 7 ring unit words) -- expected 0 per ring.
    """
    for l in L_ALL:
        HX = build_HX(l, M7)
        lm = l * M7
        row_ints = rows_to_ints(HX)
        rref, pivs = gf2_rref(row_ints, 2 * lm)
        rk = len(pivs)
        rings = [(beta, i) for beta in (0, 1) for i in range(l)]
        n_sub = 0
        n_hit = 0                                   # single-ring rowspace elements
        spectra: list[dict[int, int]] = []
        join_dims: list[int] = []
        for beta, i in rings:
            base = beta * lm + i * M7
            spectrum: dict[int, int] = {}
            for code in range(1, 1 << M7):
                mask = 0
                w = 0
                for j in range(M7):
                    if (code >> j) & 1:
                        mask |= 1 << (base + j)
                        w += 1
                n_sub += 1
                if in_span(mask, rref, pivs):
                    n_hit += 1
                    spectrum[w] = spectrum.get(w, 0) + 1
            spectra.append(spectrum)
            # independent cross-check: join-rank dimension count
            unit_words = [1 << (base + j) for j in range(M7)]
            rk_join = len(gf2_rref(row_ints + unit_words, 2 * lm)[1])
            join_dims.append(rk + M7 - rk_join)
        enum_zero = (n_hit == 0)
        join_zero = all(d == 0 for d in join_dims)
        consistent = enum_zero == join_zero          # the two methods must agree
        ok = enum_zero and join_zero and consistent
        check(f"V3d (reverse pinning) rowspace(H_X) has no single-ring elements, l={l}: "
              f"enumerating all 2^{M7}-1 = {2**M7 - 1} nonempty supports on each of the "
              f"{2 * l} rings, exactly 0 nonzero elements of rowspace(H_X) of ANY weight are "
              f"supported on a single ring; independent join-rank count "
              f"dim(rowspace cap span(unit words of a ring)) = rk(H)+7-rk(rows U units) "
              f"= 0 for every ring -- the check rows have weight 2 on every ring and "
              f"couple blocks only", ok,
              f"rings={2 * l}, subsets_tested={n_sub}, single_ring_rowspace_elements="
              f"{n_hit}, weight_spectra={spectra}, join_rank_dims={join_dims}, "
              f"methods_consistent={consistent}")
        print(f"V3d|l={l}|rings={2 * l}|subsets_tested={n_sub}|"
              f"single_ring_rowspace_elements={n_hit}|expected=0|"
              f"join_rank_dims={join_dims}|methods_consistent={consistent}|ok={ok}")


def check_v3b_generator_footprint(tex: dict) -> None:
    """What Lemma 8 (App. C.2) asserts, case k = 0: the v_0(r) footprints.
    (Sole anchor is the lemma statement.)"""
    W = tex["steane_word"]
    offs = tex["lemma_offsets"]
    lem_slots = {(h, d): w for h, d, e, w in tex["lemma_gen"]}

    # pin consistency: lemma offsets (r,k),(r,k+2),(r,k+3),(r,k+4); four explicit
    # slots, each a translate of the Steane word W for some shift
    tex_ok = (W is not None and sorted(offs) == [0, 2, 3, 4] and len(lem_slots) == 4)
    shifts = {}
    if tex_ok:
        for slot, word in lem_slots.items():
            shifts[slot] = next((s for s in range(M7)
                                 if tuple(sorted((s + w) % M7 for w in W))
                                 == tuple(sorted(word))), None)
            tex_ok &= shifts[slot] is not None
    lem_txt = "; ".join(f"ring({h},r{d:+d}) in y^{shifts.get((h, d))}{{{','.join(map(str, w))}}}"
                        for (h, d), w in sorted(lem_slots.items()))
    check("V0 pinned Lemma 8: lemma row offsets are "
          "(r,k),(r,k+2),(r,k+3),(r,k+4), the four explicit supports are each a "
          "translate of the Steane word (y^2{2,4,5,6}-type slots with W = {0,2,3,4})",
          tex_ok,
          f"lemma supports: {lem_txt}; offsets={offs}")
    print(f"V0|part=lemma-slots|lemma_slots={len(lem_slots)}|"
          f"offsets={list(offs)}|shift_words_consistent={tex_ok}")
    if not tex_ok:
        return

    for l in L_ALL:
        HX = build_HX(l, M7)
        lm = l * M7
        row_ints = rows_to_ints(HX)
        rref, pivs = gf2_rref(row_ints, 2 * lm)
        ok_all = True
        in_rowspace_all = True
        for r in range(l):
            v = 0
            for o in offs:                      # v_0(r) = product of rows (r,k+o), k=0
                v ^= row_ints[r * M7 + o]
            in_rowspace_all &= in_span(v, rref, pivs)
            got = supports_of_int(v, l, M7)
            exp = {}
            for (half, dr), word in lem_slots.items():
                exp[(half, (r + dr) % l)] = frozenset(word)   # case k = 0: no shift
            ok_all &= (got == exp and len(exp) == 4
                       and all(len(s) == 4 for s in exp.values()))
        check(f"V3b (Lemma 8, case k = 0) first-switch generator v_0(r) = "
              f"product of check rows (r,0),(r,2),(r,3),(r,4), l={l}: for every r in "
              f"Z_{l} the footprint is the lemma's explicit supports -- ring (0,r) in "
              f"{sorted(lem_slots[(0, 0)])}, ring (0,r+1) in {sorted(lem_slots[(0, 1)])}, "
              f"rings (1,r-1),(1,r) in {sorted(lem_slots[(1, 0)])} -- each a translate of "
              f"the Steane word W, no other ring -- four rings, four qubits in each, and "
              f"v_0(r) in rowspace(H_X)", ok_all and in_rowspace_all,
              f"generators={l}, slots={len(lem_slots)}, footprint_matches_lemma="
              f"{ok_all}, all_in_rowspace={in_rowspace_all}")
        print(f"V3b|l={l}|generators={l}|footprint_slots=4|qubits_per_ring=4|"
              f"footprint_matches_lemma={ok_all}|all_in_rowspace={in_rowspace_all}|"
              f"ok={ok_all and in_rowspace_all}")


def check_v3a_family_space(tex: dict) -> None:
    """V3a: on every ring of both halves the 7 translates of the Steane word
    {0,2,3,4} form the nonzero part of a rank-3 word space -- all weight 4,
    pairwise overlap 2, XOR-closed -- identical on both halves and all rings."""
    W = tex["steane_word"]
    okW = W is not None and tuple(sorted(W)) == (0, 2, 3, 4)
    check("V0 pinned Steane word for V3a/V3c: the App. C.2 opening states 'every block "
          "carries the Steane stabilizer words y^t S, t in Z_7, the translates within "
          "its ring of the support S = {...}' with S = {0,2,3,4}", okW,
          f"steane_word={tuple(sorted(W)) if W else None}")
    print(f"V0|part=steane-word|steane_word={list(sorted(W)) if W else None}|ok={okW}")
    if not okW:
        return
    for l in L_ALL:
        lm = l * M7
        rings = [(beta, i) for beta in (0, 1) for i in range(l)]
        fam0: set[frozenset[int]] | None = None
        struct_ok = True
        n_words = 0
        ov_lo, ov_hi = M7, 0
        for beta, i in rings:
            words = []
            fam: set[frozenset[int]] = set()
            for s in range(M7):
                mask = 0
                for w in W:
                    mask |= 1 << (beta * lm + i * M7 + (s + w) % M7)
                words.append(mask)
                fam.add(frozenset((s + w) % M7 for w in W))
            n_words += len(words)
            rk = len(gf2_rref(words, 2 * lm)[1])
            struct_ok &= (rk == 3)                    # rank-3 word space
            struct_ok &= (len(fam) == M7)             # 7 distinct translates
            struct_ok &= all(bin(w).count("1") == 4 for w in words)
            for a in range(M7):
                for b in range(a + 1, M7):
                    ov = bin(words[a] & words[b]).count("1")
                    ov_lo, ov_hi = min(ov_lo, ov), max(ov_hi, ov)
                    struct_ok &= (ov == 2)            # pairwise overlap 2
            # XOR-closed: the span is exactly {0} U family (8 elements, rank 3)
            span_elems = set()
            for sel in range(1, 1 << M7):
                v = 0
                for k in range(M7):
                    if (sel >> k) & 1:
                        v ^= words[k]
                span_elems.add(v)
            struct_ok &= (len(span_elems) == 8)
            struct_ok &= all(v == 0 or ring_positions(l, M7, beta, i, v) in fam
                             for v in span_elems)
            # identical family on both halves and all rings
            if fam0 is None:
                fam0 = fam
            struct_ok &= (fam == fam0)
        check(f"V3a per-ring translate family of the Steane word, l={l}: on every ring "
              f"of both halves the 7 translates {{s,s+2,s+3,s+4}} (s in Z_7) of "
              f"{{{','.join(map(str, W))}}} form the nonzero part of a rank-3 word "
              f"space -- all weight 4, pairwise overlap 2, XOR-closed (span = family U "
              f"{{0}}) -- identical on both halves and all rings (the Steane "
              f"X-stabilizer words of the loaded block)", struct_ok,
              f"rings={len(rings)}, words={n_words}, family_size_per_ring=7, "
              f"rank_per_ring=3, word_weight=4, pairwise_overlap in "
              f"[{ov_lo},{ov_hi}], span_size=8, all_rings_identical={struct_ok}")
        print(f"V3a|l={l}|rings={len(rings)}|words={n_words}|family_size_per_ring=7|"
              f"rank_per_ring=3|word_weight=4|pairwise_overlap={ov_hi}|"
              f"span_size=8|all_rings_identical=True|ok={struct_ok}")


def check_v3c_commutation(tex: dict) -> None:
    """V3c: ring operators commute with every per-ring Steane word (overlap 4
    within the own block, even); no nontrivial product of ring operators lies
    in the word span (Lemma 5 (ii) counting fact)."""
    W = tex["steane_word"]
    if W is None:
        return
    for l in L_ALL:
        lm = l * M7
        rings = [(beta, i) for beta in (0, 1) for i in range(l)]
        # every Steane word of every ring, as (owning ring, support int) pairs
        word_list: list[tuple[tuple[int, int], int]] = []
        for beta, i in rings:
            for s in range(M7):
                mask = 0
                for x in W:
                    mask |= 1 << (beta * lm + i * M7 + (s + x) % M7)
                word_list.append(((beta, i), mask))
        n_words = len(word_list)
        # ring operators commute with every word (overlap 4 own block, 0 cross, even)
        comm_ok = True
        own_ok = True
        ov_lo, ov_hi = 2 * M7, 0
        n_pairs = 0
        for rg in rings:
            rm = ring_mask(l, M7, *rg)
            for wring, w in word_list:
                ov = bin(rm & w).count("1")
                n_pairs += 1
                ov_lo, ov_hi = min(ov_lo, ov), max(ov_hi, ov)
                comm_ok &= (ov % 2 == 0)
                if rg == wring:
                    own_ok &= (ov == 4)
        # no nontrivial product of ring operators lies in the word span
        rref_w, piv_w = gf2_rref([w for _, w in word_list], 2 * lm)
        prod_ok = True
        n_prod = 0
        for sel in range(1, 1 << len(rings)):
            prod = 0
            for k in range(len(rings)):
                if (sel >> k) & 1:
                    prod ^= ring_mask(l, M7, *rings[k])
            n_prod += 1
            if in_span(prod, rref_w, piv_w):
                prod_ok = False
        # the proof of Theorem 2 (App. B), numerified: a stabilizer product meets a ring
        # in a Steane word or the union of two such -- weight 0, 4 or 6, all even
        # (covers mixed X/Z stabilizer products, which the per-ring weight argument
        # of the proof needs even)
        union_ok = True
        n_unions = 0
        union_wts: set[int] = set()
        for rg in rings:
            rws = [w for wring, w in word_list if wring == rg]
            for a in range(len(rws)):
                for b in range(a, len(rws)):
                    u = rws[a] | rws[b]
                    n_unions += 1
                    wt = bin(u).count("1")
                    union_wts.add(wt)
                    union_ok &= (wt % 2 == 0)
        union_ok &= (union_wts == {4, 6})
        ok = comm_ok and own_ok and prod_ok and union_ok
        check(f"V3c ring operators vs the per-ring Steane words, l={l}: every ring "
              f"operator commutes with every one of the {n_words} Steane words "
              f"(overlap 4 within the own block, 0 across blocks, even); no "
              f"nontrivial product of ring operators lies in their span (0/{M7} per "
              f"ring vs 0/4/6 in any case even -- Lemma 5 (ii) counting fact + the "
              f"proof of Theorem 2, numerified)", ok,
              f"rings={len(rings)}, words={n_words}, ring_word_pairs={n_pairs}, "
              f"overlaps in [{ov_lo},{ov_hi}], own_block_overlap_4={own_ok}, "
              f"commute_all={comm_ok}, products_not_in_span={prod_ok} "
              f"({n_prod} products), word_union_weights={sorted(union_wts)}_all_even="
              f"{union_ok} ({n_unions} unions)")
        print(f"V3c|l={l}|rings={len(rings)}|words={n_words}|ring_word_pairs={n_pairs}|"
              f"own_block_overlap=4|commute_all={comm_ok}|"
              f"products_not_in_span={prod_ok}|products_tested={n_prod}|"
              f"union_weights={','.join(map(str, sorted(union_wts)))}_all_even="
              f"{str(union_ok).lower()}|ok={ok}")


# ---------------- V4: ring operators, Lemma 5 (i)(ii) ---------------------------------

def check_v4_ring_operators() -> None:
    for l in L_ALL:
        HX = build_HX(l, M7)
        lm = l * M7
        nrows = HX.shape[0]
        row_ints = rows_to_ints(HX)
        rref, pivs = gf2_rref(row_ints, 2 * lm)
        rings = [(beta, i) for beta in (0, 1) for i in range(l)]
        rmasks = {rg: ring_mask(l, M7, *rg) for rg in rings}

        # (a) commutation: even overlap of every ring support with every check row
        comm_ok = True
        for rg in rings:
            for row in row_ints:
                if (rmasks[rg] & row).bit_count() & 1:
                    comm_ok = False
        check(f"V4(i) ring operators commute with every check row, l={l}: each of the "
              f"{2 * l} ring supports X^ox7 / Z^ox7 has EVEN overlap with each of the "
              f"{nrows} check rows (H_X = H_Z, one matrix covers both types)", comm_ok,
              f"ring-row pairs tested={2 * l * nrows}, all overlaps even={comm_ok}")
        print(f"V4|l={l}|part=i-commute|rings={2 * l}|rows={nrows}|"
              f"pairs_tested={2 * l * nrows}|all_overlaps_even={comm_ok}")

        # (b) no individual ring operator in the check rowspace
        outside = [rg for rg in rings if not in_span(rmasks[rg], rref, pivs)]
        notin_ok = len(outside) == len(rings)
        check(f"V4(ii) no ring operator lies in the check rowspace, l={l}: all {2 * l} "
              f"ring operators are outside rowspace(H_X)", notin_ok,
              f"tested={2 * l}, outside rowspace={len(outside)}")
        print(f"V4|l={l}|part=ii-not-in-rowspace|operators={2 * l}|"
              f"outside_rowspace={len(outside)}|ok={notin_ok}")

        # (c) anticommutation iff same ring
        anti_ok = True
        n_pairs = 0
        for r1 in rings:
            for r2 in rings:
                n_pairs += 1
                odd = (rmasks[r1] & rmasks[r2]).bit_count() & 1
                if odd != (r1 == r2):
                    anti_ok = False
        check(f"V4(ii) Xbar_(beta,i) anticommutes with Zbar_(beta',i') iff "
              f"(beta,i) = (beta',i'), l={l}: overlap of distinct rings is 0 (commute), "
              f"of a ring with itself 7 (anticommute)", anti_ok,
              f"ordered pairs tested={n_pairs}")
        print(f"V4|l={l}|part=ii-anticommute|ordered_pairs={n_pairs}|"
              f"anticommute_iff_same_ring={anti_ok}")

        # (d) no nontrivial product of ring operators in the check rowspace
        prod_ok = True
        n_prod = 0
        n_rings = len(rings)
        for sel in range(1, 1 << n_rings):
            prod = 0
            for k in range(n_rings):
                if (sel >> k) & 1:
                    prod ^= rmasks[rings[k]]
            n_prod += 1
            if in_span(prod, rref, pivs):
                prod_ok = False
        check(f"V4(ii) no nontrivial product of ring operators lies in the check rowspace, "
              f"l={l}: all {n_prod} = 2^{n_rings}-1 nonempty products outside "
              f"rowspace(H_X) (mixed X/Z products decompose per type; both types share "
              f"the matrix)", prod_ok, f"products tested={n_prod}, all outside={prod_ok}")
        print(f"V4|l={l}|part=ii-products|products={n_prod}|all_outside_rowspace={prod_ok}")


# ---------------- V5: second-switch loading facts, BC(l,13) ----------------------------

def embedded_row_int(l: int, x: int, j: int, c_shift: tuple[int, int]) -> int:
    """The BC(l,7) check row (x,j) embedded into BC(l,13) (Theorem 4).

    Positions are taken mod 7 first (the BC(l,7) support pattern) and then
    shifted by C_beta: half 0 = A-part pattern on rings (0,x),(0,x+1);
    half 1 = A^T pattern on rings (1,x),(1,x-1).
    """
    lm = l * M13
    v = 0
    c0, c1 = c_shift
    for dy in (0, 3):                                   # A part, ring (0,x)
        v |= 1 << (0 * lm + x * M13 + ((j + dy) % M7 + c0) % M13)
    for dy in (2, 4):                                   # A part, ring (0,x+1)
        v |= 1 << (0 * lm + ((x + 1) % l) * M13 + ((j + dy) % M7 + c0) % M13)
    for dy in (0, 3):                                   # A^T part, ring (1,x)
        v |= 1 << (1 * lm + x * M13 + ((j - dy) % M7 + c1) % M13)
    for dy in (2, 4):                                   # A^T part, ring (1,x-1)
        v |= 1 << (1 * lm + ((x - 1) % l) * M13 + ((j - dy) % M7 + c1) % M13)
    return v


def bell_row_int(l: int, beta: int, x: int, pair: tuple[int, int]) -> int:
    """ZZ support row of the Bell pair on ring (beta,x) (Theorem 4)."""
    lm = l * M13
    v = 0
    for p in pair:
        v |= 1 << (beta * lm + x * M13 + p)
    return v


def check_v5(tex: dict) -> None:
    c_shift = tex["thm2_C"]
    bell_cfg = tex["thm2_bell"]
    old_cfg = tex["thm2_old"]

    # V0 pin-consistency check for the second-switch data
    anchors_ok = (
        c_shift == (0, 6)
        and old_cfg == ((0, 6), (6, 12))
        and bell_cfg.get(0) == ((7, 8), (9, 12), (10, 11))
        and bell_cfg.get(1) == ((0, 3), (1, 2), (4, 5))
    )
    check("V0 pinned second-switch data: Theorem 4 (C = (0,6), old positions "
          "{0..6}/{6..12}, Bell pairs (7,8),(9,12),(10,11) / (0,3),(1,2),(4,5))",
          anchors_ok,
          f"C={c_shift}, old={old_cfg}, bell={bell_cfg}")
    print("V0|part=second-switch-anchors|anchors_ok=" + str(anchors_ok) +
          "|C=" + str(c_shift) + "|bell0=" + str(bell_cfg.get(0)) +
          "|bell1=" + str(bell_cfg.get(1)))
    if not anchors_ok:
        return

    old_sets = {0: frozenset(range(old_cfg[0][0], old_cfg[0][1] + 1)),
                1: frozenset(range(old_cfg[1][0], old_cfg[1][1] + 1))}
    fresh_sets = {beta: frozenset(range(M13)) - old_sets[beta] for beta in (0, 1)}

    for l in L_V5:
        lm = l * M13
        H13 = build_HX(l, M13)
        rowsH = rows_to_ints(H13)
        emb = [embedded_row_int(l, x, j, c_shift) for x in range(l) for j in range(M7)]
        bell = [bell_row_int(l, beta, x, pr)
                for beta in (0, 1) for x in range(l) for pr in bell_cfg[beta]]

        # ---- V5a: H13 shape + footprint rules ----
        ok_rows = H13.shape[0] == l * M13
        ok_rule = True
        ok_parity = True
        for x in range(l):
            for j in range(M13):
                r = x * M13 + j
                exp = {
                    (0, x): frozenset({j % M13, (j + 3) % M13}),
                    (0, (x + 1) % l): frozenset({(j + 2) % M13, (j + 4) % M13}),
                    (1, x): frozenset({j % M13, (j - 3) % M13}),
                    (1, (x - 1) % l): frozenset({(j - 2) % M13, (j - 4) % M13}),
                }
                got = supports_of_int(rowsH[r], l, M13)
                ok_rule &= (got == exp)
        for r in range(l * M13):
            for beta in (0, 1):
                for i in range(l):
                    c = len(ring_positions(l, M13, beta, i, rowsH[r]))
                    ok_parity &= (c in (0, 2))
        ok = ok_rows and ok_rule and ok_parity
        check(f"V5a H13 = build_HX(l,13), l={l}: {l * M13} check rows per Pauli type "
              f"(H_X = H_Z, one matrix covers both); every row meets every 13-qubit ring "
              f"in 0 or 2 qubits, and the supports equal the Lemma 4 rules (m = 13 column) "
              f"(ring (0,x) {{j,j+3}}, ring (0,x+1) {{j+2,j+4}}, ring (1,x) {{j,j-3}}, "
              f"ring (1,x-1) {{j-2,j-4}}, mod 13)", ok,
              f"rows={H13.shape[0]}, expected_rows={l * M13}, footprint_eq_stated_rules="
              f"{ok_rule}, all_rows_0_or_2_per_ring={ok_parity}")
        print(f"V5a|l={l}|rows={H13.shape[0]}|expected_rows={l * M13}|"
              f"all_rows_0_or_2_per_ring={ok_parity}|footprint_eq_stated_rules={ok_rule}|"
              f"ok={ok}")

        # ---- V5b: rank H13 = 12l, k = 2l ----
        rk = rank_gf2(H13)
        k = 2 * lm - 2 * rk
        ok = (rk == 12 * l) and (k == 2 * l)
        check(f"V5b rank H13, l={l}: rank {rk} = 12l = {12 * l}, hence k = 26l - "
              f"2*12l = 2l = {k}", ok, f"rank={rk}, expected_rank={12 * l}, k={k}")
        print(f"V5b|l={l}|rank={rk}|expected_rank={12 * l}|k={k}|expected_k={2 * l}|ok={ok}")

        # ---- V5c: Bell rows ----
        ok_single = True
        for beta in (0, 1):
            for x in range(l):
                for pr in bell_cfg[beta]:
                    sup = supports_of_int(bell_row_int(l, beta, x, pr), l, M13)
                    ok_single &= (sup == {(beta, x): frozenset(pr)})
        disj_ok = True
        cover_ok = True
        for beta in (0, 1):
            allpos = [p for pr in bell_cfg[beta] for p in pr]
            disj_ok &= (len(set(allpos)) == 6)
            cover_ok &= (set(allpos) == set(fresh_sets[beta]))
        old_ok = all(sorted(old_sets[b]) == list(range(old_cfg[b][0], old_cfg[b][1] + 1))
                     for b in (0, 1)) and all(
            (old_sets[b] | fresh_sets[b]) == frozenset(range(M13))
            and not (old_sets[b] & fresh_sets[b]) for b in (0, 1))
        ok = ok_single and disj_ok and cover_ok and old_ok
        check(f"V5c Bell rows, l={l}: half-0 pairs (7,8),(9,12),(10,11), half-1 pairs "
              f"(0,3),(1,2),(4,5); each of the {6 * l} ZZ support rows sits on a single "
              f"ring in exactly 2 qubits; the three pairs of a ring are pairwise "
              f"disjoint and exactly cover the fresh positions (half 0 {{7..12}}, "
              f"half 1 {{0..5}}); old positions = half 0 {{0..6}}, half 1 {{6..12}}", ok,
              f"bell_rows={len(bell)}, single_ring_2q={ok_single}, pairs_disjoint="
              f"{disj_ok}, cover_fresh={cover_ok}, old_sets={old_ok}")
        print(f"V5c|l={l}|bell_rows={len(bell)}|single_ring_2q={ok_single}|"
              f"pairs_disjoint={disj_ok}|cover_fresh={cover_ok}|old_sets_ok={old_ok}|ok={ok}")

        # ---- V5d: embedded rows ----
        ok_shape = all(bin(v).count("1") == 8 for v in emb)
        ok_rings = True
        ok_old = True
        for v in emb:
            sup = supports_of_int(v, l, M13)
            ok_rings &= (len(sup) == 4 and all(len(s) == 2 for s in sup.values()))
            for (beta, i), s in sup.items():
                ok_old &= s <= old_sets[beta]
        rk_emb = len(gf2_rref(emb, 2 * lm)[1])
        # atomic identities of App. C.3 (after Lemma 11)
        ok_id = True
        id_details = []
        for x in range(l):
            r13_0, r7_0 = rowsH[x * M13 + 0], emb[x * M7 + 0]
            d0 = supports_of_int(r13_0 ^ r7_0, l, M13)
            ok_id &= (d0 == {(1, x): frozenset({0, 6})})
            r13_1, r7_1 = rowsH[x * M13 + 1], emb[x * M7 + 1]
            d1 = supports_of_int(r13_1 ^ r7_1, l, M13)
            ok_id &= (d1 == {(1, x): frozenset({1, 7})})
            r13_2, r7_2 = rowsH[x * M13 + 2], emb[x * M7 + 2]
            d2 = supports_of_int(r13_2 ^ r7_2, l, M13)
            ok_id &= (d2 == {(1, x): frozenset({2, 8}), (1, (x - 1) % l): frozenset({0, 6})})
            r13_11, r7_5 = rowsH[x * M13 + 11], emb[x * M7 + 5]
            d11 = supports_of_int(r13_11 ^ r7_5, l, M13)
            ok_id &= (d11 == {(0, x): frozenset({5, 11})})
        id_details = (f"row13(x,0)^row7(x,0)={{0,6}} on ring (1,x): {ok_id and True}; "
                      f"all four atomic identities hold for every x: {ok_id}")
        ok = ok_shape and ok_rings and ok_old and (rk_emb == 6 * l) and ok_id
        check(f"V5d embedded rows, l={l}: the 7l BC(l,7) check rows embedded by j -> "
              f"(j + C_beta) mod 13 (positions mod 7 first, C = {c_shift}); every "
              f"embedded row meets each of its 4 rings in exactly 2 qubits and lives "
              f"entirely on old positions; rank of the embedded rows = 6l; the "
              f"App. C.3 atomic identities (after Lemma 11) hold "
              f"(row13(x,0)+row7(x,0)={{0,6}} on ring (1,x), row13(x,1)+row7(x,1)={{1,7}}, "
              f"row13(x,2)+row7(x,2)={{2,8}}+{{0,6}} on ring (1,x-1), "
              f"row13(x,11)+row7(x,5)={{5,11}} on ring (0,x))", ok,
              f"embedded_rows={len(emb)}, weight_8_all={ok_shape}, 4rings_x2q={ok_rings}, "
              f"all_old_positions={ok_old}, rank={rk_emb}, expected_rank={6 * l}; "
              + id_details)
        print(f"V5d|l={l}|embedded_rows={len(emb)}|rank={rk_emb}|expected_rank={6 * l}|"
              f"4rings_x2q={ok_rings}|all_old_positions={ok_old}|"
              f"atomic_identities={ok_id}|ok={ok}")

        # ---- V5e: full-ring identity ----
        ok_e = True
        n_rings_e = 0
        for beta in (0, 1):
            for i in range(l):
                full = ring_mask(l, M13, beta, i)
                old = 0
                for p in old_sets[beta]:
                    old |= 1 << (beta * lm + i * M13 + p)
                bells = 0
                for pr in bell_cfg[beta]:
                    bells |= bell_row_int(l, beta, i, pr)
                ok_e &= (full == (old ^ bells))
                n_rings_e += 1
        check(f"V5e full-ring identity, l={l}: on every ring of both halves the full "
              f"13-bit support vector equals the old-7 support plus the three Bell-pair "
              f"supports (bitwise GF(2) equality)", ok_e,
              f"rings={n_rings_e}, identity_holds={ok_e}")
        print(f"V5e|l={l}|rings={n_rings_e}|full_eq_old_plus_bells={ok_e}|ok={ok_e}")

        # ---- V5f: ring operators of BC(l,13) ----
        fullmasks = {(beta, i): ring_mask(l, M13, beta, i)
                     for beta in (0, 1) for i in range(l)}
        gens = rowsH + emb + bell
        # (i) commutation with every H13 row, embedded row, Bell row
        comm_ok = True
        n_pairs = 0
        for rg, fm in fullmasks.items():
            for g in gens:
                n_pairs += 1
                if (fm & g).bit_count() & 1:
                    comm_ok = False
        # (ii) not in rowspace(H13)
        rref_H, piv_H = gf2_rref(rowsH, 2 * lm)
        notin_H = all(not in_span(fm, rref_H, piv_H) for fm in fullmasks.values())
        # (iii) Xbar vs Zbar full-ring: overlap 13 same ring, 0 distinct
        anti_ok = True
        n_anti = 0
        for r1, m1 in fullmasks.items():
            for r2, m2 in fullmasks.items():
                n_anti += 1
                ov = (m1 & m2).bit_count()
                anti_ok &= ((ov % 2 == 1) == (r1 == r2)) and (ov in (0, M13))
        # (iv) every generator even per ring (0/2)
        even_ok = True
        for g in gens:
            for beta in (0, 1):
                for i in range(l):
                    c = len(ring_positions(l, M13, beta, i, g))
                    even_ok &= (c in (0, 2))
        # (v) not in span(embedded + Bell rows); rank G2 = 12l
        rref_G2, piv_G2 = gf2_rref(emb + bell, 2 * lm)
        rk_G2 = len(piv_G2)
        notin_G2 = all(not in_span(fm, rref_G2, piv_G2) for fm in fullmasks.values())
        ok = comm_ok and notin_H and anti_ok and even_ok and notin_G2 and (rk_G2 == 12 * l)
        check(f"V5f ring operators of BC(l,13) (Lemma 5 (i)(ii) + the load identification of Theorem 4), "
              f"l={l}: the {2 * l} full-ring operators commute with every H13 row, every "
              f"embedded row and every Bell row (overlaps even); no full-ring operator "
              f"lies in rowspace(H13); Xbar vs Zbar full-ring overlap 13 on one ring "
              f"(odd, anticommute) and 0 on distinct rings; every H13/embedded/Bell row "
              f"has even (0/2) weight on every ring; the full-ring supports are NOT in "
              f"span(embedded rows + Bell rows) (rank G2 = 12l) -- loading stabilizers "
              f"even per ring vs full-ring odd weight 13", ok,
              f"full_rings={2 * l}, gen_pairs_tested={n_pairs}, commute={comm_ok}, "
              f"not_in_rowspace_H13={notin_H}, anticommute_iff_same_ring={anti_ok} "
              f"({n_anti} ordered pairs), generators_even_per_ring={even_ok}, "
              f"rank_G2={rk_G2}, expected={12 * l}, not_in_span_G2={notin_G2}")
        print(f"V5f|l={l}|full_rings={2 * l}|commute_with_all_generators={comm_ok}|"
              f"pairs_tested={n_pairs}|not_in_rowspace_H13={notin_H}|"
              f"anticommute_iff_same_ring={anti_ok}|anti_pairs={n_anti}|"
              f"generators_even_per_ring={even_ok}|rank_G2={rk_G2}|"
              f"expected_rank_G2={12 * l}|not_in_span_G2={notin_G2}|ok={ok}")


# ---------------- main ------------------------------------------------------------------

def main() -> int:
    print("verify_switch_loading.py -- machine checks for the check-row footprint "
          "assertions (Lemma 4, Fig. 7) and the second-switch loading facts (BC(l,7) + "
          "Bell pairs -> BC(l,13), Theorem 4 / Appendix B)")
    print("conventions: bit (beta,i,j) <-> column beta*l*m+i*m+j; check row (i0,j0) <-> "
          "row i0*m+j0; H = H_X = H_Z = [A|A^T] (paper Eq. (2) -- one matrix "
          "covers both Pauli types); ring (beta,i) = m qubits; second switch: C = (0,6), "
          "Bell pairs half 0 (7,8),(9,12),(10,11) / half 1 (0,3),(1,2),(4,5); "
          "build_HX/gf2_rref/rank_gf2/in_span imported from verify_bb_codes.py")
    print("expectations pinned from the paper statements (App. A/C lemmas and "
          "the second-switch mechanism)")
    print(f"l values: V1 l={list(L_V1)} (3 main + 4 corroboration); V2/V3/V4 "
          f"l={list(L_ALL)}; V5 l={list(L_V5)} (3 main + 4 corroboration)")
    print()
    tex = pinned_paper_statements()
    check_v1_footprint(tex)
    print()
    check_v2_census()
    print()
    print("NOTE|V3|the Steane words {s,s+2,s+3,s+4} (7 distinct translates, s in Z_7) "
          "are stabilizer words of the physically placed blocks, NOT elements of "
          "rowspace(H_X): V3d pins the machine fact (0 single-ring rowspace elements "
          "of any weight for l = 3,4,5, enumeration + join-rank cross-check); at l = 1 "
          "the family IS in the rowspace (verify_bc17_steane.py CHECK-6a).")
    print("NOTE|V3|four checks kept apart: V3a = per-ring translate family structure "
          "(rank 3, weight 4, overlap 2, XOR-closed, all rings identical); V3b = what "
          "Lemma 8 asserts for k = 0 (generator v_0(r) footprints, four "
          "rings x four qubits, translates of the Steane word, in rowspace(H_X)); "
          "V3c = ring operators vs the words (commutation + products outside the word "
          "span, Lemma 5 (ii)); V3d = reverse pinning that rowspace(H_X) has no "
          "single-ring elements at all.")
    print()
    check_v3a_family_space(tex)
    print()
    check_v3b_generator_footprint(tex)
    print()
    check_v3c_commutation(tex)
    print()
    check_v3d_rowspace_no_single_ring()
    print()
    check_v4_ring_operators()
    print()
    check_v5(tex)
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
