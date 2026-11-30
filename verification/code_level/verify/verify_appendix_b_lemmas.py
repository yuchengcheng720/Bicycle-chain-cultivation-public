r"""Machine verification of Lemma 4 (ring footprints) and Lemma 5 (ring operators) of
App. A.1 and of the measurement-invariance identity behind Prop. 2 (App. B).

The lemma statements are transcribed here as exact GF(2) assertions on the
l = 3 instances BC(3,7) and BC(3,13) (ring circumference m = 7 resp. 13),
recomputed from build_HX(l, m) of verify_bb_codes.py.  Everything else is
reused, nothing rebuilt: gf2_rref / in_span / rank_gf2 / rows_to_ints from
verify_bb_codes.py; the ring-support helpers supports_of_int / ring_mask /
ring_positions and the constants M7 / M13 from verify_switch_loading.py.
One value is cross-checked against the recorded V5a|l=3 line of
verify_switch_loading_output.txt (CHECK-L1b-v5a); the lemma statements
themselves are asserted exactly as stated in the paper.

Conventions (verify_bb_codes.py; paper Eq. (2): H_X = H_Z = (A|A^T)):
  BC(l,m): H = H_X = H_Z = [A | A^T], l*m x 2*l*m over GF(2); ONE matrix covers
  both Pauli types.  Data qubit (beta,i,j) <-> column beta*l*m + i*m + j; check
  row (i0,j0) <-> row i0*m + j0; a = 1 + y^3 + x y^2 + x y^4.  Ring (beta,i) =
  the m qubits (beta,i,j), j in Z_m; ring operator = X^{ox m} resp. Z^{ox m}
  on it; X-Z pairing of supports v_X, v_Z = popcount(v_X AND v_Z).

Checks (PASS/FAIL per line, one line per CHECK item):
  CHECK-L1a       Lemma 4 footprint, BC(3,7): every H_X(3,7) row meets every
                  7-qubit ring in 0 or 2 qubits; row (i0=0, j0=0) has footprint
                  EXACTLY ring (0,0) {0,3}, ring (0,1) {2,4}, ring (1,0) {0,4},
                  ring (1, -1 mod 3) {3,5} -- and no other ring.
  CHECK-L1b       Lemma 4 footprint, BC(3,13): every H_X(3,13) row meets every
                  13-position ring in 0 or 2 qubits; row13(x=0, j=0) has
                  footprint EXACTLY ring (0,0) {0,3}, ring (0,1) {2,4},
                  ring (1,0) {0,10}, ring (1, -1 mod 3) {11,9} -- no other ring.
  CHECK-L1b-v5a   cross-anchor: the recomputed row13(x=0, j=0) supports equal
                  the Lemma 4 rules (m = 13 column) as implemented in check_v5 of
                  verify_switch_loading.py, AND the recorded V5a|l=3 line of
                  verify_switch_loading_output.txt reads ok=True with
                  all_rows_0_or_2_per_ring=True, footprint_eq_stated_rules=True.
  CHECK-L2-7a/b/c, CHECK-L2-13a/b/c   Lemma 5 (ii) and Cor. 1 (n = 7 / n = 13):
      a. overlap(Xbar_(beta,i), Zbar_(beta',i')) = n * delta: the (2l x 2l)
         X-Z overlap matrix equals n * I exactly; n odd => the
         anticommutation matrix (n*I mod 2) is I, i.e. anticommute iff same
         ring.
      b. every element of rowspace(H_X) has even weight on every ring: all
         basis rows verified one by one (per-ring evenness is GF(2)-linear,
         so the basis check is exact for the whole rowspace) + random GF(2)
         row combinations as corroboration.
      c. no nontrivial product of ring operators lies in rowspace(H_X): all
         2^{2l} products enumerated per type (X type vs rowspace(H_X), Z type
         vs rowspace(H_Z); mixed products decompose per type since both types
         share the one matrix), the 2^{2l}-1 nontrivial ones all tested
         outside the rowspace.
  CHECK-L3        measurement-invariance identity (proof of Prop. 2), random numerical: for random
                  4-qubit density matrices rho and random commuting M, L with
                  M Hermitian unitary, Pi_s = (I + sM)/2:
                      sum_{s=+-1} tr(Pi_s rho Pi_s L) = tr(rho L).
                  >= 20 trials (64 run), fixed seed, numpy float64 engine;
                  exact-Fractions fallback if numpy is unavailable (the
                  identity also has a hand proof, so a fallback failure is
                  reported, not fatal to the appendix).

Output: the console text is also written to
verify_appendix_b_lemmas_output.txt alongside this script (same style as
verify_switch_loading_output.txt).  Exit 0 iff every check passes, else 1.

Run:  python verify_appendix_b_lemmas.py
"""
from __future__ import annotations

import os
import random
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(SCRIPT_DIR, "verify_appendix_b_lemmas_output.txt")
V5A_OUT_PATH = os.path.join(SCRIPT_DIR, "verify_switch_loading_output.txt")

sys.path.insert(0, SCRIPT_DIR)
from verify_bb_codes import build_HX, gf2_rref, in_span, rank_gf2, rows_to_ints  # noqa: E402
from verify_switch_loading import M7, M13, ring_mask, ring_positions, supports_of_int  # noqa: E402

L = 3                    # lemma instances are the l = 3 codes
RINGS = [(0, i) for i in range(L)] + [(1, i) for i in range(L)]
N_RANDOM = 1000          # random GF(2) rowspace combinations, CHECK-L2 part (b)
TRIALS_L3 = 64           # random trials for CHECK-L3
TRIALS_L3_EXACT = 24     # trials on the exact-Fractions fallback path
SEED = 20261006          # fixed seed -- the machine check is reproducible

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if not ok:
        failures.append(name)
    return ok


# ---------------- CHECK-L1a: Lemma 4 footprint, BC(3,7) --------------------------------

def check_l1a() -> None:
    m = M7
    HX = build_HX(L, m)
    rows = rows_to_ints(HX)
    ok_parity = True
    worst = 0
    for v in rows:
        for beta in (0, 1):
            for i in range(L):
                c = len(ring_positions(L, m, beta, i, v))
                worst = max(worst, c)
                ok_parity &= c in (0, 2)
    row0 = rows[0 * m + 0]                       # check row (i0=0, j0=0)
    sup = supports_of_int(row0, L, m)
    exp = {
        (0, 0): frozenset({0, 3}),               # ring (0,0)
        (0, 1): frozenset({2, 4}),               # ring (0,1)
        (1, 0): frozenset({0, 4}),               # ring (1,0)
        (1, (0 - 1) % L): frozenset({3, 5}),     # ring (1, -1 mod 3)
    }
    ok_row0 = sup == exp
    sup_txt = "; ".join(f"({b},{i}):{{{','.join(map(str, sorted(s)))}}}"
                        for (b, i), s in sorted(sup.items()))
    ok = ok_parity and ok_row0
    check(f"CHECK-L1a Lemma 4 footprint, BC({L},{m}): every one of the "
          f"{HX.shape[0]} H_X({L},{m}) rows meets every {m}-qubit ring in 0 or 2 "
          f"qubits; the row (i0=0, j0=0) has footprint exactly ring (0,0) {{0,3}}, "
          f"ring (0,1) {{2,4}}, ring (1,0) {{0,4}}, ring (1,-1 mod {L}) {{3,5}} -- "
          f"touching no other ring", ok,
          f"rows={HX.shape[0]}, rings={len(RINGS)}, max_qubits_on_any_ring={worst}, "
          f"parity_0_or_2_all_rows={ok_parity}, row00_footprint_eq_claim={ok_row0}; "
          f"row00 supports: {sup_txt}")
    print(f"L1a|l={L}|m={m}|rows={HX.shape[0]}|rings={len(RINGS)}|"
          f"parity_0_or_2_all_rows={ok_parity}|row00_footprint_eq_claim={ok_row0}|ok={ok}")


# ---------------- CHECK-L1b: Lemma 4 footprint, BC(3,13) -------------------------------

def check_l1b() -> frozenset[int]:
    m = M13
    HX = build_HX(L, m)
    rows = rows_to_ints(HX)
    ok_parity = True
    worst = 0
    for v in rows:
        for beta in (0, 1):
            for i in range(L):
                c = len(ring_positions(L, m, beta, i, v))
                worst = max(worst, c)
                ok_parity &= c in (0, 2)
    row0 = rows[0 * m + 0]                       # row13(x=0, j=0)
    sup = supports_of_int(row0, L, m)
    exp = {
        (0, 0): frozenset({0, 3}),               # ring (0,0)
        (0, 1): frozenset({2, 4}),               # ring (0,1)
        (1, 0): frozenset({0, 10}),              # ring (1,0)
        (1, (0 - 1) % L): frozenset({11, 9}),    # ring (1, -1 mod 3)
    }
    ok_row0 = sup == exp
    sup_txt = "; ".join(f"({b},{i}):{{{','.join(map(str, sorted(s)))}}}"
                        for (b, i), s in sorted(sup.items()))
    ok = ok_parity and ok_row0
    check(f"CHECK-L1b Lemma 4 footprint, BC({L},{m}): every one of the "
          f"{HX.shape[0]} H_X({L},{m}) rows meets every {m}-position ring (beta,i) in "
          f"0 or 2 qubits; the row row13(x=0, j=0) has footprint exactly ring (0,0) "
          f"{{0,3}}, ring (0,1) {{2,4}}, ring (1,0) {{0,10}}, ring (1,-1 mod {L}) "
          f"{{11,9}} -- touching no other ring", ok,
          f"rows={HX.shape[0]}, rings={len(RINGS)}, max_qubits_on_any_ring={worst}, "
          f"parity_0_or_2_all_rows={ok_parity}, row13_x0_j0_footprint_eq_claim={ok_row0}; "
          f"row13(x=0,j=0) supports: {sup_txt}")
    print(f"L1b|l={L}|m={m}|rows={HX.shape[0]}|rings={len(RINGS)}|"
          f"parity_0_or_2_all_rows={ok_parity}|"
          f"row13_x0_j0_footprint_eq_claim={ok_row0}|ok={ok}")
    return sup


def check_l1b_v5a(sup_row0: frozenset[int]) -> None:
    """Cross-anchor with verify_switch_loading.py: (i) the recomputed supports of
    row13(x=0, j=0) equal the Lemma 4 rules (m = 13 column) as implemented in check_v5;
    (ii) the recorded V5a|l=3 machine line of verify_switch_loading_output.txt
    reads ok=True with both footprint flags True."""
    m = M13
    x, j = 0, 0
    exp_v5a = {                                   # exactly the check_v5 rule dict
        (0, x): frozenset({j % m, (j + 3) % m}),
        (0, (x + 1) % L): frozenset({(j + 2) % m, (j + 4) % m}),
        (1, x): frozenset({j % m, (j - 3) % m}),
        (1, (x - 1) % L): frozenset({(j - 2) % m, (j - 4) % m}),
    }
    rule_ok = sup_row0 == exp_v5a
    flags: dict[str, str] = {}
    found = False
    if os.path.exists(V5A_OUT_PATH):
        with open(V5A_OUT_PATH, encoding="utf-8") as f:
            for line in f:
                if line.startswith(f"V5a|l={L}|"):
                    found = True
                    for kv in line.strip().split("|")[1:]:
                        if "=" in kv:
                            k, v = kv.split("=", 1)
                            flags[k] = v
                    break
    file_ok = (found and flags.get("ok") == "True"
               and flags.get("all_rows_0_or_2_per_ring") == "True"
               and flags.get("footprint_eq_stated_rules") == "True")
    ok = rule_ok and file_ok
    check("CHECK-L1b-v5a cross-anchor with verify_switch_loading.py: the recomputed "
          "row13(x=0, j=0) supports equal the Lemma 4 rules (m = 13 column) as implemented "
          "in check_v5 (ring (0,x) {j,j+3}, ring (0,x+1) {j+2,j+4}, ring (1,x) "
          "{j,j-3}, ring (1,x-1) {j-2,j-4}, mod 13), and the recorded V5a|l=3 line "
          "of verify_switch_loading_output.txt reads ok=True, "
          "all_rows_0_or_2_per_ring=True, footprint_eq_stated_rules=True", ok,
          f"v5a_rule_eq_row00_supports={rule_ok}, v5a_line_found={found}, "
          f"v5a_flags={flags}")
    print(f"L1b-v5a|l={L}|v5a_rule_eq_row00_supports={rule_ok}|"
          f"v5a_line_found={found}|v5a_ok={flags.get('ok')}|"
          f"v5a_all_rows_0_or_2={flags.get('all_rows_0_or_2_per_ring')}|"
          f"v5a_footprint_eq_stated_rules={flags.get('footprint_eq_stated_rules')}|ok={ok}")


# ---------------- CHECK-L2: Lemma 5 (ii) and Cor. 1, n = m = 7 / 13 --------------------

def check_l2(m: int, tag: str) -> None:
    n = m
    HX = build_HX(L, m)
    HZ = build_HX(L, m)          # project convention H_Z = H_X (one matrix, both types)
    rowX = rows_to_ints(HX)
    rowZ = rows_to_ints(HZ)
    lm = L * m
    rrefX, pivX = gf2_rref(rowX, 2 * lm)
    rrefZ, pivZ = gf2_rref(rowZ, 2 * lm)
    rk = rank_gf2(HX)

    # ---- (a) overlap(Xbar_(beta,i), Zbar_(beta',i')) = n * delta ----
    xmask = {(b, i): ring_mask(L, m, b, i) for (b, i) in RINGS}
    zmask = {(b, i): ring_mask(L, m, b, i) for (b, i) in RINGS}
    O = [[(xmask[r1] & zmask[r2]).bit_count() for r2 in RINGS] for r1 in RINGS]
    nI = [[(n if a == b else 0) for b in range(len(RINGS))]
          for a in range(len(RINGS))]
    ok_mat = O == nI                              # overlap matrix is exactly n * I
    n_odd = (n % 2 == 1)                          # n*I mod 2 = I  <=>  n odd
    ok_a = ok_mat and n_odd
    ov_values = sorted({x for row in O for x in row})
    check(f"CHECK-L2-{tag}a ring-operator overlaps, BC({L},{n}): the 2l x 2l overlap "
          f"matrix overlap(Xbar_(beta,i), Zbar_(beta',i')) equals {n} * I exactly "
          f"(diagonal {n}, off-diagonal 0; observed overlap values {ov_values}); "
          f"n = {n} is odd, so the anticommutation matrix ({n}*I mod 2) is the "
          f"identity -- Xbar anticommutes with Zbar iff same ring", ok_a,
          f"n={n}, n_odd={n_odd}, rings={len(RINGS)}, ordered_pairs={len(RINGS)**2}, "
          f"overlap_matrix_eq_nI={ok_mat}, overlap_values={ov_values}")
    print(f"L2-{tag}a|n={n}|n_odd={n_odd}|rings={len(RINGS)}|"
          f"ordered_pairs={len(RINGS)**2}|overlap_values={ov_values}|"
          f"overlap_matrix_eq_nI={ok_mat}|ok={ok_a}")

    # ---- (b) every rowspace element even on every ring ----
    ok_basis = True
    for v in rowX:
        for beta in (0, 1):
            for i in range(L):
                if len(ring_positions(L, m, beta, i, v)) % 2:
                    ok_basis = False
    rng = random.Random(SEED)
    ok_rand = True
    for _ in range(N_RANDOM):
        v = 0
        for r in rowX:
            if rng.getrandbits(1):
                v ^= r
        for beta in (0, 1):
            for i in range(L):
                if len(ring_positions(L, m, beta, i, v)) % 2:
                    ok_rand = False
    ok_b = ok_basis and ok_rand
    check(f"CHECK-L2-{tag}b rowspace even per ring, BC({L},{n}): every basis row of "
          f"rowspace(H_X) (all {HX.shape[0]} check rows, verified one by one) has EVEN "
          f"weight on every one of the {len(RINGS)} rings; {N_RANDOM} random GF(2) row "
          f"combinations corroborate (each even on every ring).  Per-ring evenness is "
          f"GF(2)-linear, so the basis check is exact for the whole rowspace "
          f"(rank {rk})", ok_b,
          f"rows={HX.shape[0]}, rank={rk}, random_combos={N_RANDOM}, "
          f"basis_rows_even_per_ring={ok_basis}, "
          f"random_combos_even_per_ring={ok_rand}")
    print(f"L2-{tag}b|n={n}|rows={HX.shape[0]}|rank={rk}|random_combos={N_RANDOM}|"
          f"basis_rows_even_per_ring={ok_basis}|"
          f"random_combos_even_per_ring={ok_rand}|ok={ok_b}")

    # ---- (c) no nontrivial ring-operator product in rowspace(H_X) ----
    n_rings = len(RINGS)
    n_sub = 1 << n_rings                          # 2^(2l) products per type
    violations: list[tuple[str, int]] = []
    n_tested = 0
    for sel in range(1, n_sub):                   # skip sel = 0 (the identity)
        px = 0
        pz = 0
        for k in range(n_rings):
            if (sel >> k) & 1:
                px ^= xmask[RINGS[k]]
                pz ^= zmask[RINGS[k]]
        n_tested += 1
        if in_span(px, rrefX, pivX):
            violations.append(("X", sel))
        if in_span(pz, rrefZ, pivZ):
            violations.append(("Z", sel))
    ok_c = not violations
    check(f"CHECK-L2-{tag}c ring-operator products outside rowspace, BC({L},{n}): all "
          f"2^(2l) = {n_sub} products of the {n_rings} ring operators enumerated per "
          f"Pauli type (X type against rowspace(H_X), Z type against rowspace(H_Z); "
          f"mixed X/Z products decompose per type since both types share the matrix); "
          f"the {n_sub - 1} nontrivial products (identity excluded) are EACH outside "
          f"the rowspace", ok_c,
          f"subsets_enumerated_per_type={n_sub}, nontrivial_tested_per_type={n_tested}, "
          f"violations={len(violations)}")
    print(f"L2-{tag}c|n={n}|subsets_per_type={n_sub}|"
          f"nontrivial_tested_per_type={n_tested}|violations={len(violations)}|ok={ok_c}")


# ---------------- CHECK-L3: measurement-invariance identity ----------------------------

def _check_l3_numpy(np, dim: int, trials: int) -> tuple[bool, str, str]:
    """numpy float64 engine.  Returns (ok, detail, machine_line_without_ok)."""
    rng = np.random.default_rng(SEED)
    eye = np.eye(dim)

    def gauss():
        return rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))

    max_err = max_comm = max_id = 0.0
    control_gap = None
    for t in range(trials):
        G = gauss()
        Hm = (G + G.conj().T) / 2                 # random Hermitian
        evals, Q = np.linalg.eigh(Hm)
        signs = np.where(evals >= 0, 1.0, -1.0)
        M = (Q * signs) @ Q.conj().T              # Hermitian unitary, spec M^2 = I
        max_id = max(max_id, float(np.abs(M @ M.conj().T - eye).max()),
                     float(np.abs(M - M.conj().T).max()))
        Pp = (eye + M) / 2                        # Pi_+ = (I + M)/2
        Pm = (eye - M) / 2                        # Pi_- = (I - M)/2
        G2 = gauss()
        Lm = Pp @ G2 @ Pp + Pm @ G2 @ Pm          # random L commuting with M
        max_comm = max(max_comm, float(np.abs(M @ Lm - Lm @ M).max()))
        G3 = gauss()
        rho = G3 @ G3.conj().T                    # random density matrix
        rho = rho / np.trace(rho).real
        lhs = np.trace(Pp @ rho @ Pp @ Lm) + np.trace(Pm @ rho @ Pm @ Lm)
        rhs = np.trace(rho @ Lm)
        max_err = max(max_err, float(np.abs(lhs - rhs)))      # full COMPLEX gap
        if t == 0:                                # test-has-teeth control, NOT a gate
            Lnc = G2                              # non-commuting L
            lhs_nc = np.trace(Pp @ rho @ Pp @ Lnc) + np.trace(Pm @ rho @ Pm @ Lnc)
            control_gap = float(np.abs(lhs_nc - np.trace(rho @ Lnc)))
    ok = (max_err < 1e-8) and (max_comm < 1e-8) and (max_id < 1e-8)
    detail = (f"trials={trials}, dim={dim}, max|lhs-rhs|={max_err:.3e}, "
              f"max|[M,L]|={max_comm:.3e}, max Hermitian-unitary defect={max_id:.3e}; "
              f"non-commuting control (trial 1, informational) gap={control_gap:.3e} "
              f"(the identity genuinely needs [M,L] = 0)")
    mr = (f"L3|engine=numpy|dim={dim}|trials={trials}|max_abs_err={max_err:.3e}|"
          f"max_commutator={max_comm:.3e}|control_gap={control_gap:.3e}")
    return ok, detail, mr


def _fmatmul(A, B):
    return [[sum(A[i][t] * B[t][j] for t in range(len(B))) for j in range(len(B[0]))]
            for i in range(len(A))]


def _ftrace(A):
    return sum(A[i][i] for i in range(len(A)))


def _check_l3_exact(dim: int, trials: int) -> tuple[bool, str, str]:
    """Exact-arithmetic fallback (Fractions) when numpy is unavailable."""
    from fractions import Fraction
    rng = random.Random(SEED)
    ok = True
    for _ in range(trials):
        perm = list(range(dim))
        rng.shuffle(perm)
        sg = [1 if rng.getrandbits(1) else -1 for _ in range(dim)]
        P = [[1 if j == perm[i] else 0 for j in range(dim)] for i in range(dim)]
        Pt = [[P[j][i] for j in range(dim)] for i in range(dim)]
        PD = [[P[i][k] * sg[k] for k in range(dim)] for i in range(dim)]
        M = [[Fraction(x) for x in row] for row in _fmatmul(PD, Pt)]  # Hermitian unitary
        I = [[Fraction(int(i == j)) for j in range(dim)] for i in range(dim)]
        Pp = [[(I[i][j] + M[i][j]) / 2 for j in range(dim)] for i in range(dim)]
        Pm = [[(I[i][j] - M[i][j]) / 2 for j in range(dim)] for i in range(dim)]
        G = [[Fraction(rng.randint(-1, 1)) for _ in range(dim)] for _ in range(dim)]
        Lm = _fmatadd(_fmatmul(Pp, _fmatmul(G, Pp)), _fmatmul(Pm, _fmatmul(G, Pm)))
        comm = _fmatadd(_fmatmul(M, Lm),
                        [[-x for x in row] for row in _fmatmul(Lm, M)])
        ok &= all(x == 0 for row in comm for x in row)      # [M, L] = 0 exactly
        C = [[rng.randint(-1, 1) for _ in range(dim)] for _ in range(dim)]
        CCt = _fmatmul(C, [[C[j][i] for j in range(dim)] for i in range(dim)])
        tr = _ftrace(CCt)
        rho = [[Fraction(x, tr) for x in row] for row in CCt]  # trace-1 PSD, exact
        lhs = (_ftrace(_fmatmul(_fmatmul(_fmatmul(Pp, rho), Pp), Lm))
               + _ftrace(_fmatmul(_fmatmul(_fmatmul(Pm, rho), Pm), Lm)))
        rhs = _ftrace(_fmatmul(rho, Lm))
        ok &= (lhs == rhs)                                  # exact equality
    detail = (f"engine=exact Fractions (numpy unavailable), trials={trials}, dim={dim}, "
              f"every identity exact, all commutators [M,L] exactly 0: {ok}")
    mr = f"L3|engine=exact|dim={dim}|trials={trials}"
    return ok, detail, mr


def _fmatadd(A, B):
    return [[a + b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def check_l3() -> None:
    dim = 16                                      # 4 qubits
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is None:
        ok, detail, mr = _check_l3_exact(dim, TRIALS_L3_EXACT)
    else:
        ok, detail, mr = _check_l3_numpy(np, dim, TRIALS_L3)
    check(f"CHECK-L3 measurement-invariance identity of Prop. 2 (random numerical): for random "
          f"4-qubit density matrices rho and random commuting M (Hermitian unitary) "
          f"and L, with Pi_s = (I + sM)/2, sum_(s=+-1) tr(Pi_s rho Pi_s L) = tr(rho L); "
          f"{TRIALS_L3} >= 20 trials, fixed seed {SEED}, numpy engine (exact-Fractions "
          f"fallback if numpy unavailable; the identity also carries a hand proof)",
          ok, detail)
    print(mr + f"|ok={ok}")


# ---------------- main ------------------------------------------------------------------

def main() -> int:
    print("verify_appendix_b_lemmas.py -- machine checks for Lemma 4 (ring "
          "footprints) and Lemma 5 (ring operators) of App. A.1 and the "
          "measurement-invariance identity of Prop. 2 (App. B), l = 3 instances")
    print("conventions: bit (beta,i,j) <-> column beta*l*m+i*m+j; check row (i0,j0) <-> "
          "row i0*m+j0; H = H_X = H_Z = [A|A^T] (paper Eq. (2) -- one matrix "
          "covers both Pauli types); ring (beta,i) = the m qubits (beta,i,j), ring "
          "operator = X^{ox m} resp. Z^{ox m}; build_HX/gf2_rref/in_span/rank_gf2/"
          "rows_to_ints imported from verify_bb_codes.py; supports_of_int/ring_mask/"
          "ring_positions, M7/M13 imported from verify_switch_loading.py")
    print(f"instances: l = {L}; m = {M7} (BC({L},{M7}): CHECK-L1a, CHECK-L2-7) and "
          f"m = {M13} (BC({L},{M13}): CHECK-L1b, CHECK-L2-13); lemma statements "
          f"hard-coded as exact GF(2) assertions, cross-checked against the recorded "
          f"V5a|l={L} line of {os.path.basename(V5A_OUT_PATH)}")
    print(f"seed={SEED} (fixed, reproducible); CHECK-L2b random GF(2) combos="
          f"{N_RANDOM} per n; CHECK-L3 trials={TRIALS_L3}")
    print()
    check_l1a()
    print()
    sup_row0_13 = check_l1b()
    print()
    check_l1b_v5a(sup_row0_13)
    print()
    check_l2(M7, "7")
    print()
    check_l2(M13, "13")
    print()
    check_l3()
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
