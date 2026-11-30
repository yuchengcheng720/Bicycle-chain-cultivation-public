# Code-level verification

Standalone machine checks for the algebraic and enumerative statements of
the paper's appendices. Scripts that print PASS/FAIL verdicts exit
non-zero when a check fails; `verify/verify_step2_module.py`,
`verify/verify_bb_codes.py`, `appD/A1/enum_switch1.py`, `appD/A1/enum_I2.py`,
`appG/cert/theory_checks.py`, `appG/cert/ff_inputs.py` and
`appG/m7/m7_inputs.py` record values (some with internal assertions),
and the tests compare them with the references. The shipped `*_output.txt` / `*.out` / `*.json` files record the expected
output. `tests/test_code_level.py` runs each script and compares against
those references (`tests/normalize_diff.py` normalises wall-clock, memory
and solver-witness fields on both sides; everything else is byte-for-byte).

Dependencies: Python 3.13, `numpy`, `scipy` (the MILP distance checks), and
`stim` (the two `appD/A1/xcheck_stim.py` simulations). The whole test
suite takes about 11 minutes; the heaviest items are
`appG/cert/theory_checks.py` (about 5–6 min) and
`appD/A2/verify/v2_lemma1_codewords.py` (about 3 min, ~1 GB).

## `verify/` — the `verify_*` family

| Script | Verifies | Runtime |
|---|---|---|
| `verify_bb_codes.py` | BC(l,m) construction sanity: rank, weight enumeration, exact MILP distances (reference output is an archive over several (l,m) values) | 2 s |
| `verify_appendix_b_lemmas.py` | Lemma 4 (check-row footprints) and Lemma 5 (ring operators) of App. A.1, and the measurement-invariance identity in the proof of Prop. 2 (App. B); cross-checks the V5a line of `verify_switch_loading_output.txt` | 1 s |
| `verify_bc17_steane.py` | BC(1,7) as two Steane codes (Theorem 1, App. A.2): factorisations, ideals, ranks, [[14,2,3]] | 0.4 s |
| `verify_embedding_search.py` | Appendix C.4 "Choice of embedding": exhaustive search at l = 3 — m'=13 has exactly one embedding with d_switch >= 3, the paper's; additional check, not in the paper: none for m' = 9, 11 | 25 s |
| `verify_normalizer_distance.py` | Lemma 6(ii) (App. A.3; W^perp = I + P) applied in C.1, and no undetectable harmful error of weight <= 2 on both windows; the bare distance d_C (7 on window 1, 10 on window 2) is supplementary | 26 s, ~4 GB |
| `verify_step1_kernel.py` | A first-switch kernel identity over F8[x]/(x^l - 1) (supplementary; not used by the proof of Theorem 3 in App. C.2) | <1 s |
| `verify_step1_syndromes.py` | First-switch generators and syndromes (Lemmas 8 and 9, Table II), weight-3 witnesses | 1 s |
| `verify_step1_upperbound.py` | First-switch upper-bound proof identities | <1 s |
| `verify_step2_cancellation.py` | Row cancellations showing that the same-class pairs of Lemma 11 (iii) lie in W_2 (App. C.3) | <1 s |
| `verify_step2_module.py` | Records, for the second switch: dim I_2 = 3l + 4[5\|l] by direct rank (l = 1..30), psi of Lemma 12 in I_2, the weight-3 classes detected by its translates, a weight-4 witness; plus a Smith-form computation and script-internal labels (R1..R8) that the paper does not use (see its docstring) | <1 s |
| `verify_step2_upper_bound.py` | Second-switch dimension counting in W_2^perp = I_2 + Pi, 21 checks | 1 s |
| `verify_step2_w3_w4_counts.py` | Exact weight-3/weight-4 counts for the second switch (App. C.3; corroborate Theorem 5) | 2 s |
| `verify_switch_loading.py` | Lemma 4 check-row footprints (Fig. 7(a)), Steane-word families, ring-operator commutation, second-switch embedding/Bell data of Theorem 4 (V1–V5) | 1 s |
| `verify_window_center_reading.py` | Lemma 6 (window center, App. A.3), applied in C.1 on both windows | 1 s |

The scripts that quote paper-statement values (`verify_switch_loading.py`
in particular) pin them as constants next to their provenance comments; the
V0 checks verify the pins are internally consistent (each pinned support is
a translate of the Steane word, the configuration tuples equal the stated
values) before the numeric loops compare the computation against them.

`verify_bb_codes_output.txt` records runs over several (l,m) values
(BC(3,7) through the m = 3,5,9,11 series). `python verify_bb_codes.py
archive` regenerates the whole file in the same order and layout (about
11 minutes); the default run (`sanity`, 2 s) reproduces its BC(3,7)
section, which is what the test checks. MILP witness supports are
solver-chosen examples — the asserted value is the distance — so they are
normalised in comparisons (`python tests/normalize_diff.py <new file>
verify/verify_bb_codes_output.txt`).

## `appA/`, `appB/`, `appC/`, `appD/`, `appG/` — appendix evidence

- `appA/verify/verify_appA.py` — checks of Appendix A: Lemma 3 (rank H = l(m-1), N = span{x^r sigma(y)}), the
  factor-five remark, Lemma 4 (footprints), Cor. 1 (ring parity), the
  BC(1,7) identities of Theorem 1. About 1.5 s.
- `appB/verify/verify_appB.py` — Appendix B (Prop. 2 and the
  noiseless switches of Theorems 2 and 4): V0–V6 on BC(2,7)/BC(1,7). About 1.5 min.
- `appC/dimI1.py` — dim I1 = 3l for l = 1..30 (Lemma 8; exceptions
  listed, none), and the values at l = 1, 2, 3, 5, 10. <1 s.
- `appD/A1/` — first-switch window enumeration (`enum_switch1.py`,
  `structure.py`), the second-switch interface I2 (`enum_I2.py`),
  cross-checks against stim
  (`xcheck_stim.py`) and against the logical-level model
  (`xcheck_logical.py`); `RUN.md` lists the commands, artifacts, runtimes.
- `appD/A2/verify/` — Lemmas 1–2 (Sec. II D, proved in Appendix D): `v1`–`v6` (conventions,
  codewords, tableau, dense model, parity, iceberg comparison), 0.1 s–3 min.
- `appG/cert/` — numerical checks of the algebraic facts used in the
  proof of Theorem 8 (App. G.3): `theory_checks.py` (Lemmas 15 and 16
  and the vector u of App. G.3, plus computations marked supplementary
  in its docstring, which the paper's proof does not use) and
  `ff_inputs.py` (an independent pure-Python F_4096 computation of the
  field facts and the class equation of the proof; the ring polynomials
  are read from `bc_algebra`). Each docstring maps the script's notation
  to the paper's. Both refuse to overwrite an existing output; rerun
  them in a fresh copy of the directory (the test wrapper does this).
- `appG/m7/` — the m = 7 case: `m7_inputs.py` (flat_u backtracking,
  gcd checks) plus reference outputs `out/dsw_m7_*.json` of a transposed-
  grid d_switch integer program solved with Gurobi (a cross-check needing
  a solver licence; the script is not part of this repository).

## `proof_checks/` — independent Appendix A and C proof checks

`proof_checks.py` rebuilds the proof statements of Appendices A and C from the
paper's definitions (nothing is imported from the rest of the repository)
and checks them numerically for l up to 30; `negative_controls.py`
perturbs one definition at a time and requires the matching check to FAIL,
so a PASS is not vacuous. `out/proof_checks_l30.json` is the reference
output. Runtime about a second.

## Reproducing

```
cd verification/code_level
python verify/verify_switch_loading.py        # any script, rc 0 = pass
python -m pytest tests -q                     # everything, vs references
```

A direct run of a `verify/*.py` script other than `verify_bb_codes.py`,
`verify_step1_kernel.py` and `verify_step2_upper_bound.py` (which only print)
rewrites its reference `*_output.txt` next to it; the test suite runs the scripts in a scratch
copy and compares their output with the shipped references.
