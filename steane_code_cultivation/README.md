# steane_code_cultivation — stage-1 injection and cultivation on the Steane code

This module builds and samples the stage-1 circuit of the paper (Appendix E 4):
a magic state is injected into the Steane [[7,1,3]] code (the d=3 color code;
one Steane block fills one ring of a BC code, and BC(1,7) is two Steane codes)
and cultivated by one stabilizer round and a double check, with every shot
discarded on any detection event (full postselection).

## Layout

| File | What it is |
|---|---|
| `injection_circuit.py` | circuit construction: injection styles (degenerate / bell / unitary), check constructions (`double` = vendored Gidney cat check, `zflag` = Z-flagged double check, `single2`), schedules (`gen` = vendored generator output, `compact` = rule-5 rescheduled), noise writing |
| `circuit_schedule.py` | the compact scheduler and the direct noise writing on the step table (rules 1-6 of the noise and scheduling convention in `switching/README.md`; rule 5 = everything parallelized, qubits prepared one step before first use) |
| `check_variants.py` | zflag / single2 check constructions and the d=3 double-check cross-check |
| `exact_t_mode.py` | exact-T rewriting of the S-version circuit text (S -> T, Y groups -> T†·X·T sandwiches) |
| `clifft_simulator.py` | clifft sampling wrapper (keep / discard / logical-error counting) |
| `noise_audit.py` | step-by-step audit of the noised circuit (categories in the module docstring) |
| `postselection_mask.py` | detector mask for the full postselection |
| `fidelity_stats.py` | Wilson interval and keep-rate statistics |
| `run_formal.py` | the formal entry point (chunked, resumable; writes manifest / summary / chunk records) |
| `_vendor/` | vendored `gen` / `cultiv` code from Gidney et al. (see `_vendor/PROVENANCE.md`) |
| `tests/` | pytest suite; `tests/baseline/` holds the six pinned reference circuits |

## Running

```sh
python -m pytest steane_code_cultivation/tests -q                          # fast suite
python steane_code_cultivation/run_formal.py --shots 20000 --seed 5       # small formal run
python steane_code_cultivation/run_formal.py --summarize <run_dir>        # re-summarize a run
```

The formal defaults are the paper configuration: unitary injection, `zflag`
check, `compact` schedule, exact-T mode, p=1e-3, uniform noise, full
postselection (commands run from the repository root). `--mode Y` switches to
the |Y> variant (paper Appendix E 7; its kept-error rate is the p_init of the
route-1 |Y> batch); in that mode the check defaults to
`double` (Gidney's double check) instead of `zflag`, with the `compact`
schedule. Outputs land in `steane_code_cultivation/results/<mode>/<run_id>/`;
the same seed reproduces the same counts bitwise. The `double` + `gen`
configuration (used by the `tests/baseline/` circuits) is reached by passing
both options explicitly.

Dependencies are pinned in `requirements/` (stim, clifft, numpy, ...); the
vendored `gen`/`cultiv` tree is self-contained (a minimal sinter-compatible
shim is included, so sinter itself is not required).

## Sources of the check circuits in `check_variants.py`

- `_ZFLAG_TEXT` (the `zflag` check): the double-check circuit text produced by
  the vendored code of Gidney, Shutty and Jones (CC BY 4.0,
  `THIRD_PARTY_LICENSES/LICENSE.gidney`), adapted by adding two Z flags whose CX gates follow
  the Crumble circuit of Fig. 8 of Chan, Strikis, Sun and Cai,
  arXiv:2609.17706; the changes are listed in the comment above the text.
- `_SINGLE_TEXT` (one long single check, used twice by `single2`): transcribed
  from the Crumble circuit of the "minimally modified long single-check
  version" in Section 6 of the same paper by Chan et al., with qubit indices
  remapped to the vendored numbering (mapping in the comment above the text).
