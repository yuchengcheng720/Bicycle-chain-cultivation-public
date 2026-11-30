# decoder_soft_output_filter - Relay-BP soft-output post-selection (forced gap + sector BP-OSD)

This module implements the soft-output decoder used after the switching circuits: a Relay-BP hard
decision on the full detector error model (DEM), a per-sector BP-OSD "forced gap" confidence, and the
acceptance-versus-error curve machinery that sweeps the hard-postselection window W and the gap
threshold tau. The circuits themselves live in the sibling `switching/` module (route 1 = BC(3,7)
single switch, route 2 = BC(5,7) -> BC(5,13)); its `run/run_formal.py` is the CPU entry point that
consumes this decoder. The paper's route-1 numbers were produced through that entry point with this
decoder; the paper's route-2 numbers come from the GPU reimplementation in `route2production_gpu/`
(paper Appendix F 1 and F 3); the route-2 path of `switching/` is a separate CPU implementation
whose results have not been compared with the production numbers.

## Pipeline

stim sampling -> drop shots with any detector firing in the first W layers -> the remaining shots are decoded on the **full DEM** (all detectors, including
the W hard-postselected layers, whose syndrome entries are all zero at that point) with Relay-BP ->
failure = any of the 4l observables mispredicted (12 at l=3; for the |Y> target the switching
settlement counts a shot as failed when some ring has w = 1, see below) -> forced gap -> threshold sweep over tau (total
retention, conditional logical error rate). Total retention = hard-postselection retention x gap
acceptance rate. W = R+1 (pure hard postselection) is the baseline point: kept samples have the zero
syndrome and need no decoding. Decoding is independent of W (full DEM, all detectors), so one batch
decoded once feeds all windows simultaneously (correlated, not independent samples).

## The forced gap (two-sector generalisation of the reference definition)

In this README and in the module docstrings, "the reference" means the authors' single-sector
soft-output decoder from which `_vendor/forced_gap.py` was adapted (see its header for the list of
changes); it is not part of this release. The forced-gap construction itself follows Wills, Yoder and
Chuang, arXiv:2605.20346 (the paper's forced-gap reference); the paper's Appendix F 2 describes the
two-sector, augmented form implemented here.

- Relay-BP runs on the full undecomposed DEM (one column per error mechanism) and produces the
  4l-bit observable prediction (12 bits at l=3) - this is the final correction. Without an explicit `relay_kwargs`
  the module uses the baseline seven parameters of `_vendor/relay_core.py::RELAY_KWARGS` (alpha 0.85,
  gamma0 0.2, gamma_dist_interval (-0.24, 0.54), num_sets 400, pre_iter 80, set_max_iter 60,
  stop_nconv 5); this default and `PRODUCTION_RELAY_OVERRIDES` are the baseline that the corpus gates
  pin, not the parameters of the formal runs. The formal runs pass their parameters explicitly:
  route 1 on BC(3,7) uses `switching/routes/route1.py::RELAY_KWARGS_ROUTE1` (alpha 1.15, gamma0 0.2,
  (-0.24, 0.54), pre_iter 40, num_sets 500, set_max_iter 80, stop_nconv 5) and route 2 on BC(5,13)
  uses `route2production_gpu/config/decode.py::RELAY_PROD_KW`, also recorded in
  `switching/run/route2_magna.py` (alpha 0.85, gamma0 0.2, (-0.24, 0.48), pre_iter 60, num_sets 500,
  set_max_iter 60, stop_nconv 5). These are the values of Table V of the paper.
- Notation map to the paper (Appendix F 2): the paper's reference confidence Delta corresponds to `g_eff`
  (`gap`, set to -inf on a failed decode), the augmented confidence Delta^aug to `gap_aug` (with the
  same -inf convention), the postselection score Delta^pen = Delta^aug - c_it ln(1 + n_it)^0.9 to
  `g_eff_aug`, and the per-sector Delta_P to the per-sector gaps; the paper's sectors P in {X, Z},
  check matrix D, observation matrix L and score Theta.
- Score S(e) = sum e*log(p/(1-p)). Each CSS sector is solved with BP-OSD (CS30: min-sum, 10 rounds +
  OSD_CS order 30): same_s pins the sector's 2l Relay-predicted bits; forced_{s,i} flips only bit i
  and leaves the other logical bits free. Sector 0 = X-check detectors + Xbar_d*X_R, sector 1 =
  Z-check detectors + Zbar_d*Z_R (`sector_matrices.py` does the projection; sector membership comes
  from `SwitchCircuit.detector_basis` / `.observables`, never from coordinates).
- gap = S_same_total - max_i S_forced_i = min_s(same_s - max_{i in s} forced_{s,i}) (a forced problem
  changes only one sector; the other sector's contribution cancels exactly -
  `combine_sector_gaps` computes the full definition and asserts the identity).
- G_eff = Relay converged and all 2(1 + 2l) sub-problems (14 at l=3) passed `verified_decode` ? gap : **-inf** (order-
  preserving convention: non-converged / failed shots occupy the lowest confidence quantile; they are
  never flattened to 0, which would bury deterministic failures mid-ranking and pollute the tau = 0
  acceptance point). `q_balanced` = g_eff minus the same iteration penalty used by g_eff_aug - the
  reference's empirical ranking quantity, kept for comparison only.
- **The production selection quantity is `g_eff_aug`**: `(converged and all sub-problems passed ?
  gap_aug : -inf) - 2.4*log1p(iterations)^0.9` (constants `AUG_ITER_PENALTY_C = 2.4`,
  `AUG_ITER_PENALTY_EXP = 0.9`, the paper's Delta^pen; `-inf` stays `-inf`; `aug_iter_penalty_c = 0`
  restores the unpenalised semantics bit for bit). `gap_aug` keeps its unpenalised meaning; `gap`,
  `g_eff` and `q_balanced` are unchanged by the penalty.
- **Augmented candidates** (why gap_aug exists): the true value of forced_i is "the most likely
  solution in the class with bit i flipped", while BP-OSD only returns one feasible solution (a lower
  bound). Two further feasible candidates enter the max: (a) the all-pinned problem with only bit i
  flipped (same matrix and decoder as the same problem); (b) the same solution plus the dangling
  column that flips only observable i (in this circuit the p_init mechanism). The max can only move
  forced closer to the true optimum, so gap_aug <= gap (asserted per shot) and gap_aug <= the p_init
  cap.
- **p_init cap**: sector 0 has 2l dangling p_init mechanisms (flipping only Xbar_d*X_R, no detectors),
  so "same solution + one p_init edge" is always a forced candidate => the true gap <=
  -log(p_init/(1-p_init)). Zero and most low-weight syndromes sit exactly at this cap. BP-OSD is a
  heuristic and occasionally misses the candidate (overestimating the gap slightly); this is kept as
  in the reference, without clamping.
- Cost: 1 Relay call + up to 2(1 + 4l) BP-OSD problems per unique syndrome (2(1 + 2l)
  reference-convention + 4l augmented; 26 at l=3, 42 at l=5; paper Appendix F 2). Identical syndromes within a batch are solved once; sector sub-problems are cached by
  (sector syndrome, sector logical bits) - BP-OSD is deterministic, so the cache is exact.

## The Relay backend (fast; the only backend)

`relay_bp_bc` 0.2.2+bc.fast1 - the PyPI package `relay-bp` 0.2.2 renamed, plus a per-row-seeded entry
point and output-preserving speedups (see `vendor/relay_bp_bc/` at the repository root). Each syndrome
row first resets the decoder and is then seeded with a row seed
blake2b-64(domain label || run seed || detector count || packed syndrome), so a row's entire output
depends only on (run seed, syndrome) - never on batch composition, chunking, worker or cache state.
Iteration counts are reported in the relay_bp 0.1.0 convention: reported value minus the number of
converged legs, with that count returned by the Rust extension rather than hard-coded.

Two cache layers exploit this (both provably output-neutral, pinned by tests):

- a whole-row LRU in `SoftOutputDecoder.decode` (`ROW_CACHE_LIMIT` = 200k entries; key = packed
  syndrome, value = one fixed-length `ROW_FIELDS` record, no posteriors), and
- the per-sector BP-OSD LRU (`CACHE_LIMIT` = 200k entries per sector; the sub-problem matrices
  [H;A] / [H;A_i] are pre-built once at construction).

Statistics: `dec.row_cache_stats`, `dec.cache_stats`, `dec.cache_info()`. Re-binding
`dec.relay` is rejected (decode raises TypeError); to change the run seed, build a new decoder.

### Relay-BP parameters: module baseline vs formal-run values

| Convention | Location | alpha | Use |
| --- | --- | --- | --- |
| Module default | `_vendor/relay_core.py::RELAY_KWARGS` | 0.85 | `RelayDecoder(relay_kwargs=None)` / the `SoftOutputDecoder` default; tuning baseline and corpus-gate reference |
| Baseline override BC(3,7) | `PRODUCTION_RELAY_OVERRIDES["BC(3,7)"]` | 1.15 | intermediate tuning stage on the [[42,6,6]] switching circuit (alpha only); used by tests |
| Baseline override BC(3,13) | `PRODUCTION_RELAY_OVERRIDES["BC(3,13)"]` (empty override) | 0.85 | the baseline values; used by tests |
| Formal route 1, BC(3,7) | `switching/routes/route1.py::RELAY_KWARGS_ROUTE1` | **1.15** | the formal route-1 runs (Table V of the paper) |
| Formal route 2, BC(5,13) | `route2production_gpu/config/decode.py::RELAY_PROD_KW` (also `switching/run/route2_magna.py`) | **0.85** | the formal route-2 campaign (Table V of the paper) |

The three module-level conventions share the other six baseline parameters; the two formal sets
differ from them in gamma_dist_interval, pre_iter, num_sets and set_max_iter (values in the
forced-gap section above and in Table V). The formal entry points pass their seven parameters
explicitly and record them in the run manifest (`params.relay_kwargs`); the `RELAY_KWARGS` body and
`PRODUCTION_RELAY_OVERRIDES` never change, because the corpus gates depend on them. Unknown codes in
`production_relay_kwargs(<code>)` raise KeyError - no silent fallback.

## Statistics conventions: block-level and per-state

`acceptance_curve.summarize` emits, per window:

| Key | Per-shot quantity | Use |
| --- | --- | --- |
| `any` | any of the 4l correlated quantities (12 at l=3) flipped (block-level fail_any; the paper's block error rate P_block, Appendix E 2; for the |Y> target in the switching settlement, see the bullets below) | **thresholds and operating points are always chosen on this** (the paper's Megaquop-route section) |
| `weighted` | 1 - prod_rings (1 - w_ring) (probability that the state of at least one ring fails, rings treated as independent) | block-level weighted convention, for comparison; its value at the any operating point is `block_weighted_err` in `per_ring_counts` |
| `per_ring` | failed rings / 2l (a ring fails when either its Xbar*X_R or Zbar*Z_R flips) | unweighted per-state error rate (mean over the kept set), reported for comparison |
| `per_ring_weighted` | sum_rings w_ring / 2l (linear average across rings) | **the paper's per-state infidelity 1-F** (Appendix E 2, mean over the kept set) |
| `per_ring_counts` | raw per-ring three-class counts | uniformity check of the 2l rings' marginal error rates |

- Bit layout: the route-1 stim circuit writes 2l Xbar_ring*X_ref observables in ring order followed
  by 2l Zbar_ring*Z_ref in the same order, so observable r and r+2l are ring r's (Xbar*X_R, Zbar*Z_R).
  `observable_ring_layout(circuit)` re-checks this from the OBSERVABLE_INCLUDE -> MPP supports and
  refuses anything malformed.
- Single-ring weight w (the `weighted` single-block formula, from |<T|P|T>|^2): only Xbar*X_R flipped
  => residual Zbar, w = 1; only Zbar*Z_R flipped => residual Xbar, w = 1/2; both => residual Ybar,
  w = 1/2. The |Y> target state uses w = Xbar*X_R XOR Zbar*Z_R instead (`state="Y"`). In
  `acceptance_curve.failure_metrics`, `any` and `per_ring` do not depend on `state`; the
  switching settlement used by the formal batches (`switching/run/settle.py`,
  `failure_metrics_wide(state="Y")`) also changes them for |Y>: `any` = some ring has w = 1
  (a Ybar residual does not count, paper Appendix E 7) and `per_ring` = sum_rings w / 2l.
- Operating points: the `point` entries of per_ring / per_ring_weighted / per_ring_counts all use the
  tau selected on the any curve at the target error rate (`wilson_upper` likewise via any's Wilson
  upper bound); no separate threshold sweep. Per-state Wilson intervals treat the sum of per-state
  values as a weighted count (ring correlations ignored - an approximation).
- `per_ring_counts` points carry `X`/`Y`/`Z` per-ring counts (X = only Zbar*Z_R flipped, Y = both,
  Z = only Xbar*X_R; ring order `beta{b}_i{i}`), derived `fail_unweighted` = X+Y+Z and
  `fail_weighted` = Z + (X+Y)/2, the block-level `fail_any` and `block_weighted` readings at the same
  tau, and `uniformity.{unweighted,weighted}` = `ring_uniformity_test` (Pearson chi^2 with a
  conditional Monte-Carlo p value, 20k simulations, seed 0, plus an asymptotic chi^2(2l-1) p value for
  reference).

## Installation

The binary dependencies are vendored at the repository root (not in this directory):

```bash
python -m pip install --no-deps vendor/relay_bp_bc/wheels/relay_bp_bc-0.2.2+bc.fast1-cp313-cp313-manylinux_2_28_x86_64.whl      # Linux
python -m pip install --no-deps vendor/relay_bp_bc/wheels/relay_bp_bc-0.2.2+bc.fast1-cp313-cp313-win_amd64.whl                 # Windows
```

`vendor/relay_bp_bc/` also holds the four patches, both build scripts and
PROVENANCE.md (hashes, toolchain pins, exactness arguments, cross-platform notes). The patched
`ldpc 2.4.1+bc.osdcs1` wheel and its patch series live in `vendor/ldpc/`; the patch is
output-preserving relative to an unpatched `ldpc==2.4.1` built in the same Linux environment.
On Windows the PyPI original is the only build available; its MSVC output is not bitwise
identical to the Linux wheel, so the Linux-pinned wheel-identity, corpus, fuzz and edge tests
here are marked xfail on Windows. Use `tests/platform_acceptance.py` as the Windows acceptance gate.
Also required: numpy, scipy, stim and pytest.

## Tests

Run from this directory (or pass the directory to pytest from the repository root):

```bash
python -m pytest tests/ -q
```

- `tests/test_relay_bc_gates.py` - the three relay_bp_bc gates: A (per-row equality with fresh
  relay_bp 0.1.0 decoders under the same row seeds; requires `relay_bp` 0.1.0, which is not part of
  this release - skipped when absent), B (bitwise equality with the un-accelerated reference build on
  the frozen corpus, f32/f64, all output fields including posterior digests), C (determinism under
  shuffling, re-batching, caching and 2 spawn workers) plus environment checks (installed extension =
  vendored wheel; the two wheels (Linux, Windows) under `vendor/relay_bp_bc/wheels` intact) and the pinned row-seed
  definition. Fixtures: `tests/fixtures/relay_bc_corpus_{inputs,expected_ref}.npz`.
- `tests/test_ldpc_osd_corpus.py` - the ldpc corpus gate: the installed ldpc must reproduce the
  PyPI-original 2.4.1 output bitwise on a frozen corpus (real sector sub-problems of two switching circuits, flat
  prior variants, random and sampled syndromes, 3000-matrix fuzz, 27 edge-case groups) with coverage
  floors. Fixtures: `tests/fixtures/ldpc_osd_corpus_{inputs,expected}.npz`.
- `tests/test_soft_output_fast.py` - end-to-end determinism of `SoftOutputDecoder` (fast backend):
  scheduling independence and cache invariance, bitwise over all row fields.
- `tests/test_soft_output_decoder.py`, `tests/test_acceptance_curve.py`, `tests/test_external_dem.py`
  - decoder structure, curve statistics against brute force, and the external-DEM interface.
- `tests/platform_acceptance.py` - the platform-acceptance script (not collected by pytest; see
  below).

The fixtures are bitwise-equivalence gates: expected values come from the reference builds
(the un-accelerated relay_bp_bc wheel and the PyPI-original ldpc wheel, neither shipped) and must not
be regenerated to accommodate new code.

### platform_acceptance.py

Run before starting a formal batch on a new platform (apart from the `--out` report, the script
writes nothing outside the system temp dir; it reads only the repository's code, test fixtures and
vendored wheels):

```bash
python decoder_soft_output_filter/tests/platform_acceptance.py --out <dir outside the repository>/acceptance.json
```

Blocking items (any FAIL => do not start a batch): E environment (installed extension = this
platform's vendored wheel; the two wheels (Linux, Windows) in `vendor/relay_bp_bc/wheels` intact), A gate A, C gate
C and pinned values, D the fast-backend determinism gate, R a run_formal smoke (route 1, 600 shots,
1 worker vs `--workers N --start-method spawn`, all chunk fields bitwise equal). Reference items
(non-blocking): B gate B difference statistics against the Linux expected values, L libm fingerprints
(C-library `log` vs correctly rounded values over all decoder priors), S circuit / DEM / sampling /
chunk-field sha256 comparisons against the embedded Linux reference values. Exit code 0 = all
blocking items passed (warnings allowed; gate A reports SKIP with a warning when `relay_bp` 0.1.0,
which the release does not ship, is not installed). `--print-reference` prints this machine's fingerprints for
updating the constants on Linux; `--allow-unvendored` downgrades a locally built extension to a
warning.

Cross-platform scope: Windows batches are **not** reconciled bitwise against Linux batches - only the
statistical conventions must match (the Relay prior `ln`, numpy SIMD/BLAS, ldpc and stim sampling can
differ at the ulp level or in the sampled sequence; see `vendor/relay_bp_bc/PROVENANCE.md`). The
same-machine determinism gates remain bitwise everywhere.

## Files

| File | Purpose |
| --- | --- |
| `soft_output_decoder.py` | public interface `SoftOutputDecoder(sw, seed, backend=None, relay_backend=None, row_cache_size=200000, relay_kwargs=None, dem=None, sector_det_mask=None)`: `decode(dets)` -> predicted / converged / iterations / gap / g_eff / q_balanced / decode_ok / gap_aug / g_eff_aug (in-batch dedup, exact sector cache, whole-row LRU) |
| `sector_matrices.py` | CSS sector projection (circuit filtering and DEM-level, with the external-DEM / detector-mask interface used by route 2) |
| `acceptance_curve.py` | layering (first_detection_layer), residual bit masks, any/weighted/per-state failure conventions, full threshold sweep, maximum retention at a target error rate, Wilson intervals, per-ring counts and uniformity tests, `summarize` |
| `_vendor/relay_fast.py` | relay_bp_bc wrapper: per-row seeding, dedup, LRU, platform-to-wheel mapping |
| `_vendor/relay_core.py` | Relay-BP invocation core, DEM conversion, RELAY_KWARGS and the production override table |
| `_vendor/forced_gap.py` | forced-gap sub-problem builders and `verified_decode` |
| `tests/` | gates and corpora described above |

## Interface

```python
import sys
sys.path.insert(0, "<repo>/switching")                 # for the circuit builder
sys.path.insert(0, "<repo>/decoder_soft_output_filter")

from routes.route1 import build_route1
from soft_output_decoder import SoftOutputDecoder
from acceptance_curve import first_detection_layer, resid_bits, failure_metrics, sweep, max_retention_at, summarize

sw = build_route1(p=1e-3, version="stim")              # BC(3,7) route-1 circuit
dec = SoftOutputDecoder(sw, seed=0)                    # construction ~1.5 s, ~0.4 GB resident
dets, obs = sw.circuit.compile_detector_sampler(seed=1).sample(1000, separate_observables=True)
first = first_detection_layer(dets, sw.detector_layer)  # hard_keep(W) = first > W
out = dec.decode(dets)                                  # or decode only dets[first > W]
fail_any = (out["predicted"] != obs).any(axis=1)
```

The switching module's `run/run_formal.py` is the CPU entry point that drives this decoder over
chunked batches (the route-1 formal batches ran through it; route 2's formal numbers come from
`route2production_gpu/`), records the manifest (including the vendored wheel identity), and settles the
acceptance curves; see the switching module's README for the batch commands.
