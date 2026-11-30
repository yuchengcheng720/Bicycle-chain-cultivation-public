# switching — the switching stage: circuits, checks, and formal batches

This module implements the switching stage that follows the stage-1 magic state injection
(`steane_code_cultivation`): 2l Steane blocks, each carrying an injected Tbar (or |Y>) state
with an E(p_init) Zbar injection error, are switched into a bicycle chain code BC(l, m) (a
self-dual family of bivariate bicycle codes; paper Section II A) and then either kept in
BC(l,7) under stabilizer rounds with soft-output postselection (route 1) or taken through a
global double check and a second switch into a larger code (route 2). It contains the circuit
builders, the verification checks, the formal batch entry point `run/run_formal.py` and the
settling code `run/settle.py`. The route-1 batches behind the paper's megaquop numbers were
run with this entry point. The paper's route-2 (gigaquop) numbers come from the GPU production
package `route2production_gpu/`; the route-2 entry here is a separate CPU path. It differs
from the production pipeline at least in the decoder implementation (the vendored
`relay_bp_bc` and `ldpc` wheels here, the package's own GPU Relay-BP and OSD there), in how
the decoder is called and in the Relay-BP iteration cap (`RUN.md`, section 8); its results
have not been compared with the production numbers. How to run batches: see `RUN.md`.

## The two routes

| Route | Circuit | Defaults |
|---|---|---|
| route 1, megaquop (`routes/route1.py`) | 2l Steane Tbar blocks -> measure all BC(l,7) stabilizers, R noisy rounds + a final noiseless round | l=3, R=3 |
| route 2, gigaquop (`routes/route2.py`) | 2l Steane Tbar -> BC(l,7) -> double check (an internal segment of route 2, on BC(l,7)) -> Bell pairs added -> BC(l,13) | l=5: BC(5,7)=[[70,10,6]] -> BC(5,13)=[[130,10,10]] |

Route 2 in detail:

- Second-switch distance: when 5 divides l, the second switch has d_switch = 4 — the
  interface's first detector layer must contain four extra elements beyond the 3l products
  of I2, otherwise it stays 3 (paper Theorem 5(ii), proved in Appendix C 3). The
  implemented interface anchor realizes this; circuit-level exact enumeration confirms d = 4.
- The double check on BC(l,7) removes the need for a separate distillation stage. The
  sequence: switch to BC(l,7) and measure exactly one round of stabilizers, feed the random
  gauge signs forward (noiseless classically controlled Paulis), apply one global transversal
  H_XY double check (not a single check), add Bell pairs and switch to BC(l,13) for 7 noisy
  rounds plus the noiseless final round. Hard postselection covers 3 layers: the BC7 round
  (first-layer anchor, d_switch = 3), the double check itself, and BC13 round 1 (interface
  anchor, d_switch = 4); the remaining 6 BC13 rounds are soft-postselected at settling time.
- The route 2 T variant is simulated exactly (true T) with the patched magna wheel
  (`magna_accel`, wheels in `vendor/magna/wheels/`); the S surrogate (stim) is used for DEM
  enumeration, and the Y variant's circuit is all Clifford so stim is exact there.

## T and Y variants

One entry point, `run/run_formal.py`; `--state T|Y` (default T) selects the target state.
New batches write to `switching/results/<state>/<run_id>/` and the run_id always carries the
state segment (`route1_T_l3_...` vs `route1_Y_l3_...`, `route2_T_l5_..._catm3z_...` vs
`route2_Y_l5_..._H3p2_...`).

Route 2 Y (H3p2) is an additional CPU implementation outside the paper: the paper does not
sample the gigaquop route with |Y> injected, and the |Y> check it describes (Appendix E 7) is
the circuit of its Fig. 10 (the catm3z check) with S in place of T, not H3p2. This release
ships no route-2 Y data.

| | route 1 T | route 1 Y | route 2 T | route 2 Y (not in the paper; no data shipped) |
|---|---|---|---|---|
| entry | `--route 1` | `--route 1 --state Y` | `--route 2` | `--route 2 --state Y` |
| circuit | `build_route1(version="stim")` | same as T (only the p_init value differs) | `build_route2(check="catm3z")`: clifft -> magna true T; decoding uses the stim_ref frame | `build_route2(target="Y", check="H3p2", version="stim_ref")`: all Clifford |
| check | none (the BC7 switch round) | none | CATM3_Z (`core/double_check.py`, 365 qubits) | H3p2 (`core/double_check_y.py`, 332 qubits + 10 reference qubits) |
| decoding | Relay fast + forced gap, hard window W=1 | same as T | layers <= 3 hard postselection; Relay decodes the 20-bit frame on the L-prime DEM (`run/route2_magna.py`) | layers <= 3 hard postselection; Relay decodes the frame offline on the full DEM; soft filter on the layer >= 4 sub-DEM (`run/route2_stim.py`) |
| settling | per-ring Zbar -> 1, Xbar/Ybar -> 1/2 | per-ring w = Xbar*X_R XOR Zbar*Z_R (Xbar, Zbar -> 1; Ybar -> 0) | mean of magna's per-shot exact conditional failure probability | per-ring w_r = z_r XOR x_r, counted (same settling machinery as route 1) |
| default p_init | 3.356e-7 | 1.409e-7 (`P_INIT_Y`) | 3.356e-7 | 1.409e-7 |
| Relay params | `RELAY_KWARGS_ROUTE1` (final) | same as route 1 T | `RELAY_KWARGS_ROUTE2` (final); c = 2.4 as route 1 | same as route 2 T |
| results | `results/T/route1_T_...` | `results/Y/route1_Y_...` | `results/T/route2_T_..._catm3z_...` | `results/Y/route2_Y_..._H3p2_...` |

- Route 1 Y: the circuit is identical to T except for the p_init value (1.409e-7 in place of
  3.356e-7, so the two manifests record different `circuit.sha256`); sampling, decoding and
  chunk format are the same; the settling weights change, and with them the block criterion
  `any` (a shot fails when some ring has w_r = 1; a Ybar residual does not count)
  (`routes/route1.py::ring_failure_weight`, `settle.failure_metrics_wide(state="Y")`,
  `acceptance_curve.RING_CLASS_WEIGHT_Y`).
- Route 2 Y circuit (H3p2): two full-population cat trees A1, A2 plus two half-population
  trees H0 (rings 0-4) and H1 (rings 5-9), fed over three steps: every data qubit is fed once
  by A1, once by A2 and once by its half tree, one feed in each of steps 1, 2 and 3, with the
  order set by Latin-square roles (no data qubit idles in the check body). The population-wide S sits
  in the head slot (the BC7 measurement step), the 3-step check body follows, and S_DAG sits
  in the tail slot (the BC13 round-1 reset step). Root detectors: [A1 (XOR m0)],
  [A2 XOR A1], [H0], [H1], each followed by that tree's merged MZ. The measured operators
  are products of Ybar over the full population (A1, A2) and over each half (H0, H1) — the
  half products are still Pauli logical operators, which is why the Y check can measure them
  (the T-version half-population H_{X,+-Y} would break cross-half stabilizers). X feedforward
  landing on already-S-ed data emits CY (S X S_DAG = Y). The halves must be rings {0..4} /
  {5..9}: of the 126 5+5 partitions only this one cuts all 10 cross-half ring pairs.
  Regression pins (`tests/test_route2_y.py`): rounds13=2 weights 1/2/3 malignant 0
  (n4 = 442, slow item), noise audit 0 violations at r2/r7, layers <= 3 acceptance
  le3 = 0.0681 +/- 0.0003.
- Route 2 Y skips L-prime: in the full DEM the circuit-fault groups differ only by x_r and
  z_r flipping together (x_r XOR z_r unchanged); with p_init > 0 two further groups are the
  input E(p_init) Zbar_r, caught by the check root detectors shared by the five rings of a
  half — all inside hard-postselection layer 2. The entry point verifies these groups at
  build time and records the count in manifest `circuit.twin`.
- p_init provenance: T 3.356e-7 and Y 1.409e-7 are the kept-error rates of the stage-1
  formal batches (`steane_code_cultivation`, 1e10 shots each); they are copied as constants
  into `routes/route1.py` (`P_INIT_STEANE_CULTIVATION`, `P_INIT_Y`) with the source batches
  recorded there. The constant `P_INIT_STEANE_CULTIVATION_LEGACY` = 8.88e-7 is not used by
  the formal batches; some circuit-hash tests build their circuits with it.

## Noise and scheduling convention

The noise model is the uniform depolarizing circuit noise model of Gidney, Shutty and Jones
(arXiv:2409.17595), as stated in the paper's Appendix E 1; the order of the 8 CX layers is
the depth-8 schedule of Ismail et al. (arXiv:2606.25011, Table II; `core/codes.py`). The
rules below are applied uniformly to the whole circuit, boundaries included. `p = 1e-3`
throughout.

1. Time is discretized into steps (TICK intervals); each qubit carries at most one operation
   per step. A prepared-but-unmeasured physical qubit (data or ancilla) with no operation in
   a step gets DEPOLARIZE1(p).
2. DEPOLARIZE2(p) after every CX; X/Z flip after R/RX and before M/MX; DEPOLARIZE1(p) after
   single-qubit gates (e.g. the check's T).
3. Measurement and reset never share a step (no MR). One round = reset step + 8 CX layers +
   measurement step; data qubits idle twice per round.
4. No H gates: Bell a qubits are prepared directly with RX (Z-flip noise), b qubits with R.
5. Everything parallelizable is parallelized; new qubits are prepared as late as possible,
   ready one step before first use.
   - Input boundary: the DEPOLARIZE1 wait step after the input block (ideal encoding +
     E(p_init) Zbar) is kept, and the BC(l,7) ancilla reset is placed in the same step, so
     input data idles only once before the first CX layer.
   - Second-switch interface: BC(l,7) measurement step (BC(l,7) data idle; a RX, b R) ->
     BC(l,13) reset step (BC(l,7) data idle; Bell CX(a->b); BC13 ancilla reset) -> BC13 CX
     layers. The measurement step between the codes counts as data idle: the BC(l,7) data idle
     exactly 2 steps between the two codes, Bell qubits zero.
6. Reference qubits, the input encoding, the final noiseless round and the closing MPP are
   noiseless and never count as idle.

Uniform is the only noise model in this release. The schedule of the 8 CX layers is the
depth-8 interleaved SCHED_X/SCHED_Z order (one X-type and one Z-type check term per layer,
always on opposite half-boards, so every data qubit joins at most one CX per layer).

## Route 2 readout frames, twin columns, and the L-prime fix

The `version="stim_ref"` circuit completes the end readout into an absolute frame: each ring
gets a noiseless reference qubit, Bell stabilizers a_r = Ybar_r X_ref and c_r = Zbar_r Z_ref
are available, the first-layer anchor m0 becomes the product over rings of (Ybar_r X_ref_r),
and one noiseless CX step mid-circuit (accumulator -> all reference qubits) makes all 4l
frame bits determined at p = 0. Observables: the first 2l are z_r = Xbar13*Y_ref (Xbar type;
frame bit z flips on a Zbar/Ybar residual) and the last 2l are x_r = Zbar13*Z_ref (Zbar
type; frame bit x flips on an Xbar/Ybar residual). True-T failure weights: Zbar -> 1,
Xbar/Ybar -> 1/2. The relative view is recovered as a_r = z_r XOR x_r, d_k = x_k XOR x_0,
and matches the relative-frame (`_ref_frame="rel"`) DEM column for column (`twin_gate.relative_view`, pinned by
tests). The coupling position is recorded in `params["ref_coupling"]` (catm3z: the latest
convergence step of each merge root, after that step's operations; pipe: step
k = max(first feed) + 1, before its operations).

The mid-circuit coupling is necessarily a labelling boundary: the same physical fault
before vs after the coupling differs by gc (= X_refs = prod_r Ybar_r, flipping all 4l frame
bits) — a bookkeeping artifact that is physically trivial under true T. In the DEM this
creates "twin" columns with identical detectors and observables differing by gc (silent,
weight 2). The fix is the structured L-prime re-labelling: for each gc twin pair, the
"after coupling" side's observable is relabelled to the "before" side (which side is which
is decided by Pauli propagation). The twin-column gate validates it: group the
non-decomposed DEM by detector set, count groups with equal detectors but different
observables, and require the count after L-prime to equal that of the relative-frame
stim_ref circuit — otherwise `TwinGateError`.

Gate readings (p = 1e-3, p_init = 0, uniform): l=5 catm3z rounds13=2: 0 groups before
completion -> 8 groups (8 gc twin pairs, twin mass sum prod p = 7.469e-7) -> 0 after
L-prime; rounds13=7 the same 0 -> 8 -> 0. l=2 single (pipe) rounds13=2: 251 -> 252
(4 pairs) -> 251; l=3 single: 74 -> 75 (4 pairs) -> 74. A magna cross-check at p = 0
(injection control only) injects a twin pair (l=5 r2: Y260X0@t12 with Y260@t11): layers <= 3
postselection accepts 1, zero-frame failures 0, gc frame-flip failures 0.9990234 (= 1 -
2^-10); l=2 pipe gives 0.9375 (= 1 - 2^-4).

Variants that do not support the absolute frame (single's sync/jit, zflag, seq2, seq2b —
their collection qubits are data qubits reset by measurement, or their single collection
qubit's X is labelled gc) raise ValueError under `_ref_frame="abs"` and must be built with
`_ref_frame="rel"`; `checks/route2_verify.py` always uses rel.

Known limitations: L-prime handles weight-2 (paired) gc twins; weight-3 combinations with
inconsistent labels are not treated. `SoftOutputDecoder` builds its DEM from the circuit
text, so consuming the L-prime DEM requires passing it explicitly (the route 2 worker does:
`twin_gate` returns `dem_lprime` and `route2_magna` hands it to the decoder). The forced-gap
soft filter for route 2 is built on the layer >= 4 sub-DEM instead of the full DEM, because
the absolute-frame projection is not CSS-separable in layers 2-3 and the full-detector
projection would cap the gap at about 13.6 nat; accepted shots have all layer <= 3
detectors zero, so the sub-DEM is the right object (both sector sub-DEMs at l=5 r7 have
5590 columns, no ambiguity groups, no dangling columns). `acceptance_curve.observable_ring_layout`
accepts only pure X/Z MPP readouts (neither stim_ref variant); the decoder's
`observable_basis` recognizes the new descriptor ([0]*2l + [1]*2l).

## Layout

```
switching/
├── core/
│   ├── timeline.py        step scheduler: operations are registered per step; commit() adds gate noise,
│   │                      idle DEPOLARIZE1 for live untouched qubits (live set: R/RX enter, destructive
│   │                      measurement leaves), a noiseless set (reference qubits), noiseless free segments
│   │                      (input encoding, E(p_init), closing MPP/TPP); one qubit twice in a step -> StepConflict
│   ├── codes.py           BC(l,m) geometry on top of bc_algebra (l, m always passed explicitly), the depth-8
│   │                      interleaved CX schedule, the second-switch embedding j -> S_b*j + C_b (S=(1,1), C=(0,6)), Bell pairing
│   ├── rounds.py          one syndrome round = reset step + 8 CX layers + measurement step; parallel fill
│   │                      slots (reset/measure slots, plus step_slot(i) used to fold the cat check into the
│   │                      BC7 CX layers 4-8 and BC13 round 1)
│   ├── flag_rounds.py     flagged variant of the switch round (bc7_flags); optional, not used by default
│   ├── detectors.py       first-layer anchor (Steane -> BC7), round-to-round differences, final difference,
│   │                      interface anchor (BC7+Bell -> BC13; 4l+4 rows per type when 5 | l)
│   ├── boundaries.py      input blocks (ideal encoding, E(p_init) Zbar, the DEP1 wait step merged with the
│   │                      first reset step), final noiseless MPP; readout adapters sharing one physical step
│   │                      sequence: "stim" (noiseless reference qubits, logical Bell pairs, no T in the
│   │                      circuit) / "clifft" (TPP injection, T-basis readout); the route 2 stim_ref frame
│   ├── double_check_y.py  the Y-version H3p2 check (plan_y / CatPlanY, y_ref_coupling, emit_cat_detectors_y,
│   │                      emit_feedforward_y; reuses the cat preparation / merge primitives of double_check)
│   └── double_check.py    the route 2 BC(l,7) segment: first-round gauge-sign feedforward (minimum-weight
│                          gauge corrections as noiseless classically controlled Paulis) and the double check
│                          constructions. CHECKS: "catm3z" (default, l=5 only: three cat trees, check body
│                          4 steps, 365 qubits, no X frame, preparation folded into BC7 layers 4-8, merges
│                          folded into BC13 round 1; layer-2 detectors = roots A, B XOR A, C XOR B plus 102
│                          merged MZ) / "single" (unflagged single sandwich, circuit hash pinned in the tests) /
│                          "zflag" (Chan-style Z flags) / "seq2","seq2b" (sequential variants, not
│                          competitive). Schedules for the non-default variants: sync (2h+6 steps) / jit (as-late-as-possible, 2h+4 at l=5) /
│                          pipe (default for them: dual-accumulator r1/r2 pipeline, body 14 steps at l=5,
│                          13 at l=3, highest retention — about 1.86x jit — at the cost of a 2.7x larger
│                          weight-4 logical probability P4 (route2_verify task e3) and a 1.38x larger
│                          check miss coefficient c' (task e4)); catm3z brings its own schedule and requires the other check knobs
│                          to stay at their defaults; sync/jit require check="single"
├── routes/
│   ├── route1.py          Steane -> BC(l,7): build_route1(p, p_init, l, rounds, version, postselect_layers);
│   │                      P_INIT_STEANE_CULTIVATION (T), P_INIT_Y (Y), P_INIT_STEANE_CULTIVATION_LEGACY (tests only),
│   │                      STATES, ring_failure_weight / stim_weighted_failure(state=), RELAY_KWARGS_ROUTE1
│   ├── route2_y.py        build_route2(target="Y") implementation (H3p2; versions stim / stim_ref)
│   └── route2.py          Steane -> BC(l,7) round -> feedforward -> double check -> Bell -> BC(l,13):
│                          build_route2(p, p_init, l, rounds13, tree, latency_steps, version="clifft"|"stim"|
│                          "stim_ref", coords, ring_order, schedule=None|"pipe"|"sync"|"jit", check="catm3z"|
│                          "single"|"seq2"|"seq2b"|"zflag", check_merge, rounds7, _ablate, bc7_flags,
│                          _ref_frame="abs"|"rel"); stim_ref defaults to the absolute frame, _ref_frame="rel"
│                          builds the relative frame (no reference-qubit completion)
├── run/
│   ├── run_formal.py      the unified formal entry point (--route 1|2 --state T|Y): manifest, chunking
│   │                      (default 20000), resume, _COMPLETE written last, --shard/--merge multi-node support;
│   │                      --relay-backend fast (the only backend)
│   ├── route2_magna.py    route 2 T worker: clifft -> magna true T, external controller (layers <= 3 trigger
│   │                      -> zero frame; else Relay on the L-prime DEM + layer >= 4 sub-DEM forced gap),
│   │                      per-shot alignment cross-check (Route2AlignmentError), RELAY_KWARGS_ROUTE2
│   ├── route2_stim.py     route 2 Y worker: stim sampling, layers <= 3 hard postselection, Relay frame decode
│   │                      on the full DEM, sub-DEM soft filter, per-shot fail_rings / fail (Route2YBundle /
│   │                      Route2YWorker, CHUNK_FIELDS_Y)
│   └── settle.py          settling: block error rate, per-ring, block-level weighted, per_ring_weighted
│                          (the paper's 1-F), retention-error curves with a tau sweep and Wilson intervals;
│                          uint64 observable masks (l=5 has 20 observables);
│                          route 2 goes through write_summary_route2 (exact conditional failure probabilities)
├── checks/                see the next section
├── tests/                 the pytest suite: circuit determinism and sha pins (route 1 / route 2 variants /
│                          catm3z / Y), timeline units, distance and twin-gate gates, formal-entry gates
│                          (end-to-end determinism across worker counts, resume validation, sharding and merge
│                          equivalence, seed-overlap refusal), clifft cross-checks; slow items are marked and
│                          enabled with SWITCHING_SLOW=1
└── results/<state>/<run_id>/   default output root for formal batches
```

## What the checks verify

| Script | What it verifies | Expected reading (uniform) |
|---|---|---|
| `checks/distance.py` (+ `_plog.py`) | exact low-weight enumeration on the non-decomposed DEM, p_init = 0 (route 1 only; the E(p_init) Zbar injection is an undetectable weight-1 logical by construction): wt1/wt2/n3/P3 and plog's P4, cross-checked between a plain dictionary enumeration and plog's hashed variant | route 1 l=3: wt1 = wt2 = 0, n3 = 189, P3 = 2.06e-8, n4 = 5313, P4 = 1.88e-10 — i.e. distance exactly 3 |
| `checks/twin_gate.py` | the twin-column gate and L-prime re-labelling of the stim_ref absolute frame (plus `relative_view` and an optional magna twin-pair cross-check); CLI: --l --rounds13 --check --schedule --magna --shots --p-init | see the frame section above: 0 -> 8 -> 0 groups at l=5 catm3z |
| `checks/catm3z_verify.py` (+ `checks/catm3z/` tools) | catm3z regression pipeline: circuit md5 against the reference, p = 0 determinism, noise audit R1-R6, protocol proof (order, GF(2) back-substitution, 200 random tableau states), p0 exact run, check-only brute gate over all single faults, weight 1-3 enumeration; `--full` extends weights 1-3 to the whole circuit; steps already done are skipped (resumable) | noise audit 0 violations; p0 accepts 1 with 0 errors; brute gate 0 mismatches; check-segment weights 1-3 malignant 0; whole circuit: weight 1/2 malignant 0, weight 3 malignant 70, all in the BC7 round's second CX layer (bc7:cx2), total probability 9.77e-12 |
| `checks/catm3z_le3.py` | layers <= 3 hard-postselection retention (le3) of the 7-round catm3z circuit, exact true T via magna | le3 = 0.0554385 +/- 0.000229 at 1e6 shots, seed 11 |
| `checks/route2_verify.py` | route 2 verification tasks `ff / e1..e6 / budget`: feedforward weights and detectability of measurement errors, p = 0 determinism with negative controls, idle census, exact low-weight enumeration (with ring counts and segment attribution), the check's miss coefficient c', clifft feasibility, per-layer retention, and the noise accounting for layer-2 discards; `--schedule` defaults to sync, jit/pipe results carry a filename suffix, stim_ref is always built in the relative frame | outputs JSON per task under the given --out directory; the exact-enumeration totals reconcile with `distance.exact_low_weight` and plog |
| `checks/hxy_logical.py` | machine check of the logical action of the transversal H_XY-type check (stim tableau + small clifft examples): why the T-before-T_DAG order is required (the input Tbar|+bar> is a +1 eigenstate of prod (Xbar+Ybar)/sqrt2 only then), why a wrong gauge sign breaks the check only under true T, and that whole-ring X hooks are caught 63/64 | all sub-checks pass; writes a JSON report |

Acceptance principle: the code has no compatibility switches for other conventions;
correctness is pinned by p = 0 detector/observable structure checks
and the exact distance gate. Re-parallelizing the per-round X/Z staggering (Bravyi style)
is deliberately out of scope.

## Relation to sibling modules

| Module (repo root) | What switching uses it for |
|---|---|
| `bc_algebra/` | BC-code geometry and GF(2) linear algebra: `bc_code.check_matrix(l,m)`, `check_terms`, `rings`, `ring_qubits`, `steane_generators`, `steane_stabilizer_vectors`; `gf2.rref / left_nullspace / rank / solve_left`. bc_algebra's own defaults (BC_L=3, BC_M=7) are never relied upon — switching always passes l and m explicitly |
| `steane_code_cultivation/` | the source of p_init (see the T/Y section); the stage-1 module whose output blocks this module switches |
| `decoder_soft_output_filter/` | the `SoftOutputDecoder` (Relay-BP base + BP-OSD forced-gap soft filter), imported unchanged. Interface points consumed: the constructor (`relay_backend`, `row_cache_size`, `relay_kwargs`, `seed`; route 2 adds `dem`, `sector_det_mask` and `dec.relay.stats["decode_cpu_s"]`), `AUG_ITER_PENALTY_C` (= 2.4) and `CACHE_LIMIT`, `_vendor.relay_fast` (`EXPECTED_VERSION`, `SEED_DOMAIN`), `_vendor.relay_core` (`RELAY_KWARGS`, `RelayDecoder`, `production_relay_kwargs`), and the `acceptance_curve` helpers reused by settle.py (`sweep`, `wilson_interval`, `per_ring_at`, `ring_point`, ...). `sector_matrices.py` only enters the manifest code-hash ledger. Per unique syndrome the decoder runs 1 Relay-BP decode and up to 2(1 + 4l) BP-OSD sub-problems (paper Appendix F 2; 26 at l=3, 42 at l=5) |
| `magna_accel/` | `to_magna.convert` (clifft text -> magna, plus POSTSELECT appending) used by the route 2 T worker and the catm3z checks; the patched wheel `magna_quantum 0.1.0+bc.selmany1` lives in `vendor/magna/wheels/` |
| `vendor/` | the fast-backend wheel `relay_bp_bc 0.2.2+bc.fast1` in `vendor/relay_bp_bc/wheels/`, the patched `ldpc 2.4.1+bc.osdcs1` in `vendor/ldpc/wheels/`, magna in `vendor/magna/wheels/` — install commands in `vendor/README.md` and `RUN.md` |

## Running

```sh
python -m pytest switching/tests -q                       # module suite (slow items need SWITCHING_SLOW=1)
python switching/run/run_formal.py --route 1 --shots 20000 --workers 4 --seed 1 \
    --run-id smoke_route1 --out-root runs/route1_smoke    # route 1 smoke batch (about 2 min)
python switching/run/run_formal.py --route 2 --shots 20000 --chunk 5000 --workers 2 --seed 1 \
    --out-root runs/route2_smoke                          # route 2 T smoke (needs the magna wheel; about 6 min)
python switching/run/run_formal.py --summarize <run_dir>  # re-settle a run
```

The smoke durations are wall-clock times measured on one x86-64 workstation; they vary with the CPU.

The route-1 formal defaults are the paper configuration: l=3, R=3, p=1e-3, p_init
3.356e-7 (T) / 1.409e-7 (Y), hard window W=1, chunk 20000. Route 2 defaults to l=5,
rounds13=7 and hard postselection fixed at layer 3, with the catm3z check for T (the paper's
check circuit) and H3p2 for Y (outside the paper, see the T and Y section). Outputs land in `switching/results/<state>/<run_id>/`;
the same seed reproduces the same chunks bitwise. Gates to run before a batch, pilot
procedure, output-file meanings, resume rules and multi-node sharding: `RUN.md`.
