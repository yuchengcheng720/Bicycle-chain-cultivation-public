# Route-1 (megaquop) formal runs

The two 5x10^8-shot formal batches of route 1 (BC(3,7) switching, 3 noisy rounds), quoted in
Sec. III B, Fig. 4(a), Fig. 11 (|Y>) and App. E.3/E.7. Each directory holds the three
reader-facing files of the run; the run logs, timing traces and acceptance plots are in the
Zenodo record (see `../ZENODO.md`). The per-chunk shards are not deposited.

| Run | State | Seed | N | p_init | hard retention kappa_h (W=1) | hard-only P_block | hard-only 1-F |
|---|---|---|---|---|---|---|---|
| `T/route1_T_l3_p0.001_R3_N500000000_seed20261111/` | T | 20261111 | 500,000,000 | 3.356e-7 | 0.64978413 | 4.5680e-5 | 1.5415e-5 |
| `Y/route1_Y_l3_p0.001_R3_N500000000_seed20261112/` | Y | 20261112 | 500,000,000 | 1.409e-7 | 0.649785374 | 4.1414e-5 | 1.8569e-5 |

"Hard-only" = switching round 1 with hard postselection only, no soft filter
(`windows["1"]` of `summary.json`; P_block from metric `any`, 1-F from metric
`per_ring_weighted`, both `no_gap_filter`).

## What the files are

- `summary.json` — headline counters and the analysis windows: `windows["1"]` (hard
  postselection after round 1 only), which the paper quotes, and `windows["2"]` to
  `windows["4"]` (hard postselection on more detector layers, up to all detectors of all
  three noisy rounds in `windows["4"]`), shipped for comparison; each window carries the
  error metrics (`any` = block error P_block,
  `per_ring_weighted` = per-state infidelity 1-F) split by soft-filter confidence and with
  per-target operating points (`targets["5e-06"]` etc.).
- `manifest.json` — run configuration and identity: parameters (route 1, l = 3, R = 3 rounds,
  p = 1e-3 uniform, p_init, min_layer = 1, chunked sampling with chunk = 20,000 shots, seeds),
  the pinned Relay-BP decoder parameters (alpha 1.15, gamma0 0.2, 500 sets, ... and the
  iteration penalty c = 2.4), the circuit description (BC(3,7) = [[42,6]], 90 qubits, 150
  detectors, ring pairing and observable semantics) with its sha256, and the sha256 of every
  source file that produced the run.

  The shipped `manifest.json` and `summary.json` are release editions of the files the runs
  wrote (the Zenodo record holds the run files; `../ZENODO.md`); every numerical value and recorded hash
  field is unchanged, and `curves.csv` is the run's own file. The edits: description strings
  (`semantics` and the `relay` notes in the manifest; the per-ring class labels and, in the
  |Y> run, `failure_rule` in the summary) are translated into English; `relay_params_status`
  is rewritten in English and points to the paper's Table V; `params.run_dir` is reduced to the run directory name; `env.node` is redacted and
  `env.platform` is shortened to the architecture and C library. In the |Y> run,
  `p_init_status` (manifest and summary) points to the shipped stage-1 batch
  `data/stage1/Y/...` and omits the md5 of the stage-1 summary it cited, and the manifest
  `semantics`, which in the run file states that the circuit is the one of the |T> run,
  adds that the two differ in p_init and that the stage-1 batches differ in the check
  (zflag for |T>, double for |Y>). The field `relay.wheel` records the wheel path at run
  time; the wheel with that `relay.wheel_sha256` is shipped as
  `vendor/relay_bp_bc/wheels/relay_bp_bc-0.2.2+bc.fast1-cp313-cp313-manylinux_2_28_x86_64.whl`.
- `curves.csv` — the full postselection sweep (185,036 data rows for T, 174,468 for Y): columns
  `W,metric,confidence,tau,n_keep,total_retention,fail_count,err,err_lo95,err_hi95`.
  Figures and paper numbers use `W = 1` (hard postselection after round 1) with
  `confidence = g_eff_aug`: P_block = metric `any`, 1-F = metric `per_ring_weighted`
  (same tau grid, row-aligned).

## How the runs were produced and how to recompute

Produced by the `switching` module's route-1 formal entry (`run/run_formal.py`) with the
parameters in `manifest.json`: 25,000 chunks of 20,000 shots, seed 20261111 (T) / 20261112
(Y), stim sampling of the pinned circuit, Relay-BP soft-output decoding with the pinned
parameters, and the settlement sweep (`run/settle.py`) that writes `curves.csv` and the
`windows` of `summary.json`. The module's test suite checks on small fixed-seed runs that the
chunk results do not depend on the number of workers, the chunk assignment or the row cache,
and that spawned workers match a serial run (`switching/tests/test_run.py`). The platform check
`decoder_soft_output_filter/tests/platform_acceptance.py` reports whether the default |T>
circuit's sha256 equals the one in the T run's `manifest.json` (`69332efc...`). `figures/gen_route1_cost.py --report` recomputes
the route-1 numbers the paper quotes from the shipped `summary.json`/`curves.csv`.
