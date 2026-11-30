# RUN — running the switching formal batches

Reader-facing guide for running the CPU formal batches: environment, pre-batch gates, the
formal-batch commands for route 1 and route 2 (T and Y), output-file meanings, resume, and
multi-node sharding. Route 1 here is the path that produced the paper's route-1 (megaquop)
sampling numbers. The paper's route-2 (gigaquop) numbers come from the GPU production
package `route2production_gpu/`; the route-2 entry here is a separate CPU path (section 8
lists how it differs). All commands run from the repository root; p = 1e-3
throughout.

## 1. What a batch runs

Route 1 (megaquop): 2l Steane Tbar blocks (each with an E(p_init) Zbar injection error)
switch into BC(l,7) and take R noisy syndrome rounds plus a final noiseless round.
Defaults are the paper configuration — l=3, R=3, p_init 3.356e-7 (T) / 1.409e-7 (Y),
hard window W=1 (`--min-layer 1`), chunk 20000 — so a formal batch needs only
`--route 1 --state T|Y`, `--shots`, `--seed`, `--workers`. The decoder is
`decoder_soft_output_filter`'s `SoftOutputDecoder`, imported unchanged: a Relay-BP base
plus the BP-OSD forced-gap soft filter. Route 2 (gigaquop): see section 8.

Relay parameters (final values, written to manifest `params.relay_kwargs`):

| | alpha | gamma0 | gamma_dist_interval | pre_iter | num_sets | set_max_iter | stop_nconv |
|---|---|---|---|---|---|---|---|
| route 1 (`routes/route1.py::RELAY_KWARGS_ROUTE1`) | 1.15 | 0.2 | (-0.24, 0.54) | 40 | 500 | 80 | 5 |
| route 2 (`run/route2_magna.py::RELAY_KWARGS_ROUTE2`; T and Y share it) | 0.85 | 0.2 | (-0.24, 0.48) | 60 | 500 | 60 | 5 |

The soft-filter iteration penalty is c = 2.4 (`AUG_ITER_PENALTY_C`), shared by both routes:
`g_eff_aug = (converged and all subproblems passed ? gap_aug : -inf) -
c * log1p(iterations)^0.9`; chunks store the value at decode time, settling only sorts.

Relay backend: `--relay-backend fast` (default) is `relay_bp_bc 0.2.2+bc.fast1`. Each
syndrome row resets the decoder and is seeded with blake2b(domain label || run seed ||
detector count || syndrome), run seed = `--seed` — a row's output depends only on (run
seed, syndrome), never on chunk, worker or position, so worker-held decoders and the
whole-row LRU cache (`--row-cache-size`, default 200000 rows, about 50 MB per worker)
save time without changing output. fast is the only backend; the flag is kept for
command-line compatibility.

## 2. Environment

CPython 3.13, Linux x86-64 (the vendored patched wheels are CPython 3.13 manylinux x86-64 builds; the
relay_bp_bc wheel is tagged manylinux_2_28, i.e. glibc 2.28 or newer):

```bash
python -m pip install -r requirements/cpu.txt
python -m pip install --no-deps \
  vendor/ldpc/wheels/ldpc-2.4.1+bc.osdcs1-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl \
  vendor/relay_bp_bc/wheels/relay_bp_bc-0.2.2+bc.fast1-cp313-cp313-manylinux_2_28_x86_64.whl \
  vendor/magna/wheels/magna_quantum-0.1.0+bc.selmany1-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl
```

The magna wheel is needed only for route 2 T; a missing or version-mismatched
relay_bp_bc / magna build makes a new batch exit 2 before creating any directory. One run
stays on one machine and one environment: the manifest records package versions and
extension sha256s and `--resume` compares them item by item. Batches on different
platforms are not expected to agree bitwise; within one platform the worker count, chunk
assignment and resume never change the output.

## 3. Gates before a batch (in this order)

After changing machine or reinstalling dependencies, run in order; any failure stops the
batch:

```bash
python -m pytest decoder_soft_output_filter/tests/test_ldpc_osd_corpus.py -q       # (a) patched OSD-CS == PyPI ldpc
python -m pytest decoder_soft_output_filter/tests/test_relay_bc_gates.py -q        # (b) relay_bc gates A/B/C
python -m pytest decoder_soft_output_filter/tests/test_soft_output_fast.py -q      # (c) fast-backend determinism
python -m pytest switching/tests -q                       # switching suite (clifft items skip without clifft)
# smoke batch (scratch output root, not results/):
python switching/run/run_formal.py --route 1 --shots 20000 --workers 4 --seed 1 \
    --run-id smoke_route1 --out-root runs/route1_smoke
```

(a) patched OSD-CS vs PyPI ldpc; (b) relay_bc gates (A anchored to relay_bp 0.1.0,
B bitwise vs the unaccelerated build, C scheduling-independent); (c) fast-backend
determinism (batch / per-row / shuffled / split, cache sizes). Gate A runs when `relay_bp` is
installed (and fails unless it is 0.1.0, which `requirements/` does not include); without it pytest
reports the gate-A items as skipped (`importorskip`) and gates B and C still run, so a
passing (b) without gate A has not checked the anchor to 0.1.0.

Smoke expectations: `summary.json` `windows["1"]["hard_retention"]` in 0.6-0.67;
`timing.cpu_s_per_shot` = worker CPU seconds per sampled shot; `timing.cache` = row and
sector cache hit counters (caches warm with longer runs and bigger chunks).

## 4. Pilot batch (1e6 shots)

The route 1 formal sample size is fixed at N = 5e8 for both T and Y; the pilot is a
health check, not an N estimate. BC(3,7) has distance 6, so route 1's own error rate
dominates the injection floor 6 * p_init: with the soft filter the 1e-5 point (W = 1,
metric `any`, `g_eff_aug`) sits at retention kappa 0.568 in both shipped formal batches
(`data/route1/*/summary.json`) while the floor is about 2.0e-6 (T) / 0.85e-6 (Y), and 5e8
shots then give about 2800 failures (+/- 4% at 95%) at 1e-5. Cost of the shipped formal
batches (`summary.json` `timing.cpu_s_per_shot`): T 0.00615 CPU s per sampled shot, about
855 core-hours for 5e8 shots; Y 0.00625, about 868 core-hours. The cost depends on the
machine. Wall clock ≈ N * cpu_s_per_shot / workers.

```bash
python switching/run/run_formal.py --route 1 --shots 1000000 --workers 24 --seed <pilot-seed>
```

Read from `summary.json`: (1) kappa =
`windows["1"]["any"]["g_eff_aug"]["targets"]["1e-05"]["point"]["retention"]` (W = 1,
metric `any`, penalized confidence `g_eff_aug`, target 1e-5; a null `point` means no tau
reaches 1e-5 at 1e6 shots — inspect `3e-05` / `1e-04` before proceeding); (2)
`timing.cpu_s_per_shot` (wall clock in the last line of `run.log`); (3)
`windows["1"]["hard_retention"]`, about 0.65. The pilot uses its own fresh seed interval
(section 5). Route 1 Y measured reference: hard retention 0.6435, 1 failure in 12871
kept shots without the soft filter, 6.6 ms wall per shot, 184 MB peak RSS.

## 5. The formal batch

```bash
python switching/run/run_formal.py --route 1 --shots 500000000 --workers 24 --seed <new-seed>
python switching/run/run_formal.py --route 1 --state Y --shots 500000000 --workers 24 --seed <new-seed>
```

- `--seed` is required for a new batch; pick a fresh value not used by any other batch.
- Seed intervals must not overlap. Chunk i is seeded `seed + i`, so a batch occupies
  `[seed, seed + ceil(N / chunk))` — 5e8 / 20000 = 25000 seeds; overlapping batches share
  random numbers and are not independent. Before creating a directory the entry point
  scans every manifest under the same results root (`T/` and `Y/`, shard and merged
  directories included) and exits 2 without creating anything on an overlap with a batch
  whose model configuration matches (`SEED_CONFIG_KEYS`: route, state, noise, l, p, p_init,
  rounds, check), suggesting the smallest non-conflicting seed. Batches of different
  configurations are not checked against each other. Configurations that differ only in
  p_init or state share samples when they share seeds on the same machine and stim
  version (their route-1 circuits differ only in p_init), so such batches are not independent;
  the two route-1 formal batches (T, seed 20261111; Y, seed 20261112) report T and Y
  separately, so any correlation between them does not bias either number.
  `--allow-seed-overlap` is only for intentional reproduction (bitwise tests, shard
  reconciliation). The scan is local —
  seeds across separate machines must be kept apart manually.
- Run directory: `switching/results/<state>/<run_id>/` with run_id
  `route1_{T,Y}_l3_p0.001_R3_N<N>_seed<s>` (route 2:
  `route2_{T,Y}_l5_p0.001_R7_{catm3z,H3p2}_N<N>_seed<s>`); an existing directory is
  refused; `_COMPLETE` is written last and marks a finished run. Keep `--chunk` at 20000
  for new batches. `--baseline` (route 1 only)
  runs the all-hard-postselection reference (W = R+1, pure stim sampling, no decoding)
  and writes `baseline.json`.

Full parameter list (argparse defaults are None; effective defaults come from the route
constants):

| Flag | Meaning (effective default) |
|---|---|
| `--route 1\|2` / `--state T\|Y` | route (required for a new batch) / target state (T) |
| `--l` / `--rounds` | ring count (route 1: 3; route 2: 5) / noisy rounds R (route 1: 3; route 2 = rounds13: 7) |
| `--check` | route 2 only: catm3z (T default) / H3p2 (Y default; not in the paper) / single (T only; a small test example, not a formal configuration) |
| `--p` / `--noise` / `--p-init` | physical error rate (1e-3) / noise model (uniform only, this release) / injection error (T 3.356e-7, Y 1.409e-7) |
| `--min-layer` | decode shots with first_layer > min_layer (route 1: 1 = W 1; route 2 fixed 3, else exit 2) |
| `--relay-alpha` | override only the Relay alpha; recorded in `relay_params_status` |
| `--seed` / `--shots` | both required for a new batch; chunk i sampling seed = seed + i, fast Relay run seed = seed; shots fixed in the manifest |
| `--chunk` | shots per chunk (20000) |
| `--relay-backend` | fast, the only backend; the flag is kept for command-line compatibility |
| `--row-cache-size` | row LRU cache entries per worker (200000, about 50 MB; 0 = off); speed only |
| `--workers` / `--start-method` | worker processes (4); auto / fork / spawn (auto = fork where available, else spawn; scheduling only, not in the manifest) |
| `--run-id` / `--out-root` | default `route<r>_<state>_l<l>_p<p>_R<R>[suffix]_N<N>_seed<seed>`; run parent directory (`switching/results/<state>/`) |
| `--resume DIR` / `--summarize DIR` | resume an existing run / settle only (same as `settle.py DIR`) |
| `--baseline` | route 1 only: all-hard-postselection baseline -> `baseline.json` |
| `--shard K/N`, `--shard-weights`, `--merge`, `--preflight`, `--preflight-out`, `--preflight-compare`, `--expect-fingerprint`, `--allow-seed-overlap` | sharding controls; section 9 |

## 6. Resume and settle

```bash
python switching/run/run_formal.py --resume switching/results/<state>/<run_id> --workers 24
python switching/run/settle.py switching/results/<state>/<run_id>      # settle only
```

- Resume skips chunks already on disk; a run with `_COMPLETE` is a no-op. Any parameter
  the resume command states explicitly (`--relay-backend`, `--p-init`, ...) must match
  the manifest.
- Before resuming everything is validated, and any mismatch refuses with a printed diff
  (exit 2): explicit parameters vs manifest; code sha256 of the ledger files
  (`run_formal.py::COMMON_FILES` / `ROUTE_FILES` / `ROUTE_FILES_Y`: entry, settle, route
  and core files, `bc_algebra`, decoder key files — route 2 adds the workers and
  `magna_accel/to_magna.py`, route 2 Y adds the Y check and stim worker); the circuit
  text sha256 (route 2 also the clifft/magna text and L-prime DEM sha256s plus
  `relay_params_status`); and environment versions. Do not modify these files mid-run.
- Do not delete or edit chunk files by hand; `--row-cache-size` and `--workers` affect
  only speed and memory and may change on resume (not written back).

## 7. Output files

A run directory contains:

- `manifest.json` — batch identity: `params` (route, state, l, p, p_init, rounds, check,
  chunk, seed, relay_kwargs, aug_iter_penalty_c, p_init_status, ...), circuit digest and
  sha256 (`circuit.sha256`, `dem_sha256`, `circuit.twin`), `code_sha256` (the file
  ledger), `env`, the relay backend with its vendored wheel, `ring_pairs` / `ring_labels`.
- `chunks/chunk_<i>.npz` — one per chunk. Route 1 fields: `first_layer` (uint8; first
  detector layer that fired, R+2 if none), `decoded`, `raw_obs` / `resid` (uint64
  bit-masks, bit j = observable j), `g_eff`, `gap`, `g_eff_aug`, `gap_aug`, `q_balanced`
  (float32), `converged`, `iterations` (int32), `decode_ok`. Route 2 T has no `raw_obs` /
  `resid`; in their place it stores `frame` (uint64, bit j = stim_ref observable j) and
  adds `accepted`, `fail_prob` (per-shot exact conditional failure probability, block
  level), `fail_prob_rings` (float64 n x 2l; 0 on rejected shots, max_r <= block <= sum_r
  checked), `weight` (always 1, checked at settle), `relay_cpu_s` / `soft_cpu_s` (excluded
  from bitwise comparisons) and `acc_dets_packed` (`route2_magna.CHUNK_FIELDS`); route 2 Y
  keeps the route-1 fields and adds `fail_rings` (uint16, bit r = w_r) and `fail`.
- `timing.jsonl` — one line per chunk: n, decoded, unique, wall_s, cpu_s, pid, cache hit
  increments (`row_*`, `sector_*`); route 2 adds accepted counts, per-stage CPU seconds
  and `maxrss_mb`; plus `run.log`, `summary.json`, `curves.csv`,
  `acceptance_curve.png` (with matplotlib) and `_COMPLETE` (written last).

`summary.json` (route 1): per hard window W, `hard_retention` and a tau sweep over
`g_eff` / `g_eff_aug` with the failure metrics `any` (block error rate; operating points
are selected on it), `weighted` (block-level 1 - prod_d (1 - w_d) of
`route1.stim_weighted_failure`: Xbar X_R residual -> 1, Zbar Z_R -> 1/2), `per_ring`,
`per_ring_weighted` (read at the `any`-selected tau on the same tau) and
`per_ring_counts` (per-ring X/Y/Z counts plus a uniformity test at the operating point);
for state Y the ring weights change and with them `any`, which then counts a shot as
failed when some ring has w_r = 1 (a Ybar residual does not count; module README). Route 2 settles through
`write_summary_route2`: window W = 3; the failure quantity is the per-shot exact
conditional failure probability (mean + sample standard error + a conservative Wilson
95%); `per_ring_weighted` = the 2l-ring average of `fail_prob_rings` (the paper's
per-state infidelity 1 - F), read at the tau chosen on the block-level `fail_prob`,
each point also carrying the per-ring `rings` values; `curves.csv` gains a
`metric = per_ring_weighted` block — read as
`summary["windows"]["3"]["per_ring_weighted"]["g_eff_aug"]["targets"]["1e-05"]["point"]["err"]`.

## 8. Route 2 batches

Defaults: `--l 5 --rounds 7`, check catm3z (T) / H3p2 (Y), chunk 20000, the final Relay
parameters of section 1. Route 2 Y with H3p2 is outside the paper: the paper does not
sample the gigaquop route with |Y> injected, and the |Y> check it describes (Appendix E 7)
is its Fig. 10 circuit (catm3z) with S in place of T; no route-2 Y data are shipped. Refused with exit 2 and no directory: `--baseline`,
`--min-layer` != 3, a state/check mismatch (H3p2 only for Y; Y accepts only H3p2),
`--check` on route 1. `--check single` is accepted for T: it builds the unflagged single
sandwich, a small configuration the tests use (for example `--check single --l 2
--rounds 2`); it is not a formal configuration.

This route-2 path is a separate CPU implementation, not the code that produced the
paper's route-2 numbers (those come from `route2production_gpu/`, paper Appendix F 1 and
F 3), and its results have not been compared with the production numbers. The two differ
at least in the following. The decoders are different implementations: here the vendored
`relay_bp_bc` wheel and the patched `ldpc` BP-OSD, there the package's own GPU Relay-BP and
OSD. Here the decoder is called from a controller inside the magna circuit, once per
shot, whereas the production pipeline runs three passes (magna sampling with hard
postselection, batched GPU decoding of the kept shots, replay of each kept shot with the
decoded correction). And here Relay-BP runs its full schedule (60 + 500 x 60 iterations,
Table V), whereas the production GPU decoder stops after 10^4 iterations.

Route 2 T (magna true T): one magna run per chunk (chunk i RNG = `random.Random(seed + i)`,
single-threaded; chunks parallelized across `--workers` processes). The true-T circuit
carries a controller before the final T-basis readout: it reads all detectors; any
layer <= 3 trigger returns a zero frame (the shot is dropped by POSTSELECT); otherwise
Relay (fast backend, run seed = `--seed`, per-syndrome seeding) decodes the 4l = 20-bit
frame on the L-prime DEM, applied as CX/CZ per ring, and the same decode yields the
forced-gap quantities on the layer >= 4 sub-DEM. tau only decides acceptance, never the
frame, so one run settles all taus; every shot is cross-checked against the controller
log (`Route2AlignmentError` aborts the batch). `fail_prob` is magna's exact conditional
failure probability; `fail_prob_rings` = (acceptance - moment_r) / 2 from lowering the
per-ring "records succeed" moment in the same sampling, at about 1.17x chunk CPU cost.

Route 2 Y (stim + Relay offline): the circuit is all Clifford, so stim sampling is exact
(chunk i seed = seed + i, no magna needed). Layers <= 3 hard postselection; Relay decodes
the frame on the full DEM (same final parameters) and the soft filter runs on the
layer >= 4 sub-DEM; per-shot 0/1 failure bits are settled by counting with the route 1
machinery (state Y); no L-prime / twin gate is needed (module README).

```bash
# smoke batches (scratch output roots)
python switching/run/run_formal.py --route 2 --shots 20000 --chunk 5000 --workers 2 --seed 1 \
    --out-root runs/route2_smoke
python switching/run/run_formal.py --route 2 --state Y --shots 20000 --chunk 5000 --workers 2 --seed 1 \
    --out-root runs/route2y_smoke
# formal batches / resume / settle
python switching/run/run_formal.py --route 2 --shots <N> --workers 24 --seed <new-seed>
python switching/run/run_formal.py --route 2 --state Y --shots <N> --workers 24 --seed <new-seed>
python switching/run/run_formal.py --resume switching/results/T/<run_id> --workers 24
python switching/run/settle.py switching/results/Y/<run_id>
```

Expected smoke readings (reference acceptance +/- 3 sigma, sigma the binomial standard
error at N = 20000): T `windows["3"]["hard_retention"]` within 0.0554 +/- 0.0049
(0.0505-0.0603; sigma = 0.0016) with `weights_all_one` true; Y within 0.0681 +/- 0.0053
(0.0628-0.0734; sigma = 0.0018). Measured reference (single machine): a
20000-shot T smoke accepted 0.0539 +/- 0.0016 (`catm3z_le3` reference 0.0554), 0
failures among accepted shots without the soft filter, 100% decode_ok and Relay
convergence; T costs about 0.049 CPU s per sampled shot (Relay ~65%, soft filter ~29%,
magna + alignment ~6%), 0.59 s Relay per accepted shot (p95 1.24) and 0.27 s soft filter
(p95 0.46), about 370 MB peak RSS per worker — about 14 core-hours per 1e6 shots. A
6000-shot Y smoke accepted 0.0723 (le3 reference 0.0681 +/- 0.0003), 0 failures, 29.5 ms
wall per sampled shot, 0.41 s per accepted shot (Relay 0.19 + filter 0.20), 319 MB peak
RSS — about 8 core-hours per 1e6 shots.

Additional gates before a route 2 batch (after section 3): the magna patch self-checks
(`python -m pytest magna_accel/tests -q`); the switching suite then covers the route 2
formal-entry, twin-gate and per-ring frame tests (`SWITCHING_SLOW=1` adds an l=5 catm3z
frame-injection check).

## 9. Multi-node sharding and merge

A batch splits across nodes and merges exactly: chunk i's output depends only on
(i, `--seed`) — sampling seeds are seed + i (stim and magna), the fast Relay is seeded
per syndrome from the run seed, caches only save time; the only nondeterministic fields
are route 2 T's per-shot `relay_cpu_s` / `soft_cpu_s`
(`route2_magna.NONDETERMINISTIC_FIELDS`), never compared. `tests/test_shard.py` pins on
all three paths that a single-machine run equals a merged 3-shard run — chunk arrays and
summaries (minus `timing`) bitwise. The route 2 T case of that test runs the small
`--check single --l 2 --rounds 2` example, not the l=5 catm3z configuration.

Partition rule: `n_chunks = ceil(shots / chunk)`; indices 0..n_chunks-1 are cut into N
contiguous segments by `--shard-weights w0,w1,...` (default equal; integers, decimals
and fractions allowed). Segment k ends at round(n_chunks * (w0 + ... + wk) / sum(w)),
exact Fraction arithmetic, round-half-up; the last segment ends exactly at n_chunks; any
empty segment exits 2. Example: 1e10 shots, chunk 20000 -> 500000 chunks; weights
64,32,48 cut [0, 222222), [222222, 333333), [333333, 500000). Every node's command line
must be identical except `--shard` and `--workers`.

File layout: each node writes only `<out-root>/<run_id>_shard<K>of<N>/` (default
out-root `switching/results/<state>/`) with `manifest.json`, `chunks/` (its segment
only), `run.log`, `timing.jsonl` — no `summary.json`, no `_COMPLETE`. The shard
manifest's `shard` section is the single authority (the full partition plan plus this
shard's index and range). A shard
directory that already exists refuses without `--resume`; never start the same shard on
two nodes at once (no locking beyond this refusal); shard and merged directories of one
base_run_id are not seed conflicts against each other. Resume of a failed node:
`--resume <shard dir> --workers <n>` refills only that shard's missing chunks following
the manifest's plan (a disagreeing `--shard` / `--shard-weights` exits 2, no
re-splitting); the section 6 checks apply unchanged.

Merge (single writer, re-entrant):

```bash
python switching/run/run_formal.py --merge switching/results/T/<run_id> \
    switching/results/T/<run_id>_shard0of3 switching/results/T/<run_id>_shard1of3 \
    switching/results/T/<run_id>_shard2of3
```

It first compares the shard manifests item by item (params except run_dir, circuit,
code_sha256, relay, relay_kwargs, magna, env version keys, the partition plan) and exits
2 without writing anything on a mismatch. It then copies the chunks into the merged
`chunks/` (an index already present is compared by array content — equal passes,
different errors; unreadable files, out-of-segment indices and wrong sample counts are
errors) and copies each shard's manifest / run.log / timing.jsonl to
`shards/shard<K>of<N>.*`. The merged `manifest.json` carries the common parts plus a
`sharded` section; settling aggregates `shards/*.timing.jsonl` too (`timing_sources`).
With indices covering exactly 0..n_chunks-1 and total = shots, summary and `_COMPLETE`
are written; with shards missing, a partial summary with `merge.missing_chunk_ranges`
(exit 0). Late shards can be merged in a second pass; re-merging is idempotent; merging
a completed run is a no-op. The merged directory cannot be `--resume`d — top up the
shard and merge again.

Preflight: the exact start command plus `--shard K/N --preflight [--preflight-out F]`
builds the shard manifest in memory (no directory, no chunks), writes a fingerprint
JSON (identity fields, digest, node info; digest = first 16 hex digits of the sha256 of
the canonical identity JSON) and checks local readiness (magna / relay_bp_bc installed,
output root writable, shard directory absent). `--preflight-compare f1.json f2.json ...`
runs on any machine, lists per-key differences and checks shard indices (unique,
0..N-1 complete); when all agree it prints the common digest and exits 0. Preflight and
`--merge` use the same identity keys (`run_formal.shard_identity`), so a passing
preflight cannot be rejected at merge for identity reasons; `--expect-fingerprint
<digest or fingerprint json>` on the start / resume command makes the local digest a
gate (exit 2 before creating the directory on mismatch).

A two-node run with equal weights: on each node (same commit and environment, repository
root) run the identical command line plus `--shard 0/2 --workers <n>` / `--shard 1/2
--workers <m>`, optionally `--preflight` first; with all shard directories gathered in
one place, merge with the command above and settle (a production-sized split uses three
shards with weights 64,32,48). Without `--shard`, behaviour, layout, filenames and
summaries are unchanged.

## 10. Check scripts (reference)

The verification entry points behind the module README's checks table (not part of the
batch pipeline):

```bash
python switching/checks/hxy_logical.py [--out report.json]            # logical action of the H_XY check
python switching/checks/distance.py [--l 3] [--rounds 3] [--p 1e-3]   # route 1 exact distance gate
python switching/checks/twin_gate.py [--l 5] [--rounds13 2] [--check catm3z] [--magna] [--shots 200]
python switching/checks/route2_verify.py <ff|e1|e2|e3|e4|e5|e5_hook|e6|budget> [--out DIR] [options]
python switching/checks/catm3z_verify.py --out <dir> [--full] [--workers 1]
python switching/checks/catm3z_le3.py [--shots 1000000] [--seed 11] [--rounds13 7]
```

Expected readings (uniform): `distance.py` route 1 l=3 -> wt1 = wt2 = 0, n3 = 189,
P3 = 2.06e-8 (n4 = 5313, P4 = 1.88e-10), i.e. distance exactly 3. `twin_gate.py` l=5
catm3z with `--p-init 0` -> 0 groups before frame completion, 8 after, 0 after L-prime
(rounds13=7 the same); with the default p_init (3.356e-7) each count is one higher (1, 9,
1: the extra group is the 2l E(p_init) Zbar_r sharing the layer-2 check-root detector) and
`groups_lprime_outside_postselect` = 0; `--magna` adds the paired-injection cross-check. `catm3z_verify.py` -> noise
audit 0 violations, protocol proof over 200 random states, p0 accepts 1 with 0 errors,
brute gate over all single faults 0 mismatches, check-segment weights 1-3 malignant 0;
`--full` (whole circuit, on the order of an hour single-process) -> weights 1/2
malignant 0, weight 3 malignant 70, all in bc7:cx2, total probability 9.77e-12.
`catm3z_le3.py` -> le3 = 0.0554385 +/- 0.000229 (1e6 shots, seed 11, about 30 s,
270 MB). `route2_verify.py` writes one JSON per task; its exact-enumeration totals
reconcile with `distance.exact_low_weight` and plog. Without `--out` it writes to
`switching/results/route2_verify/` (git-ignored); the other checks write only where `--out` points.
