# Route-2 (gigaquop) 5e10 campaign — curated data package

Sufficient-statistics release edition of the production campaign `route2_T_5e10_campaign` v2.
Every number the paper quotes from this campaign (Sec. III C, Fig. 4(b), Table IV, Fig. 6(b),
App. E.3) can be recomputed from this package alone; the raw per-wave products (the 17.6 GB tar of
the Zenodo record) are not needed. (The per-segment survival fractions of App. E.3 are not campaign products; see the
end of Sec. 4.) The full campaign archive (every wave's products, the per-machine ledgers, the
hourly monitoring history of `m0r`, the retained-row closure check and traces) is in the Zenodo
record (see `../ZENODO.md`).

Verification entry point: `python3 verify_curated.py` (needs numpy). All 24 anchors PASS.

## 1. Campaign identity

- Campaign `route2_T_5e10_campaign` v2: production sampling plus final tau calibration, run on
  two machines with campaign labels `m0r` (waves 0..30517) and `m1n` (waves 30518..61035).
- Sampling plan (frozen before the run): seed = 650001221 + wave_id; 819,200 shots per wave
  (50 chunks of 16,384); the final wave 61035 is truncated to 128,000 shots so the pooled total
  is exactly 50,000,000,000. A wave that fails is re-executed with the same seed (at most twice);
  the campaign had 75 such re-executions (41 on m0r, 34 on m1n) and zero lost waves, so every
  wave in `waves.csv` follows the plan seed rule and no make-up seed was ever drawn (the make-up
  seed interval [651001222, 651101221) is disjoint from the plan interval and stayed unused).
- Production code identity (recorded values, checked by `verify_curated.py`): the identity
  records of the first wave on each machine (`compliance/`) record the `route2production_gpu`
  package with `package_code_sha` starting `e969459b12f789c6` and the same algorithm digest
  `algo_sha = d5df9f0c1c8d2be0ffa821e190d4c92d8f7398eee0e2b392590b622b4d0cd58c`.
  These two anchors are frozen production values; `verify_curated.py` checks the recorded
  values, it does not hash the shipped code. The files in `compliance/` are redacted copies of
  the production identity records; their per-file hashes describe the production code. The
  release copy of the package differs from it: of the 99 recorded package files, 9 are
  identical, 54 differ and 36 are not shipped. The differences are text edits (comments,
  docstrings, messages, line endings, licence headers) and, in a few files, code edits: the
  checks against the pre-production check records and the magna core hash-prefix check are
  removed, the resource toggles `R2P_LOW_VRAM` and `R2P_NO_CUDA_GRAPHS` are added, and the
  rollup and hierarchical aggregation also accept waves written by the bench alone (no `identity.json`, no `_COMPLETE`
  marker; they need a self-consistent identity core and a passing bench result);
  `route2production_gpu/docs/MAPPING.md` lists them per file.
  The root `README.md` (Provenance) gives the counts for the dependencies and assets. A snapshot
  of the production package is in the Zenodo archive (`../ZENODO.md`).
- Correctness of the release code: the package is accepted by behaviour, not by source
  bytes. The bitwise replay check (`route2production_gpu/docs/RUN.md`, step A6) reruns waves
  0 and 1916 from their public seeds; the accepted count, the wave `chunk_digest_sha` and (wave 1916)
  the four retained rows must equal the production ledger values pinned in
  `route2production_gpu/tests/test_replay_reference.py`, so a passing replay shows that the
  release package reproduces those production waves bit for bit. `MANIFEST.sha256` pins the
  release bytes of this data package.
- Role of the decoder in the reported numbers: for each accepted shot, `fail_prob` is computed
  exactly (magna) for the correction the decoder actually returned; it is not the decoder's own
  estimate of its success. The reported P_block and 1-F therefore estimate the protocol as run,
  decoder included; their sampling uncertainty is given by the Wilson intervals below.
- Circuit: the sampled circuit starts from ideally encoded Stage-2 input blocks, each given a
  logical Zbar error with probability p_init = 3.356e-7, the kept-state error rate of stage-1
  Steane cultivation (paper App. E.1 and F.1; stage 1 itself is not simulated, it enters only
  through p_init) -> BC(5,7) switch round -> global double check (CATM3_Z) -> BC(5,13) with
  7 noisy rounds; p = 1e-3 uniform depolarizing; hard postselection keeps
  shots whose first fired detector is in a layer > 3 (193 postselected detectors of 1103);
  soft confidence g_eff_aug with iteration penalty c = 2.4 and iteration cap 10000 (fp32).

Final account (also in `stats/campaign_totals.json`; the wave, shot and accepted counts equal
the per-machine sums of `waves.csv`, which no shipped script checks but a reader can recompute
from the CSV; cap hits and retained rows are not in `waves.csv`):

| | m0r | m1n | pooled |
|---|---|---|---|
| waves | 30,518 | 30,518 | 61,036 |
| shots | 25,000,345,600 | 24,999,654,400 | 50,000,000,000 |
| accepted | 1,393,018,351 | 1,392,895,738 | 2,785,914,089 |
| cap hits | 8,660 | 8,772 | 17,432 |
| retained hard-sample rows | 11,505 | 11,625 | 23,130 |
| acceptance rate | 5.5720% | 5.5717% | 5.5718% |

## 2. Store contract and derived quantities (read before using the data)

- **Store contract = reduced.** Per-shot rows are discarded by default. A shot that survives
  hard postselection and has at least one non-zero ring failure probability is kept as a
  *retained row* ("hard sample"):
  `row_mask = accepted & (fail_prob != 0 | any(fail_prob_rings != 0))`.
- **fail_prob is the exact conditional failure probability, not a sampled count.** The final
  2l = 10 rows of the TPP_DAG read out in the T basis without sampling; each ring contributes
  q_r = (1 - m_r)/2 with m_r the magna exact expectation of the product of accepted Z
  observables, and `fail_prob = 1 - prod_r (1 - q_r)` per shot (`verify_curated.py` checks
  this on all 23,130 rows to an absolute tolerance of 1e-12).
- **q_r physical rule** (target state |T> = T|+> is an equator state; the cultivation
  observable is proportional to X+Y): a ring's logical **Z flip gives q_r = 1** (certain
  failure); **X or Y residual gives q_r = 1/2** (equal superposition); no residual gives
  q_r = 0. q_r > 0 iff that ring fails. The fail_prob lattice spectrum is
  {1 - 2^-k, k = 1..10} plus {1.0}.
- **Tau criterion.** The main working-point criterion is the *unweighted whole-block error
  count* (each retained row counts 1) >= K; the weighted expected fail count (sum of
  fail_prob, X/Y residuals at 1/2) is a secondary column. The working point is the pooled
  unweighted **K = 10** crossing, i.e. the end of the sweep: bin 4012, tau = 14.671875,
  P_block = 3.691e-9, 1 - F = 5.906e-10. K = 25 (bin 3291, tau = 3.40625) and K = 20 are
  kept for comparison.
- **Paper-facing quantities.** P_block = unweighted count / n_keep ("carries", the paper's
  P_block definition); 1 - F = (sum over retained rows of sum_r q_r) / (n_keep * 2l)
  (per-magic-state infidelity, weighted); weighted fail_count / n_keep is a fourth quantity
  (expected readout bias, secondary). Wilson 95% intervals use (integer count, n_keep)
  binomial intervals.

## 3. Histogram conventions (both confidences)

Histograms cover [-48, 96] with step 1/64 and NB = 9218 cells; confidences are g_eff_aug
(primary) and g_eff (secondary); **cell k has lower tau edge -48 + (k-1)/64** (bin 3272 ->
3.109375); floating-point cell edges get a +/-1 correction (see `hist_bins` in
`verify_curated.py`); `verify_curated.py` checks hist.sum() == n_accepted for each machine
and for the pooled histogram. n_keep(tau) is the
histogram suffix sum over the full accepted population, not only the hard samples.

## 4. Directory layout

```
stats/   m0r_sufficient.npz / m1n_sufficient.npz   (dual-confidence histograms + totals)
         m0r_retained_rows.npz (.meta.json)        (all m0r hard samples, 21 fields incl. rows_wave)
         m1n_retained_rows.npz (.meta.json)        (all m1n hard samples, same 21 fields)
         campaign_totals.json                      (two-machine + pooled final account)
tau/     tau_final_v2_tables.json                  (final full-campaign tables: three pools x
                                                    unweighted/weighted x K=10/20/25, crossing
                                                    details +/-10 bins + weighted reach-10 column)
         tau_final_table.json                      (compact comparison table)
         tau_final_v2_{unweighted,weighted}_{m0r,m1n,pooled}.csv  (six full curves, downsampled)
         tau_final_v2_tables_m1n.json              (the same tables computed from the m1n stats
                                                    alone; its m1n K table equals the m1n K table
                                                    of tau_final_v2_tables.json field by field)
         quick_scan_k25_all_interpools.json        (K = 25 and K = 10 crossings per pool, with
                                                    1 - F (infidelity_1mF); bin, tau, cnt, n_keep,
                                                    P_block and Wilson95 equal those in
                                                    tau_final_v2_tables.json for all three pools)
         rollup_full/{summary.json,curves.csv,manifest.json}  (production settle_hist rollup over the
                                                    full campaign; see Sec. 6)
compliance/ identity_m0r_w0.json / identity_m1n_w30518.json (identity records of the first wave
                                                    on each machine; both record the same algo_sha)
waves.csv                                             (all 61,036 waves: wave, machine, seed, shots,
                                                      accepted, chunk_digest_sha)
verify_curated.py                                     (anchor recomputation; all PASS = accepted)
MANIFEST.sha256                                       (sha256 of every file in this package)
```

Not carried over from the campaign's curated package: the per-wave canonical ledgers
(`ledger/*.json`, 2 x 39 MB; `waves.csv` is the extracted reader-facing table; the
per-machine ledgers are in the Zenodo archive), the campaign check records (`gates/`:
instance-pair comparisons, closure and accounting checks; the retained-row closure check is
in the Zenodo archive), the hourly monitoring histories (the `m0r` history is in the Zenodo
archive), the campaign plan (not deposited; its reader-relevant
content — seed rule, per-wave shots, retry/make-up rules, stop conditions — is in Sec. 1),
machine description files, and the remaining compliance memos. Per-segment survival
fractions are not recorded anywhere in the campaign products (the reduced store keeps only the global n_accepted); App. E.3 instead samples them
on the circuit itself (`figures/route2_volume.py`).

## 5. Recomputation anchors

`verify_curated.py` recomputes the values in this table from `stats/` and compares them, except
the entries marked (not compared): the Wilson intervals are not compared (`verify_curated.py`
prints them for the pooled K = 25, K = 20 and K = 10 rows; the m1n unweighted interval is the
value recorded in `tau/tau_final_v2_tables.json`, `anchors`), the tau values follow from the
bin through the edge formula of Sec. 3, and the m1n weighted anchor is read at its given bin
3272 rather than located as a crossing.

| Anchor | Value |
|---|---|
| pooled shots | 50,000,000,000 (exact) |
| m1n weighted (weighted fail-count criterion) | bin 3272, tau = 3.109375, fail_count = 10.75, n_keep = 1,380,548,643, err = 7.786759310877827e-9 |
| m1n unweighted | bin 3291, tau = 3.40625, cnt = 10, n_keep = 1,380,291,102, P_block = 7.244848558039896e-9, Wilson95 [3.9353916750396895e-09, 1.3337384132756161e-08] (not compared) |
| pooled K = 25 | bin 3291, tau = 3.40625, cnt = 25, n_keep = 2,760,705,923, P_block = 9.055654856868288e-9, 1 - F = 1.448904777098926e-9 |
| pooled K = 10 | bin 4012, tau = 14.671875, cnt = 10, n_keep = 2,709,281,626, P_block = 3.6910153245176144e-9, 1 - F = 5.905624519228183e-10 |
| pooled K = 20 | bin 3531, tau = 7.15625, cnt = 20, n_keep = 2,750,341,821, P_block = 7.271823395656391e-9, Wilson95 [4.707606160519186e-9, 1.1232761114818066e-8] (not compared); 1 - F = 1.1271e-9 is printed by `figures/gen_route2_cost.py --report` (not compared) |
| no filter (pooled) | P_block = 8.302481433769726e-6, 1 - F = 3.852110889698006e-6 |

`tau_final_v2_*` are the final full-campaign tables. The anchors above are recomputed from
this package's stats by `verify_curated.py`. The pooled weighted K = 10 point
(bin 3983 / tau = 14.21875 / fail 10.25 / n_keep 2,713,027,767) appears identically in
`tau_final_v2_tables.json`, `tau_final_v2_weighted_pooled.csv` and the `sweep` section of
`tau_final_table.json`. `tau_final_table.json` also records a comparison of the production
rollup with a separate recomputation (not shipped): equal N and n_accepted, and 5 of 5 target
points equal for each confidence.

## 6. How the files were produced and how to recompute

- `stats/` histograms and retained rows were written per wave by the production wave runner
  (`route2production_gpu`) and pooled here; `verify_curated.py` rebuilds every curve from them
  (suffix sums + exact per-row fail probabilities) and compares against the anchors above.
- `tau/tau_final_v2_*` and `tau_final_table.json` were produced by separate recomputation
  scripts (not shipped) from the campaign statistics, not by the production rollup; the
  comparison with the production rollup recorded in `tau_final_table.json`
  (`production_vs_replica`) is described in Sec. 5. `verify_curated.py` recomputes the anchors
  of Sec. 5 from `stats/` without those scripts.
- `rollup_full/` is the output of the production rollup (the campaign's settle_hist path):
  `curves.csv` is the production file; in `summary.json` and `manifest.json` the descriptive
  text fields are translated into English and the host name, platform string and GPU names are
  redacted.
- `waves.csv` was extracted from the two canonical per-wave ledgers (fields: wave, machine,
  seed, shots, accepted, chunk_digest_sha); its per-machine sums equal
  `stats/campaign_totals.json` exactly. Readers who replay a wave (seed = 650001221 + wave)
  with the route-2 GPU reproduction chain must reproduce the wave's `accepted` count and
  `chunk_digest_sha` exactly (the bitwise replay check; see the repository README).
- Machine references appear only as the campaign labels `m0r` / `m1n`.
