# Overhead of the compared schemes: how each entry is obtained

This directory documents and reproduces the space-time volumes and error rates of the schemes
compared against this work. They appear in:

- App. E.3, "Volumes of the compared schemes";
- Table IV;
- Fig. 6 (`figures/gen_comparison.py`);
- the "Space-time overhead" paragraph of Sec. V.

Layout: Sec. 2 of this README documents each entry; its scripts are in `scripts/` and its
extracted data in `data/`.

Third-party code and data are not vendored. Each script names its source in its header and
takes local paths as arguments; the input files and their identifiers are:

| Input | Source | Identifier |
|---|---|---|
| `assets/emulated-historical-stats.csv` | github.com/Strilanc/magic-state-cultivation | commit `871e68f`, md5 `1a07ac72f83455d65e4a2b431ce6567f` |
| `data/all_paper_data_v2.csv` | github.com/kaavyas99/MSC_foldedH | commit `9378fd22`, md5 `2c7fcabe1ffbbf29a569697481ade967` |
| `sample_circuits/fd3_baseline_ckt.stim` | same repository and commit | md5 `d45e73ded90cb0cd183b1f1a6b94178b` |
| `sample_circuits/fd5_base_new.stim` | same repository and commit | md5 `430e3286a7e697531852a2c82ad0117c` |
| `LER_results_MSC_comparison.pdf` | arXiv source of 2503.18657 v1 | md5 `758d59af632c33996575603e9ba3a91c` |
| `SpacetimeVolume.pdf` | arXiv source of 2509.05232 v2 | md5 `0295eb29ac791506c5410ffd7edf8b1e` |
| `cultivation_numerics.pdf` | arXiv source of 2509.05232 v2 | md5 `e471a0a13e34d3826e0c5b2feb901d11` |

The two CSV files under `data/` are point tables extracted by `scripts/gidney_points.py` and
`scripts/chen_points.py` from the first and fifth inputs above (third-party data, see Sec. 2.2
and 2.3). The values in `gidney_points_p1e-3.csv` come from the csv of
github.com/Strilanc/magic-state-cultivation, which is distributed under the Apache License 2.0;
the values in `chen_points_p1e-3.csv` are read from a figure of Chen et al. (arXiv 2503.18657).
The upstream terms apply to these values; `LICENSE-DATA` at the repository root states the scope
of this repository's data licence. Run every script with `python -I`.

## 0. Convention (App. E.3, first paragraph)

- **Noise.** Uniform depolarizing noise, p = 1e-3.
- **Round.** A round ends with a stabilizer (or magic-check) measurement. The injection is a round of its own, as in Gidney's Fig. 15. Every round has length 1.
- **Qubits per round, N_q(rho).** Live qubits, as in Chen's `volume_calc.py::active_qubits_calc` (the convention adopted here, aimed at neutral-atom platforms).
  - A qubit counts from its reset to its measurement. Once measured, it no longer counts unless it is reset again.
  - A reset belongs to the round in which the qubit is first used. Gidney's `make_lifetime_plot.py::circuit_to_layers` opens a new round at a reset that follows two-qubit gates, and Chen's stage counts are taken after the stage's start resets.
- **Survival phi(rho).** The fraction of attempts that reach the start of round rho, with phi(1) = 1. An attempt discarded by a postselection pays only for the rounds before the discard.
- **Volume per attempt:** Vbar = sum_rho N_q(rho) phi(rho).
- **Volume per delivered state:** V_T = Vbar / phi_final, divided further by the number of states per batch.
- **Error rate.** The T-state error rate.
  - Schemes that simulate only the S surrogate (Gidney, Chen, Claes) are doubled, following Gidney's Assumption 3.1.
  - Exact-T simulations (ours, Sahay fault-distance 3) are not doubled.
  - Sahay fault-distance 5 has only a |Y>-surrogate simulation and is entered undoubled.
- **Noise-free readout.** The noise-free readout that ends a simulated circuit only scores the delivered state; in operation the state is consumed instead. It is not a round, as in Gidney's `compute_expected_injection_growth_volume`, where an MPP opens no new layer. Chen's PerfMeas term and Claes's "Escaped" cell count it, so both are removed from their entries.
- **Not counted:** the consumption step (teleportation, homomorphic CNOT, ...).

## 1. Status

| Scheme | Megaquop entry (V_T, error) | Gigaquop entry (V_T, error) | Status |
|---|---|---|---|
| This work | 215, 4.31e-7 | 2.45e3, 5.91e-10 | verified |
| Gidney et al. 2409.17595 | 6.6e3 (8.1e3 as published), 2.65e-6 | 1.03e5 (1.27e5 as published), 7.9e-10 | verified; recounted with its code |
| Chen et al. 2503.18657 | 897 (994 as published), 2.1e-6 | 7.47e3 (7.71e3 as published), 6.4e-10 | verified; PerfMeas term dropped |
| Xu et al. 2510.06159 | ~1080 (860 + 217), 5e-5 | no scheme | verified |
| Claes 2509.05232 | 654, 1.3e-6 (900 at 1e-6 in its Table 1) | 1.41e4, ~1.5e-9 (2.46e4 at 2e-9 in its Table 1) | verified; recounted from its Fig. 1, upper bounds |
| Sahay et al. 2509.05212 | 647, 9.6e-7 | 4.18e3, 1.06e-9 | verified |
| Menon et al. 2610.10731 | 215 / 431 (CCZ / T usage), 1.2e-5 | 3.1e3 / 6.2e3 (direct count), 1.6e-8 | verified |

Where a row differs from the value printed in the source ("as published"), the entry is our
recount from the source's circuits, code or figures (derivation per entry in Sec. 2); the
published value is shown for comparison.

**Multipliers quoted in Sec. V.** Each is an entry's V_T divided by ours (215.01 megaquop,
2453.4 gigaquop; Sec. 2.1), with the unrounded entries of Sec. 2:

- Megaquop: Sahay 646.8/215.01 = 3.01, Claes 654/215.01 = 3.04 and Chen 897/215.01 = 4.17
  ("3.0 to 4.2 times" on the RP2 and surface codes); Gidney 6575/215.01 = 30.6 ("31 times");
  Xu 1077/215.01 = 5.01 ("about five times"), at an error rate 5e-5/4.31e-7 = 116 times ours
  ("more than 100"); Menon 215.3/215.01 = 1.00 (CCZ usage) and 430.5/215.01 = 2.00 (T usage),
  at 1.2e-5/4.31e-7 = 28 times our error rate.
- Gigaquop: Sahay 4182/2453.4 = 1.70, Chen 7467/2453.4 = 3.04, Claes 14126/2453.4 = 5.76 and
  Gidney 102685/2453.4 = 41.9 ("1.7 to 42 times"); Menon f = 5, 3111/2453.4 = 1.27 (CCZ usage)
  and 6222/2453.4 = 2.54 (T usage), where 3111 = 2268/(2*0.45^3)/4, at an error rate
  1.6e-8/5.91e-10 = 27 times ours.

No script computes the multipliers themselves; each is one division. The denominators are
printed by `figures/gen_route1_cost.py --report` (215.01) and `figures/route2_volume.py`
(2453.4). The numerators whose scripts run without third-party inputs: Claes 654 and 14126
(`scripts/claes_volume.py`, which holds the Fig. 1 cell readings of `scripts/claes_fig1_steps.py`),
and Xu 1077 (`scripts/xu_volume.py`, which prints 1077.5). Chen 897 and 7467 need only shipped
data: the last MSC-3 and MSC-5 points of `data/chen_points_p1e-3.csv` (994 and 7708) minus 97 and 241.
The others need the third-party inputs of the table above: Gidney 6575 and 102685 are the
live/cumulative ratios printed by `scripts/gidney_live_volume.py` (Gidney repository) applied to
the published volumes 8070.6 and 127164.4 of the shipped `data/gidney_points_p1e-3.csv`; Sahay 646.8 and
4182 come from `scripts/sahay_live_rounds.py` on the Sahay circuits (Sec. 2.6). The Menon
entries have no script; their arithmetic is in Sec. 2.7.

## 2. Verified entries

### 2.1 This work

The scripts for our own numbers are in the repository's `figures/` directory, because they
also draw the paper's figures.

**Megaquop (route 1, l = 3, 6 states per batch).**

- **Stage 1.** Four rounds on 13, 14, 15 and 15 qubits:
  - injection, steps 1-15;
  - stabilizer round, steps 16-25;
  - the two halves of the double check, steps 26-33 and 34-41.

  The last two rounds include the two Z flags (qubits 15 and 16). Qubits 4 and 5 are measured in the stabilizer round and no longer count.
- **Stage-1 volume.** phi = (1, 1, 0.84840, 0.81136) and retention eta = 0.6751101347, so Vbar_1 = 13 + 14 + 15(0.84840 + 0.81136) = 51.896 and V_1 = Vbar_1/eta = 76.871.
- **Switching part.** Three noisy rounds on 84 qubits (42 data, 42 ancilla). The hard postselection comes after the first round and keeps kappa_h = 0.6498, so Vbar_2 = 84(1 + 2*kappa_h) = 193.164.
- **Operating point.** kappa = 0.507247798 (the `curves.csv` row with W = 1, confidence g_eff_aug and n_keep = 253623899), giving V_T = V_1/kappa + Vbar_2/(2l*kappa) = 151.5 + 63.5 = **215.01** and 1-F = 4.3108e-7.
- **Data.**
  - Stage-1 formal run: `data/stage1/unitary-T-zflag-compact-shots10000000000-formal-seed20261019/`. eta is the `keep_rate_raw` field of its `summary.json`.
  - Route-1 formal run: `data/route1/T/route1_T_l3_p0.001_R3_N500000000_seed20261111/`.
  - 0.84840 and 0.81136 are the survival fractions after steps 25 and 33, from a 2e6-shot stim sample of the stage-1 circuit whose seed is not recorded. `verification/circuit_level/volume/resample_arrival.py` draws a fixed-seed 2e6-shot sample of the same circuit (0.84882 and 0.81174, recorded in its `out/resample_arrival.json`) and asserts that both lie within 3 sigma of the constants.
- **Script.** `figures/gen_route1_cost.py --report` prints `V1=76.871` and `op ... V_T=215.01`.

**Gigaquop (route 2, l = 5, 10 states per batch).**

- **Stage 1.** As above, V_1 = 76.871.
- **Nine further rounds:**
  - the switching round to BC(5,7) on 211 qubits (70 data, 70 ancilla, and 71 cat qubits initialized in it);
  - the global double check on 235 qubits (its cat states are read out once, so it is one round);
  - the switching round to BC(5,13) on 348 qubits, 88 of them cat qubits still being read out;
  - six rounds on the 260 qubits of BC(5,13).
- **Survival.**
  - The first three rounds are reached by fractions 1, 0.48736 and 0.42591, sampled on the S-surrogate circuit.
  - The same sample keeps 0.055743 through the hard postselection (layers <= 3). The exact-T run measured kappa_h = 2785914089/5e10 = 0.055718, which agrees to 0.05%; this validates the surrogate's survival fractions (stated in App. E.3).
  - The last six rounds are reached by the measured kappa_h.
- **Volume per attempt.** Vbar_2 = 211 + 235*0.48736 + 348*0.42591 + 6*260*kappa_h = 560.67.
- **Operating point.** K = 10, the end of the scan, with kappa = 2709281626/5e10 = 0.054186. Then V_T = V_1/kappa + Vbar_2/(10*kappa) = 1418.7 + 1034.7 = **2453.4**, and 1-F = 5.91e-10. Hard postselection alone would give 2385.9.
- **Conventions:**
  - a round's N_q is every qubit live at any step of that round;
  - Stage-1 attempts waiting for each other are not charged;
  - the 10 noiseless reference qubits are not counted;
  - the final noiseless MPP is not a round.
- **Data.** The route-2 GPU 5e10 campaign, curated package `data/route2/` (sufficient statistics; `verify_curated.py` checks its 24 anchors).
- **Script.** `figures/route2_volume.py [shots=4e6] [seed=20261119]`, which builds its circuits from `switching/routes/route2.py`.

### 2.2 Gidney, Shutty, Jones 2409.17595 (color-code cultivation, escape to a d = 15 grafted surface code)

- **Code parameters** (`scripts/gidney_code_params.py <repo>/src`, which builds `cultiv.make_post_escape_matchable_code(dcolor, dsurface=15)`):
  - dcolor = 3: 226 data qubits, 225 independent stabilizers, k = 1, graphlike X and Z distance 15. Not listed as [[n,k,d]]: Table IV keeps d = 15.
  - dcolor = 5: 229 data qubits, 227 independent stabilizers, the code declares 1 logical, graphlike distance 15. Table IV keeps d = 15. Checked with `scripts/gidney_code_extra_logical.py`: both declared logicals commute with every stabilizer and are independent of them, stim agrees on the rank, and the centralizer has 2 dimensions beyond stabilizers + declared logical. So the code object as built has one extra unfixed qubit, a gauge qubit at the corner of the colour-code region with weight-2 operators X(4,0)X(5,1) and Z(4,2)Z(5,1); it is not a counting artifact. The distance 15 is that of the declared logical with the gauge qubit free (stim graphlike search on the code-capacity circuit). Whether the circuit measures a further stabilizer that fixes it was not checked. The paper (E.3 (ii)) lists the code by d = 15 alone, noting the irregular stabilizers (weights 2-6) and this gauge qubit.

- **Code.** `github.com/Strilanc/magic-state-cultivation`, commit `871e68ff6df2f75190b1bfd6351459d1b5a037e3`.
- **How it gets its end-point volumes.**
  - `tools/write_historical_data_csv.py` writes `assets/emulated-historical-stats.csv` (md5 `1a07ac72f83455d65e4a2b431ce6567f`).
  - Circuit: `cultiv.make_end2end_cultivation_circuit(dcolor=d1, dsurface=15, basis='Y', r_growing=d1, r_end=1, inject_style='unitary')`, with uniform depolarizing noise 1e-3.
  - Volume per attempt: `cultiv.compute_expected_injection_growth_volume(circuit, discard_rate=0)`. Each gap cut is then divided by its keep rate (`select_rep_stats`).
  - Error rates are surrogate rates times `DOUBLING_S_GIVES_T_ASSUMPTION = 2`, so they are already doubled.
- **Its count.**
  - A layer is a run of gates followed by its measurements and resets.
  - The qubits of a layer accumulate and never leave (`layer_qubits[l] |= layer_qubits[l-1]`).
  - The resets at a layer's end are charged to that layer.
  - Survival is estimated from the detector error model: per layer, it multiplies (1 - p) over the errors caught by postselected detectors.
- **Extraction.** `scripts/gidney_points.py <csv>` writes `data/gidney_points_p1e-3.csv` (md5 `ca6af8f79b9bc887029d1a52b8178149`; reproduced byte for byte). Table IV uses:
  - the last point of the d1 = 3 curve: gap 69, V = 8070.6, keep 0.2254, 2.65e-6;
  - the last point of the d1 = 5 curve: gap 116, V = 127164.4, keep 0.0051, 7.9e-10, a point resting on 4 failures.
- **Recount.** `scripts/gidney_live_volume.py <repo>/src`. It stubs the `pygltflib` and `chromobius` modules, which are not needed to build circuits or the error model.
  - Layers and survival are kept. Only N_q changes to live qubits: end-of-layer resets move to the next layer, and measured qubits leave.
  - It first reproduces Gidney's own values exactly: 1819.275 per attempt for d1 = 3 and 645.079 for d1 = 5.

| End point | Per attempt: Gidney -> live | Ratio | Table IV |
|---|---|---|---|
| d1 = 3 | 1819.275 -> 1482.222 | 0.81473 | 8071 -> **6575** (6.6e3) |
| d1 = 5 | 645.079 -> 520.900 | 0.80750 | 127164 -> **102685** (1.03e5) |

- **Rounds left out (kept as published).** The error and discard statistics (csv metadata r1 = d1, r2 = 5) come from circuits with r_end = 5, while `write_historical_data_csv.py` (lines 835, 872-875) evaluates the volume on the r_end = 1 circuit. After the escape `_escape_stage.py` runs r_growing + 2 + r_end rounds on the grown code: 10 (d1 = 3) and 12 (d1 = 5) in the simulated circuits, 6 and 8 in the volume circuits. Table IV keeps his convention and App. E.3 (ii) states that four closing rounds are left out. `gidney_live_volume.py` takes an optional r_end argument (default 1) for a recount with all rounds.
- **Where the difference comes from.** Almost all of it is the round assigned to the reset at the growth step, not the removal of measured qubits.
  - d1 = 3: layer 5, the reset of 447 added surface-code qubits, gives 326.9 of the 337.1 difference (97%).
  - d1 = 5: layers 3, 5 and 11 give 112.6 of 124.2 (91%).
  - Leaving the resets in their own layer, d1 = 3 would only drop to 8026.
  - App. E.3 item (ii) states this.

### 2.3 Chen et al. 2503.18657 (MSC on RP2 codes)

- **Code.** `github.com/Zihan-Chen-PhMA/Cultiv_T_RP2`, commit `77ad9b3dcc858ff9a5b92e80eca33d191aa16b3d`; the volumes are in `volume_calc.py`.
- **Its count.**
  - Stages are listed by hand.
  - `active_qubits_calc` adds qubits at R/RX and removes them at M/MX/MPP. A stage's count is taken after its start resets.
  - Round lengths are 0.5 for MorphTo, 1.5 for MorphBack&Grow, and 1 otherwise.
  - Survival is taken at round start, and the sum is divided by the final survival.
  - The end-to-end version adds a final term, final survival x last-round qubits (PerfMeas); the ungrown version does not.
- **Relation to ours.** The qubit count is the rule adopted in Sec. 0. The end-to-end final term (PerfMeas: `stages[-2].active_qubits * final_survival_rate`, `volume_calc.py` lines 129-130) counts the noise-free logical readout as one more round of the last stage; we drop it, which subtracts the last-stage qubit count from V_T. Counted from its circuits (`circuit_garage/rp_3_sc_7_end2end_4_full_rds.stim`, `rp_3_rp_5_sc_11_end2end_6_full_rds.stim`, own parser: live qubits after the last round's resets), the last stage holds 97 (distance-7 rotated surface code) and 241 (distance 11). Its plotted volumes come from this function (`mega_plots.py` lines 415, 445). The escaped rounds themselves (3 at d = 7, 5 at d = 11) are kept. The 0.5/1.5 round lengths of its morphing rounds are left as published.
- **Error rate.** Its figure gives undoubled surrogate rates, and we double them. The scale is confirmed by the Gidney points in the same figure: at the 24 volumes that match a row of `data/gidney_points_p1e-3.csv`, the csv value is 2.003-2.017 times the figure value, i.e. half to within 1% (the precision of reading the figure).
- **Extraction.** `scripts/chen_points.py <pdf>` reads the vector paths of `LER_results_MSC_comparison.pdf` from its arXiv source (md5 `758d59af632c33996575603e9ba3a91c`). It writes `data/chen_points_p1e-3.csv` (md5 `defaed9705ee68e72cb31d6cf939ddb3`; reproduced byte for byte).
  - Megaquop: the last MSC-3 point, 994 at 1.060e-6, doubled to 2.1e-6; minus 97 gives **897**.
  - Gigaquop: the last MSC-5 point, 7708 at 3.222e-10, doubled to 6.4e-10; minus 241 gives **7467** (7.47e3).

### 2.4 Xu et al. 2510.06159 (batched: color codes, thin surface codes, merged into a BB code)

- **Source.** The last paragraph of its Sec. S5 ("Code merging") and its Table II. No public code was located; the numbers depend only on the formulas in the paper.
- **Its count** (reproduced by `scripts/xu_volume.py`):
  - W = N_CSBB*T/6, where N_CSBB = 648 is the data plus ancilla qubits of the merged [[324,6,7]] code in every code cycle.
  - The merged code runs t_m = 5 cycles. The first two (tau_X = 2) are postselected, each passing with eta = eta_Z*eta_X = 0.65.
  - A nontrivial syndrome restarts the attempt, so passing the first two cycles takes t_0 = (1+eta)/eta^2 = 3.905 cycles on average.
  - A final soft-information postselection keeps eta_X^s * eta_Z^s = 0.94 x 0.89, giving T = (t_0 + t_m - 2)/(eta_X^s*eta_Z^s) = 8.254.
  - The paper rounds T ~ 8 and states W ~ 860 qubit*cycles per kept |T>, with 6 states per batch.
- **Relation to ours.**
  - A code cycle is one round of stabilizer extraction.
  - Its ancillas are reset and measured every cycle, so the live count is also 648 per round.
  - Failed cycles are charged in full and the total is divided by the retention, as in our convention.
  - So 860 enters unconverted.
- **Differences.**
  1. *Input cultivation.* It takes the input color-code |T> states to be perfect and leaves out their cost. We add it: the overall success rate is 0.65^2 * 0.94 * 0.89 = 0.354, so each delivered state consumes 2.83 inputs. At V_1 = 76.871 this adds 217, for V_T ~ **1077** (Table IV: ~1080).
  2. *Cycle 0.* The cycle in which the color and surface codes merge, before the BB code joins and with fewer qubits, is not counted. This favors it, the effect is small, and we do not add it.
  3. *Rounding.* Its formula unrounded gives W = 891. We keep the published 860, a 3.6% difference.
- **Error rate.** 5e-5 is the sum p_L^Z + p_L^X + p_TL = 1.6e-5 + 2.9e-5 + 8e-6 of its Table II, for states held in [[324,6,7]].

### 2.5 Claes 2509.05232 (cultivation on the surface code with two-qubit gates only)

- **Source.** arXiv v2 source: Table I, Fig. 1 (`SpacetimeVolume.pdf`), Fig. 2 (`cultivation_numerics.pdf`); paper text lines 66, 116 of `CultivationWriteup.tex`. No code or data are published (no availability statement; GitHub and Zenodo searches empty).
- **Its count.** Volume = integral of (qubits activated) x (fraction surviving) over equal-width cells, divided by the overall success rate (Fig. 1 caption, "somewhat arbitrary"; line 116, cycle division "fairly arbitrary").
  - The qubit curve only grows (activated so far), so measured qubits keep counting.
  - The last cell, "Escaped", counts the full escaped code once more at the final survival.
  - Its error rates are already doubled (Table I caption, Fig. 2 caption, line 112).
- **Recount** (`scripts/claes_fig1_steps.py <SpacetimeVolume.pdf>` reads the cells; `scripts/claes_volume.py` does the sum; `scripts/claes_fig2_stars.py <cultivation_numerics.pdf>` reads the operating points):
  - The "Half-stabilize + Deform" cell has no measurement (a half round of syndrome extraction and the deformation CXSWAP circuit; text lines 65, 169-178; survival equal before and after), so it joins the following "Check T" round.
  - The "Escaped" cell is dropped (noise-free readout, Sec. 0). The rounds on the escaped code are kept: three d = 7 rounds on 94 qubits (d = 3), three d = 11 rounds on 236 (d = 5).
  - Qubits stay cumulative (no circuits to count live qubits), so the entries are upper bounds.
  - Operating points: those marked in its Fig. 2.

| | Cells (qubits x survival) | Vbar | Retention | V_T | Error |
|---|---|---|---|---|---|
| d = 3 | 9*1 + 17*1 + 26*0.8878 + 26*0.8072 + 26*0.6534 + 3*94*0.487 | 224.39 | 0.343 | **654** | 1.34e-6 |
| d = 5 | 9 + 17 + 26*0.8856 + 26*0.8044 + 40*0.6505 + 55*0.4848 + 76*0.3717 + 76*0.2799 + 76*0.0884 + 3*236*0.0267 | 197.77 | 0.0140 | **1.41e4** | ~1.5e-9 |

- **Second reading of the same PDFs:** the cells and survival fractions were also read off the figures a second time, separately from the scripts, and agree with them to the third digit. That reading gives Vbar = 215.4 (d = 3) and 188.7 (d = 5) because it merges the measurement-free encoding step into the first stabilizer round; under our convention the injection is a round of its own (Sec. 0, as in Gidney Fig. 15), which adds 9 and gives our 224.4 / 197.8. Its V_T at the marked points: 628 and 1.35e4 (ours 654 and 1.41e4, difference 9/r). The same reading notes: no code or data (v1, v2 only); error rates already doubled (TeX L101, L109, L112); the d = 5 table volume uses retention 0.010 while its error rate is the Fig. 2 marker at 0.0140. An empirical rule reproduces all three Table 1 volumes to < 1 %: sum(cells before "escaped") / r + 2*N_final with r = 1 - rounded discard (903 / 4430 / 24595 vs 900 / 4400 / 24600), i.e. the escaped step charged with survival 1 and width 2. This is a guess; the paper does not state it. The Fig. 1 qubit fractions give N_final = 94 / 236 rather than 2d^2 - 1 = 97 / 241 (effect < 1 %).
- **Notes.** With its own definition the cells give 809 for d = 3 (its table: 900, an 11% gap of unknown origin) and 24363 for d = 5 at the Fig. 1 retention 0.0100 (its table: 24600). Its d = 5 table row mixes points: the error rate is that of the Fig. 2 marker (retention 0.014), the volume that of retention 0.010, where the curve reads about 8.4e-10 on few failures.

### 2.6 Sahay et al. 2509.05212 (fold-transversal cultivation on the surface code)

- **Data and circuits.** `github.com/kaavyas99/MSC_foldedH` at commit `9378fd22`: `data/all_paper_data_v2.csv` (md5 2c7fcabe1ffbbf29a569697481ade967), `sample_circuits/fd3_baseline_ckt.stim` (d45e73ded90cb0cd183b1f1a6b94178b), `sample_circuits/fd5_base_new.stim` (430e3286a7e697531852a2c82ad0117c). Its scripts were read, not run.
- **Live-qubit rounds.** `scripts/sahay_live_rounds.py <circuit.stim> [shots] [seed] [grouping] [retention] [chunk]` cuts the circuit after every measurement instruction, counts live qubits per segment (reset -> first use -> measurement; idle live qubits count), and samples survival under hard postselection (detectors without a 4th coordinate or with coordinate 1). The sample depends on the seed and on `chunk` (shots per sampler call, default 500000), so the commands below fix both (the second uses the default chunk, 500000). The numbers below were reproduced with these commands, run from this directory (stim 1.16.0):

  ```bash
  python -I scripts/sahay_live_rounds.py <MSC_foldedH>/sample_circuits/fd3_baseline_ckt.stim 2e6 20261119 "1|2|3|4|5|6|7|8" 0.40304 1e6
  python -I scripts/sahay_live_rounds.py <MSC_foldedH>/sample_circuits/fd5_base_new.stim 4e6 20261119 "1|2|3|4|5|6|7+8|9+10|11|12|13" 0.10104
  ```
- **Fault distance 3** (megaquop): row `Tcirqhandoff-hookinj-g3-3ps1_stabe7x3`, gap >= 63: retention 0.40304, LER 9.627e-7 (319 errors), exact T, not doubled.
  - `fd3_baseline_ckt.stim` is the Y-surrogate baseline of the same structure for the first eight segments (the T row's checks use 4 CCZ per check; read in `handoff_run_3err.py`); its hard-postselection survival 0.630 matches the T row's 0.62935 (hookinj injection).
  - Live counts 17, 17, 16, 16, 25, 97, 97, 97 - equal to the hand-filled values (round 4 touches 12 in the Y circuit, but 4 idle data qubits are live). The final noise-free round is not counted.
  - phi = 1, 0.94722, 0.83118, 0.76949, 0.74133, 0.63039 (2e6 shots, seed 20261119, chunk 1e6; first command above): Vbar = 260.69, V_T = 646.8. Table: **647** (the paper lists these fractions and the per-round sum, so it uses this sample; `scripts/sahay_volume.py` is a separate 2e6-shot sample, 260.5 / 646).
- **Fault distance 5** (gigaquop): row `e2e-Y-hookinj-220-stabe13x3-1003newcycheck`, gap >= 118: retention 0.10104, LER 1.060e-9 (117 errors), |Y> surrogate, not doubled. `fd5_base_new.stim` is this row's circuit (hard-postselection survival 0.26730 vs 0.26726).
  - Segments 7/8 and 9/10 are split only by the measurement of the GHZ flag qubit 77, which is neither a stabilizer nor a magic-check measurement, so each pair is one round: 11 rounds.
  - Live counts 17, 17, 16, 16, 49, 49, 47, 47, 337, 337, 337 (the merged rounds take the union, 47); the final noise-free round is not counted.
  - phi (4e6 shots, seed 20261119, default chunk 5e5; second command above) 1, 0.94720, 0.83077, 0.76919, 0.74115, 0.51374, 0.37590, 0.30687, 0.26730 x3: Vbar = **422.5**, V_T = 422.5/0.10104 = **4.18e3**.
  - If the flag measurements did end rounds: 13 rounds, Vbar = 453.4, V_T = 4.49e3.

### 2.7 Menon et al. 2610.10731 (single-shot CCZ factory on tricycle/quadcycle codes)

- **Source.** arXiv 2610.10731, paper and supplementary information. No code used.
- **The 432 qubits** (SI Sec. XI Table 2 peak counts 162 + 270; SI Sec. XIV layout): each tricycle block 27 data + 27 Z-check ancillas ("the X checks are dropped entirely"); each quadcycle block 54 data + 36 X-check ancillas (its 108 Z-check atoms wait off-array and join only in the last stage, outside the factory). 432 = 3*54 + 3*90.
- **Rounds** (f = 3):
  1. Single-shot preparation of the tricycle and quadcycle blocks, one stabilizer measurement each, in parallel: 432 live.
  2. Fan-out, transversal CCZ, homomorphic CNOT, closed by the transversal X measurement of the tricycle blocks. The quadcycle X-check ancillas were measured in round 1 and are not reused (the factory measures only "the X checks for the quadcycle code and the Z checks for the tricycle codes"); the fan-out reuses the Z-check ancillas (Methods: "the ancilla patch reuses the qubits that served as Z-syndrome ancillae"). Live: 3*(27 + 27) + 3*54 = **324**.
- **Acceptance.** 0.76^3 = 0.439 for the whole factory, postselected once at the end ("every run with a nontrivial detector outcome is rejected"; Methods: "cube of the single-block acceptance fractions"), so both rounds are charged in full. Check: its SI Table 2 rows 972 + 1890 + 243 + 162 + 243 + 324 = 3834 qubit*layers per attempt; 3834/(2*0.76^3) = 4367, which rounds to 4.4e3 against its Table 1 4.3e3. Matching 4.3e3 needs alpha^3 in [0.4407, 0.4511], i.e. alpha = 0.761-0.767, within the reading "76%" of its Fig. 1(c); the f = 3 entry (215 / 431) therefore carries about +/-1% from this reading.
- **f = 3 result.** Vbar = 432 + 324 = 756, per CCZ state 756/(2*0.438976) = 861.1, per |T>-equivalent state **215.3** (CCZ usage, /4) and **430.5** (T usage, /2).
- **f = 5, direct count.** Its f = 5 factory pairs [[81,3,5]] tricycle with [[162,6,14]] quadcycle blocks (code table), n_G = 27 against 9 for f = 3. The reference states that volumes scale with the code size at fixed depth, so per attempt 3 x 756 = 2268 qubit*rounds. Its Fig. 1(c) top axis gives the per-pair acceptance 76 / 68 / 45 % (p_CCZ = p) and 74 / 66 / 42 % (p_CCZ = 2p) for f = 3 / 4 / 5. Per CCZ state 2268/(2*0.45^3) = 12444, per |T>-equivalent state **3.1e3** (CCZ) and **6.2e3** (T).
  - Consistency with its Table 1: only the p_CCZ = p series reproduces its volumes. With the 12-layer exception applied to the 36 X-check ancillas of each quadcycle block (+216 qubit*layers, 4050 per f = 3-sized attempt): f = 4 4050*(4/3)/(2*0.68^3) = 8587 (table 8.6e3), f = 5 4050*3/(2*0.45^3) = 66667 (table 6.7e4). Scaling the whole 1890 preparation row by 12/10 (4212) gives 8930 and 69333, which do not match, so that conversion is not used.
  - Its Methods state p_CCZ = 2p for Table 1, which contradicts the volumes; App. E.3 says so.
  - Layer accounting re-verified (f = 3 / 4 / 5, per CCZ state, against its Table 1 4.3e3 / 8.6e3 / 6.7e4):
    - p series, +216 on the X-check ancillas for f = 4, 5 (none for f = 3, whose [[54,6,6]] has weight 6): 4367 / 8587 / 66667, all three match within the acceptance reading;
    - p series, whole 1890 row x 12/10: 8930 / 69333 for f = 4 / 5, both off;
    - p series, data and ancilla idle in the two extra layers (+540): 9274 / 72000, off;
    - 2p series (acceptance 74 / 66 / 42 %), any reading: f = 3 >= 4731, f = 4 >= 8891, f = 5 >= 77624, all off.
  - f = 5 per-round live counts (1296, 972) are scaled from the f = 3 layout, not counted from an f = 5 layout, which it does not give; App. E.3 says so.
- **Note.** Under CCZ usage its f = 3 volume (215.3) equals ours (215.0); its entries also stop at the |det> state and leave out extraction (App. E.3, two omissions; the CZ gates left by the extraction are consumption-time Clifford corrections, uncounted for every entry).

## Files

- `scripts/` - the reproduction scripts of Sec. 2. Ten of the twelve take third-party inputs (not vendored) as arguments and print a usage line when run without them; `claes_volume.py` and `xu_volume.py` take no arguments (the values they read from the papers are written into the scripts).
- `data/` - the extracted point tables (`gidney_points_p1e-3.csv`, `chen_points_p1e-3.csv`), reproduced byte for byte by the extraction scripts.
