# Stage-1 (Steane-code cultivation) formal runs

The two 10^10-shot formal batches of the first cultivation stage that the paper quotes
(Sec. III A and App. D.4, E.3, E.4, E.7): the |T> batch that feeds route 1 (uniform T) and route 2, and the
|Y> batch that feeds the |Y> variant of route 1. Each directory holds the four reader-facing
files of the run; the per-chunk logs and timing traces of these runs are not deposited.

| Run | Check variant | Seed | Shots | keep_rate_raw (eta) | kept_err (p_init) |
|---|---|---|---|---|---|
| `unitary-T-zflag-compact-shots10000000000-formal-seed20261019/` | zflag | 20261019 | 10,000,000,000 | 0.6751101347 | 3.3564894e-7 |
| `Y/unitary-Y-double-compact-shots10000000000-formal-seed20261024/` | double | 20261024 | 10,000,000,000 | 0.7251812706 | 1.4093028e-7 |

Further headline numbers (fields of `summary.json`):

- T batch: passed = 6,751,101,347 kept states; attempts per kept state = 1.4812398;
  logical errors = 2266; kept_err Wilson 95% = [3.2211e-7, 3.4976e-7].
- Y batch: passed = 7,251,812,706; attempts = 1.3789656; logical errors = 1022;
  kept_err Wilson 95% = [1.3255e-7, 1.4984e-7].

## What the files are

- `manifest.json` — run configuration and identity: parameters (style, mode, p = 1e-3 uniform
  noise, check variant, compact schedule, chunked sampling), the circuit size (`circuit_info`:
  17 qubits, 41 steps and 22 detectors for |T>; 15 qubits, 37 steps and 20 detectors for |Y>),
  the sha256 of all three circuit artifacts, the sha256 of every source file that produced
  the run, and the runtime environment. The `circuits` hashes pin the exact bytes of the shipped circuits. The
  source-file hashes are those of the files at the time of the run: in the shipped
  `steane_code_cultivation` module, 16 of the 59 recorded files differ from them (9 top-level
  modules and 7 files under `_vendor/`). Eleven of them differ only in comments, docstrings
  and string literals; `run_formal.py`, `injection_circuit.py`, `circuit_schedule.py`,
  `exact_t_mode.py` and `noise_audit.py` also have code changes (argument checks of the noise
  model and target, timing fields and, against the |T> run, the |Y> mode). The regenerated
  circuits are compared with the shipped ones through their sha256 (see below).
- `cult_noiseless.stim` — the noiseless cultivation circuit (detector/observable structure;
  used for the ideal readout reference).
- `cult_input.clifft.txt` — the full noisy circuit the sampler runs (injection, cultivation and
  readout with all noise channels) in the Clifft text format; in the |T> run it carries the
  T and T_DAG gates. In the |Y> run it is byte-identical to `cult_noisy.stim`
  (equal sha256 in `manifest.json`).
- `summary.json` — the counters: shots, discards, passed, keep_rate_raw = passed/shots,
  attempts_raw = 1/keep_rate_raw, logical_errors, kept_err (with Wilson 95% bounds), plus the
  same circuit hashes. The field semantics are documented in the `semantics` entry of
  `manifest.json`; in the |Y> run, both files also carry a `mode_semantics` entry. The
  shipped `summary.json` differs from the run's own file only in translated
  description strings (the thread note of `batch_policy` in both runs and, in the |Y> run,
  `mode_semantics`); every number is unchanged.

In the |T> run the noisy circuit `cult_noisy.stim` (hash pinned in
`manifest.json`/`summary.json`) is not shipped: `../../steane_code_cultivation/run_formal.py`
regenerates it and records its sha256 in the new run's manifest. In the |Y> run its bytes are
those of the shipped `cult_input.clifft.txt`.

## How the runs were produced and how to recompute

The runs were produced by the `steane_code_cultivation` module's formal entry point
(`run_formal.py`) with the parameters recorded in `manifest.json`: 100 chunks of 100,000,000
shots, chunk seeds derived as `SeedSequence(entropy=seed, spawn_key=(i,))` (formula in
`seed_derivation`), full-detector postselection, and the observable readout against the
noiseless reference. Recompute with the same seed in the shipped module:

```
python -m steane_code_cultivation.run_formal --style unitary --mode T \
    --check zflag --schedule compact --p 0.001 --noise uniform \
    --shots 10000000000 --chunk 100000000 --seed 20261019
```

(the |Y> batch: `--mode Y --check double ... --seed 20261024`). With the same package versions
(pinned in `requirements/`), the regenerated circuits match the shipped `cult_noiseless.stim` /
`cult_input.clifft.txt` byte-for-byte; compare the circuit sha256 values in the new run's
manifest with the shipped ones. The module's test suite pins sha256 values of the default |T> and
|Y> circuit texts (`tests/test_y_mode.py`, `tests/test_formal_circuit.py`), checks the chunk-seed
derivation, and checks on a small fixed-seed run that the summary counters equal an
independent per-chunk recomputation and do not depend on the thread count
(`tests/test_run_formal.py`).
