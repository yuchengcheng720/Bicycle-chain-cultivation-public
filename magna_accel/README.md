# magna_accel — fast exact evaluation for true-T circuits (patched magna + magna_fast)

**Purpose.** Exhaustive missed-fault enumeration, combination search, and stratified sampling on circuits that
contain non-Clifford (true T) gates all go through the fast path in this directory. The engine is [magna](https://github.com/itpyi/magna) (upstream pinned commit `5684747`) with a batched
native entry patched in, plus the `magna_fast.py` layer on top of it. This combination is the standard tool for
true-T enumeration and sampling: an S surrogate cannot see the fault-distance demotion that Gidney-style double
checks suffer under a true T layer.

The patch chain, build scripts, shipped wheels, and all product hashes are documented at
[`vendor/magna/PROVENANCE.md`](../vendor/magna/PROVENANCE.md) (repository root).

## Install

```bash
# magna declares no dependencies; --no-deps leaves numpy etc. untouched
python -m pip install --no-deps --force-reinstall \
    vendor/magna/wheels/magna_quantum-0.1.0+bc.selmany1-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl
```

The wheels are built with portable flags (x86-64 baseline, `-O3 -flto`, GCC 14), measured 1-6% faster than a
`-march=native` LTO build (see "Wheel build method" in the PROVENANCE). CPython 3.13 only; Linux x86-64 with
glibc 2.28+ or Windows x86-64 — the cp313 win_amd64 wheel is in `vendor/magna/wheels/`. Where the wheel cannot
install (glibc < 2.28), build the native core in place instead of installing into the venv:

```bash
bash vendor/magna/build_native.sh -p <python> <dir>   # defaults to -march=native -flto
# in your script: mf.use_variant("<dir>") before the first use of magna
```

On Windows, `magna_fast` needs no separately built native core, but `exhaustive_w2_vec` runs with `workers=1`
only (its multiprocess path uses fork); `build_native.sh` is Linux-only.

## The three modules

- **`magna_fast.py`** — the fast-call layer over magna: compile a `.magna` circuit once, keep a table of all
  single faults (noise categories x alternatives), evaluate arbitrary combinations of them exactly through the
  native batch entry, and deduplicate combinations by Pauli-frame equivalence class (three speedup layers,
  detailed in the module docstring). Also contains the vectorized weight-2/weight-3 enumeration over
  equivalence classes, the vectorized `FaultSampler` and `hunt` (scaled importance sampling with stratified
  A_k / E_k outputs).
- **`gate.py`** — the brute gate: cross-checks equivalence-class dedup (`exhaustive_w2_vec` / `exhaustive_w2`)
  against direct per-pair evaluation (`brute_w2`) over the full weight-1/weight-2 set, optionally against a
  reference result JSON. Importable (`run_gate(fc, ref=...)`) or as a CLI
  (`python gate.py --magna X.magna --nobs N --out g.json`; exit code 0 = PASS).
- **`to_magna.py`** — circuit text conversion: stim/clifft text to `.magna` text (next section).

## Where circuit texts come from (to_magna)

`to_magna.to_magna(text, post="all", drop_e=False)`: all other lines pass through unchanged (magna's syntax is
close to stim); only three things are done — `TPP/TPP_DAG/SPP/SPP_DAG Z...Z` lines are rewritten onto a parity
ancilla as `T/T_DAG/S/S_DAG` (all-Z products only), a `POSTSELECT det[...]` line is appended at the end (default:
all detectors; magna's DETECTOR is the raw parity, which must be verified to be all 0 at p=0 before it can be
postselected directly), and the `E(` lines can optionally be dropped (keeping only the p sector).
`convert(text, post_dets)` is the original interface; its output is byte-identical. REPEAT blocks are not
handled.

- `steane_code_cultivation` (stage-1 d=3 check):
  `t = exact_t_mode.to_t_mode_text(str(injection_circuit.make_noisy_circuit(make_cultivation_circuit(inject_style=..., check=...), p=..., noise=...)))`,
  then `to_magna(t)` (`tests/test_to_magna.py` rebuilds the double circuit this way and checks the md5).
- `switching` (route 2): `build_route2(..., version="clifft").circuit` is text that already writes T/T_DAG; for
  the p sector use `to_magna(text, drop_e=True)` (the "base" circuit); to postselect a subset, pass
  `post=[...]` (e.g. indices from `postselect_mask`).
- Both modules are called read-only from here; this directory never modifies them.

## API quick reference (`import magna_fast as mf`, with `magna_accel` on `sys.path`)

```python
fc = mf.FastCircuit("X.magna", nobs=6)          # compile once; singles table = all noise categories x alternatives (fc.n, fc.cat, fc.prob, fc.pcat)
acc, err = fc.evaluate(index_matrix)            # int64 matrix (-1 padded) or variable-length lists -> exact
                                                # "accepted" / "accepted and wrong" float64 arrays
fk = mf.FrameKeys(fc)                           # Pauli-frame equivalence keys (ell=5 takes about 8 s); unknown instructions raise
v = mf.exhaustive_w2_vec(fc, fk, measures, workers=1)   # full exact weight 2 (measure row 0 must be all ones), one call per class pair
r = mf.exhaustive_w2(fc, fk)                    # weight 2 (same-row merging + memoization, small circuits)
I, J, acc, err = mf.brute_w2(fc)                # direct per-pair evaluation (gate reference)
tc = mf.TripleCounter(mf.ClassTable(fc, fk, measures)); mf.w3_rows(fc, tc, ab_pairs)   # weight 3 (dense, small circuits)
mat, k, logL = mf.FaultSampler(fc, scale).draw(rng, b)   # vectorized fault drawing
h = mf.hunt(fc, scale, shots, seed)             # scaled importance sampling, stratified outputs
mf.magna_info(); mf.batch_available(); mf.require_batch(); mf.use_variant(path)
```

- Importing this module is the fast path: when `FastCircuit` cannot detect the native batch entry
  `_native.sample_selected_many` it raises `MagnaBatchUnavailable` by default (with install instructions); only
  an explicit `allow_slow=True` falls back to per-combo native calls (2-3x slower) with a `RuntimeWarning`.
- The fallback and diagnostics helpers (`allow_slow`, `MagnaBatchUnavailable`, `magna_info`, `batch_available`,
  `require_batch`) exist so that no caller needs to touch the variant machinery: scripts import this directory
  directly instead of pointing `use_variant` at a separately built variant.

## Usage rules

1. **Run a new circuit through the brute gate before using frame-equivalence-class dedup on it for the first
   time** (`gate.py`: weight-2 per-pair identity). The frame propagation rules (drop Z after M, drop X after MX,
   R/RX zero the frame, feed-forward multiplies the controlled Pauli when the record is flipped) have been
   verified bitwise over all pairs of the double and zflag first-stage circuits only.
2. **Weight-3 dedup has only been spot checked** (random member triples bitwise identical to the class
   representatives; the counting identities were verified in full); do targeted spot checks before reporting
   weight-3 numbers.
3. **ell=5 weight 3 cannot use `TripleCounter`**: it is a dense m x K x K array, and K = 24109 is about 9 GB —
   it does not fit; a streaming/sparse algorithm would be needed (not implemented).
4. Compile one `FastCircuit` per process and do not share it across threads; parallelism is multiprocess only
   (`exhaustive_w2_vec(workers=...)` uses fork, each child compiles its own copy).
5. Reported numbers use p = 1e-3.

## Tests

```bash
python -m pytest magna_accel/tests -q [--run-slow]    # from the repository root
```

19 items (1 marked `slow`, skipped by default): brute gate 1 (double: reproduces 96 malignant pairs /
2.5461303839809965e-07 mass / 2 975 653 pairs bitwise identical), gate 2 (zflag, slow), batch entry = per-combo
calls, missing batch entry raises and `allow_slow` falls back, `use_variant` guards, `to_magna` byte-exactness
and the live rebuild from `steane_code_cultivation`, frame keys / weight-3 counting and spot checks,
`FaultSampler` / `hunt`. Without the slow item the suite takes roughly 13 s; with `--run-slow` roughly 30 s. The
tests never read or write any `results/`; temporary `.magna` files go only to pytest's `tmp_path`.

## Platform acceptance (Windows build)

The Windows native core (cross-compiled win_amd64 wheel, see the PROVENANCE) is validated by running the same
acceptance script on both platforms; run it before route-2 batches of the `switching/` route-2 CPU path
(magna true-T sampling with external controllers) on Windows. The paper's route-2 numbers come from
`route2production_gpu/`, which loads its own patched magna core. PowerShell, from the repository root:

```powershell
python -X utf8 magna_accel\tests\platform_acceptance.py `
    --out acc_magna_win.json [--make-route2 <empty dir>]
# the last line must read ACCEPTANCE PASS; bring acc_magna_win.json back and reconcile:
#   python magna_accel/tests/platform_acceptance.py --compare <linux.json> acc_magna_win.json
```

Blocking items (details in the script docstring): environment/version/native sha256, the external-controller
smoke checks, the exact-quantity gate with a cross-platform fingerprint, same-seed parsing and sampling, and
(when given) the route-2 smoke runs; the Linux reference values are baked into the script (`LINUX_REF`).
