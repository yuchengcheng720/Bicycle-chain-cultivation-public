# Efficient and Addressable Magic State Cultivation on High-Rate Codes

Code, data summaries and machine checks for reproducing the results of the paper
*Efficient and Addressable Magic State Cultivation on High-Rate Codes*
([arXiv:2612.05984](https://arxiv.org/abs/2612.05984)).

## Overview

The paper prepares magic states on bicycle chain codes BC(l, m), a self-dual family
of bivariate bicycle codes. A magic state is injected into the Steane code (the d=3
color code; BC(1,7) is two copies of it) and cultivated by one stabilizer round and a
double check with full postselection (*stage 1*). 2l such blocks are then switched,
one per ring, into BC(l, 7) (l = 3 for route 1, l = 5 for route 2) and either kept
there for two further stabilizer rounds postselected on the soft output (*route 1*,
the paper's megaquop route) or, after a global double check on BC(5,7), switched a second time into BC(5,13) (*route 2*, the paper's gigaquop route).
Route 2 is sampled by a GPU production chain in three passes: exact true-T sampling
with hard postselection, a Relay-BP + soft-output OSD decode of the kept shots, and a
replay of each kept shot that applies the decoded correction before readout.

The repository contains the code and curated data behind every simulated
number quoted in the paper (listed in `data/SUMMARY.csv`); sampling is
fixed-seed:

- the sampling modules of both stages and both routes (CPU and GPU);
- the machine checks behind the appendices, at code level and circuit level;
- the data summaries of all formal runs (raw data of the two routes: Zenodo, 17.6 GB);
- the figure and cost-report generators, and the comparison-scheme overhead
  reproduction (Table IV, Fig. 6).

## Repository layout

```
README.md  TESTING.md  LICENSE  LICENSE-DATA  CITATION.cff  THIRD_PARTY_LICENSES/  pytest.ini
requirements/                           CPU reproduction stacks (see README there)
vendor/{ldpc,relay_bp_bc,magna}/        patched third-party sources, build scripts and ready-built
                                        wheels (Linux for all three; Windows for relay_bp_bc and magna)
bc_algebra/                             BC(l, m) check matrices and GF(2) helpers
steane_code_cultivation/                stage 1: Steane-code injection and cultivation
switching/                              switching stage: circuits, checks, route-1 production entry
decoder_soft_output_filter/             Relay-BP soft-output decoder (forced gap + sector BP-OSD)
magna_accel/                            exact-T evaluation on true-T circuits (patched magna)
route2production_gpu/                   route-2 GPU production chain (+ its requirements/, docs/)
verification/{code_level,circuit_level,circuit_figures}/
                                        machine checks behind the appendices and circuit figures
figures/                                data-figure and cost-report generators
data/{stage1,route1,route2}/            data summaries of all formal runs (+ SUMMARY.csv, ZENODO.md)
overhead_comparison/                    how each compared scheme's Table IV / Fig. 6 entry is obtained
tests/                                  repository-level pytest entry (algebra, vendor integrity)
tools/run_checks.py                     all-suite CPU test runner
```

### What is in the release

The repository ships the code, the curated sufficient statistics and the machine
checks. It does not ship the paper source or PDF, the 17.6 GB of raw route-1 and route-2 data
(deposited in Zenodo), a prebuilt production magna core (built from the patches
under `vendor/magna/`), or the local plotting and QA tooling used while preparing
the paper. The reproduction table marks the one GPU-only spot check.

## Requirements

Linux x86-64 (any CPU reproduction) with CPython **3.13**. Windows x86-64 is
supported for the CPU reproduction stack (`requirements/cpu-windows.txt`):
remaining POSIX-only helpers are marked and skipped there, and the decoder's
Linux-pinned wheel-identity and bitwise corpus/fuzz/edge tests are marked as
expected failures (xfail) there, because the PyPI MSVC `ldpc` build differs from
the Linux build bit for bit
(`decoder_soft_output_filter/tests/platform_acceptance.py` is the decoder's
platform check for Windows). See `TESTING.md` for Windows setup and expected suite counts.

- **CPU stack**: `pip install -r requirements/cpu.txt`, then the three vendored
  wheels with `--no-deps`; exact commands are at the top of each file and in
  `vendor/README.md`. The vendored wheel/patch hashes are checked by
  `tests/test_vendor_integrity.py`.
- **GPU stack** (route-2 reproduction chain only): one CUDA GPU of compute
  capability 8.x (Ampere/Ada; the native extensions are compiled for sm_80 only,
  newer architectures need `KERNEL_ARCH` in `route2production_gpu/config/driver.py`
  changed, which changes `package_code_sha`), CUDA toolkit with `nvcc` 12.6, the
  CPU stack above in the same environment, then
  the three-step install in
  `route2production_gpu/requirements/`: `torch` first, then `gpu.txt`, then
  `gpu-triton.txt` with `--no-deps` last; see `route2production_gpu/docs/RUN.md`. On
  cards with 8 GB or less VRAM set `R2P_LOW_VRAM=1` and `R2P_NO_CUDA_GRAPHS=1`;
  they only insert cache-clearing calls and replace CUDA-graph replay by
  per-call launches, and do not change any algorithmic value.
- The route-2 native extensions (two CUDA kernels) build in-package on first
  use; the patched magna core is placed under
  `route2production_gpu/sampler/_build/core/` once (patch chain and build
  recipe: `vendor/magna/PROVENANCE.md`).

## Quick test

From the repository root, with the CPU stack installed:

```bash
python -m pytest -q                 # repository-level entry (tests/: 11 checks, seconds)
python tools/run_checks.py --quick  # root checks + 24 data anchors
python tools/run_checks.py          # all CPU module suites (tens of minutes)
```

Each module also carries its own suite, e.g.
`python -m pytest switching/tests -q`,
`python -m pytest verification/code_level/tests -q`,
`python -m pytest route2production_gpu/tests route2production_gpu/campaign/tests -q`.
`TESTING.md` lists every suite, its command, observed runtime and expected
pass/skip counts. Markers `slow` and `gpu` select the heavier checks;
`posix_only` items are skipped on Windows.

## Reproducing the paper

Every row: how the full production number was produced, what a full rerun
costs, and the recommended spot check. Run the spot check first; the shipped
data summaries and recorded outputs let you check the quoted values without a
full rerun (`data/SUMMARY.csv` gives the command for each).

| Paper item | Shipped data | Full rerun | Spot check |
|---|---|---|---|
| Sec. III A, App. D.4/E.3/E.4/E.7 (stage-1 cultivation) | `data/stage1/` (two 10^10-shot batches; seeds 20261019 T, 20261024 Y) | `steane_code_cultivation/run_formal.py` with the `manifest.json` parameters (100 chunks x 10^8 shots, CPU) | `python -m pytest steane_code_cultivation/tests -q` (91 checks; fixed-seed circuits and bitwise fixtures) |
| Sec. III B, Fig. 4(a), Fig. 11, App. E.3/E.7 (route 1) | `data/route1/` (two 5x10^8-shot batches; seeds 20261111 T, 20261112 Y) | `switching/run/run_formal.py --route 1 --state T\|Y` with the manifest parameters (25,000 chunks x 20,000 shots, CPU, `--workers`) | `python -m pytest switching/tests/test_run.py -q` (fixed-seed end-to-end chunk determinism) |
| Sec. III C, Fig. 4(b), Table IV, Fig. 6(b), App. E.3 (route-2 campaign) | `data/route2/` (sufficient statistics of all 61,036 waves; `waves.csv` per-wave table) | `route2production_gpu` sampling chain (`docs/RUN.md`); 5x10^10 shots = 61,035 waves of 819,200 shots plus one 128,000-shot tail wave, on GPUs of compute capability 8.x | `python data/route2/verify_curated.py` (24 anchors, CPU only); the GPU-only bitwise replay check is step A6 of `route2production_gpu/docs/RUN.md` |
| Appendix algebraic/enumerative statements (App. A-D; App. G, the proofs for Sec. IV) | `verification/code_level/` (`appA/`-`appD/`, `appG/`) (checks + recorded expected outputs) | each `verify_*` script (minutes each, CPU) | `python -m pytest verification/code_level/tests -q -k bc17` (runs `verify/verify_bc17_steane.py` in a scratch copy and compares its output with the shipped `verify_bc17_steane_output.txt`; a direct run of the script rewrites that reference, after which `git diff` shows any difference; the full suite `python -m pytest verification/code_level/tests -q` runs every script against its recorded output) |
| Circuit-level statements (fault counts, distances, budgets, enumerations, volumes; Theorems 7 and 8 of Sec. IV in `thm7_batched/`) | `verification/circuit_level/` | per-group scripts (quick groups: minutes; heavy enumerations: see its README) | `python -m pytest verification/circuit_level/tests/test_circuit_level.py::test_dcheck_zbar4_shipped_ring0 -q` (seconds; the App. D.4 terms Delta_3, Delta_4, Delta_Zbar and their sum); the fast suite `python -m pytest verification/circuit_level/tests -q` takes about 22 minutes (`TESTING.md`) |
| Circuit figures (structure-asserting) | `verification/circuit_figures/` | the two generator scripts (seconds each; `gen_stage1_circuit.py` reads the stage-1 T-batch circuit from `data/stage1`) | run one generator with `--report`, e.g. `python verification/circuit_figures/gen_double_check_circuit.py --report` (prints the structural facts it asserts) |
| Fig. 4, Fig. 6, cost numbers | `figures/` | the `gen_*` scripts with `--report` against shipped `data/` (minutes) | `--report` prints the quoted numbers |
| Table IV / Fig. 6 comparison entries | `overhead_comparison/` | the 12 scripts after fetching the listed third-party inputs (sources, versions and md5 in its README) | per-script report vs the digitised csv |
| Literature values | `overhead_comparison/README.md` | not recomputed; sources cited in place | — |

`data/SUMMARY.csv` maps every simulated number cited in the paper (as defined in
`data/README.md`) to the file and field it comes from, how it was produced, and
how to verify it.

### Determinism and platforms

- All sampling is seeded; a rerun with the same seed and package versions
  reproduces the shipped values. Within one platform, decoder outputs do not
  depend on worker count, chunking or position (`switching/RUN.md`).
- Across platforms, the route-1 CPU stack is not expected to agree bitwise
  (stim sampling and DEM priors may differ with the platform C library).
  `decoder_soft_output_filter/tests/platform_acceptance.py` runs blocking checks
  that must pass on the new platform (installed decoder build, agreement with
  `relay_bp` 0.1.0 when that package is installed, decoder determinism under row seeds, shuffling, splitting and spawn workers, and a
  bitwise serial-vs-parallel `run_formal` smoke run) and reports, without
  failing, the differences from the Linux reference values (decoder corpus
  outputs, C-library `log` values, the circuit, DEM-prior and sampled-syndrome
  hashes, and the smoke-run chunk hashes).
- The route-2 replay check is bitwise: a replayed wave must reproduce the
  production `accepted` count and `chunk_digest_sha` exactly (procedure:
  `route2production_gpu/docs/RUN.md`, step A6).

## Data

The repository ships data summaries only (~68 MB of curated statistics; the
files are listed in `data/README.md` with their paper locations). The raw
data of the two routes (17.6 GB: route-1 run files and logs, the full route-2
campaign archive with every wave's products, ledgers, monitoring history and
traces) are deposited in the Zenodo record
[10.5281/zenodo.24504873](https://doi.org/10.5281/zenodo.24504873), published
together with this repository (see `data/ZENODO.md`).

Verify the shipped bytes and recompute the quoted route-2 numbers from the
shipped package alone:

```bash
(cd data && sha256sum -c MANIFEST.sha256)
(cd data/route2 && sha256sum -c MANIFEST.sha256)
(cd route2production_gpu/assets && sha256sum -c MANIFEST.sha256)
python data/route2/verify_curated.py     # 24 anchors, needs numpy only
```

## Provenance

- `m0r` and `m1n` are campaign batch labels for the two production machines,
  not hostnames; no other machine reference is shipped.
- The production runs recorded the sha256 of every code file they executed
  (route 2: the redacted copies of the production identity records in
  `data/route2/compliance/`; route 1 and stage 1: `code_sha256` in each run's
  `manifest.json`). The code in this repository is not byte-identical to that
  production code. For route 2, the differences are text edits (comments,
  docstrings, messages, line endings, licence headers) and, in a few files, code
  edits (checks against pre-production check records and the magna core
  hash-prefix check removed, the resource toggles `R2P_LOW_VRAM` and
  `R2P_NO_CUDA_GRAPHS` added, and the rollup and hierarchical aggregation extended to
  accept a wave written by the bench alone, without the scheduler's identity record and
  completion marker, provided its self-computed identity core is consistent and its
  bench result file reports a pass over the planned shots), listed per file in
  `route2production_gpu/docs/MAPPING.md`. Measured against the recorded
  hashes:
  - route 2 package (`route2production_gpu/`): of 99 recorded files, 9 are
    identical (the empty `__init__.py` files), 54 differ and 36 are not shipped
    (the campaign scheduler and wave runner, the pre-production check framework
    `gates/`, the sampler variant `sampler/bc_selmany2.py`, the magna
    source-preparation and build scripts, the pipeline hook
    `seam/pipeline_hook.py`, and the tools that extract rows, build schedules,
    generate syndromes, build relay assets, stamp check records and check a
    deployment); of 24
    recorded dependency files, 1 is identical, 22 differ and 1 is not shipped;
    of 7 recorded assets, 5 are identical, `meta.json` differs only in a
    translated note and 1 is not shipped;
  - route 1 (both runs): of 17 recorded files, 1 is identical, 15 differ and
    1 is not shipped;
  - stage 1 (both runs, T and Y): of 59 recorded files, 43 are identical and
    16 differ (code changes in five of them; `data/stage1/README.md`).

  The recorded hashes therefore describe the production code, not this tree.
  `verify_curated.py` checks the recorded identity values of the two shipped identity
  records, one per machine (equal `algo_sha`, the `package_code_sha` prefix); it does
  not hash the shipped files. The route-2 archive in the Zenodo record contains a snapshot of
  the production package that sampled the campaign (`data/ZENODO.md`). That the
  release code still computes what production computed is checked by running it:
  the replay check (`route2production_gpu/docs/RUN.md`, step A6) reruns two
  production waves from their seeds and must match the production ledger values
  pinned in `route2production_gpu/tests/test_replay_reference.py` bit for bit;
  `route2production_gpu/tests/test_decode_tables.py` pins the digest of the
  production decoder tables; the tests in `decoder_soft_output_filter/tests/`
  compare the vendored decoder builds bitwise with frozen reference outputs.
  The shipped data are pinned by the `MANIFEST.sha256` files.

## License

- **Code** — MIT; see `LICENSE`. This covers the Python modules, scripts,
  tests, build files, and the entry points under `data/` and `figures/`,
  except the third-party-derived files listed below.
- **Curated data** — Creative Commons Attribution 4.0 International
  (CC BY 4.0); see `LICENSE-DATA`. This covers the non-code data files under
  `data/`. For the two CSV files under `overhead_comparison/data/` it covers only
  the authors' extraction and arrangement: the values of
  `gidney_points_p1e-3.csv` come from `assets/emulated-historical-stats.csv` of
  github.com/Strilanc/magic-state-cultivation (Apache-2.0), and those of
  `chen_points_p1e-3.csv` are read from a figure of Chen et al., arXiv:2503.18657
  (`THIRD_PARTY_LICENSES/README.md`, `overhead_comparison/README.md`).
- **Reference outputs and test fixtures** — MIT, as part of the code. This
  covers the non-code files outside `data/` and `vendor/` that the code
  produces or reads, such as the `out/` directories and `*_output.txt` files under
  `verification/`, the test fixtures and baselines, and
  `route2production_gpu/assets/`.
- **Third-party components** keep their own licenses; see
  `THIRD_PARTY_LICENSES/` and the per-vendor `PROVENANCE` documents under
  `vendor/`. The scripts, documentation and shim that the authors wrote under
  `vendor/` are MIT; the upstream sources, patches and wheels there keep their
  own licences (`THIRD_PARTY_LICENSES/README.md`). The vendored Steane-code
  materials under `steane_code_cultivation/_vendor/` are CC BY 4.0.
- **Third-party-derived files outside `vendor/`** are not covered by the MIT
  licence and keep the licence of their source, stated in each file header:
  - `route2production_gpu/seam/gpu_driver/mg*.py` (nine modules: `mgalgebra`,
    `mgbits`, `mgcertificate`, `mgcontraction`, `mgexperiment`, `mgnetwork`,
    `mgphase`, `mgscalar`, `mgstate`) are Python transcriptions of magna
    (commit 5684747) and are MPL-2.0 (`THIRD_PARTY_LICENSES/LICENSE.magna`);
  - `route2production_gpu/seam/gpu_driver/torch_engine.py`, `derive_gpu.py` and
    `route2production_gpu/seam/bench_tasks.py` reimplement magna logic (in PyTorch,
    NumPy and Python respectively) and are MPL-2.0;
  - `route2production_gpu/relay/tables/edge_tables.py`,
    `route2production_gpu/kernels/relay_sched/kernel.cu` and the Triton min-sum
    kernels of `route2production_gpu/sector/sector_bpgpu.py` are derived from
    tridec and are Apache-2.0 (`THIRD_PARTY_LICENSES/LICENSE.tridec`).
- **Attributions without a licence change**: the BP semantics of
  `sector_bpgpu.py` replicate ldpc 2.4.1 (MIT); `philox_sampler.py`, `nvrtc_engine.py`
  and `twopass_gpu.py` follow the conventions of magna PR #5. See
  `THIRD_PARTY_LICENSES/README.md`.

## Citation

If you use this code or data, please cite the paper ([arXiv:2612.05984](https://arxiv.org/abs/2612.05984)):

```bibtex
@misc{yu2026efficientaddressablemagicstate,
  title={Efficient and Addressable Magic State Cultivation on High-Rate Codes},
  author={Cheng-Cheng Yu and Zi-Han Chen and Ming-Cheng Chen and Chen Zhao},
  year={2026},
  eprint={2612.05984},
  archivePrefix={arXiv},
  primaryClass={quant-ph},
  url={https://arxiv.org/abs/2612.05984},
}
```

The Zenodo record can be cited as DOI [10.5281/zenodo.24504873](https://doi.org/10.5281/zenodo.24504873);
`CITATION.cff` describes this repository.
