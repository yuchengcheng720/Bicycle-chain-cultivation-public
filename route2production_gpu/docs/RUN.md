# RUN — zero-to-run sequences

Section A sets up one GPU machine (a CUDA device of compute capability 8.x, i.e. Ampere or
Ada) and checks it with the bitwise replay check. Section B runs waves and merges them; the merge and settlement steps are pure
CPU and run on any machine. Running waves on several GPU machines needs only one rule:
every machine runs the same package bytes and the same production magna core (step B1).

Conventions: all commands run from the **repository root** (the package imports as
`route2production_gpu`; the settle dependencies `switching/` and
`decoder_soft_output_filter/` sit beside it and are wired in by `_paths.ensure_deps()`).
`python` is the interpreter of the environment built in step A1. Do not set any
algorithm env: retired env names are refused at start, a set `R2P_SEED` is refused as
well; only the names parsed by `config/driver.py:runtime_env()` are allowed (see
"Environment discipline").

## A. Set up and verify a GPU machine

1. **Python environment**: CPython 3.13, from the repository root. The route-2 chain
   settles with the CPU decoder stack (`switching/`, `decoder_soft_output_filter/`),
   so install the CPU stack first, then the GPU pins on top of it:
   ```bash
   pip install -r requirements/cpu.txt
   pip install --no-deps vendor/ldpc/wheels/ldpc-*-manylinux*.whl \
       vendor/relay_bp_bc/wheels/relay_bp_bc-*-manylinux*.whl \
       vendor/magna/wheels/magna_quantum-*-manylinux*.whl
   pip install torch==2.10.0+cu126 --extra-index-url https://download.pytorch.org/whl/cu126
   pip install -r route2production_gpu/requirements/gpu.txt
   pip install --no-deps -r route2production_gpu/requirements/gpu-triton.txt
   ```
   The last step is the campaign's triton 3.8.0 override (torch declares
   triton==3.6.0 on Linux, so the two pins cannot resolve in one pass). It must come
   last: installing `gpu.txt` re-resolves torch's dependencies and would put
   triton 3.6.0 back. `pip check` then reports the torch/triton mismatch, which is
   expected. The `gpu.txt` step pins scipy, clifft, ninja and numpy; scipy stays at
   the CPU pin 1.18.1.
2. **CUDA toolkit**: `nvcc` 12.6 class. The native extensions are built by
   `torch.utils.cpp_extension`, which locates the toolkit through `CUDA_HOME` (or the
   `nvcc` on `PATH`). With a system toolkit under `/usr/local/cuda` nothing needs to be
   set. With a toolkit elsewhere, for example one installed by conda, set both:
   ```bash
   export CUDA_HOME=/path/to/cuda-12.6          # directory holding bin/nvcc
   export CPATH=$CUDA_HOME/targets/x86_64-linux/include:$CPATH
   ```
   `CPATH` is needed when the CUDA headers (`cuda_runtime.h`) are not under
   `$CUDA_HOME/include`, as in the conda "targets" layout. These variables only select
   the compiler and headers; they are read by the toolchain, never by the package, and
   the codegen flag `-gencode=arch=compute_80,code=sm_80` is passed explicitly
   (`TORCH_CUDA_ARCH_LIST` is not read).
   The NVRTC library used by the EVAL engine is searched in `torch/lib`, then in the pip
   `nvidia-cuda-nvrtc-cu12` wheel that torch installs, then in `/usr/local/cuda/lib64`
   (`NVRTC_CUDA_HOMES`, `config/driver.py`); `CUDA_HOME` is not read for it.
3. **Production magna core**: place the patched core under
   `route2production_gpu/sampler/_build/core/` (loading contract in
   `sampler/magna_core.py`). The source patches and the five-step build recipe are in
   `vendor/magna/PROVENANCE.md`; no binary core is shipped in the repository. Build it
   once and copy the same directory to every GPU machine that runs waves.
4. **Native decode extensions**: built in-package on first use into
   `route2production_gpu/_build/kernels/` (recipe: `config/driver.py KERNEL_SPECS`).
   They are compiled for sm_80 SASS only, with no PTX, so they run on devices of
   compute capability 8.x (Ampere, Ada). A newer architecture needs `KERNEL_ARCH`
   (`config/driver.py`) changed, which changes `package_code_sha`, so its products do
   not merge with those of an unchanged package. A first import of the decode stack
   performs the build; verify afterwards that `_build/kernels/` contains both extensions.
5. **CPU tests**:
   ```bash
   python -m pytest route2production_gpu/tests route2production_gpu/campaign/tests -q
   ```
   must be fully green.
6. **Replay check** (bitwise): rerun the two pinned waves with their public
   seeds and compare against the production ledger values pinned in
   `tests/test_replay_reference.py`:
   ```bash
   python -m route2production_gpu.seam.bench_twopass_fullgpu \
       --seed 650001221 --n-total 819200 --chunk 16384 \
       --production-out <OUT>/wave0 --store reduced
   python -m route2production_gpu.seam.bench_twopass_fullgpu \
       --seed 650003137 --n-total 819200 --chunk 16384 \
       --production-out <OUT>/wave1916 --store reduced
   R2P_REPLAY_DIR="<OUT>/wave0=0,<OUT>/wave1916=1916" \
     python -m pytest route2production_gpu/tests/test_replay_reference.py -q
   ```
   The check compares the accepted count, the wave `chunk_digest_sha` and (wave 1916)
   the four retained rows; timing fields are excluded by construction. On an 8 GB card
   add the two toggles of "Low-VRAM operation". Per-chunk digests can be listed with
   `python -m route2production_gpu.tools.chunk_digest <dir>`.

## B. Run and merge waves

1. **Same bytes everywhere**: every machine that runs waves uses the package exactly as
   verified in section A and the same `sampler/_build/core/` directory. Do not modify
   any in-package `.py/.cu/.cpp/.h/.sh`: the algorithm identity (`package_code_sha`)
   changes with every edit and the products stop merging. The decode native extensions
   need no copying; step A4 rebuilds them from the same recipe on each machine.
2. **Run a wave** (one wave, one seed):
   ```bash
   python -m route2production_gpu.seam.bench_twopass_fullgpu \
       --seed <seed> --n-total <shots> --chunk 16384 \
       --production-out <RUN> --store reduced
   ```
   The run writes `manifest.json` (identity: `algo_core` and the build fingerprint),
   `timing.jsonl`, the bench result `_work/result.npz` and, last, `wave_reduced.npz`
   (content digests, reduced histograms, retained rows); `--store full` also keeps the
   per-chunk files under `chunks/` and runs settle on them. Seed domain of the formal campaign: wave `w` used
   seed `650001221 + w` (wave 0: 650001221, wave 1916: 650003137, wave 61035:
   650062256; `data/route2/waves.csv`). Make-up seeds were reserved at
   [651001222, 651101221) and never used.
3. **Merge and settle** (pure CPU, any machine):
   ```bash
   python -m route2production_gpu.campaign.rollup merge <ROLLED> \
       --wave <RUN>[=<id>] [--wave <RUN2>[=<id>] ...] [--copy] [--no-settle] [--allow-partial]
   ```
   Rollup registers the waves and settles via `campaign/settle_hist`. A wave is taken
   only when its bench result reports `pass = true` for the planned shot count and its
   seed is not already registered. The bench writes no `_COMPLETE` marker; rollup also
   accepts the `_COMPLETE` marker that the archived production waves carry (written by
   the campaign's wave runner) in place of the bench result. Waves merge only when their algorithm cores agree:
   the `core_sha` of `manifest.json` `identity.algo_core` must match its recorded
   components and be equal across all waves, otherwise the merge is refused and the
   differing components are named. `python -m route2production_gpu.campaign.rollup
   verify <ROLLED>` rechecks a merged directory.

## Low-VRAM operation (8 GB-class cards)

Both switches below are resource-only environment toggles parsed by
`config/driver.py:runtime_env()`. They change device memory use and launch overhead,
and are designed not to change any result (the argument is in `seam/gpu_driver/cuda_graph.py`;
the replay check of step A6 run with the toggle set tests it on the two replay waves): they are
not algorithm constants, do not enter the algorithm identity, and need no source edit.

- `R2P_LOW_VRAM=1`: the driver releases cached torch allocator blocks before the
  cold NVRTC compile and before the table upload (`seam/gpu_driver/nvrtc_engine.py`).
- `R2P_NO_CUDA_GRAPHS=1`: the PASS1 kernel and the EVAL engine launch per call instead
  of capturing and replaying CUDA graphs. Graph replay runs the same kernels with the
  same parameters in the same stream order, so the outputs are expected to be bitwise
  identical (argument in `seam/gpu_driver/cuda_graph.py`); the frozen constant
  `CUDA_GRAPHS` stays `True`.
  Use it when graph capture runs out of memory, as it does on an 8 GB consumer GPU;
  the replay check of step A6 run with the toggle set checks the equivalence on that
  machine. The manifest `runtime_env` record notes `"no_cuda_graphs": true` when it
  is set.

Accepted values for both: `1/true/yes/on` and `0/false/no/off` (case-insensitive);
anything else is refused at start.

## Environment discipline

`runtime_env()` parses: `CUDA_VISIBLE_DEVICES`, `R2P_ENGINE_CACHE_DIR`,
`R2P_LOG_LEVEL`, `CUDA_MPS_*`, `R2P_NUMA_NODE`, `R2P_LOW_VRAM`, `R2P_NO_CUDA_GRAPHS`.
Every retired algorithm env name (the names in `RETIRED_ALGO_ENV`,
`config/driver.py`) makes the process refuse to run. Seeds enter only through `--seed`. Toolchain variables such as
`CUDA_HOME`, `CPATH`, `CXX` and `MAX_JOBS` are read only by the compiler build (step A2).
