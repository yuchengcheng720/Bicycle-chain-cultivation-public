# relay_bp_bc 0.2.2+bc.fast1 (vendored Relay-BP decoder)

`relay_bp_bc` is the fast Relay belief-propagation decoder backend of this project: the PyPI package `relay-bp` 0.2.2 renamed to an independent package, plus a per-row-seeded entry point and output-preserving speedups. The algorithm is identical to upstream `relay-bp` 0.2.2; the only behavioural additions are per-row seeding and iteration-count reporting. The Python wrapper is `decoder_soft_output_filter/_vendor/relay_fast.py` (row-seed derivation in `row_seed`, platform-to-wheel mapping in `VENDORED_BUILDS`).

Platform support is CPython 3.13 only, x86-64. Two wheels are vendored in `wheels/`:

- `relay_bp_bc-0.2.2+bc.fast1-cp313-cp313-manylinux_2_28_x86_64.whl` (glibc Linux)
- `relay_bp_bc-0.2.2+bc.fast1-cp313-cp313-win_amd64.whl` (Windows)

Historical cp312 Windows wheels are not shipped; `build_wheel_win.sh` still produces both cp312 and cp313, and only the cp313 artifact is used in this release. This directory also holds the four patches, the two build scripts, and [PROVENANCE.md](PROVENANCE.md) (hashes, toolchain pins, cross-platform notes).

## The patches

- **0001-rename-and-packaging.patch** - rename and packaging: pyproject package name `relay-bp-bc`, static version `0.2.2+bc.fast1`, `module-name = relay_bp_bc._relay_bp_bc`, stim extras removed; crate library name, `#[pymodule]`, `sys.modules` key and Python-side imports renamed to match; pyo3 `auto-initialize` feature dropped (the manylinux image ships a static CPython that cannot link it, and an extension module does not need it). Every modified file carries an Apache-2.0 §4(b) modification statement. No algorithm code is touched.
- **0002-per-row-seeded-entry.patch** - per-row seeded entry point: `relay.rs` gains `initialize_decoder()`, `reseed(seed)`, `last_num_conv()`, `num_executed_sets()` and `decode_detailed_seeded(det, seed)` (initialize plus reseed, then the original `decode_detailed`, returning results plus converged-leg and executed-leg counts); the new `seeded.rs` adds the pyclasses `SeededRelayDecoderF32`/`SeededRelayDecoderF64` with `decode_rows(detectors, seeds, return_posteriors=False, return_decoding=False)`, returning a dict of `observables`, `success`, `iterations` (upstream 0.2.2 convention), `num_conv_legs`, `num_executed_sets`, `decoding_quality`, plus optional `posterior_ratios` and `decoding`. Rows are decoded serially with the GIL released; an unknown `stopping_criterion` raises `ValueError`.
- **0003-exact-speedups.patch** - output-preserving speedups, confined to `crates/relay_bp/src/bp/min_sum.rs`; the per-function exactness argument is summarised below.
- **0004-release-profile-lto.patch** - the root `Cargo.toml` `[profile.release]` gains `lto = "fat"` and `codegen-units = 1`.

Upstream 0.2.2 already resets the BP messages at the start of every decode; the only state that could still flow between rows is the RNG stream (seeded once, advanced row by row). Patch 0002 reseeds before each row and removes that residual coupling.

## Exactness of 0003, per function

Fast paths engage only when `data_scale_value is None` (`v2c` additionally requires `max_data_value is None`); all other inputs take the upstream loops unchanged.

- `c2v`: same in-row access order, same `<=` comparisons, same `alpha * m` and sign flips; only the iterator becomes raw slices with unchecked indexing - bitwise identical.
- `compute_variable_prior`: the unscaled `/ 1` is dropped; under IEEE-754 `x / 1 == x` always holds, including signed zeros, infinities and NaN propagation.
- `v2c`: `compute_variable_prior(j)` reads only posterior entry `j`, so hoisting the prior computation ahead of the column loop still reads the previous-round values; the per-column forward and backward accumulation order is unchanged and `bound_magnitudes` is a no-op without a bound - bitwise identical.
- `compute_decoded_detectors`: with CSC storage the GF(2) syndrome `H e mod 2` visits only columns with `decoding[j] != 0`; upstream adds `u8` with wraparound and reduces mod 2, and wraparound preserves parity - identical result. Non-CSC matrices take the upstream path.
- `get_decoding_quality`: `config.log_prior_ratios()` is computed once and cached in `new()` (the config is an immutable `Arc`); the cached f64 values and their summation order equal those of the trait default that recomputes on every call.

Rust performs no floating-point multiply-add contraction and the shipped artifacts contain zero FMA instructions; `ln` comes from the host libm, as upstream.

## Build step 0

Not a patch file: `build_wheel.sh` itself runs `mv src/relay_bp src/relay_bp_bc` and `rm -rf src/relay_bp_bc/stim` on the extracted sdist. The optional `stim` subpackage depends on `beliefmatching`, which this project does not use.

## Installing the vendored wheels

Linux and Windows, CPython 3.13 (pip accepts forward slashes on Windows):

```bash
python -m pip install --no-deps vendor/relay_bp_bc/wheels/relay_bp_bc-0.2.2+bc.fast1-cp313-cp313-manylinux_2_28_x86_64.whl
python -m pip install --no-deps vendor/relay_bp_bc/wheels/relay_bp_bc-0.2.2+bc.fast1-cp313-cp313-win_amd64.whl
```

Expected sha256 values (`sha256sum` or `Get-FileHash`):

- Linux wheel: `0fd97fbe738d3b3b89c28cbb2b39cb2793b516a99b6aa241008edb11855d54f4`
- Windows wheel: `090502aa04bda6e4ec23c15d3118ee5fcc4a7c0fc49a6ad7ac19f157ba79603d`

## Rebuilding from source

The upstream source is not committed to this repository. Download the sdist into a directory
`<src_dir>` outside this repository (`.gitignore` does not cover downloads in the working tree):

```bash
pip download relay-bp==0.2.2 --no-deps --no-binary :all: -d <src_dir>
```

This yields `<src_dir>/relay_bp-0.2.2.tar.gz`, sha256 `be47a267b87f20bf2545cf744646c5f6abbbac5425f4221586449f9f3355d892` (equal to the digest published on PyPI; `build_wheel.sh` verifies it before building).

Linux builds, run from the repository root (pinned manylinux image; the exact rustc version string is pinned inside `build_wheel.sh` - see PROVENANCE.md):

```bash
TMPDIR=<tmp> bash vendor/relay_bp_bc/build_wheel.sh <relay_bp-0.2.2.tar.gz> <out_dir> fast
TMPDIR=<tmp> bash vendor/relay_bp_bc/build_wheel.sh <relay_bp-0.2.2.tar.gz> <out_dir> ref
```

`fast` applies patches 0001-0004 and is the shipped product. `ref` applies only 0001-0002 with the upstream release profile; this un-accelerated reference build (`0.2.2+bc.ref1`) generates the expected values for the bitwise-equivalence corpus tests and is neither shipped nor installed.

Windows cross-build from a Linux host; no Microsoft toolchain, SDK or license is involved. Place the pinned downloads in `<dl_dir>` first, a directory outside this repository; the commands below download into the current directory, so run the downloads from `<dl_dir>` and the build from the repository root. The script verifies each sha256, and the build container runs with `--network none`:

```bash
cd <dl_dir>
curl -sSLf -o llvm-mingw-20260922-ucrt-ubuntu-22.04-x86_64.tar.xz https://github.com/mstorsjo/llvm-mingw/releases/download/20260922/llvm-mingw-20260922-ucrt-ubuntu-22.04-x86_64.tar.xz
curl -sSLf -o python.3.12.10.nupkg https://api.nuget.org/v3-flatcontainer/python/3.12.10/python.3.12.10.nupkg
curl -sSLf -o python.3.13.12.nupkg https://api.nuget.org/v3-flatcontainer/python/3.13.12/python.3.13.12.nupkg
pip download --no-deps --only-binary :all: --platform manylinux_2_12_x86_64 --python-version 3.13 maturin==1.15.0 -d .
rustup target add x86_64-pc-windows-gnullvm
cd <repository root>
TMPDIR=<tmp> bash vendor/relay_bp_bc/build_wheel_win.sh <relay_bp-0.2.2.tar.gz> <out_dir> <dl_dir> fast
```

The script emits cp312 and cp313 `win_amd64` wheels; only the cp313 artifact is used in this release.

## Semantics: per-row seeding and iteration counts

Each row's output depends only on the matrix, the priors, the seven Relay decoder parameters fixed at construction, that row's syndrome and that row's seed - nothing else. Batch order, chunking, worker count, caches and reruns cannot change a row's result. The wrapper derives row seeds as blake2b-64 over the domain string, run seed, detector count and packbits-encoded syndrome (`decoder_soft_output_filter/_vendor/relay_fast.py`), so equal syndromes receive equal seeds, which makes whole-batch deduplication and cross-chunk caching safe.

This is verified, not assumed: the scheduling-independence test in `decoder_soft_output_filter/tests/test_relay_bc_gates.py` (shuffled row order, re-batching, caching, work split across subprocesses) reproduces a one-shot whole-batch decode bitwise, and the corpus tests in the same file compare the shipped build row by row against the un-accelerated reference build (f32 and f64 corpora) with bitwise-identical results.

Iteration counts: upstream 0.2.2 increments the counter before the convergence test, so every converged leg reports one extra iteration. `decode_rows` returns `iterations` in that upstream convention together with `num_conv_legs`; the adjusted count is `iterations_old = iterations_raw - num_conv_legs`. `num_conv_legs` comes from the Rust extension rather than a hard-coded constant, and varies with `stop_nconv` and with runs that exhaust `num_sets`.

Cross-platform behaviour: bitwise deterministic on the same platform; across Linux and Windows, statistically equivalent only - see PROVENANCE.md.
