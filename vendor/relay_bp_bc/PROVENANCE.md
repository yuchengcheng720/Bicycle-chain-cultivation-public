# PROVENANCE - vendor/relay_bp_bc

Facts, pins and hashes for the vendored `relay_bp_bc 0.2.2+bc.fast1` build. Reader-facing overview: [README.md](README.md). The upstream sdist is the sole source input; every sha256 below was recorded at build time and is reproduced verbatim.

## Upstream

| Item | Value |
|---|---|
| Package | PyPI `relay-bp==0.2.2` |
| Sdist | `relay_bp-0.2.2.tar.gz`, sha256 `be47a267b87f20bf2545cf744646c5f6abbbac5425f4221586449f9f3355d892`, equal to the digest published on PyPI; `build_wheel.sh` verifies it before building |
| Source policy | upstream source is not committed to this repository; obtain the sdist with `pip download relay-bp==0.2.2 --no-deps --no-binary :all:` |

## License

Apache-2.0, declared in the upstream `pyproject.toml`. The upstream sdist carries no LICENSE file, so neither do the built wheels; the canonical license text is provided in this repository at `THIRD_PARTY_LICENSES/LICENSE.relay-bp`. Every file modified by patch 0001 carries an Apache-2.0 §4(b) modification statement, as required for modified distributions.

## Patch and script hashes

| File | sha256 |
|---|---|
| `0001-rename-and-packaging.patch` | `96b3e42a51e220a80f9230d4ceac6381b94664c913935c584c9241e02fb919aa` |
| `0002-per-row-seeded-entry.patch` | `a1d0b60b839e6e0b3b7d738c761584944ad3f41be8b6ad6abdde67cef16bcbd4` |
| `0003-exact-speedups.patch` | `1bf3b02d41fbd57b943bcb42d42c844ec7ced00af136effc234b084cfd0097b8` |
| `0004-release-profile-lto.patch` | `ee9667f1dc9907adb6942b0b98dafd803a75dff280be1d3e022db369c9ed9745` |
| `build_wheel.sh` | `4ea4b5eb1d77e2f457d3a661f9eccc3c088f4592d686875485c91a1b44716954` |
| `build_wheel_win.sh` | `6e83127f6341c0008f1d1454530a66a6d31aaf93607be553ae529b2797b83a47` |

The two build scripts differ from the originals used for the shipped builds by
comment edits only: one machine-local container note line removed each, and
the patch-series label in the header comment reworded. Neither edit changes
build behaviour. Pre-edit sha256, for traceability:
`69ac004c5e89952769cfbd0453062e7123ddc6e3b2c863def9237b7066349e72` and
`01b47e44a400b6abbb6add9c717ee6467af3789ae454f668625cbaf542669aca`. Every
hash in this table is also pinned by `tests/test_vendor_integrity.py`.

## Linux build (shipped manylinux wheel)

| Item | Value |
|---|---|
| Command | `TMPDIR=<tmp> bash vendor/relay_bp_bc/build_wheel.sh <sdist> <out_dir> fast` |
| Container image | `quay.io/pypa/manylinux_2_28_x86_64@sha256:4131ddd7acb9c6c966af02fe7e71edc51e078c2d41f475966697676430bfa2ae`, run with `--cpus 4 --memory 8g` |
| Rust | host toolchain mounted read-only into the container; `rustc 1.99.0 (b940084d7 ...)` - the exact version string is pinned inside `build_wheel.sh` |
| Build tool | maturin 1.15.0; `maturin build --release --locked --compatibility manylinux_2_28` |
| Crate versions | `cargo --locked` with the `Cargo.lock` shipped inside the sdist (rand 0.8.5, rand_chacha 0.3.1, rand_core 0.6.4) |
| Codegen | baseline x86-64 (no `target-cpu`), `lto = "fat"`, `codegen-units = 1` |
| Reproducibility | `SOURCE_DATE_EPOCH=1792454400`; two consecutive builds of the same input are byte-identical |
| Other variants | `ref` (see below) and an optional `fast-v3` comparison build (`-C target-cpu=x86-64-v3`); `fast-v3` is not the default and is not shipped |

## Products

| Artifact | sha256 |
|---|---|
| `wheels/relay_bp_bc-0.2.2+bc.fast1-cp313-cp313-manylinux_2_28_x86_64.whl` (shipped) | `0fd97fbe738d3b3b89c28cbb2b39cb2793b516a99b6aa241008edb11855d54f4` |
| inner `relay_bp_bc/_relay_bp_bc*.so` of that wheel | `51a7644dd4e0721e1a2ad660b285981479ad924045125ca107dfafe3eae5ccea` |
| `wheels/relay_bp_bc-0.2.2+bc.fast1-cp313-cp313-win_amd64.whl` (shipped) | `090502aa04bda6e4ec23c15d3118ee5fcc4a7c0fc49a6ad7ac19f157ba79603d` |
| inner `relay_bp_bc/_relay_bp_bc.cp313-win_amd64.pyd` (2,522,624 B) | `63e7e4d9bdfe2f7ac8fadfdf58d601c3112b542fb5eb671bebd1dee11057e581` |
| `relay_bp_bc-0.2.2+bc.fast1-cp312-cp312-win_amd64.whl` (historical, not shipped) | `4d6c2360a10d6f2893513f705b500d706033d6aa19b20e0ac02c10939ee7f023` |
| inner `relay_bp_bc/_relay_bp_bc.cp312-win_amd64.pyd` (2,523,648 B; historical, not shipped) | `582f4fae855ec2d823e57b8d7149663990bc9c5061d24c65d0cd5cee7de84539` |

The inner extension-module hash of the Linux wheel is re-checked after installation and pinned by `decoder_soft_output_filter/tests/test_relay_bc_gates.py::test_installed_builds`. Artifact audit of the shipped wheels: the highest GLIBC symbol version required is 2.28 (Linux); zero FMA instructions in either artifact; zero `zmm` instructions; the only `ymm` instructions are rand_chacha's AVX2 runtime dispatch (integer operations, identical output in every branch).

## Reference build (equivalence testing only, not shipped)

`build_wheel.sh ... ref` applies patches 0001-0002 only and keeps the upstream release profile, producing `relay_bp_bc-0.2.2+bc.ref1-cp313-cp313-manylinux_2_28_x86_64.whl` sha256 `1b5f6c55c94d5eb389326eb0222da5a5279084f1b89ae5830557d4f0f4651c44`, whose inner `.so` has sha256 `f52ba8a0173b178faf7e9f8c726435025f8209123c5517bce018eb7705fb671e`. This un-accelerated build generates the expected values for the bitwise-equivalence corpus tests; it must not be regenerated to match the accelerated build.

## Windows cross-build

Performed on a Linux host. No Microsoft toolchain, Windows SDK, or Microsoft license is involved: the MSVC target would require downloading the MSVC CRT and Windows SDK, and downloading them implies accepting Microsoft's license terms, so the llvm-mingw UCRT toolchain is used instead.

| Item | Value |
|---|---|
| Command | `TMPDIR=<tmp> bash vendor/relay_bp_bc/build_wheel_win.sh <sdist> <out_dir> <dl_dir> fast` |
| Rust target | `x86_64-pc-windows-gnullvm`, same rustc as the Linux build; `rustup target add x86_64-pc-windows-gnullvm` only adds the rust-std component |
| Linker | llvm-mingw 20260922 UCRT build, clang/lld 23.1.2 |
| Python import libraries | `python3XX.lib` extracted from python.org's own NuGet packages (see pinned downloads) |
| Container image | `python:3.13-bookworm@sha256:073ffebb96ae4d0ed73ccad59f08c47bd84af8a79f5258130f8458ac50ad9ff4` (gcc present as the script's host linker; llvm-mingw requires glibc 2.34 or newer, which the manylinux_2_28 image does not provide) |
| Flags beyond the Linux build | link-only `-C target-feature=+crt-static` (libunwind statically linked into the .pyd) and `-Wl,--no-insert-timestamp` (PE header timestamp zeroed); code generation settings are identical |
| Network | `cargo fetch --locked` on the host; the build container runs with `--network none` and maturin `--frozen` |
| Reproducibility | `SOURCE_DATE_EPOCH=1792454400`; two consecutive builds are byte-identical |
| Wheel tags | per-version cp312 and cp313 wheels, no abi3 (the pyo3 restricted-API path is unverified by the test suite and rust-numpy's abi3 support is incomplete); the script emits both, this release ships and uses only cp313 |

Pinned downloads (each sha256 is verified by the script):

| Download | sha256 |
|---|---|
| `llvm-mingw-20260922-ucrt-ubuntu-22.04-x86_64.tar.xz` | `bb7bb7654b33d5aa8712acb837c963b2e0c56352560c76105270a3268c665c21` (matches the digest published on the upstream release page) |
| `python.3.12.10.nupkg` | `0eb85c2dfccccf1b17352de4c397f69194035b7d37149eacc16f1147d93de3b8` |
| `python.3.13.12.nupkg` | `389c0228afbb3530f6cd079f5cec44139b1441dd51c85ec704f7a63f1c9f3802` |
| `python312.lib` extracted from the 3.12 NuGet package | `f55daa479f2d82a073efbe6315c2164eb6c955cb1cc722ce03705afa8c93544f` |
| `python313.lib` extracted from the 3.13 NuGet package | `9a63ed97472b56d2ab720b3da1f66f95468489e96064dc2b4c9d8e39c238626e` |
| `maturin-1.15.0-py3-none-manylinux_2_12_x86_64.manylinux2010_x86_64.musllinux_1_1_x86_64.whl` | `653020a63525bb224e5ab0adf02e17a2e08bc86dbea7fc1399c9a56d7529b99e` |

The NuGet package digests match the records in the nuget.org package directory.

Fetch commands for the four downloads (run on the host; the build container has no network):

```bash
curl -sSLf -o llvm-mingw-20260922-ucrt-ubuntu-22.04-x86_64.tar.xz \
  https://github.com/mstorsjo/llvm-mingw/releases/download/20260922/llvm-mingw-20260922-ucrt-ubuntu-22.04-x86_64.tar.xz
curl -sSLf -o python.3.12.10.nupkg https://api.nuget.org/v3-flatcontainer/python/3.12.10/python.3.12.10.nupkg
curl -sSLf -o python.3.13.12.nupkg https://api.nuget.org/v3-flatcontainer/python/3.13.12/python.3.13.12.nupkg
pip download --no-deps --only-binary :all: --platform manylinux_2_12_x86_64 --python-version 3.13 maturin==1.15.0 -d .
rustup target add x86_64-pc-windows-gnullvm
```

### References in pinned scripts and patches

The patches `0001`-`0003` are hash-pinned and their text is also compiled into the wheels' Python
files. Their Apache-2.0 modification notices (with the date of each change) and their `[... 000N]`
tags name the authors' development repository, and their pointer to the `_vendor/relay_patch/`
directory of that repository corresponds to `vendor/relay_bp_bc/` here.

`build_wheel_win.sh` is hash-pinned and keeps the comment wording of the original script: its
reference to "fetch commands in relay_patch/README.md" means the commands above, and its "three
pinned downloads" are the llvm-mingw archive and the two NuGet packages; the maturin wheel listed
below them in the same comment is the fourth download, also sha256-checked by the script.

Imported DLLs of the Windows `.pyd`: `pythonXY.dll`, `kernel32.dll`, `ntdll.dll`, `bcryptprimitives.dll` (the Rust standard library's `ProcessPrng`, Windows 10+), `api-ms-win-core-synch-l1-2-0.dll`, and the UCRT forwarders `api-ms-win-crt-{runtime,math,private,string,stdio,environment,filesystem,locale,convert,heap}-l1-1-0.dll` (built into Windows 10+; no vcruntime140, no libunwind, libgcc or libwinpthread). Math functions are imported from UCRT: `ceil exp2 log pow round trunc truncf`; the Linux wheel imports `log pow exp2` from glibc. Disassembly: zero FMA and zero `zmm` instructions; `ymm` only in rand_chacha's AVX2 runtime dispatch, as on Linux.

## Applicability and cross-platform consistency

- Applicability: glibc Linux x86-64 and Windows x86-64, CPython 3.13. `ln` is taken from the host libm. Before starting production batches on a new machine, run the tests under `decoder_soft_output_filter/tests`, in particular `decoder_soft_output_filter/tests/test_relay_bc_gates.py` and the platform acceptance script `decoder_soft_output_filter/tests/platform_acceptance.py`.
- The only place the Rust code depends on the platform math library is the prior LLR `((1-p)/p).ln()` in `min_sum.rs` (computed in f64; the F32 decoder converts the f64 result). `powf` occurs only in the `alpha == Some(0.)` branch, which the production alpha values (1.15 and 0.85) never reach. Everything else is IEEE-754 basic arithmetic and neither artifact contains FMA instructions, so whenever `ln` returns the same double on both platforms for a circuit's priors, the Relay outputs are bitwise identical.
- Linux verification (glibc 2.39): `log` is correctly rounded - zero difference against 60-digit decimal references - on all 18 distinct prior ratios of the equivalence corpus and the default circuit, and on the 10 distinct sector ratios. Whether UCRT's `log` is correctly rounded cannot be checked from Linux; the libm fingerprint check of the platform acceptance script reports the difference count on real Windows, and zero differences means the Relay priors match Linux bitwise.
- Same platform: outputs are bitwise deterministic and, because of per-row seeding, independent of row order, batching, worker count and caches.
- Across platforms: statistical equivalence only - do not reconcile Linux and Windows batches bitwise. The UCRT and glibc `log` may differ at the ulp level, stim sampling and DEM priors may differ with the stim build, and Python-side quantities (numpy `log`, BLAS `ddot` summation order, `log1p`) may differ at the ulp level as well; none of this changes the statistical behaviour. The platform acceptance script fingerprints the circuit, the sampling and the DEM priors so any difference is detected and quantified.
- Platform-independent by construction (verified): row seeds via blake2b-64 with explicit little-endian encoding, `packbits`, the stable sort used at settlement, and manifest and chunk text with uniform LF newlines.
- Provenance caveat: the Windows wheels were cross-compiled from a Linux host and validated under Wine, whose `ucrtbase` is Wine's own implementation and does not represent real Windows, and then with the platform acceptance script on a real Windows 11 machine (blocking groups passed; gate A skipped without `relay_bp` 0.1.0); the platform acceptance script is the authority on each new machine.

## What the tests verify

- `decoder_soft_output_filter/tests/test_relay_bc_gates.py`: per-row seeded decoding of the corpus under its two frozen parameter sets ("prod", an intermediate BC(3,7) set that is not the Table V set, and "alt"); a row-by-row bitwise comparison of the shipped build against the un-accelerated reference build ("prod" f32, "alt", and f64 corpora; observables, success, iteration counts, converged and executed leg counts, decoding quality, decoding and posteriors); a scheduling-independence test (shuffled row order, re-batching, caching, work split across subprocesses versus a one-shot whole-batch decode); and `test_installed_builds`, which pins the installed extension-module hash to the vendored value.
- `decoder_soft_output_filter/tests/platform_acceptance.py`: the platform acceptance script - blocking environment and decode checks plus a formal-run smoke test, and reference statistics covering corpus differences, the libm fingerprint, and circuit and sampling fingerprints.
