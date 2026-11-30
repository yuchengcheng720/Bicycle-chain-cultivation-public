# PROVENANCE - vendor/magna

Facts and fingerprints for the vendored, patched magna build. Every hash below
is reproduced exactly as verified at packaging time.

## Upstream

| Item | Value |
|---|---|
| Project | magna, tensor-network true-T simulator (arXiv:2610.22315) |
| Repository | https://github.com/itpyi/magna |
| Pinned commit | `56847478c840395735146ef1e1ccdc3d8aedc10f` (upstream `main` pointed at this commit when vendored; commit tree hash `6c6c1d3605c025548b957a277f73a69f6ad3f81d`) |
| PyPI name | `magna-quantum` |
| Upstream version | `0.1.0` |
| Declared dependencies | none (`dependencies = []`) |

## Vendored source tarball

`magna-5684747-src.tar.gz` is a `git archive` of the pinned commit restricted
to the parts needed for packaging: `pyproject.toml`, `setup.py`, `LICENSE`,
`THIRD_PARTY_NOTICES.md`, `README.md`, `MANIFEST.in`, `docs/software/index.md`
and `core/`, 145 items in total, compressed with `gzip -n`.

- sha256: `af634d0ee527c537b5b9a7dd483ccb2cd3fa19db68ccefabcbfdd0be6a7f9823`
- `examples/`, `tests/` and `scripts/` are excluded: they contain third-party
  circuit files covered by upstream `THIRD_PARTY_NOTICES`, and none of them is
  needed to build the patched package.
- `upstream_files.sha256` holds the pre-patch sha256 anchors of the five
  upstream files that selmany1 modifies (`setup.py`, `pyproject.toml`,
  `core/magna/native/compile/plan.hpp`, `core/magna/native/bindings/bindings.cpp`,
  `core/magna/native/bindings/file_execution_bindings.hpp`); upstream files
  modified only by the later patches are not anchored. `prepare_source.sh`
  verifies these anchors before patching.

## License

The upstream `LICENSE` is **MPL-2.0** (file sha256
`3f3d9e0024b1921b067d6f7f88deb4a60cbe7a78e76c64e3f1d7fc3b779b9d04`; it ships
inside the source tarball and inside the wheels at
`dist-info/licenses/LICENSE`). MPL-2.0 permits redistribution and modification
provided that modified MPL files remain under MPL-2.0 and that source is
provided with executable forms. Both conditions are satisfied here: the
upstream source tarball, the complete diffs of every patch step and the new
`sample_selected_many.hpp` are all shipped in this directory. The new file
`sample_selected_many.hpp` is itself MPL-2.0.

## Patch step 1: selmany1

`magna-5684747-bc.selmany1.diff`, sha256
`a22170a3179c3366f3aa7de75d04de59d18719c2d7e9158187b5c2f6e0c26c43`,
6 files, +57/-3:

| File | Change |
|---|---|
| `core/magna/native/bindings/sample_selected_many.hpp` | **new**, 46 lines, sha256 `b76e7e83aa54e42102f23f497df5c424d21079103461278f70317aa39da535b5`. Batched native entry `sample_selected_many(handle, rng, idx: bytes[int64, count*width], width) -> bytes[float64, count*2]`; C++ inner loop `run.sample(hooks, noise_actions(run.noise, selected))`; each group returns (acceptance, error) from the same `contribution()` as `sample_file_execution(...)['statistics']`, bitwise identical; no existing code path is changed |
| `core/magna/native/bindings/file_execution_bindings.hpp` | one added line: `#include "sample_selected_many.hpp"` (before `file_batch_handle`) |
| `core/magna/native/bindings/bindings.cpp` | one added method-table line registering `sample_selected_many` (`METH_VARARGS`) |
| `core/magna/native/compile/plan.hpp` | one added line: `#include <optional>` (g++ 13/14 compile fix) |
| `setup.py` | adds `-include optional/limits/cstdint/algorithm/cstring` (compile fix); adds the `MAGNA_BC_EXTRA_FLAGS` environment hook, applied to both compile and link, default empty, meaning upstream flags |
| `pyproject.toml` | version `0.1.0` -> `0.1.0+bc.selmany1` |

The standalone copy of `sample_selected_many.hpp` shipped beside the patches
has the same sha256 as the file carried by the patch.

## Patch chain (SERIES)

The five steps apply in order with `patch -p1` onto upstream commit
`56847478c840395735146ef1e1ccdc3d8aedc10f`:

| # | Stage | File | Fingerprint |
|---|---|---|---|
| 1 | selmany1 | `magna-5684747-bc.selmany1.diff` | md5 `d00628fb9a7e901a8cf9825b975dc452` |
| 2 | selmany2 | `magna-5684747-bc.selmany2.diff` | md5 `985020c4d6fc8986902dbe0d9d66d097` |
| 3 | selmany3 | `magna-5684747-bc.selmany3.diff` | md5 `f2180a33d3fcb392a81eb9a836589c9b` |
| 4 | c2 | `devbuild_c2_delta.patch` | sha256 `ab51f07888a48ecda8c38e6ab71033456086aca2be8dbf1c0ae892fef847584d` |
| 5 | v5 | `v5.patch` | sha256 `511292ba3d7710af24cb06a0d5c7bf69ecf4c08ddd3c3a233c84528e2d72bce1` |

- selmany2 adds `bc_capture`, a single-shot capture entry.
- selmany3 adds the capture-many-supplied stream.
- c2 modifies 8 files and adds 2. The shipped `devbuild_c2_delta.patch` is a
  derived patch whose file headers were rewritten to standard `a/...` and
  `b/...` form so that the whole chain applies uniformly with `-p1`. It was
  verified during release preparation to produce a byte-identical tree to the
  original c2 patch, which required `-p6` because of deep historical header
  paths; the original (sha256
  `020a6f4c9aa4036f99df2c6706be00fe422271468a112c97bd1d5ec3ad8a60c1`) is not
  shipped.
- Hunk-body digest of the original c2 patch:
  `27c35928543e4e1a091b2051770114a123f6946f1a5c2283a2c2055ff1e2f229`.
  Normalisation: split the patch into lines at LF, keeping every line byte for
  byte with its line ending; a line matching `@@ -a[,b] +c[,d] @@` opens a hunk,
  and it plus the following lines up to the announced old/new counts (`b` and
  `d`, default 1; a ` ` line counts for both sides, `-` for old only, `+` for
  new only) are kept, as are `\ No newline at end of file` markers; every other
  line (the `diff ...`, `--- ...` and `+++ ...` file headers) is dropped; the
  kept lines are concatenated in order and hashed with sha256. For this patch
  the result equals simply deleting every line that starts with `diff `, `--- `
  or `+++ `. `tests/test_vendor_integrity.py` checks that the shipped derived
  patch has the same hunk-body digest, so the two patches differ only in their
  file-header lines (paths and timestamps). With the original patch at hand,
  setting `MAGNA_C2_ORIGINAL_PATCH=<path>` additionally runs the full check:
  both patches are applied (`-p6` and `-p1`) to two copies of the selmany3 tree
  and the resulting trees are compared byte for byte.
- v5 is the final step; the native core that sampled the campaign was built from
  this tree and has a sha256 beginning `e83bbd8b` (acceptance is by wave replay,
  see below).
- The intermediate "shotpar" (v4) patch is not shipped and is not part of the
  chain: v4 and v5 are siblings (both based on the post-c2 tree; v5 = v4 plus
  one default-flag flip), so they cannot be stacked.

`prepare_source.sh` checks every fingerprint against `SERIES` (prefix match)
before applying anything, and aborts on a missing or mismatched patch.

## Wheel build method

**Linux** (`build_wheel.sh`): built inside the pinned image
`quay.io/pypa/manylinux_2_28_x86_64@sha256:4131ddd7acb9c6c966af02fe7e71edc51e078c2d41f475966697676430bfa2ae`
(GCC 14.2.1; CPython 3.13 in the container; setuptools 80.9.0, wheel 0.45.1,
auditwheel 6.4.0) with `pip wheel --no-deps --no-build-isolation` followed by
`auditwheel repair`. `SOURCE_DATE_EPOCH=1792085289`.
`MAGNA_BC_EXTRA_FLAGS="-g0 -flto=auto -fno-semantic-interposition"`, a
portable x86-64 baseline: no `-march`, and `-g0` strips the debug info the
sysconfig flags would otherwise add (the `.so` shrinks from about 47.6 MB to
about 2.3 MB). Byte-reproducible: two consecutive builds with the original
script (see "Build scripts" below) produced the same wheel sha256.

**Windows** (`build_wheel_win.sh`): cross-compiled on a Linux host with the
llvm-mingw 20260922 UCRT toolchain (clang/lld 23.1.2) against python.org NuGet
Python headers and libraries; the script pins and verifies every downloaded
component by sha256 before use. libc++ and libunwind are linked statically and
the PE timestamp is zeroed. Byte-reproducible: two consecutive builds with the
original script (see "Build scripts" below) produced byte-identical wheels and
build logs. The script produces both cp312 and cp313
wheels; only cp313 is used and shipped here.

## Build scripts

The shipped wheels were built with earlier versions of the scripts, which
applied only the selmany1 patch. The shipped scripts differ from them as
follows (sha256 of the shipped scripts are pinned in
`tests/test_vendor_integrity.py`):

| Shipped script | Change relative to the original | Original sha256 |
|---|---|---|
| `build_wheel.sh` | one line: `prepare_source.sh` is called with `-u selmany1` | `d9712cee391140d4c256415bbed7dfb41bc770f937d26c2b04f29cdc6ece5bfb` |
| `build_wheel_win.sh` | the same `-u selmany1` line, and one non-ASCII character removed from each of the two comment references to this file's "Windows" section | `bb1c803ded9e29448e3e8df2914dbbfe240d2a933d265c0513214f635b2b7439` |
| `prepare_source.sh` | rewritten: applies the patches listed in `SERIES` in order, verifies their fingerprints, and takes `-u <stage>` to stop after a stage (the original applied selmany1 only) | `b4e677855cc45940b1bd32d26ae4ba0fef5ec4642fe82cd0d965cdabf52a79fc` |
| `build_native.sh` | rewritten: builds from the full series by default (`-u` to truncate) and records the applied series in `BUILD_INFO.txt`; same compile flags | `5a242758a2256c8e038912abf7d8cbceb374c6bdee27399a3dd91a240d5567cc` |

With `-u selmany1` the shipped `prepare_source.sh` applies the same single
patch as the original. The byte-reproducibility statements above were verified
with the original `build_wheel.sh` and `build_wheel_win.sh`; the shipped
scripts were not separately rebuilt to the same check. `prepare_source.sh`
applying the full chain is exercised by
`tests/test_vendor_integrity.py::test_magna_patch_chain_applies` (marked slow).

## Windows downloads

`build_wheel_win.sh` expects five files in `<dl_dir>` and verifies each sha256
before use. They can be fetched into the current directory with the commands
below; run them from `<dl_dir>`, a directory outside this repository:

```bash
cd <dl_dir>
curl -sSLf -o llvm-mingw-20260922-ucrt-ubuntu-22.04-x86_64.tar.xz \
  https://github.com/mstorsjo/llvm-mingw/releases/download/20260922/llvm-mingw-20260922-ucrt-ubuntu-22.04-x86_64.tar.xz
curl -sSLf -o python.3.12.10.nupkg https://api.nuget.org/v3-flatcontainer/python/3.12.10/python.3.12.10.nupkg
curl -sSLf -o python.3.13.12.nupkg https://api.nuget.org/v3-flatcontainer/python/3.13.12/python.3.13.12.nupkg
pip download --no-deps --only-binary :all: -d . setuptools==80.9.0 wheel==0.45.1
```

| Download | sha256 |
|---|---|
| `llvm-mingw-20260922-ucrt-ubuntu-22.04-x86_64.tar.xz` | `bb7bb7654b33d5aa8712acb837c963b2e0c56352560c76105270a3268c665c21` |
| `python.3.12.10.nupkg` | `0eb85c2dfccccf1b17352de4c397f69194035b7d37149eacc16f1147d93de3b8` |
| `python.3.13.12.nupkg` | `389c0228afbb3530f6cd079f5cec44139b1441dd51c85ec704f7a63f1c9f3802` |
| `setuptools-80.9.0-py3-none-any.whl` | `062d34222ad13e0cc312a4c02d73f059e86a4acbfbdea8f8f76b28c99f306922` |
| `wheel-0.45.1-py3-none-any.whl` | `708e7481cc80179af0e556bbf0cc00b8444c7321e2700b8d8580231d13017248` |

The first three are the same files as for the relay_bp_bc Windows build
(`vendor/relay_bp_bc/PROVENANCE.md`); setuptools and wheel are the versions
used by the Linux wheel build and serve only `build_py`, the dist-info metadata
and `wheel pack`.

## References in pinned scripts and patches

The build scripts and the patches of `SERIES` are hash-pinned, so their comments keep the
wording of the development build. Comments in the patches (dates, work-package, ledger and
specification references such as `WP4`, `§A`, `gate-1` or `LINUX_TODO.md`) are internal
references of that build and do not correspond to files of this repository. In the scripts:

- `build_wheel.sh`: "same digest as decoder ldpc_patch" means the same manylinux image digest
  as `vendor/ldpc/build_wheel.sh`; "(remote, no docker, ...)" describes the host-native build of
  `build_native.sh`.

- `build_wheel_win.sh` refers twice to `../PROVENANCE.md "Windows"`: the
  Windows material is in this file, sections "Wheel build method" (Windows
  paragraph), "Windows downloads" and "Windows ctype shim".
- `build_wheel_win.sh` refers to
  `decoder_soft_output_filter/_vendor/relay_patch/build_wheel_win.sh`: that
  script ships as `vendor/relay_bp_bc/build_wheel_win.sh`.

## Products

All built from the selmany1-only tree (`prepare_source.sh -u selmany1`).

| Artifact | Size | sha256 |
|---|---|---|
| `wheels/magna_quantum-0.1.0+bc.selmany1-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl` | 1088812 B | `536c35e2481e41b671995ac273333b5416f04697a290d3e5e2092e1078e1ff43` |
| its `magna/_native.cpython-313-x86_64-linux-gnu.so` | - | `b7027352bf1a85424c3cf35dabc17337fa1955a310fec6e27b6df52b89dc14a6` |
| `wheels/magna_quantum-0.1.0+bc.selmany1-cp313-cp313-win_amd64.whl` | 1438640 B | `4c25b9675c9811b9e8855f262023801a44eb971c9a2970bb9af17d51e437580c` |
| its `magna/_native.cp313-win_amd64.pyd` | - | `a66ea83b85b79fc1aed5f5bf15adfe9d3e1c8641bb8d2798dd5cc9bf2d3ee38d` |

The historical cp312 Windows wheel is not shipped; its hashes, for reference
only, are wheel sha256
`1e6228e44560b96559774aac195afad0bc33f108ac01c7f0d706b60b89d4571e` and pyd
sha256 `34a80bb3fbf8923f793747695c86c8cac62a8e264a4e4405643ae4a5c94be3f6`.

The Linux `.so` links only libstdc++, libm, libgcc_s, libpthread, libc and
ld-linux (auditwheel bundled nothing). The Windows `.pyd` imports only
`python313.dll`, `KERNEL32.dll` and the UCRT forwarder DLLs shipped with
Windows 10 or newer; there is no vcruntime140, libc++, libunwind or
libwinpthread DLL.

## Native build and acceptance

`build_native.sh` compiles the six translation units with the host `g++` in one
command (no containers, no setuptools), default flags
`-march=native -flto=auto -fno-semantic-interposition`, and writes
`<output_dir>/magna/` containing the Python package, the `_native*.so` shared
object and `BUILD_INFO.txt`, which records the applied patch series.

- Equivalence: the historical production build script used exactly the same
  compile flags as the defaults of `build_native.sh`.
- Acceptance of a locally rebuilt v5 core is by **bitwise wave replay against
  the production ledger** (documented in the route2production_gpu package),
  not by matching a fixed sha256. The production core was built once with
  g++ 11.4 and the same binary was copied to both sampling machines; its sha256
  begins `e83bbd8b`, as recorded in the build fingerprint of
  `data/route2/compliance/identity_*.json` and in every wave manifest. Because
  the flags include `-march=native`, each build of the same tree gives different
  bytes (an earlier v5 build of the development phase began `7061f1cb`); a
  rebuilt core is valid once the replay passes.

## Windows ctype shim (`win_pctype_shim.c`)

Windows-only link shim, not part of the magna patch. libc++ on MinGW/UCRT
resolves `ctype<char>::classic_table()` to the pointer returned by the UCRT's
`__pctype_func()`, and the classic facet caches that pointer; any later
`setlocale()` in the process (importing numpy is enough) lets the UCRT free the
old locale table, the cached pointer dangles, `std::regex` character classes
such as `\s` read garbage, and the magna parser reports `invalid instruction
syntax` for every new circuit. The shim defines `__pctype_func` and
`__imp___pctype_func` inside the `.pyd`, returning a static "C"-locale
classification table (UCRT masks; entries 0-127 per the C locale, 128-255
zero). It affects only the libc++ inside this `.pyd` (the `.pyd` exports only
`PyInit__native`), and the build fails if the `.pyd` still imports
`__pctype_func`.

## Cross-platform consistency

Scope: the Windows wheels were compared with the Linux wheel under Wine 11.20
(Windows 10 emulation, python.org NuGet Python 3.12.10 and 3.13.12; Wine's
`ucrtbase` is Wine's own implementation) and, for the cp313 wheel, on a real
Windows 11 x86-64 machine (CPython 3.13.13), both times with
`magna_accel/tests/platform_acceptance.py` and its `--compare` mode against a
Linux run of the same script. The statements below hold for both comparisons;
on another machine, run the same script and reconcile with `--compare`.

- Exact quantities (the weight-2 fault enumeration and 20000 weight-3 fault
  combinations) were bitwise identical between Windows (Wine and real) and Linux.
- Same-seed sampling: the RNG consumes only raw `mt19937_64` output through
  custom rational-coin and rejection sampling (no `std::*_distribution`), so
  the sampled sequence does not depend on the standard library's distribution
  code; in the compared cases, acceptance and error counts under the same seed
  matched the Linux counts.
- Estimates may differ in their last few ulps: statistics accumulate in
  `long double` and Windows threads default to 53-bit x87 precision (Linux uses
  64-bit). Example (Wine and real Windows): `0.09025` versus
  `0.0902500000000001`. The largest relative difference of an estimate was
  1.1e-15 under Wine and 1.4e-15 on real Windows (up to 9 ulp; standard errors
  up to 2.8e-15). These differences are far below the weight of one count, so
  in the compared cases the counts matched and only the final digits of the
  printed estimates and standard errors differed.
