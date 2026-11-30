# vendor/magna - patched magna tensor-network true-T simulator

This directory vendors a patched build of [magna](https://github.com/itpyi/magna)
(PyPI `magna-quantum`), the tensor-network true-T simulator of arXiv:2610.22315.
The patches add a batched native entry point, `_native.sample_selected_many`,
so many fault combinations can be sampled from one prepared circuit without
re-entering Python per draw; results are bit-for-bit identical to calling the
existing single-shot interface per group.

Two artifacts are shipped:

1. **selmany wheel** - `magna_quantum-0.1.0+bc.selmany1` (Linux and Windows,
   CPython 3.13), built from the selmany1-only tree; installed with
   `--no-deps` after the PyPI pins of `requirements/cpu.txt` (commands in that
   file's header) and used by the CPU-side exact-T helpers.
2. **Full patch chain** - five steps (selmany1 -> selmany2 -> selmany3 -> c2
   -> v5) applied in order with `patch -p1` onto upstream commit
   `56847478c840395735146ef1e1ccdc3d8aedc10f`; it rebuilds the v5 native core
   used by the route-2 GPU reproduction chain (host build via
   `build_native.sh`). The intermediate "shotpar" (v4) patch is not shipped:
   v4 and v5 are siblings (both based on the post-c2 tree; v5 = v4 plus one
   default-flag flip), so they cannot be stacked.

## Layout

| File | Purpose |
|---|---|
| `README.md`, `PROVENANCE.md`, `SERIES` | this guide; facts and hashes; ordered patch list with fingerprints |
| `magna-5684747-src.tar.gz`, `upstream_files.sha256` | upstream source subset; pre-patch sha256 anchors of the five upstream files that selmany1 modifies |
| `magna-5684747-bc.selmany1.diff`, `magna-5684747-bc.selmany2.diff`, `magna-5684747-bc.selmany3.diff`, `devbuild_c2_delta.patch`, `v5.patch` | the five patch steps, in order |
| `sample_selected_many.hpp`, `win_pctype_shim.c` | new binding file added by selmany1 (standalone copy); Windows-only link shim (see below) |
| `prepare_source.sh`, `build_native.sh`, `build_wheel.sh`, `build_wheel_win.sh` | build scripts |
| `wheels/` | the shipped wheels |

## Installing the wheel

CPython 3.13 only. Linux x86-64 with glibc (the wheel carries the
manylinux_2_24 / manylinux_2_28 tags) or Windows x86-64; magna declares no
dependencies. On hosts where the wheel cannot install (for example glibc older
than 2.28), build the native core instead (below).

    # Linux
    python -m pip install --no-deps vendor/magna/wheels/magna_quantum-0.1.0+bc.selmany1-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl
    # Windows
    python -m pip install --no-deps vendor/magna/wheels/magna_quantum-0.1.0+bc.selmany1-cp313-cp313-win_amd64.whl

## Preparing patched source

    vendor/magna/prepare_source.sh [-u <stage>] <upstream> <dest_dir>

`<upstream>` may be a clean git checkout at the pinned commit, an unpacked
source tree, or the vendored tarball `vendor/magna/magna-5684747-src.tar.gz`
(this script has no default; `build_native.sh` and `build_wheel.sh` use the
vendored tarball when `-s` is not given). The script first verifies
the anchors in `upstream_files.sha256` (the five upstream files that selmany1
modifies; files modified only by later patches are not anchored) and the fingerprint of every patch in
`SERIES` (md5 or sha256, prefix match); anything missing or mismatched aborts
the run. The default applies the whole chain; `-u <stage>` stops after a named
stage, e.g. `-u selmany1` for the tree the shipped wheels are built from:

    vendor/magna/prepare_source.sh -u selmany1 vendor/magna/magna-5684747-src.tar.gz <tmp>/magna-src

Options go before the two positional arguments (the script parses them with
`getopts`).

## Building the native core (Linux)

    vendor/magna/build_native.sh [-s <upstream>] [-p <python>] [-x <flags>] [-u <stage>] <output_dir>

Compiles the six translation units with the host `g++` in one command (no
containers, no setuptools), default flags `-march=native -flto=auto
-fno-semantic-interposition`. Output: `<output_dir>/magna/` with the Python
package, the `_native*.so` shared object and `BUILD_INFO.txt`, which records
the applied patch series.

A locally rebuilt v5 core is accepted by **bitwise wave replay against the
production ledger** (documented in the route2production_gpu package), not by
matching a fixed sha256: the production core was built with g++ 11.4 and its
sha256 begins `e83bbd8b` (recorded in `data/route2/compliance/identity_*.json`);
a different compiler or CPU is expected to produce a different, still valid,
core once the replay passes.

## Building the wheels

    vendor/magna/build_wheel.sh [-s <upstream>] [-x <flags>] <output_dir>

Builds the portable Linux wheel inside a pinned manylinux_2_28 image,
`SOURCE_DATE_EPOCH` fixed, flags `-g0 -flto=auto -fno-semantic-interposition`
(x86-64 baseline, no `-march`). Two consecutive builds with the original version of this script
were byte-identical; the shipped script was not rebuilt to the same check (`PROVENANCE.md`,
"Build scripts").

    vendor/magna/build_wheel_win.sh [-s <upstream>] [-x <flags>] <output_dir> <download_dir>

Cross-compiles the Windows wheel on a Linux host with the llvm-mingw UCRT
toolchain; downloads are pinned and verified by sha256. The script produces
both cp312 and cp313 wheels; only cp313 is used and shipped here.

## Windows ctype shim

`win_pctype_shim.c` (Windows-only, not part of the magna patch) is linked
into the `.pyd`. libc++ caches the UCRT `__pctype_func()` pointer behind
`ctype<char>::classic_table()`; any later `setlocale()` in the process -
importing numpy is enough - frees the old locale table, the cached pointer
dangles, and `std::regex` character classes then read garbage, making the
magna parser reject every new circuit with `invalid instruction syntax`.
The shim pins a static "C"-locale classification table inside the `.pyd` so
the table can never dangle; the build fails if the `.pyd` still imports
`__pctype_func`.

## Applicability

- Linux x86-64 with glibc (wheel: manylinux tags; native build: bash and a
  host g++).
- Windows x86-64, Windows 10 or newer (the `.pyd` needs only the UCRT shipped
  with the OS). The Windows wheel was checked against Linux under Wine 11.20 and on
  a real Windows 11 machine (`PROVENANCE.md`, "Cross-platform consistency").
- CPython 3.13 only; the historical cp312 Windows wheel is not shipped.

Full facts, hashes, license terms and cross-platform consistency notes are in
`PROVENANCE.md`.
