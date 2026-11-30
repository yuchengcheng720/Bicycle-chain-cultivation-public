# Vendored ldpc wheel (2.4.1+bc.osdcs1)

This directory vendors a patched Linux wheel of [ldpc](https://github.com/quantumgizmos/ldpc)
(the `BpOsdDecoder` package). The patch replaces the implementation of the
combination-sweep stage of ordered statistics decoding (OSD-CS) with a faster one. It is a
pure optimization: the candidate set, candidate order, weights, and the strict `<` update
rule are unchanged, and decoded output is bitwise identical to the PyPI release
`ldpc==2.4.1` (same upstream commit, same machine; argued in PROVENANCE; checked bitwise on the
shipped corpus on one machine).

The fast path activates only for combination sweep with `0 < osd_order <= k` and
`m*n <= LDPC_BC_OSDCS_FAST_MAX_MN` (compile-time default `2^26 = 67108864`). OSD-0, OSD-E,
order 0, and oversized problems run the original upstream code.

## Files

| File | Purpose |
|---|---|
| `README.md` | this file |
| `PROVENANCE.md` | upstream identity, hashes, build recipe, precision argument |
| `ldpc-2.4.1-bc.osdcs1.diff` | the patch, applied on top of the pinned upstream commit |
| `upstream_files.sha256` | sha256 of the upstream files before patching, verified by the build script |
| `build_wheel.sh` | reproducible Docker build of the cp313 manylinux wheel |
| `sortcheck.cpp` | sort-equivalence harness: patched sort vs host glibc `qsort` vs `std::stable_sort` |
| `wheels/ldpc-2.4.1+bc.osdcs1-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl` | the prebuilt wheel |

License: MIT (Copyright (c) 2024 Joschka Roffe). A copy is kept at
`THIRD_PARTY_LICENSES/LICENSE.ldpc` (repository root) and inside the wheel
(`dist-info/licenses/LICENSE`).

## Installing (glibc Linux x86-64, CPython 3.13)

From this directory:

    python -m pip install --no-deps --force-reinstall \
        wheels/ldpc-2.4.1+bc.osdcs1-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl

Dependencies are those of PyPI `ldpc==2.4.1`; with `--no-deps` they must already be
satisfied in the target environment. Verify the wheel:

    sha256sum wheels/ldpc-2.4.1+bc.osdcs1-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl
    # expected: 6e3c0038555552099c8dba0c9486e80a54c459d89e05f686dd30c9d38c4cc4bb

After installing, and whenever the wheel is installed on a new machine, run the equivalence
test from the repository root:

    python -m pytest decoder_soft_output_filter/tests/test_ldpc_osd_corpus.py

## Windows x86-64

No patched Windows wheel exists, and the patch changes speed only, not output. On Windows
install the PyPI original:

    python -m pip install ldpc==2.4.1

The PyPI Windows build (MSVC: UCRT `log`, MSVC `qsort`) does not match the Linux builds
bit for bit, so the Linux-generated test expectations do not hold on Windows; the
affected decoder tests are marked xfail there.

## Rebuilding the wheel

The upstream source is not vendored; obtain it with git at the pinned commit (the PyPI
sdist of 2.4.1 is incomplete and cannot be used). Clone it to a directory `<ldpc_src>` outside
this repository; `.gitignore` does not cover a clone inside the working tree:

    git clone https://github.com/quantumgizmos/ldpc.git <ldpc_src>
    git -C <ldpc_src> checkout d3429964cd4ffe1abfc041c6ec8b8425cb174f40

Then, from this directory, with Docker available:

    bash build_wheel.sh <ldpc_src> <output-dir>

The script verifies the checkout commit and cleanliness and checks it against
`upstream_files.sha256`; applies the diff to a temporary copy (the checkout itself is never
modified; `TMPDIR` is honored); builds inside the manylinux_2_28 image pinned by digest with
GCC 14.2.1 and pinned build dependencies (numpy 2.5.3, Cython 3.2.2, setuptools 80.9.0,
wheel 0.45.1, auditwheel 6.4.0); sets `SOURCE_DATE_EPOCH` to the upstream commit time,
which makes two consecutive builds byte-identical; repairs the wheel with auditwheel; and
writes the wheel, its sha256, and a build log to `<output-dir>`; a successful rebuild must
reproduce the wheel sha256 in `PROVENANCE.md`.

## sortcheck.cpp

`sortcheck.cpp` checks the ordering half of the patch: on random arrays full of ties,
signed zeros, infinities, and NaN, it compares the patched glibc-merge replica against the
host glibc `qsort` and against `std::stable_sort`. Build it against the patched sources:

    g++ -O3 -std=c++20 -march=x86-64 -mtune=generic -fno-strict-overflow -ffp-contract=off \
        -I<patched-src_cpp-dir> sortcheck.cpp -o sortcheck && ./sortcheck

Reference outcome: over 60000 arrays the replica matches `qsort` exactly; `std::stable_sort`
diverges on NaN-containing inputs (counts in `PROVENANCE.md`), which is why it was not used.
