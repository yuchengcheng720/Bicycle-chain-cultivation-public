# PROVENANCE: vendored ldpc (2.4.1+bc.osdcs1)

Record of origin, hashes, build recipe, and equivalence evidence for the patched ldpc
wheel in this directory. Reader-facing instructions are in `README.md`; this file records
facts.

## Upstream

| Item | Value |
|---|---|
| Project | https://github.com/quantumgizmos/ldpc |
| Commit | `d3429964cd4ffe1abfc041c6ec8b8425cb174f40` |
| Relation to PyPI | this commit is the source of the PyPI release `2.4.1` |
| PyPI sdist | incomplete (files missing); cannot be used for builds; always start from the git checkout |
| Vendoring | upstream source is not vendored at all; `upstream_files.sha256` anchors the touched upstream files pre-patch and is verified by `build_wheel.sh` before patching |

## License

MIT (Copyright (c) 2024 Joschka Roffe). The license text is preserved inside the wheel
(`dist-info/licenses/LICENSE`) and stored at `THIRD_PARTY_LICENSES/LICENSE.ldpc`
(repository root), sha256
`8e3a6c34477756c5abb278c153e25b447edc334145716e83f4ed121beadd03bb`.

## Patch

`ldpc-2.4.1-bc.osdcs1.diff`, sha256
`ef100e4b96d042c5b4e0e8192f98e1a0a4b8fe90f42cd49c0785d309d17577b6`.

| File touched | Change |
|---|---|
| `src_cpp/osd.hpp` | +321 lines, additions only: the OSD-CS fast path; original code retained verbatim |
| `src_cpp/sort.hpp` | +42 / -7, replaces the libc `qsort` dependency with an in-tree replica of glibc's stable merge sort |
| `pyproject.toml` | version `2.4.1` -> `2.4.1+bc.osdcs1` |

Threshold: compile-time macro `LDPC_BC_OSDCS_FAST_MAX_MN`, default `2^26 = 67108864`.
When `m*n` of the parity-check matrix exceeds it, the original upstream path runs
throughout (including candidate strings). The default can be overridden with `-D` at build
time; `0` disables the fast path entirely. The largest decoding matrix in this project
(303 x 4164 = 1261692) is far below the threshold.

## Build method

| Item | Value |
|---|---|
| Image | `quay.io/pypa/manylinux_2_28_x86_64@sha256:4131ddd7acb9c6c966af02fe7e71edc51e078c2d41f475966697676430bfa2ae` (pinned by digest) |
| Compiler | GCC 14.2.1 (Red Hat 14.2.1-11; the PyPI original wheel was built with the -7 build of the same GCC version) |
| Build dependencies (pinned) | numpy 2.5.3, Cython 3.2.2, setuptools 80.9.0 (same Generator as the PyPI original wheel), wheel 0.45.1, auditwheel 6.4.0 |
| `SOURCE_DATE_EPOCH` | the upstream commit time (read from git) |
| Reproducibility | two consecutive builds of the same script were byte-identical |
| Container | `--rm --cpus 4 --memory 8g`; the patched copy is mounted read-only and built inside the container; only the output directory is writable |
| CXX subtlety | setuptools replaces (not appends to) the sysconfig CFLAGS with `$CXXFLAGS` for C++ compiles, so `build_wheel.sh` rebuilds `CXXFLAGS` as sysconfig CFLAGS plus `-ffp-contract=off` |

## Compile flags

Read from the `DW_AT_producer` string of the built extension:

- PyPI original: `-mtune=generic -march=x86-64 -g -O3 -O3 -std=c++20 -fno-strict-overflow -fPIC`
- This build: the same flags plus an explicit `-ffp-contract=off`

No FMA contraction, no fast-math; the patched extension carries no dynamic `qsort`
symbol.

## Products and reference hashes

| Artifact | sha256 |
|---|---|
| Vendored wheel `wheels/ldpc-2.4.1+bc.osdcs1-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl` | `6e3c0038555552099c8dba0c9486e80a54c459d89e05f686dd30c9d38c4cc4bb` |
| Its `ldpc/bposd_decoder/_bposd_decoder*.so` | `d4b817e7c6b71c168222995e3730a2e30654d1c91c47a880ce31856b06978541` |
| Reference: PyPI original `ldpc-2.4.1-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl` | `9a77bcfd3570bc3cda0c429ba9e5b3a4404c422228d3b6fcc1b0e7dee6493cdf` |
| Its `_bposd_decoder*.so` | `1a80697917186afd6544f6a0321ea5be221a436b0a591ad3725bb164fb86a785` |

The inner `.so` sha256 was re-verified after installation into the working environment.
Install: `python -m pip install --no-deps --force-reinstall wheels/<wheel>`.
Rollback: `python -m pip install --no-deps --force-reinstall ldpc==2.4.1` (PyPI original).

## Why the output is bitwise identical (summary; code comments are authoritative)

- Compatible syndrome: dense exact path. Upstream `rref` picks pivots greedily along the
  sorted column order, so the pivot set depends only on the column order, not on which
  rows happen to be selected. Under a compatible syndrome, `lu_solve` returns the unique
  solution supported on the pivot columns, independent of row selection; a dense
  Gauss-Jordan on the bit-packed `[H_perm | s]` therefore yields the same OSD-0 and the
  same candidate solutions. Weights use the same expression `log(1/p_i)` accumulated in
  the same ascending order over the same doubles; candidate order and the strict `<`
  update are untouched. Early truncation (dropping a partial sum that has already reached
  the current minimum) is enabled only when all weight terms are `>= 0`: adding
  non-negative doubles never decreases an IEEE sum, so no comparison outcome changes.
- Incompatible syndrome: upstream replay plus linearity. Here row selection would
  matter, so the patch runs upstream `rref` and `lu_solve` unchanged for OSD-0, then uses
  that `lu_solve` is GF(2)-linear in its right-hand side (zero-initialized state, XOR
  only): every candidate equals `x0` XOR the XOR of the `lu_solve` images of the chosen
  non-pivot columns, and all images are produced at once by replaying the upstream
  forward/back-substitution loops with bitsets.
- Candidate-string implicitization. Under the fast-path conditions the `k` unit strings
  and `C(order,2)` pair strings are no longer materialized (about 15 MB saved per decoder
  at `k` around 3870); they are enumerated from the construction-time `(k, order)`,
  matching upstream semantics where the `osd_order` / `osd_method` setters do not re-run
  `osd_setup`. `osd_order > k` (an out-of-bounds write upstream), OSD_E, OSD_0, and
  `order = 0` never enter the fast path; a rank that disagrees with the construction-time
  `k` (possible only if the pcm was mutated) falls back to materializing candidate
  strings exactly as upstream does.
- Ordering independent of host libc. glibc `qsort` (a stable top-down merge,
  `msort_with_tmp`, while the buffer is at most a quarter of physical memory) is replaced
  by a step-by-step replica: same comparator, same `n1 = n/2` split, same rule of taking
  the left element when `cmp(left, right) <= 0`. The resulting permutation is identical
  for any input, including NaN soft decisions where the comparator is not a strict weak
  ordering, so results no longer depend on the host libc. `std::stable_sort` was rejected:
  without NaN it matches `qsort` (a stable sort of a strict weak order is unique), but
  with NaN its different merge tree (insertion-sorted blocks, bottom-up merges) yields
  different permutations. `glibc_msort` is written from the algorithm (split, recursive
  sort of both halves, left-preferring merge, copy back) to reproduce glibc's merge order;
  it contains no glibc source.

References in the pinned patch: the comment in `src_cpp/sort.hpp` of
`ldpc-2.4.1-bc.osdcs1.diff` points to `_vendor/ldpc_patch/README.md` for the sort
verification; in this release that material is this section and the next one, and the
harness is `sortcheck.cpp`. Other comments in the patch keep the wording of the development
build; they do not refer to files of this repository.

## Equivalence evidence

Sort harness (`sortcheck.cpp`): 60000 random arrays with abundant ties, signed zeros, and
infinities, 19192 of them containing NaN.

| Comparison | Differing permutations |
|---|---|
| patched replica vs host glibc `qsort` | 0 of 60000 |
| `std::stable_sort` vs `qsort`, arrays without NaN | 0 |
| `std::stable_sort` vs `qsort`, arrays with NaN | 12385 of 19192 |

Decode corpus tests (`decoder_soft_output_filter/tests/test_ldpc_osd_corpus.py` in this
repository; 14 test items). Expected outputs were produced with the PyPI original wheel
(its version and inner `.so` sha256 verified) and must be reproduced bit for bit. Corpus
composition:

| Category | Calls | Notes |
|---|---|---|
| Real decode calls, first circuit generation | 10010 | 7366 entered OSD |
| Real decode calls, current circuit | 22009 | 17816 entered OSD |
| LLR variants (quantized / uniform / sampled) | 3000 each, per circuit | derived from the real calls |
| Random problems | 1500 + 500 | 84.6% / 88% incompatible syndromes |
| Fuzz: random small matrices x 12 order/method settings | 36000 | 25286 entered OSD; 11.4% incompatible; 3820 OSD-E calls entered OSD |
| Boundary problems | 261 in 27 groups | zero syndrome; order == k; full-rank break; tall matrices; p = 1 / 0 / 1.5 / NaN / 1e-300 / 5e-324; all-0.5 inputs; single zero/nonzero columns; empty and duplicate columns; order 1; mutating `osd_order`/`osd_method` after construction; OSD_E; OSD_0; `ms_scaling` 0 with 100 rounds; row-rank-deficient incompatible systems |

Corpus fixtures: `ldpc_osd_corpus_inputs.npz` (685298 B, md5
`118affad16887abcbd5a7de7ca7025ff`) and `ldpc_osd_corpus_expected.npz` (821515 B, md5
`4a37d1f0db18e89f18fa08e355165297`), shipped alongside the tests.

Bitwise equivalence after install is re-checked by
`decoder_soft_output_filter/tests/test_ldpc_osd_corpus.py`. Run it on any new machine before
starting production decoding.

## Scope

- Platform: glibc Linux x86-64, CPython 3.13. On Windows x86-64 use the PyPI original
  `ldpc==2.4.1` (see `README.md`).
- `log` is taken from the host libm, exactly as upstream; the bitwise-identity claim is
  "patched == original on the same machine".
- Cross-platform: the Windows PyPI build is an MSVC build (UCRT `log`, MSVC `qsort`,
  which is not a stable sort), so Linux and Windows decode outputs are not expected to
  match bit for bit.
