# Testing

All commands run from the repository root with one of the CPU stacks installed
(`requirements/cpu.txt` on Linux, `requirements/cpu-windows.txt` on Windows).

## Quick checks

```bash
python -m pytest -q                 # repository checks: 11 tests (10 passed, 1 skipped without `MAGNA_C2_ORIGINAL_PATCH`)
python tools/run_checks.py --quick  # the above + 24 data anchors
```

The skipped repository check is the full comparison of the derived magna c2 patch
with the original patch, which is not shipped; it runs only when
`MAGNA_C2_ORIGINAL_PATCH` points to a copy of that patch (`vendor/magna/PROVENANCE.md`).

`tools/run_checks.py --list` lists the CPU suites (the root suite `tests/` and the
eight module suites below). Without `--quick` it runs all of them and prints a
summary; `--only NAME` runs one suite.

## CPU module suites

Measured on a clean Linux x86-64 environment (CPython 3.13.11, CPU stack from
`requirements/cpu.txt`):

| Suite | Command | Expected | Observed |
|---|---|---|---|
| stage 1 | `python -m pytest steane_code_cultivation/tests -q` | 91 passed | 12.6 s |
| decoder | `python -m pytest decoder_soft_output_filter/tests -q` | 51 passed, 3 skipped | 4:04 |
| magna | `python -m pytest magna_accel/tests -q` | 18 passed, 1 skipped | 12.7 s |
| switching | `python -m pytest switching/tests -q` | 271 passed, 4 skipped | 2:51 |
| code level | `python -m pytest verification/code_level/tests -q` | 34 passed | 11:16 |
| circuit level (fast suite) | `python -m pytest verification/circuit_level/tests -q` | 45 passed, 4 skipped | 21:39 |
| circuit figures | `python -m pytest verification/circuit_figures/tests -q` | 2 passed | seconds |
| route 2 CPU | `python -m pytest route2production_gpu/tests route2production_gpu/campaign/tests -q` | 194 passed, 2 skipped | 7 s |
| **module total** (the eight suites above) | | **706 passed, 14 skipped** | tens of minutes |
| **`run_checks.py` total** (module total + root suite: 10 passed, 1 skipped) | `python tools/run_checks.py` | **716 passed, 15 skipped** | tens of minutes |

The circuit-level fast suite (about 22 minutes) includes exact enumerations that take 8-9 minutes each;
this is expected. The `CIRCUIT_LEVEL_SLOW` groups (90 minutes to about 4 hours) and
anything marked `gpu` are not part of this matrix; see the module README before
enabling them.

The same suites on Windows 11 x86-64 (CPython 3.13.13, `requirements/cpu-windows.txt`
plus the vendored Windows wheels; times measured on a 24-core laptop CPU):

| Suite | Result | Observed |
|---|---|---|
| stage 1 | 91 passed | 17 s |
| decoder | 40 passed, 12 xfailed, 2 skipped (Linux-pinned `ldpc` bitwise tests; see notes) | 32:41 |
| magna | 18 passed, 1 skipped | 15 s |
| switching | 271 passed, 4 skipped | 8:41 |
| code level | 34 passed | 14:37 |
| circuit level | 45 passed, 4 skipped | 27:08 |
| circuit figures | 2 passed | 13 s |
| route 2 CPU | 193 passed, 3 skipped | 18 s |
| **module total** | **694 passed, 12 xfailed, 14 skipped** | |
| **`run_checks.py` total** (+ root suite: 9 passed, 2 skipped) | **703 passed, 12 xfailed, 16 skipped** | 1:23:06 |

The 12 decoder xfails are the wheel-identity, corpus, fuzz and edge tests whose
reference data pin the Linux `ldpc` build;
`decoder_soft_output_filter/tests/platform_acceptance.py` is the decoder's platform
check for Windows; with the PyPI build its blocking groups E, C, D and R pass, and gate A
reports SKIP because `relay_bp` 0.1.0 is not installed (it is not part of the release). The
decoder suite is the one that is much slower on Windows (about 8 times the Linux time
here, because the PyPI MSVC `ldpc` build is slower); switching and the route-2 CPU suite
took about 3 times the Linux time, the other suites 1.4 times or less.

The root entry is deliberately separate: `pytest.ini` limits bare `pytest` to
`tests/`, so the repository checks stay fast.

## Data anchors and manifests

```bash
python data/route2/verify_curated.py
(cd data && sha256sum -c MANIFEST.sha256)
(cd data/route2 && sha256sum -c MANIFEST.sha256)
(cd route2production_gpu/assets && sha256sum -c MANIFEST.sha256)
```

## Platform notes

- Linux x86-64 with CPython 3.13 is the reference platform for all CPU suites.
- Windows setup: use a CPython 3.13 environment from `requirements/cpu-windows.txt`
  plus the two vendored Windows wheels. Run Python with `-X utf8` (or set
  `PYTHONUTF8=1`): the scripts print UTF-8 diagnostics and the Windows default
  text encoding is not UTF-8. Reference-pinned text artifacts are written
  UTF-8/LF explicitly by their generators; helpers whose bytes are not gated may
  use the platform default.
- On Windows x86-64 the repository checks are 9 passed and 2 skipped (the two
  `posix_only` magna patch-chain checks, one of which is also the optional full
  c2 patch comparison). The route-2 CPU face is 193 passed and 3 skipped: the
  symbol check of the built native extension, the replay check that needs a
  prior GPU replay directory (`R2P_REPLAY_DIR`), and the symlink test when the platform does not
  grant symlink-creation privilege.
- CPU decoder outputs are deterministic within one platform; cross-platform
  bitwise equality is not claimed for the route-1 CPU stack (see the root
  README). The PyPI MSVC `ldpc` build is not bitwise-identical to the vendored
  Linux wheel, so the decoder's Linux-pinned wheel-identity, corpus, fuzz and
  edge tests (12) are marked xfail on Windows. Run
  `decoder_soft_output_filter/tests/platform_acceptance.py` as the decoder's
  platform check on Windows; its blocking groups E, C, D and R pass with the PyPI
  build, and gate A reports SKIP without `relay_bp` 0.1.0. The decoder suite
  skips 2 tests on Windows against 3 on Linux: the two gate-A tests need
  `relay_bp` 0.1.0 on both platforms, and `test_installed_builds` skips only on
  Linux when `relay-bp` is not installed.
- The other skips are the same on both platforms: the slow groups of magna (1),
  switching (4) and circuit level (4), which their environment switches enable.
- The exact stage-1 enumerations are slow on Windows: the two single2 runs took
  between about 7 and 18 minutes each in different Windows runs, against 5-6
  minutes on Linux, so the harness allows up to 40 minutes per enumeration.
- Two fixed-seed Monte Carlo comparisons are not byte-exact across platforms:
  the volume resample survival fractions (same seed/shots, 5 sigma) and the
  connectivity 7-round le3 retention (1e-9 relative). Their seeds, shots,
  reference constants, circuit md5s and integer counts are still checked exactly.
  The Appendix-B lemma check prints round-off diagnostics (about 1e-15) whose
  digits depend on the BLAS build; values at or below 1e-12 may differ, every
  other number in that output is compared exactly.
- There is no CI service in this repository. The test suites, the data anchors
  and the pinned manifests are the release checks.
