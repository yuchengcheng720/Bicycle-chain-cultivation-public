# vendor — patched third-party packages

This directory carries the three third-party packages the release depends on beyond plain PyPI
pins, together with their full build chain: upstream provenance, patch series, build scripts and
ready-built wheels. The wheels, the ldpc and relay patches, the magna source tarball, the c2 and
v5 magna patches, `sample_selected_many.hpp`, `win_pctype_shim.c` and the wheel build scripts are
pinned by sha256 in `tests/test_vendor_integrity.py` (which also pins the five licence files
under `THIRD_PARTY_LICENSES/`); the three magna selmany diffs are pinned
through the md5 fingerprints in `magna/SERIES`, which the same test re-verifies. The remaining files
are not hash-pinned: `magna/build_native.sh`, `magna/prepare_source.sh`, `magna/SERIES` itself,
`ldpc/sortcheck.cpp`, the two `upstream_files.sha256` anchor lists and the documents. See each
package's `PROVENANCE.md` for upstream commits, patch contents, build methods and equivalence
arguments.

| Package | What it is | Why patched |
|---|---|---|
| `ldpc/` | `ldpc 2.4.1+bc.osdcs1` (Linux wheel) | OSD-CS fast path: bitwise-identical output to PyPI `ldpc==2.4.1` (argued in PROVENANCE; checked bitwise on the shipped corpus on one machine), only faster |
| `relay_bp_bc/` | `relay_bp_bc 0.2.2+bc.fast1` (Linux + Windows wheels) | PyPI `relay-bp 0.2.2` renamed to an independent package, plus a per-row-seeded entry point and output-preserving speedups |
| `magna/` | `magna-quantum 0.1.0+bc.selmany1` (Linux + Windows wheels) and the five-step patch series for the GPU-chain native core | batched native sampling entry `sample_selected_many` (wheel), capture plumbing for the route-2 GPU chain (full series) |

Python 3.13 only, x86-64. Licences: MIT (ldpc), Apache-2.0 (relay-bp), MPL-2.0 (magna) — see
`THIRD_PARTY_LICENSES/`.

## Installing (Linux)

```bash
python -m pip install -r requirements/cpu.txt
python -m pip install --no-deps \
  vendor/ldpc/wheels/ldpc-2.4.1+bc.osdcs1-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl \
  vendor/relay_bp_bc/wheels/relay_bp_bc-0.2.2+bc.fast1-cp313-cp313-manylinux_2_28_x86_64.whl \
  vendor/magna/wheels/magna_quantum-0.1.0+bc.selmany1-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl
```

## Installing (Windows)

```powershell
python -m pip install -r requirements\cpu-windows.txt
python -m pip install --no-deps `
  vendor\relay_bp_bc\wheels\relay_bp_bc-0.2.2+bc.fast1-cp313-cp313-win_amd64.whl `
  vendor\magna\wheels\magna_quantum-0.1.0+bc.selmany1-cp313-cp313-win_amd64.whl
```

There is no patched Windows ldpc wheel: install the PyPI original (`ldpc==2.4.1`, listed in
`cpu-windows.txt`). The patch changes speed only, not the algorithm, but the PyPI MSVC build
is not bit-for-bit identical to the Linux builds, so the decoder's Linux-pinned corpus tests are
expected to fail there; they are marked xfail on Windows (`decoder_soft_output_filter/tests/test_ldpc_osd_corpus.py`)
and `decoder_soft_output_filter/tests/platform_acceptance.py` is the Windows gate (see
`ldpc/README.md`).

## Wheel checksums (sha256)

| Wheel | sha256 |
|---|---|
| `ldpc/wheels/ldpc-2.4.1+bc.osdcs1-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl` | `6e3c0038555552099c8dba0c9486e80a54c459d89e05f686dd30c9d38c4cc4bb` |
| `relay_bp_bc/wheels/relay_bp_bc-0.2.2+bc.fast1-cp313-cp313-manylinux_2_28_x86_64.whl` | `0fd97fbe738d3b3b89c28cbb2b39cb2793b516a99b6aa241008edb11855d54f4` |
| `relay_bp_bc/wheels/relay_bp_bc-0.2.2+bc.fast1-cp313-cp313-win_amd64.whl` | `090502aa04bda6e4ec23c15d3118ee5fcc4a7c0fc49a6ad7ac19f157ba79603d` |
| `magna/wheels/magna_quantum-0.1.0+bc.selmany1-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl` | `536c35e2481e41b671995ac273333b5416f04697a290d3e5e2092e1078e1ff43` |
| `magna/wheels/magna_quantum-0.1.0+bc.selmany1-cp313-cp313-win_amd64.whl` | `4c25b9675c9811b9e8855f262023801a44eb971c9a2970bb9af17d51e437580c` |

`tests/test_vendor_integrity.py` re-checks these checksums, the patch fingerprints listed in
`magna/SERIES` and the other hash-pinned files listed above on every test run.

## Rebuilding

Each package directory contains its build chain; start from the package `README.md`. The wheel
build scripts run in containers pinned by image digest and set `SOURCE_DATE_EPOCH`; each package's
`PROVENANCE.md` states which builds were checked to be byte-reproducible. The upstream inputs
differ per package: ldpc builds from a git checkout of the pinned upstream commit, relay_bp_bc from
the PyPI `relay-bp 0.2.2` sdist (sha256 checked by the scripts), and magna from the shipped
`magna-5684747-src.tar.gz` (a `git archive` of the pinned commit); the scripts extract or copy the
upstream input and patch the copy. `magna/build_native.sh`, which builds the route-2 GPU-chain
native core, runs on the host compiler without a container and defaults to `-march=native`, so its
output is machine-specific (its acceptance is the wave replay described in `magna/PROVENANCE.md`).
