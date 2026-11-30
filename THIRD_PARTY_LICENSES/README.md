# THIRD_PARTY_LICENSES

Licences of third-party material in this repository. The upstream source, patches
and wheels under `vendor/`, the adapted code under `steane_code_cultivation/_vendor/`
and the third-party-derived files of `route2production_gpu/` listed below are not
covered by the MIT licence of the repository; each follows the licence of its
upstream package. The table also lists attributions for files of the authors that
keep the MIT licence (rows that say so) and third-party data values.

The files under `vendor/` that the authors of this repository wrote themselves
are covered by the MIT licence of the repository: the documents (`README.md`,
`PROVENANCE.md`, `SERIES`), the build and preparation scripts (`build_wheel.sh`,
`build_wheel_win.sh`, `build_native.sh`, `prepare_source.sh`), the anchor lists
(`upstream_files.sha256`), the test harness `vendor/ldpc/sortcheck.cpp` and the
Windows link shim `vendor/magna/win_pctype_shim.c`. The upstream source
tarball, the patch and diff files (including the header
`vendor/magna/sample_selected_many.hpp` that the selmany1 diff adds) and the
wheels built from them follow the upstream licences in the table below.

| File | Package | Licence | Notes |
|---|---|---|---|
| `LICENSE.gidney` | `gen` / `cultiv` code adapted in `steane_code_cultivation/_vendor/` (Gidney, Shutty and Jones, Zenodo record 10.5281/zenodo.13777072) | CC BY 4.0 | Record-wide licence of the upstream code. The adapted copy and every change are documented in `steane_code_cultivation/_vendor/PROVENANCE.md`. The `zflag` check circuit text `_ZFLAG_TEXT` of `steane_code_cultivation/check_variants.py` is adapted from the double-check circuit this code produces; its changes are listed in the comment above the text |
| `LICENSE.ldpc` | `ldpc` (upstream 2.4.1, patched as `2.4.1+bc.osdcs1`) | MIT | Copyright (c) 2024 Joschka Roffe. Copy of the upstream `LICENSE`; the wheel also carries it in `dist-info/licenses/LICENSE` |
| `LICENSE.relay-bp` | `relay-bp` (upstream 0.2.2, patched and renamed as `relay_bp_bc 0.2.2+bc.fast1`) | Apache-2.0 | Canonical Apache Licence 2.0 text. The upstream sdist declares Apache-2.0 in `pyproject.toml` but ships no licence file, so this copy is provided here. Modified files carry the §4(b) modification statements required by Apache-2.0 — see the patch files and `PROVENANCE.md` under `vendor/relay_bp_bc/` |
| `LICENSE.magna` | `magna` (upstream 0.1.0, patched as `0.1.0+bc.selmany1`) | MPL-2.0 | Copy of the upstream `LICENSE`; the wheel also carries it. MPL-2.0 obligations for modified files are met by shipping the upstream source tarball, the full patch series and the new header under `vendor/magna/` |
| `LICENSE.magna` | Python transcriptions of magna (https://github.com/itpyi/magna, commit 5684747): `route2production_gpu/seam/gpu_driver/mg{algebra,bits,certificate,contraction,experiment,network,phase,scalar,state}.py` | MPL-2.0 | Each file carries the MPL-2.0 notice and names the magna source files it transcribes |
| `LICENSE.magna` | Reimplementations of magna logic: `route2production_gpu/seam/gpu_driver/torch_engine.py` (PyTorch), `derive_gpu.py` (NumPy) and `route2production_gpu/seam/bench_tasks.py` (Python; its exact-scalar derivation reimplements magna logic, and the file is MPL-2.0) | MPL-2.0 | Each file carries the MPL-2.0 notice and names the magna source files whose logic it reimplements |
| `LICENSE.tridec` | `tridec` (https://github.com/bledden/tridec; a patched snapshot preceding 0.2.2, author Blake Ledden): `route2production_gpu/relay/tables/edge_tables.py`, `route2production_gpu/kernels/relay_sched/kernel.cu`, the Triton min-sum kernels of `route2production_gpu/sector/sector_bpgpu.py` | Apache-2.0 | Copy of the licence shipped in the tridec 0.2.2 distribution. Each derived file carries an attribution and modification statement (Apache-2.0 §4(b)) |
| `LICENSE.ldpc` | BP semantics of ldpc 2.4.1 (`src_cpp/bp.hpp`, `bp_decode_parallel`), replicated operation by operation in `route2production_gpu/sector/sector_bpgpu.py` | MIT | The file names the ldpc source it follows |
| — | Conventions of the CUDA sampler of magna PR #5 (https://github.com/itpyi/magna/pull/5): the Philox stream addressing and the exact-numerics rule followed by `route2production_gpu/seam/gpu_driver/philox_sampler.py`, `nvrtc_engine.py` and `twopass_gpu.py` | — | The conventions are followed; no code of the pull request is copied. The files are MIT like the rest of the authors' code and name the pull request |
| `LICENSE.relay-bp` (canonical Apache-2.0 text; `LICENSE.gidney` is the CC BY 4.0 licence of a different record and does not apply here) | Data values from `assets/emulated-historical-stats.csv` of `magic-state-cultivation` (https://github.com/Strilanc/magic-state-cultivation, commit 871e68f), extracted into `overhead_comparison/data/gidney_points_p1e-3.csv` | Apache-2.0 | Licence of the upstream repository. The authors' CC BY 4.0 (`LICENSE-DATA`) covers only the extraction and arrangement; source and extraction script in `overhead_comparison/README.md` |
| — | Data values read from a figure of Chen et al., arXiv:2503.18657 (`LER_results_MSC_comparison.pdf` of the v1 source), extracted into `overhead_comparison/data/chen_points_p1e-3.csv` | arXiv non-exclusive distribution licence (of the paper) | The authors' CC BY 4.0 (`LICENSE-DATA`) covers only the extraction and arrangement; source and extraction script in `overhead_comparison/README.md` |

The vendored wheels are machine code built from the patched sources documented in each
`vendor/*/PROVENANCE.md`; the licences above apply to those sources and to the wheels.
