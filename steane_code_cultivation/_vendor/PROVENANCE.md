# PROVENANCE — vendored `gen` / `cultiv`

## Source

Craig Gidney, Noah Shutty, Cody Jones, "Data for 'Magic state
cultivation: growing T states as cheap as CNOT gates'" (companion code of
arXiv:2409.17595), Zenodo record 10.5281/zenodo.13777072, subtree `code/src/`.
The record carries a single record-wide license, **CC BY 4.0**; the license
text is reproduced verbatim at `THIRD_PARTY_LICENSES/LICENSE.gidney` in the
repository root. This directory is an adapted (trimmed) copy of that code;
per CC BY 4.0 the adaptation is noted below.

## Why vendored

The formal entry point (`run_formal.py`) must be self-contained: the circuits
are generated at run time by the vendored `gen` package rather than depending
on an external read-only checkout.

## What was kept and how it was changed

| Kept | Upstream location | Changes relative to upstream |
|---|---|---|
| `gen/` (`_chunk` + `_layers` + `_util.py` + `_chunk/_test_util.py` as needed) | `gen/` | `__init__.py`: three visualization imports dropped (they pull in pygltflib); `_chunk/_chunk.py` and `_layers/_rotation_layer.py`: top-level `import sinter` replaced by `from gen import _sinter_compat as sinter` (see below); everything else verbatim; `*_test.py` removed |
| `gen/_sinter_compat.py` | — | new file: an eight-line stand-in for `sinter.group_by`, the only sinter function that the vendored `gen` calls (three call sites: two in `_chunk/_chunk.py`, one in `_layers/_rotation_layer.py`); same semantics as sinter's `group_by` (dict of key -> list in first-appearance order) |
| `cultiv/_construction/_color_code.py` | same name | verbatim |
| `cultiv/_construction/_cultivation_stage.py` | same name | verbatim |
| `cultiv/_construction/_injection_stage.py` | same name | verbatim |
| `cultiv/_construction/_integration.py` | same name | trimmed: only `make_inject_and_cultivate_circuit` + `flow_to_extra_coords` + `BASIS_COLOR_TO_EXTRA_COORDS`; the escape/surface/end2end families and their imports removed |
| `cultiv/__init__.py`, `cultiv/_construction/__init__.py` | — | new slim re-export files |

Not vendored: `latte/` (unused), the decoding / statistics / visualization
families of `cultiv` (unused), the visualization family of `gen` (unused).

In addition to the upstream-relative changes above, this copy carries
comments of its own (such as the header of `_integration.py`) that describe
the trimming. The sinter stand-in makes the upstream import chain work without
sinter / pymatching / chromobius / pygltflib installed.

## Regression check

`tests/test_injection_circuit_byte_level.py` compares the six circuits built
through the vendored code byte-for-byte (after CRLF normalization) against the
pinned reference circuits in `tests/baseline/` (`sha256` values pinned by
`tests/test_baseline_fixtures.py`).

The reference circuits are CRLF text files. For each injection style
(`bell` = `gidney_d3_cult`, `unitary`, `degenerate`), the plain file is the
noiseless circuit `injection_circuit.make_cultivation_circuit(inject_style=...,
check="double", schedule="gen")` and the `_noisy` file is that circuit after
`make_noisy_circuit(p=1e-3)`, i.e. gen's
`NoiseModel.uniform_depolarizing(1e-3).noisy_circuit_skipping_mpp_boundaries`.
The test checks that the vendored code, called through `injection_circuit.py`
with the installed stim version, reproduces these files; it does not run the
unmodified upstream code, and the script that first wrote the files is not part
of this release. The `unitary` pair has the same sha256 values as the
`cult_noiseless.stim` / `cult_noisy.stim` that
`run_formal.py --check double --schedule gen` writes
(`tests/test_formal_circuit.py::test_double_gen_circuit_file_hashes` pins the
same values).
