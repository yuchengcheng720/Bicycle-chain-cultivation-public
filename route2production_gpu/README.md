# route2production_gpu

Route-2 (true T blocks) GPU production sampling package: the single production route
of the GPU pipeline. The package holds the production path without experimental arms,
switches or fallbacks; every constant is centralized in `config/`. A few constants are
not read by this build and keep the values recorded in the production identity records
(`algo.defaults`; see `config/campaign.py`). The release constants differ from those
records in three keys only (listed in `docs/MAPPING.md`), so the release `defaults_sha`
differs from the recorded one.

Path notation: `./docs/…` means the in-package docs directory.

## Production chain

```
sampler/  (patched magna core, true-T two-pass sampling)
  → seam/bench_twopass_fullgpu  (phases A/B/C; --seed --n-total --chunk --production-out [--store])
      → seam/decode_seam.GpuDecodeBackend
          → relay/  (Relay-BP, native CUDA kernels/relay_sched)
          → sector/ (soft-output BP screen, Triton)
          → osd/    (OSD, GE native kernel kernels/ge_micro + Triton tie-break kernel)
  → seam/bench_store  (chunk content digest, wave_reduced.npz)
→ campaign/rollup + campaign/settle_hist  (wave merge and settlement, pure CPU)
```

Acceptance: a **bitwise replay check** —
rerun a wave with its public seed; the accepted count and the wave `chunk_digest_sha`
must equal the production ledger. The pinned reference values (both replay waves) live in
`tests/test_replay_reference.py`.

## Layout

| Directory | Contents |
|---|---|
| `config/` | all algorithm and execution constants (`decode.py`, `driver.py`, `campaign.py`, aggregated by `defaults.py`), each with a short comment on its role |
| `kernels/` | sources of the two native CUDA extensions (relay_sched, ge_micro); interface: `./docs/KERNEL_INTERFACE.md` |
| `relay/`, `sector/`, `osd/`, `seam/` | decode stack and bench |
| `sampler/` | patched magna core loading contract and capture contract |
| `campaign/` | two-level identity, wave merge (rollup), settlement (settle_hist), hierarchical aggregation |
| `tools/` | chunk content digest |
| `assets/relay_out/` | shipped fixtures: schedule, data, prescreen and philox row tables (`assets/MANIFEST.sha256`) |
| `tests/`, `campaign/tests/` | pure-CPU tests (plus the pinned replay-check reference) |
| `docs/` | see below |

## Hard rules

- On the production path only `config/driver.py:runtime_env()` reads `os.environ`, and
  only `_paths.py` touches `sys.path`. Retired algorithm env names make the process
  refuse to run; seeds enter only through the CLI `--seed` (a set `R2P_SEED` is refused).
  The two resource toggles `R2P_LOW_VRAM` (release cached allocator blocks) and
  `R2P_NO_CUDA_GRAPHS` (launch per call instead of replaying CUDA graphs) are parsed in
  `runtime_env()` alongside the whitelisted classes; they are not part of the frozen
  whitelist constant or the algorithm identity. They are designed to leave results bitwise
  unchanged; the argument is in `seam/gpu_driver/cuda_graph.py`, and the replay check run
  with the toggle set tests it on the two replay waves (`./docs/RUN.md`, "Low-VRAM operation").
- Products merge only when their algorithm identities agree (`campaign/identity.py`,
  `campaign/common.py:identity_diffs`). Two full A-layer records (package-code tree sha,
  defaults digest, dependency code, assets, counting basis, shots-per-chunk, seed domain)
  must be equal. A wave written by the bench alone records only the seed-independent core
  (`manifest.json` `identity.algo_core`: the same components without the seed domain), and
  waves are then compared by their cores (`core_sha`). The B layer (build fingerprint) is
  recorded, never blocking.
- The decode native extensions build in-package on first use (`_build/kernels/`);
  the production magna core is loaded from `sampler/_build/core/` (single build,
  distributed; loading contract in `sampler/magna_core.py`).
- Formal-campaign seed domain: wave `w` used seed `650001221 + w` (`data/route2/waves.csv`);
  the make-up interval [651001222, 651101221) was reserved and never used.

## Documentation

| File | Contents |
|---|---|
| `./docs/RUN.md` | zero-to-run sequences (build/verify side and sampling side), low-VRAM notes |
| `./docs/KERNEL_INTERFACE.md` | pybind interface of the two native extensions |
| `./docs/MAPPING.md` | origin of the package files and the current inventory |
| `./docs/DECODER_PROVENANCE.md` | provenance of the GPU decoder (origin, iteration cap, acceptance of changes) |

## Tests (pure CPU, run from the repository root)

```bash
python -m pytest route2production_gpu/tests route2production_gpu/campaign/tests -q
```

GPU execution requires a CUDA device of compute capability 8.x (Ampere, Ada) and Linux for
the native builds (the native extensions are compiled for sm_80 SASS only; a newer
architecture needs `KERNEL_ARCH` in `config/driver.py` changed, which changes
`package_code_sha`); the CPU face (config parsing, rollup/settle, all pure-CPU tests) runs on Linux and Windows.
Checks whose GPU or native inputs are absent skip with a reason. The pinned replay
check activates when `R2P_REPLAY_DIR` points at a replay output directory (see
`./docs/RUN.md`).
