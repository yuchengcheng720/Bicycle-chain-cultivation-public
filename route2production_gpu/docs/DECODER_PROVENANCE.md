# Provenance of the GPU decoder

## Origin

The GPU decode stack of this package (`kernels/`, `relay/`, `sector/`, `osd/` and the
decode side of `seam/`) is the production subset of the authors' GPU Relay-BP decoder,
developed for the route-2 campaign. `relay/tables/edge_tables.py`,
`kernels/relay_sched/kernel.cu` and the Triton min-sum kernels of
`sector/sector_bpgpu.py` derive from tridec (https://github.com/bledden/tridec,
Apache-2.0); each file states its origin and modifications in its header, and the
licence text is `THIRD_PARTY_LICENSES/LICENSE.tridec`.

The decoder's speed and memory optimisations are: asynchronous finalisation, CUDA-graph replay of the relay iterations, a device
tie-break kernel, successive GF(2) elimination kernels, block reductions, register staging,
integer width narrowing, a device parity kernel and overlap of chain stages.

## Iteration cap

The Relay-BP decode stops after at most 10,000 global iterations
(`config/decode.py`, `RELAY_ITER_CAP = 10000`); the full schedule of the production
parameters is `cap_iters = 60 + 500 x 60 + 16 = 30076` iterations, so the effective cap is
`min(10000, 30076) = 10000` (`relay/relay_native.py`). This cap is part of the decoder
specification, not a speed setting: it bounds the decoding time of rare, slowly converging
shots and can change the outcome of those shots. A shot still active at the cap is frozen:
it returns the best solution recorded up to that point, and it counts as converged exactly
when at least one relay leg converged (`nconv > 0`, `seam/pipeline_gpu.py`). A capped shot
with no converged leg has `g_eff_aug = -inf` and is rejected by the soft-output
postselection at every cutoff. The number of capped shots is recorded per wave
(`n_cap_hit`); the campaign total is 17,432 (`data/route2/README.md`, final account).
The paper describes the same rule (App. F 3: the decoder stops after 10^4 iterations).

## What the package keeps

- The native kernel sources `kernels/relay_sched/` and `kernels/ge_micro/`, with the
  interfaces documented in `docs/KERNEL_INTERFACE.md`.
- The Python decode stack (`relay/`, `sector/`, `osd/`, `seam/`) in its production
  shape: no switches or check scaffolding, no fallback arms on the production path, and the production configuration is frozen as
  constants in `config/` (each constant carries a short comment on its role).

`docs/MAPPING.md` lists the origin of every package file and its current sha256.

## Accepting a change

Any change to the decode stack is accepted on the same terms as the package itself:
the bitwise replay check against the production ledger (`docs/RUN.md`, step A6; the
accepted count and the wave `chunk_digest_sha` must match) and a green pure-CPU test
suite.
