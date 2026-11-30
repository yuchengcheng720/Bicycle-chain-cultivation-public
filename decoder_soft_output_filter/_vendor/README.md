# vendored decoder wrappers

This directory holds the thin Python wrappers around the vendored binary decoder packages used by
the soft-output decoder:

- `relay_core.py` - Relay-BP invocation core: DEM-to-Relay input conversion (`dem_to_relay_inputs`,
  unmerged convention), the seven generic `RELAY_KWARGS` parameters, the per-code production override
  table (`production_relay_kwargs`), and `RelayDecoder`, a plain wrapper around the upstream
  `relay_bp` 0.1.0 package (not part of this release; kept for interface documentation - the class
  only imports `relay_bp` when constructed).
- `relay_fast.py` - wrapper around the vendored `relay_bp_bc` fast build (`FastRelayDecoder`):
  per-row seeding (`row_seed`), in-batch deduplication, a cross-call LRU cache, and the
  platform-to-wheel mapping (`VENDORED_BUILDS`, `vendored_build`, `installed_extension`).
- `forced_gap.py` - forced-gap sub-problem builders (`build_same_problem` / `build_forced_problem`
  and their pre-buildable matrix / syndrome parts) and `verified_decode` for the sector BP-OSD
  problems.

The wheels, patch series and build scripts themselves live at the repository root, not here:
`vendor/relay_bp_bc/` (relay_bp_bc 0.2.2+bc.fast1 wheels for Linux and Windows, the four patches,
both build scripts, PROVENANCE.md) and `vendor/ldpc/` (the ldpc 2.4.1 OSD-CS speedup patch). See
those directories for hashes, installation commands and the exactness arguments.

These wrappers are the authors' own code under the repository MIT licence; only the wheels under
`vendor/` are third-party.
