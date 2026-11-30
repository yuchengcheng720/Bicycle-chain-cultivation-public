# -*- coding: utf-8 -*-
"""Unified formal-batch entry point: sampling -> hard-postselection window -> Relay-BP + forced gap ->
acceptance-vs-error curves. Route 1 = stim sampling (this docstring); route 2 = magna true-T sampling with an
external controller (the "Route 2" section at the end and run/route2_magna.py).

  python run_formal.py --route 1 --shots 1000000 --workers 24 --seed <fresh seed> [--l 3 --rounds 3 --min-layer 1]
                       [--chunk 20000] [--row-cache-size 200000]
  python run_formal.py --resume <run_dir>          # resume (skip chunks already on disk; verify params, code sha256, environment)
  python run_formal.py --summarize <run_dir>       # settle only (= settle.py <run_dir>; unfinished runs are marked partial)
  python run_formal.py --route 1 --baseline --shots ... --seed ...   # full-hard-postselection baseline (W = R+1, pure stim sampling)
  python run_formal.py --route 2 --shots 1000000 --workers 24 --seed <fresh seed>
                       [--l 5 --rounds 7 --check catm3z] [--chunk 20000]   # route 2 (magna; final Relay parameters)
  python run_formal.py --route 1|2 --state Y ...   # |Y⟩ variant (see the "|Y⟩ variant" section at the end)
  python run_formal.py ... --shard K/N [--shard-weights w0,w1,...] --workers <processes on this node>   # multi-node sharding
  python run_formal.py --merge <total run dir> <shard dir> [<shard dir> ...]                          # merge shards, settle, write _COMPLETE when complete
  python run_formal.py ... --shard K/N --preflight [--preflight-out F]  /  --preflight-compare f1.json ...  # preflight before starting

--state T|Y (default T): the target state. The default out-root for new batches is switching/results/<state>/
(T and Y are symmetric; an explicit --out-root overrides it), run_id =
route<r>_<state>_l<ℓ>_p<p>_R<R>[suffix]_N<N>_seed<seed> (both T and Y carry the state segment).

Design notes:
  - the circuits come from switching/routes/ (--route 1 = build_route1(..., version="stim"); --route 2 see the
    end);
  - ℓ and the round count are parameterized; the code name is taken from the circuit object
    (sw.params["code"]); the Relay seven parameters: BC(3,7) takes routes.route1.RELAY_KWARGS_ROUTE1 (the final
    parameters), other codes take production_relay_kwargs(code name), route 2 takes
    route2_magna.RELAY_KWARGS_ROUTE2 (final); the seven parameters are written into manifest
    params.relay_kwargs and the workers read them from there; the observable count is taken from the circuit;
  - raw_obs / resid are stored as uint64 masks (settle.pack_mask; route 2 with ℓ=5 has 20 observables);
  - required manifest keys have no fallback: a missing key raises instead of assuming a default;
  - --seed is required for new batches (a fixed default seed would silently reuse a seed stream already
    consumed by another batch);
  - the run directory defaults to switching/results/<state>/<run_id>/; --resume does nothing for a run that
    already has _COMPLETE.

Relay backend (--relay-backend): fast is the only backend (the argument is kept for command-line
compatibility). fast uses relay_bp_bc 0.2.2+bc.fast1 (decoder _vendor/relay_fast.py). The Relay run-level seed
is relay_seed = --seed (identity derivation; independent of the chunk); before each syndrome row the decoder is
reset and re-seeded with the row seed blake2b-64(domain label || relay_seed u64 LE || num_detectors u32 LE ||
packbits(syndrome)) - the whole-row output for a given syndrome depends only on (relay_seed, syndrome), not on
the chunk, the in-batch position, or the worker. The decoder is built once per worker at initialization and
reused across chunks; the whole-row LRU cache (--row-cache-size, default 200000 entries) and the sector BP-OSD
cache persist across chunks; caching only saves time and never changes any output. iterations follows the
relay_bp 0.1.0 convention (= the 0.2.2 reported value minus the convergence legs); the
iteration penalty of g_eff_aug consumes it.
Every chunk (chunks/chunk_<i>.npz): the stim seed = seed + i. Default chunk = 20000 shots.
Seed-interval hygiene: one batch occupies the seed interval [seed, seed + n_chunks) (n_chunks =
⌈shots / chunk⌉; the chunk seeds of stim / magna and the Relay seeds all fall inside it). Before creating a
directory, a new batch (including shard starts and --preflight) scans the manifests of the existing runs under
the same results root (when the out-root is named T or Y, both sibling subdirectories T/ and Y/ of its parent
are scanned, otherwise only the out-root; shard and merged directories included) and exits 2 without creating
anything if the interval overlaps any same-configuration batch, suggesting the smallest non-conflicting seed;
shard and merged directories of the same base_run_id do not count (the same batch); preflight records the
conflict among its problems. --allow-seed-overlap is only for intentional reproduction (bitwise-equivalence
tests, single-machine shard reconciliation); formal batches must not use it. --resume does not scan.
Decoding target: the shots with first_layer > min_layer (decoding is independent of W, so all curves with
W >= min_layer can be settled from the same batch).
Chunk fields: first_layer(uint8), decoded, raw_obs/resid(uint64), g_eff, gap,
g_eff_aug, gap_aug, q_balanced(float32), converged, iterations(int32), decode_ok.
The formal filtering quantity g_eff_aug = (converged and all subproblems pass ? gap_aug : −inf)
− c·log1p(iterations)^0.9, c = AUG_ITER_PENALTY_C (2.4), recorded in manifest params.aug_iter_penalty_c; the
chunk stores the value at decode time and settlement only sorts, never recomputes.

Run directory: manifest.json (params / seeds / circuit summary / code sha256 / environment / relay backend),
chunks/, timing.jsonl (per chunk: n, wall clock, CPU seconds, cache-hit deltas), run.log, summary.json,
curves.csv, acceptance_curve.png, _COMPLETE (written last). An existing run_id directory is rejected (use
--resume to continue). Resume consistency check (any mismatch aborts with the differences printed, exit 2): the
explicitly given CLI params (including --relay-backend) vs the manifest params; the current code sha256 vs
manifest code_sha256; the current circuit-text sha256 vs manifest circuit.sha256; the
stim/ldpc/relay_bp_bc (version and .so sha256) / numpy / python versions and the platform. --row-cache-size
does not affect output and may be changed on resume.

Cross-platform: no systemd-run; paths via pathlib throughout; multiprocessing uses fork where available
(Linux), otherwise spawn (Windows); --start-method spawn forces spawn on Linux (used by the acceptance scripts
and tests before Windows batches; scheduling only, no effect on output, not recorded in params). The manifest
records the vendored wheel matching this platform (decoder _vendor/relay_fast.VENDORED_BUILDS: Linux cp313
manylinux, Windows cp313 win_amd64; the wheels live under vendor/relay_bp_bc/wheels/ at the repository
root) and whether the sha256 of the installed extension module (.so / .pyd) matches it. Windows and Linux
batches are not compared bitwise; see the "Windows" section of RUN.md.

Route 2 (details in the run/route2_magna.py header and the route-2 section of RUN.md):
  circuit = build_route2(version="clifft"/"stim_ref", check=--check (default catm3z, only ℓ=5; single is only a
  small development/test example), ℓ default 5, --rounds = rounds13 default 7, p_init default
  P_INIT_STEANE_CULTIVATION); the hard-postselection layer is fixed at 3 (--min-layer must be 3).
  chunk i = one magna run (random.Random(seed + i), single-threaded; multiple chunks run in parallel across the
  worker processes); the controller reads all detectors before the T-basis readout: a layer <= 3 trigger returns
  the zero frame (discarded by POSTSELECT), otherwise Relay (fast backend, run-level seed = --seed, seeded per
  syndrome) decodes a 4ℓ-bit frame on the L′ DEM produced by the twin-column gate and applies CX/CZ, while
  computing the forced-gap soft quantities (sector projection on the layer >= 4 sub-DEM; see the route2_magna
  header). Chunk fields are listed in route2_magna.CHUNK_FIELDS (per shot: first_layer, accepted, decoded,
  frame(uint64), the soft quantities, converged, iterations, decode_ok, fail_prob = the exact conditional
  failure probability from magna (block level: any ring's T-basis readout fails), fail_prob_rings = the per-ring exact conditional 1 − F_r
  (n × 2ℓ), weight, the Relay / soft CPU seconds, the packbits detectors of the accepted shots);
  every shot is cross-checked against magna's acceptance bit and sampled_records via the callback log (any
  mismatch raises Route2AlignmentError and aborts the batch). Settlement: settle.py.
  The Relay seven parameters = route2_magna.RELAY_KWARGS_ROUTE2 (final: alpha 0.85, gamma0 0.2,
  gamma_dist_interval (−0.24, 0.48), pre_iter 60, num_sets 500, set_max_iter 60, stop_nconv 5; shared by T/Y),
  written into manifest params.relay_kwargs as for route 1, the workers read them from there;
  params.relay_params_status = route2_magna.RELAY_PARAMS_STATUS (starts with "final:").
  The soft iteration penalty c = 2.4 (same value as route 1). On resume, a manifest whose
  relay_params_status does not start with the current RELAY_PARAMS_STATUS, or that lacks params.relay_kwargs,
  is refused.
  magna wheels: Linux cp313, Windows cp313 (the Windows builds have not been tested on real Windows; run
  magna_accel/tests/platform_acceptance.py before starting a batch); an import failure exits 2 before any
  directory is created; env additionally records the magna_quantum version and the installed _native extension
  sha256 (compared on resume).
  Route 2 rejects --relay-backend values other than fast and --baseline (exit 2).

|Y⟩ variant (--state Y):
  Route 1 Y: the circuit is the T version (build_route1(version="stim")) with a different p_init value (identical
  bytes at equal p_init); the settlement weights change: per ring w = ox ⊕ oz (X̄/Z̄ residuals -> 1, Ȳ -> 0; routes.route1.ring_failure_weight); the
  chunk format is unchanged.
  Route 2 Y: circuit = build_route2(target="Y", check="H3p2", version="stim_ref") (fully Clifford), worker =
  run/route2_stim.py (stim sampling, layer <= 3 hard postselection, Relay decoding a 4ℓ-bit frame on the full
  DEM, soft quantities on the layer >= 4 sub-DEM; no magna needed); chunk = the route-1 format +
  fail_rings / fail; settlement by counting (the same route-1 path of settle, state="Y"). --check defaults to
  H3p2 (the only option for Y); the Relay seven parameters are the same final set as the T version.
  p_init defaults to routes.route1.P_INIT_Y = 1.409e-7 (measured by the stage-1 Y formal batch); manifest
  params record state and p_init_status (the source batch); when p_init_status starts with "placeholder", a
  WARNING is placed at the top of the manifest / run.log / summary.

Multi-node sharding (see the "Multi-node sharding" section of RUN.md):
  The output of chunk i depends only on (i, --seed) (stim / magna seed = seed + i; the Relay fast backend is
  seeded per syndrome; caching only saves time), not on the node, workers, or scheduling order (except the
  route-2 T per-shot timings relay_cpu_s / soft_cpu_s, which are excluded from comparison). A batch can
  therefore be split across nodes: --shard K/N [--shard-weights w0,...,w(N-1)] splits 0..n_chunks−1 into N
  contiguous ranges by weights (default equal weights; exact Fraction arithmetic, round-half-up;
  shard_ranges); this node runs only range K and writes <out-root>/<run-id>_shard<K>of<N>/ (with its own
  manifest, chunks/, run.log, timing.jsonl; manifest["shard"] = the complete partition plan: count, weights,
  ranges, n_chunks, chunk, last_chunk_shots, shots, base_run_id, plus this shard's own index and range - the
  single authority). The command lines of all nodes must be identical except for --shard and --workers; an
  existing shard directory without --resume exits 2; shards are not settled and do not write _COMPLETE.
  Resuming the same command with --resume <shard dir> completes this shard's missing chunks per the manifest's
  plan; a differing --shard / --shard-weights is refused (no re-splitting).
  --merge <total run dir> <shard dirs>... (merge_shards; single-writer, re-entrant): verifies the shard
  manifests (params minus run_dir, circuit, code_sha256, relay_kwargs, relay, magna, the env comparison keys,
  the partition plan) item by item -> copies the chunks (the shard directories are not deleted; an existing
  index is compared by array content, a mismatch is an error; an unreadable chunk is an error) -> copies each
  shard's manifest / run.log / timing.jsonl to shards/shard<K>of<N>.* -> the total manifest.json = the common
  part + a sharded section (the partition plan and the merged shards) -> settles (settle also aggregates the
  timings under shards/); _COMPLETE is written only when the indices are exactly 0..n_chunks−1 and the total
  sample count equals shots, otherwise only a partial summary (summary.merge.missing_chunk_ranges). Merged
  directories cannot be --resumed. Single-machine batches without --shard keep their behavior, directory
  layout, and summary bitwise unchanged.
  Preflight (surfaces identity mismatches before they would only appear at merge time):
    <exactly the start command> --shard K/N --preflight [--preflight-out F]: builds this shard's manifest in
    memory (no directories, no chunks), writes a fingerprint JSON = identity (shard_identity: exactly the keys
    checked by --merge) + digest (the first 16 hex digits of the sha256 of the canonical identity JSON) +
    node_info (node, platform, workers, core counts; not part of the digest); also checks local readiness:
    magna (route 2 T), the relay_bp_bc version, a writable output root, the shard directory not yet existing.
    --preflight-compare f1.json f2.json ...: check_shard_identities lists the differing keys (key, per-node
    values) and verifies that the K values are distinct and cover 0..N−1; on success the common digest is
    printed. Starting / resuming with --expect-fingerprint <digest|fingerprint JSON>: exits 2 before creating
    the directory if the local digest does not match.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODULE_ROOT = HERE.parent                                   # switching/
CODE_ROOT = MODULE_ROOT.parent                              # repository root (the code tree root)
DECODER_DIR = CODE_ROOT / "decoder_soft_output_filter"
for _p in (MODULE_ROOT, DECODER_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from acceptance_curve import first_detection_layer, observable_ring_layout  # noqa: E402
from run.settle import MASK_DTYPE, pack_mask, utf8_stdio, write_summary  # noqa: E402

#: The code inventory per route (repo-root-relative): recorded as sha256 in the manifest and compared item by
#: item on resume. Includes this entry point, the settlement, the routes and their core/ dependencies,
#: bc_algebra, and the key decoder files including relay_core.
COMMON_FILES = [
    "switching/run/run_formal.py", "switching/run/settle.py",
    "switching/core/timeline.py", "switching/core/codes.py", "switching/core/rounds.py",
    "switching/core/detectors.py", "switching/core/boundaries.py",
    "bc_algebra/bc_code.py", "bc_algebra/gf2.py",
    "decoder_soft_output_filter/soft_output_decoder.py", "decoder_soft_output_filter/sector_matrices.py",
    "decoder_soft_output_filter/acceptance_curve.py",
    "decoder_soft_output_filter/_vendor/relay_core.py", "decoder_soft_output_filter/_vendor/forced_gap.py",
    "decoder_soft_output_filter/_vendor/relay_fast.py",
]
ROUTE_FILES = {1: ["switching/routes/route1.py"],
               # route 2: build_route2 and its core dependencies (boundaries already in COMMON), the
               # twin-column gate, the magna worker, the clifft -> magna conversion
               2: ["switching/routes/route2.py", "switching/routes/route1.py", "switching/core/double_check.py",
                   "switching/core/flag_rounds.py", "switching/checks/twin_gate.py", "switching/checks/distance.py",
                   "switching/run/route2_magna.py", "magna_accel/to_magna.py"]}
#: The code inventory for the |Y⟩ variant (route 1 Y uses the same circuit code as T; route 2 Y switches to the
#: H3p2 circuit and the stim worker, without the magna pieces)
ROUTE_FILES_Y = {1: ["switching/routes/route1.py"],
                 2: ["switching/routes/route2.py", "switching/routes/route2_y.py", "switching/routes/route1.py",
                     "switching/core/double_check.py", "switching/core/double_check_y.py",
                     "switching/core/flag_rounds.py", "switching/checks/twin_gate.py", "switching/checks/distance.py",
                     "switching/run/route2_stim.py", "switching/run/route2_magna.py"]}
IMPLEMENTED_ROUTES = (1, 2)
#: target states (= routes.route1.STATES); runs whose manifest lacks the state key are all T
STATES = ("T", "Y")
ENV_CHECK_KEYS = ("python", "numpy", "stim", "relay_bp_bc", "relay_bp_bc_so_sha256", "ldpc",
                  "system", "machine")
#: route 2 additionally compares magna (the patched-wheel version and the installed extension sha256) on resume
ENV_CHECK_KEYS_ROUTE2 = ENV_CHECK_KEYS + ("magna_quantum", "magna_so_sha256")
RELAY_BACKENDS = ("fast",)
#: keys of the one-row-per-chunk timing.jsonl (cache counts are this chunk's deltas; row_* is nonzero only for
#: the fast backend)
TIMING_KEYS = ("chunk", "n", "decoded", "unique", "wall_s", "cpu_s", "pid",
               "row_hits", "row_misses", "sector_hits", "sector_misses")
#: route 2 additionally records: the accepted count, the Relay / soft / magna CPU seconds split, and the
#: worker's peak RSS (MB; None on Windows, where resource is unavailable)
TIMING_KEYS_ROUTE2 = TIMING_KEYS + ("accepted", "relay_cpu_s", "soft_cpu_s", "magna_cpu_s", "maxrss_mb")
#: route 2 Y (stim sampling, no magna)
TIMING_KEYS_ROUTE2_Y = TIMING_KEYS + ("accepted", "relay_cpu_s", "soft_cpu_s", "sample_cpu_s", "maxrss_mb")
#: vendored-wheel directory of the fast backend (the manifest records the path and sha256 of this platform's
#: wheel, selected per relay_fast.VENDORED_BUILDS: on Linux
#: relay_bp_bc-0.2.2+bc.fast1-cp313-cp313-manylinux_2_28_x86_64.whl; the installed extension module's sha256
#: is recorded separately in env)
RELAY_BC_WHEEL_DIR = "vendor/relay_bp_bc/wheels"
START_METHODS = ("auto", "fork", "spawn")

#: CLI defaults (argparse defaults are all None so that resume can tell "explicitly given" from "not given");
#: the None entries are filled from the route constants
#: chunk 20000, relay_backend fast (fixed defaults); row_cache_size = soft_output_decoder.ROW_CACHE_LIMIT
CLI_DEFAULTS = {"l": 3, "rounds": 3, "p": 1e-3, "chunk": 20000, "noise": "uniform", "relay_backend": "fast",
                "row_cache_size": 200_000}

_W: dict = {}


# =====================================================================================
# Circuit factory
# =====================================================================================
def build_circuit(params: dict):
    """params -> the stim switching circuit (SwitchCircuit). Only shots with first_layer > min_layer are
    decoded; postselect_mask takes no part in decoding."""
    route = int(params["route"])
    if route == 1:
        from routes.route1 import build_route1
        return build_route1(p=params["p"], p_init=params["p_init"], l=params["l"], rounds=params["rounds"],
                            version="stim", postselect_layers=params["min_layer"], noise=params["noise"])
    raise NotImplementedError("build_circuit serves route 1 only (for route 2's circuit objects see run/route2_magna.Route2Bundle)")


def route_defaults(route: int, state: str = "T", noise: str = "uniform") -> dict:
    """Route constants: p_init (per target state: T = P_INIT_STEANE_CULTIVATION, Y = P_INIT_Y = 1.409e-7),
    min_layer, and the check default."""
    from routes.route1 import p_init_default
    if state not in STATES:
        raise ValueError(f"state must be one of {STATES}")
    if route == 1:
        from routes.route1 import DEFAULT_POSTSELECT_LAYERS
        return {"p_init": p_init_default(state, noise), "min_layer": DEFAULT_POSTSELECT_LAYERS}
    if route == 2:
        from run.route2_magna import ROUTE2_MIN_LAYER
        return {"p_init": p_init_default(state, noise), "min_layer": ROUTE2_MIN_LAYER, "l": 5, "rounds": 7,
                "check": "catm3z" if state == "T" else "H3p2"}
    raise NotImplementedError(f"--route {route} is not implemented")


def run_state(P_or_args) -> str:
    """A params dict or an argparse namespace -> the target state (a missing key / None = T: manifests created
    before the state key existed are all T)."""
    v = P_or_args.get("state") if isinstance(P_or_args, dict) else getattr(P_or_args, "state", None)
    return "T" if v is None else str(v)


def default_out_root(state: str) -> Path:
    """The default out-root for new batches = switching/results/<state>/ (T and Y are symmetric; existing
    content is not migrated)."""
    if state not in STATES:
        raise ValueError(f"state must be one of {STATES}")
    return MODULE_ROOT / "results" / state


def code_name(sw) -> str:
    """The circuit object's code name ("BC(3,7)=[[42,6]]" -> "BC(3,7)"), used as the key of
    production_relay_kwargs."""
    return str(sw.params["code"]).split("=", 1)[0]


def circuit_info(sw) -> dict:
    """The manifest circuit summary: code name, detector / observable counts, layer count, the
    ring-to-observable arrangement with ring labels, and the circuit-text sha256.

    ring_pairs is verified by observable_ring_layout from OBSERVABLE_INCLUDE -> MPP supports and asserted to be
    [(k, k + 2ℓ)] (settle's weighted convention, i.e. route1.stim_weighted_failure, depends on this
    arrangement). The ring labels come from the "ring(β, i)" part of the X-side observable description
    strings."""
    k = int(sw.num_observables)
    pairs = observable_ring_layout(sw.circuit)
    nring = len(pairs)
    if pairs != [(r, r + nring) for r in range(nring)] or k != 2 * nring:
        raise ValueError(f"the observable arrangement {pairs} is not [(k, k + 2ℓ)]")
    labels = []
    for x, _ in pairs:
        m = re.match(r"\s*ring\((\d+),\s*(\d+)\)", sw.observables[x])
        labels.append(f"beta{m.group(1)}_i{m.group(2)}" if m else f"ring{x}")
    return {"code": code_name(sw), "code_full": sw.params["code"], "num_detectors": int(sw.num_detectors),
            "num_observables": k, "num_qubits": int(sw.num_qubits), "num_layers": int(sw.detector_layer.max()),
            "ring_pairs": [list(p) for p in pairs], "ring_labels": labels, "observables": list(sw.observables),
            "noise_model": sw.params.get("noise_model"),
            "sha256": hashlib.sha256(str(sw.circuit).encode("utf-8")).hexdigest()}


# =====================================================================================
# worker
# =====================================================================================
def chunk_relay_kwargs(params: dict) -> dict:
    """The Relay seven parameters = params["relay_kwargs"] (written by new_manifest via resolve_relay_params; a
    missing key raises KeyError; there is no fallback)."""
    kw = dict(params["relay_kwargs"])
    kw["gamma_dist_interval"] = tuple(float(x) for x in kw["gamma_dist_interval"])   # a list after the JSON round-trip
    return kw


def _worker_init(params: dict, circuit_factory=None) -> None:
    """Worker initialization: builds the circuit and the decoder (once per process, reused across chunks; the
    whole-row cache and the sector cache persist with it). circuit_factory is for test injection only (not part
    of the CLI; usable only when running serially in-process). Route 2: builds
    route2_magna.Route2Worker (the circuit, the twin-column-gate L′ DEM, the decoder, and the compiled magna
    task); the decoder is likewise reused across chunks."""
    from soft_output_decoder import SoftOutputDecoder
    if int(params["route"]) == 2:
        _W.clear()
        if run_state(params) == "Y":
            from run.route2_stim import Route2YWorker
            _W.update(r2=Route2YWorker(params), params=params)
        else:
            from run.route2_magna import Route2Worker
            _W.update(r2=Route2Worker(params), params=params)
        return

    sw = (circuit_factory or build_circuit)(params)
    if params["relay_backend"] != "fast":       # a missing key raises KeyError: no fallback
        raise ValueError(f"unknown relay_backend {params['relay_backend']!r} (only 'fast' is supported)")
    dec = SoftOutputDecoder(sw, seed=params["relay_seed"], aug_iter_penalty_c=float(params["aug_iter_penalty_c"]),
                            relay_backend="fast", relay_kwargs=chunk_relay_kwargs(params),
                            row_cache_size=int(params["row_cache_size"]))
    _W.update(sw=sw, dec=dec, params=params)


def _cache_counts(dec) -> dict:
    row = getattr(dec, "row_cache_stats", {}) if dec.relay_backend == "fast" else {}
    return {"row_hits": row.get("hits", 0), "row_misses": row.get("misses", 0),
            "sector_hits": dec.cache_stats["hits"], "sector_misses": dec.cache_stats["misses"]}


def decode_chunk(i: int) -> dict:
    """Chunk i: sample, classify by first detection layer, decode, persist, and return the summary (including
    worker CPU seconds)."""
    if int(_W["params"]["route"]) == 2:
        return decode_chunk_route2(i)
    params, sw, dec = _W["params"], _W["sw"], _W["dec"]
    out_file = Path(params["run_dir"]) / "chunks" / f"chunk_{i:06d}.npz"
    t0, c0 = time.time(), time.process_time()
    n = min(params["chunk"], params["shots"] - i * params["chunk"])
    sampler = sw.circuit.compile_detector_sampler(seed=params["seed"] + i)
    dets, obs = sampler.sample(n, separate_observables=True)
    first = first_detection_layer(dets, sw.detector_layer)
    todo = first > params["min_layer"]
    cc0 = _cache_counts(dec)
    r = dec.decode(dets[todo])
    cc1 = _cache_counts(dec)
    k = obs.shape[1]
    zeros = np.zeros((n, k), np.uint8)
    pred = zeros.copy()
    pred[todo] = r["predicted"]
    arr = {"first_layer": first, "decoded": todo, "raw_obs": pack_mask(obs ^ zeros), "resid": pack_mask(obs ^ pred)}
    for key, dtype, fill in (("g_eff", np.float32, np.nan), ("gap", np.float32, np.nan),
                             ("g_eff_aug", np.float32, np.nan), ("gap_aug", np.float32, np.nan),
                             ("q_balanced", np.float32, np.nan), ("converged", bool, False),
                             ("iterations", np.int32, -1), ("decode_ok", bool, False)):
        a = np.full(n, fill, dtype=dtype)
        a[todo] = r[key]
        arr[key] = a
    tmp = out_file.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arr)
    os.replace(tmp, out_file)
    return {"chunk": i, "n": n, "decoded": int(todo.sum()), "unique": r["num_unique"],
            "wall_s": time.time() - t0, "cpu_s": time.process_time() - c0, "pid": os.getpid(),
            **{k: cc1[k] - cc0[k] for k in cc0}}


def _maxrss_mb() -> float | None:
    try:
        import resource
    except ImportError:                       # Windows: no resource module; recorded as n/a (None)
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def decode_chunk_route2(i: int) -> dict:
    """Route-2 chunk i: T = one magna run (RNG = random.Random(seed + i)) decoded shot by shot by the external
    controller; Y = stim sampling (seed = seed + i) + batch Relay decoding of the accepted shots
    (run/route2_stim.py). Persists the chunk."""
    params, w = _W["params"], _W["r2"]
    out_file = Path(params["run_dir"]) / "chunks" / f"chunk_{i:06d}.npz"
    n = min(params["chunk"], params["shots"] - i * params["chunk"])
    cc0 = _cache_counts(w.dec)
    arr, info = w.run_chunk(i, n)
    cc1 = _cache_counts(w.dec)
    tmp = out_file.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arr)
    os.replace(tmp, out_file)
    return {"chunk": i, **info, "unique": info["decoded"], "pid": os.getpid(), "maxrss_mb": _maxrss_mb(),
            **{k: cc1[k] - cc0[k] for k in cc0}}


# =====================================================================================
# manifest
# =====================================================================================
def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_files(route: int, state: str = "T") -> list[str]:
    return COMMON_FILES + (ROUTE_FILES_Y if state == "Y" else ROUTE_FILES)[route]


def code_sha256(route: int, state: str = "T") -> dict:
    return {f: _sha(CODE_ROOT / f) for f in code_files(route, state)}


def relay_bc_installed() -> tuple[str | None, str | None]:
    """(the relay-bp-bc version, the sha256 of the installed extension module _relay_bp_bc*.so / *.pyd);
    (None, None) when not installed. The env key name stays relay_bp_bc_so_sha256 (on Windows it is the .pyd's
    sha256)."""
    from _vendor.relay_fast import installed_extension
    ver, _, sha = installed_extension()
    return ver, sha


def environment(route: int = 1, state: str = "T") -> dict:
    """The runtime environment; route 2 T additionally records the magna_quantum version and the installed
    _native extension sha256 (None when not installed; route 2 Y does not use magna and records nothing)."""
    env = _environment_base()
    if int(route) == 2 and state == "T":
        from run.route2_magna import magna_installed
        ver, sha, _ = magna_installed()
        env.update(magna_quantum=ver, magna_so_sha256=sha)
    return env


def _environment_base() -> dict:
    import stim
    from importlib.metadata import version
    bc_ver, bc_so = relay_bc_installed()
    return {"python": sys.version.split()[0], "numpy": np.__version__, "stim": stim.__version__,
            "relay_bp_bc": bc_ver, "relay_bp_bc_so_sha256": bc_so,
            "ldpc": version("ldpc"),
            "system": platform.system(), "machine": platform.machine(), "platform": platform.platform(),
            "node": platform.node()}


def relay_manifest(params: dict, env: dict) -> dict:
    """manifest["relay"]: the backend, the package version and fingerprints, the seed derivation, the iteration
    convention, and the cache sizes."""
    from soft_output_decoder import CACHE_LIMIT
    from _vendor.relay_fast import EXPECTED_VERSION, SEED_DOMAIN, vendored_build
    b = vendored_build()
    rel = f"{RELAY_BC_WHEEL_DIR}/{b['wheel']}" if b is not None else None
    wheel = CODE_ROOT / rel if rel is not None else None
    return {"backend": "fast", "package": "relay_bp_bc", "expected_version": EXPECTED_VERSION,
            "version": env["relay_bp_bc"], "so_sha256": env["relay_bp_bc_so_sha256"],
            "wheel": rel, "wheel_sha256": _sha(wheel) if wheel is not None and wheel.exists() else None,
            # whether the installed extension module is exactly the one inside this platform's vendored wheel
            # (False for a locally built one; not blocking, checked at settlement / registration)
            "so_matches_vendored_wheel": b is not None and env["relay_bp_bc_so_sha256"] == b["ext_sha256"],
            "run_seed": params["relay_seed"],
            "seed_derivation": "relay_seed = --seed (identity); independent of chunk index; worker; within-batch position",
            "row_seed": f"blake2b-64({SEED_DOMAIN.decode()} || relay_seed u64 LE || num_detectors u32 LE || "
                        "packbits(syndrome; bitorder=little)) as LE integer; each row first initializes the decoder then resets the gamma RNG with the row seed",
            "iterations_semantics": "iterations = legacy convention (= relay_bp 0.1.0 convention) = value reported by 0.2.2 minus converged legs (returned per row by Rust); "
                                    "g_eff_aug / q_balanced iteration penalty uses the legacy convention",
            "row_cache_size": int(params["row_cache_size"]), "sector_cache_size_per_sector": CACHE_LIMIT,
            "cache_note": "whole-row LRU and sector BP-OSD LRU only save time and do not change output (pinned by end-to-end gates)"}


def resolve_relay_params(code: str, relay_alpha: float | None, route: int = 1) -> tuple[float, dict, str]:
    """(alpha, the seven parameters, the parameter provenance): route 2 (shared by T/Y) ->
    route2_magna.RELAY_KWARGS_ROUTE2 (final); route 1 BC(3,7) (the main-text ℓ=3) ->
    routes.route1.RELAY_KWARGS_ROUTE1 (final); other codes -> production_relay_kwargs(code name); an explicit
    alpha wins (the provenance string notes the override)."""
    from _vendor.relay_core import production_relay_kwargs
    from routes.route1 import RELAY_KWARGS_ROUTE1, RELAY_PARAMS_STATUS_ROUTE1
    if int(route) == 2:
        from run.route2_magna import RELAY_KWARGS_ROUTE2, RELAY_PARAMS_STATUS
        base, status = dict(RELAY_KWARGS_ROUTE2), RELAY_PARAMS_STATUS
    elif code == "BC(3,7)":
        base, status = dict(RELAY_KWARGS_ROUTE1), RELAY_PARAMS_STATUS_ROUTE1
    else:
        base, status = production_relay_kwargs(code), f"production_relay_kwargs({code!r})"
    alpha = float(base["alpha"] if relay_alpha is None else relay_alpha)
    if relay_alpha is not None and alpha != float(base["alpha"]):
        status += f"; alpha overridden by --relay-alpha to {alpha:g}"
    return alpha, {**base, "alpha": alpha}, status


def make_params(args, run_dir: Path) -> dict:
    """CLI -> params (defaults filled in); relay_alpha is added by new_manifest after the circuit is built."""
    from soft_output_decoder import AUG_ITER_PENALTY_C
    state = run_state(args)
    g_noise = getattr(args, "noise", None) or "uniform"
    rd = route_defaults(args.route, state, g_noise)
    g = lambda name, dflt: dflt if getattr(args, name, None) is None else getattr(args, name)  # noqa: E731
    backend = g("relay_backend", CLI_DEFAULTS["relay_backend"])
    if not 0 <= int(args.seed) < 2 ** 64:
        raise ValueError("the --seed of the fast backend must lie in [0, 2^64)")
    extra = {}
    if int(args.route) == 2:
        from run.route2_magna import AUG_C_STATUS
        extra = dict(check=g("check", rd["check"]), aug_c_status=AUG_C_STATUS)
    if state == "Y":
        from routes.route1 import P_INIT_Y_STATUS
        if getattr(args, "p_init", None) is not None:
            extra["p_init_status"] = "explicit: given by --p-init"
        else:
            extra["p_init_status"] = P_INIT_Y_STATUS
    return dict(route=int(args.route), state=state, l=int(g("l", rd.get("l", CLI_DEFAULTS["l"]))),
                rounds=int(g("rounds", rd.get("rounds", CLI_DEFAULTS["rounds"]))),
                p=float(g("p", CLI_DEFAULTS["p"])), p_init=float(g("p_init", rd["p_init"])),
                noise=g("noise", CLI_DEFAULTS["noise"]),
                min_layer=int(g("min_layer", rd["min_layer"])), shots=int(args.shots),
                chunk=int(g("chunk", CLI_DEFAULTS["chunk"])), seed=int(args.seed),
                relay_backend=backend, relay_seed=int(args.seed),
                row_cache_size=int(g("row_cache_size", CLI_DEFAULTS["row_cache_size"])),
                aug_iter_penalty_c=float(AUG_ITER_PENALTY_C), run_dir=str(run_dir), **extra)


def default_run_id(P: dict) -> str:
    """route<r>_<state>_l… (both T and Y carry the state segment); route 2 appends the check name."""
    suffix = f"_{P['check']}" if int(P["route"]) == 2 else ""
    return (f"route{P['route']}_{run_state(P)}_l{P['l']}_p{P['p']:g}_R{P['rounds']}{suffix}_N{P['shots']}"
            f"_seed{P['seed']}")


def new_manifest(args, run_dir: Path, sw_factory=None) -> dict:
    """The manifest of a new run (not persisted)."""
    if int(args.route) == 2:
        return new_manifest_route2_y(args, run_dir) if run_state(args) == "Y" else new_manifest_route2(args, run_dir)
    P = make_params(args, run_dir)
    sw = (sw_factory or build_circuit)(P)
    info = circuit_info(sw)
    P["relay_alpha"], relay_kwargs, P["relay_params_status"] = resolve_relay_params(info["code"], args.relay_alpha)
    P["relay_kwargs"] = relay_kwargs
    P["relay_code"] = info["code"]
    env = environment()
    if P["state"] == "Y":
        fail = (f"fail(any) = any of the {len(info['ring_pairs'])} rings has w_r = 1; w_r = (XbarX_R bit) xor (ZbarZ_R bit)"
                " (|Y>: Xbar/Zbar residual failures; Ybar trivial; route-1 circuit identical to the T version except the p_init value; the stage-1 batches differ: |T> uses the zflag check, |Y> the double check); ")
    else:
        fail = f"fail(any) = any of the {info['num_observables']} observables has a Relay prediction error; "
    return {
        "run_id": run_dir.name, "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        **({"WARNING": _y_warning(P)} if _y_warning(P) else {}), "params": P, "workers": args.workers, "circuit": info,
        "code_sha256": code_sha256(P["route"], P["state"]), "env": env, "relay_kwargs": relay_kwargs,
        "relay": relay_manifest(P, env),
        "semantics": fail + "total retention = hard-postselection retention x gap acceptance; "
                     "g_eff_aug = (converged & decode_ok ? gap_aug : -inf) - aug_iter_penalty_c*log1p(iterations)^0.9; "
                     "raw_obs/resid = uint64 masks (bit j = observable j); ring r (XbarX_R and ZbarZ_R) bits = circuit.ring_pairs[r]",
    }


def new_manifest_route2(args, run_dir: Path) -> dict:
    """The manifest of a new route-2 run (not persisted): the circuit summary (the sha256s of the stim_ref /
    clifft / magna texts and the L′ DEM, the twin-column-gate summary, the ring bits), the Relay seven
    parameters (params.relay_kwargs, the final values) with their status, and the magna version and compile
    options."""
    from run.route2_magna import MAGNA_OPTIONS, magna_wheel, Route2Bundle
    P = make_params(args, run_dir)
    P["relay_alpha"], relay_kw, P["relay_params_status"] = resolve_relay_params("", args.relay_alpha, route=2)
    P["relay_kwargs"] = relay_kw
    b = Route2Bundle(P)
    info = b.info()
    P["relay_code"] = info["code"]
    env = environment(2)
    wheel_rel = magna_wheel()
    wheel = CODE_ROOT / wheel_rel if wheel_rel else None
    return {
        "run_id": run_dir.name, "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "relay_params_status": P["relay_params_status"],
        "params": P, "workers": args.workers, "circuit": info,
        "code_sha256": code_sha256(2), "env": env, "relay_kwargs": relay_kw,
        "relay": {**relay_manifest(P, env), "params_status": P["relay_params_status"],
                  "aug_c_status": P["aug_c_status"]},
        "magna": {"version": env.get("magna_quantum"), "so_sha256": env.get("magna_so_sha256"), "wheel": wheel_rel,
                  "wheel_sha256": _sha(wheel) if wheel is not None and wheel.exists() else None, "options": dict(MAGNA_OPTIONS),
                  "rng": "chunk i: random.Random(seed + i); single-threaded per-shot comp.sample(rng)",
                  "task": "error_observables = 2l rings; sample_records = all records except the final 2l T-basis readouts "
                          "=> error = per-shot exact conditional failure probability"},
        "semantics": "accepted = layer <=3 with no detector firing (magna acceptance; checked per shot against the callback); accepted shots receive a 4l-bit frame from Relay on the L-prime DEM"
                     " (frame uint64; bit j = stim_ref observable j); control bits (CX, CZ) for ring r = (bit 2l+r, bit r); "
                     "fail_prob = magna exact conditional failure probability (any of the 2l rings has a T-basis readout error = block-level 1 - F); fail_prob_rings[:, r] = "
                     "the exact conditional failure probability of ring r in the same shot (magna moments; (acceptance - <Pi_acc Z_o_r>)/2 = per-ring 1 - F_r); g_eff_aug = (converged & decode_ok ? gap_aug : -inf) - "
                     "aug_iter_penalty_c*log1p(iterations)^0.9 (gap computed on the layer >=4 sub-DEM); total retention = hard postselection x gap acceptance",
    }


def _y_warning(P: dict) -> str | None:
    """The |Y⟩ placeholder notice (a placeholder p_init); None for T or when nothing is a placeholder."""
    if run_state(P) != "Y":
        return None
    w = []
    if str(P.get("p_init_status", "")).startswith("placeholder"):
        w.append(f"p_init = {P['p_init']} is a placeholder ({P['p_init_status']})")
    return ("; ".join(w) + "; must be replaced before production mining (switching/RUN.md)") if w else None


def new_manifest_route2_y(args, run_dir: Path) -> dict:
    """The manifest of a new route-2 Y run (not persisted): the H3p2 stim_ref circuit summary (including the
    twin-group verification), the Relay seven parameters (the same final set as the T version) with their
    status, and the p_init status."""
    from run.route2_stim import Route2YBundle
    P = make_params(args, run_dir)
    P["relay_alpha"], relay_kw, P["relay_params_status"] = resolve_relay_params("", args.relay_alpha, route=2)
    P["relay_kwargs"] = relay_kw
    info = Route2YBundle(P).info()
    P["relay_code"] = info["code"]
    env = environment(2, "Y")
    return {
        "run_id": run_dir.name, "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        **({"WARNING": _y_warning(P)} if _y_warning(P) else {}), "relay_params_status": P["relay_params_status"],
        "params": P, "workers": args.workers, "circuit": info,
        "code_sha256": code_sha256(2, "Y"), "env": env, "relay_kwargs": relay_kw,
        "relay": {**relay_manifest(P, env), "params_status": P["relay_params_status"],
                  "aug_c_status": P["aug_c_status"]},
        "sampler": "stim detector sampler (all-Clifford circuit; stim is exact); chunk i seed = seed + i",
        "semantics": "accepted = decoded = layer <=3 with no detector firing; accepted shots receive a 4l-bit frame from Relay on the full DEM"
                     " (raw_obs / resid uint64; bit j = stim_ref observable j: bit r = z_r, bit 2l + r = x_r); "
                     "per-ring w_r = z_r xor x_r (Xbar/Zbar residual failures; Ybar trivial); fail_rings bit r = w_r; fail = any ring; "
                     "g_eff_aug = (converged & decode_ok ? gap_aug : -inf) - aug_iter_penalty_c*log1p(iterations)^0.9"
                     " (gap computed on the layer >=4 sub-DEM); total retention = hard postselection x gap acceptance; twin groups of the full DEM differ only by flipping x and z together; L-prime is not used",
    }


#: CLI args comparable against the manifest on resume (args attribute name -> params key)
RESUME_CHECK_ARGS = {"route": "route", "l": "l", "rounds": "rounds", "p": "p", "p_init": "p_init",
                     "min_layer": "min_layer", "shots": "shots", "chunk": "chunk", "seed": "seed",
                     "relay_alpha": "relay_alpha", "noise": "noise", "relay_backend": "relay_backend",
                     "check": "check", "state": "state"}


def resume_diffs(args, man: dict, sw_factory=None) -> list[str]:
    """Resume consistency check: returns difference descriptions (empty = consistent)."""
    P = man["params"]
    diffs = []
    if P.get("noise") != "uniform":
        diffs.append("manifest param noise is missing or invalid; refusing to resume")
    if P.get("relay_backend") != "fast":
        diffs.append("manifest param relay_backend is missing or invalid; refusing to resume")
    elif P.get("relay_seed") is None or "row_cache_size" not in P:
        diffs.append("manifest fast-backend run lacks relay_seed / row_cache_size; refusing to resume")
    state = run_state(P)
    if state not in STATES:
        diffs.append(f"manifest state {state!r} is invalid")
        return diffs
    for a, key in RESUME_CHECK_ARGS.items():
        v = getattr(args, a, None)
        if key == "state":                 # run_state(): a manifest without the key counts as T
            if v is not None and v != state:
                diffs.append(f"param state: CLI {v!r} != manifest {state!r}")
            continue
        if key not in P:
            continue
        if v is not None and (type(P[key])(v) != P[key]):
            diffs.append(f"param {key}: CLI {v!r} != manifest {P[key]!r}")
    cur = code_sha256(P["route"], state)
    old = man["code_sha256"]
    for f in sorted(set(cur) | set(old)):
        if cur.get(f) != old.get(f):
            diffs.append(f"code {f}: current {cur.get(f)} != manifest {old.get(f)}")
    route = int(P["route"])
    env = environment(route, state)
    for key in (ENV_CHECK_KEYS_ROUTE2 if route == 2 and state == "T" else ENV_CHECK_KEYS):
        if env.get(key) != man["env"].get(key):
            diffs.append(f"env {key}: current {env.get(key)!r} != manifest {man['env'].get(key)!r}")
    if route == 2:
        # the seven parameters are read from manifest params.relay_kwargs; a manifest with a different
        # relay_params_status or without relay_kwargs is refused on resume
        from run.route2_magna import RELAY_PARAMS_STATUS
        if not str(P.get("relay_params_status", "")).startswith(RELAY_PARAMS_STATUS):
            diffs.append(f"relay_params_status: current code {RELAY_PARAMS_STATUS!r} != manifest {P.get('relay_params_status')!r}"
                         " (a run started with other Relay parameters cannot be resumed)")
        if "relay_kwargs" not in P:
            diffs.append("manifest lacks params.relay_kwargs; refusing to resume")
        if not diffs:
            if state == "Y":
                from run.route2_stim import Route2YBundle
                cur_info, keys = Route2YBundle(P).info(), ("sha256", "dem_sha256")
            else:
                from run.route2_magna import Route2Bundle
                cur_info, keys = Route2Bundle(P).info(), ("sha256", "clifft_sha256", "magna_sha256", "dem_lprime_sha256")
            for key in keys:
                if cur_info[key] != man["circuit"].get(key):
                    diffs.append(f"circuit {key}: current {cur_info[key]} != manifest {man['circuit'].get(key)}")
        return diffs
    if not diffs:     # with the code matching, the circuit text should match; verified once more anyway (in case a dependency change alters circuit construction)
        sha = circuit_info((sw_factory or build_circuit)(P))["sha256"]
        if sha != man["circuit"]["sha256"]:
            diffs.append(f"circuit text sha256: current {sha} != manifest {man['circuit']['sha256']}")
    return diffs


# =====================================================================================
# Execution
# =====================================================================================
def pending_chunks(run_dir: Path, params: dict, indices=None) -> tuple[int, list[int], set[int]]:
    """(total chunk count, pending indices, persisted indices). When indices (for a shard = this shard's index
    range) is given, the pending ones are looked up only within it; the default = all of 0..n_chunks−1."""
    n_chunks = -(-params["shots"] // params["chunk"])
    done = {int(f.stem.split("_")[1]) for f in (run_dir / "chunks").glob("chunk_*.npz")
            if not f.name.endswith(".tmp.npz")}
    return n_chunks, [i for i in (range(n_chunks) if indices is None else indices) if i not in done], done


def mp_start_method(start_method: str | None = None) -> str:
    """The multiprocessing start method: auto/None = fork where available (Linux), otherwise spawn (Windows);
    fork / spawn = forced."""
    import multiprocessing as mp
    sm = "auto" if start_method is None else start_method
    if sm not in START_METHODS:
        raise ValueError(f"unknown start_method {sm!r}, choose from {START_METHODS}")
    if sm == "auto":
        return "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    if sm not in mp.get_all_start_methods():
        raise ValueError(f"this platform does not support start_method {sm!r}")
    return sm


def execute(run_dir: Path, params: dict, workers: int, circuit_factory=None, start_method: str | None = None,
            shard: dict | None = None) -> dict:
    """Runs the pending chunks of run_dir, settles, and writes _COMPLETE last when no chunk is missing.
    Returns the summary. With workers <= 1 or an injected circuit_factory it runs serially in this process (for
    tests), otherwise in a multiprocess pool (start_method per mp_start_method; scheduling only, no effect on
    output).
    When shard (the shard section of a shard directory's manifest) is given, only the chunks missing from this
    shard's index range shard["range"] are run, without settling and without writing _COMPLETE; it returns
    {"shard", "complete", "missing"}. Merging and settling are done by --merge (merge_shards)."""
    params = {**params, "run_dir": str(run_dir)}
    indices = None if shard is None else range(*shard["range"])
    n_chunks, todo, done = pending_chunks(run_dir, params, indices)
    route2 = int(params["route"]) == 2
    y2 = route2 and run_state(params) == "Y"
    tkeys = (TIMING_KEYS_ROUTE2_Y if y2 else TIMING_KEYS_ROUTE2) if route2 else TIMING_KEYS
    if shard is None:
        print(f"[run] {run_dir.name}: {n_chunks} chunks ({len(done)} done, {len(todo)} pending), workers={workers}",
              flush=True)
    else:
        lo, hi = shard["range"]
        head = (f"[shard {shard['index']}/{shard['count']}] {run_dir.name}: chunk index range [{lo}, {hi}), {hi - lo} chunks in total"
                f" (total {n_chunks}; {len(done & set(indices))} done in this shard, {len(todo)} pending), workers={workers}, "
                f"node={platform.node()}, {datetime.now().astimezone().isoformat(timespec='seconds')}")
        print(head, flush=True)
        with open(run_dir / "run.log", "a", encoding="utf-8", newline="\n") as log:
            log.write(head + "\n")
    warns = []
    if str(params.get("p_init_status", "")).startswith("placeholder"):
        warns.append(f"WARNING: p_init = {params['p_init']} is a placeholder ({params['p_init_status']}); must be replaced before production mining")
    if warns:
        print("\n".join(warns), flush=True)
        with open(run_dir / "run.log", "a", encoding="utf-8", newline="\n") as log:
            log.write("\n".join(warns) + "\n")
    t0 = time.time()
    if todo:
        with open(run_dir / "run.log", "a", encoding="utf-8", newline="\n") as log, \
             open(run_dir / "timing.jsonl", "a", encoding="utf-8", newline="\n") as tim:
            def record(k, info):
                msg = (f"chunk {info['chunk']} n={info['n']} decoded={info['decoded']} unique={info['unique']} "
                       f"{info['wall_s']:.0f}s cpu {info['cpu_s']:.0f}s | {k}/{len(todo)} elapsed {time.time() - t0:.0f}s")
                if route2:
                    msg += (f" | accepted {info['accepted']} relay {info['relay_cpu_s']:.1f}s soft {info['soft_cpu_s']:.1f}s "
                            + (f"sample {info['sample_cpu_s']:.1f}s" if y2 else f"magna {info['magna_cpu_s']:.1f}s")
                            + f" rss {info['maxrss_mb']}MB")
                print(msg, flush=True)
                log.write(msg + "\n")
                log.flush()
                tim.write(json.dumps({x: info[x] for x in tkeys}) + "\n")
                tim.flush()

            if workers <= 1 or circuit_factory is not None:
                _worker_init(params, circuit_factory)
                for k, i in enumerate(todo, 1):
                    record(k, decode_chunk(i))
            else:
                import multiprocessing as mp
                # default: fork on platforms where it is available (Linux); Windows has only spawn (workers
                # build their own circuit and decoder; params are picklable)
                ctx = mp.get_context(mp_start_method(start_method))
                with ctx.Pool(workers, initializer=_worker_init, initargs=(params,)) as pool:
                    for k, info in enumerate(pool.imap_unordered(decode_chunk, todo), 1):
                        record(k, info)
    if shard is not None:
        _, missing, _ = pending_chunks(run_dir, params, indices)
        tag = f"[shard {shard['index']}/{shard['count']}] {run_dir.name}"
        msg = (f"{tag}: shard complete ({len(indices)} chunks; shards do not settle or write _COMPLETE; merge with --merge after copying back)" if not missing
               else f"{tag}: shard incomplete, missing {len(missing)} chunks: {chunk_ranges(missing)} (rerun the same command with --resume)")
        print(msg + f" wall {time.time() - t0:.0f}s", flush=True)
        with open(run_dir / "run.log", "a", encoding="utf-8", newline="\n") as log:
            log.write(msg + "\n")
        return {"shard": shard["index"], "complete": not missing, "missing": missing}
    s = write_summary(run_dir)
    if not s["partial"]:
        (run_dir / "_COMPLETE").write_text(f"{run_dir.name} complete {datetime.now().astimezone().isoformat()}\n",
                                           encoding="utf-8", newline="\n")
    print(f"[done] {run_dir.name} wall {time.time() - t0:.0f}s partial={s['partial']}", flush=True)
    return s


# =====================================================================================
# Multi-node sharding: one directory per shard + an explicit merge
# =====================================================================================
#: keys of the partition plan inside a shard directory's manifest["shard"] (identical item by item across
#: shards, verified at merge; index / range are the shard's own)
SHARD_PLAN_KEYS = ("count", "weights", "ranges", "n_chunks", "chunk", "last_chunk_shots", "shots", "base_run_id")
#: route-1 chunk fields (= the keys written by decode_chunk; route 2 see route2_magna.CHUNK_FIELDS /
#: route2_stim.CHUNK_FIELDS_Y)
ROUTE1_CHUNK_FIELDS = ("first_layer", "decoded", "raw_obs", "resid", "g_eff", "gap", "g_eff_aug", "gap_aug",
                       "q_balanced", "converged", "iterations", "decode_ok")


def parse_shard(text: str) -> tuple[int, int]:
    """"K/N" -> (K, N), 0 <= K < N."""
    m = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", str(text))
    if not m:
        raise ValueError(f"--shard must be K/N (e.g. 0/3), got {text!r}")
    k, n = int(m.group(1)), int(m.group(2))
    if not (n >= 1 and 0 <= k < n):
        raise ValueError(f"--shard {text}: need N >= 1 and 0 <= K < N")
    return k, n


def parse_shard_weights(text: str | None, count: int) -> list[str]:
    """"w0,w1,..." (length = the shard count, positive; integers, decimals, and fractions all work) -> the
    list of normalized fraction strings (exact Fraction arithmetic, identical across machines); None = equal
    weights ["1"] * count."""
    from fractions import Fraction
    if text is None:
        return ["1"] * count
    try:
        ws = [Fraction(x.strip()) for x in str(text).split(",")]
    except (ValueError, ZeroDivisionError) as e:
        raise ValueError(f"failed to parse --shard-weights {text!r}: {e}") from None
    if len(ws) != count:
        raise ValueError(f"--shard-weights has {len(ws)} weights, but the shard count N = {count}")
    if any(w <= 0 for w in ws):
        raise ValueError(f"--shard-weights must be all positive: {text!r}")
    return [str(w) for w in ws]


def normalized_weights(weights) -> list:
    """Weight normalization (Fraction): used to decide whether two weight lists give the same partition plan."""
    from fractions import Fraction
    ws = [Fraction(w) for w in weights]
    tot = sum(ws)
    return [w / tot for w in ws]


def shard_ranges(n_chunks: int, weights) -> list[list[int]]:
    """Splits 0..n_chunks−1 into contiguous ranges [lo, hi) by weights: the right end of range k =
    round_half_up(n_chunks · Σ_{j<=k} w_j / Σ w) (exact Fraction arithmetic, machine-independent). The ranges
    are pairwise disjoint and cover all indices; any empty range raises ValueError (more shards than chunks, or
    weights too small)."""
    import math
    from fractions import Fraction
    ws = [Fraction(w) for w in weights]
    tot, cum, bounds = sum(ws), Fraction(0), [0]
    for w in ws:
        cum += w
        bounds.append(math.floor(n_chunks * cum / tot + Fraction(1, 2)))
    bounds[-1] = n_chunks
    ranges = [[bounds[k], bounds[k + 1]] for k in range(len(ws))]
    empty = [k for k, (lo, hi) in enumerate(ranges) if hi <= lo]
    if empty:
        raise ValueError(f"shard(s) {empty} would be empty ({n_chunks} chunks split into {len(ws)} shards, weights {list(map(str, ws))})")
    return ranges


def shard_plan(shots: int, chunk: int, weights, base_run_id: str) -> dict:
    """The complete partition plan (written into every shard directory's manifest["shard"]; the single
    authority)."""
    n_chunks = -(-int(shots) // int(chunk))
    return {"count": len(weights), "weights": [str(w) for w in weights], "ranges": shard_ranges(n_chunks, weights),
            "n_chunks": n_chunks, "chunk": int(chunk), "last_chunk_shots": int(shots) - (n_chunks - 1) * int(chunk),
            "shots": int(shots), "base_run_id": base_run_id}


def shard_dir_name(base_run_id: str, k: int, n: int) -> str:
    return f"{base_run_id}_shard{k}of{n}"


def chunk_ranges(idx) -> list[list[int]]:
    """A list of indices -> contiguous ranges [[lo, hi), ...] (for reporting missing ones)."""
    out: list[list[int]] = []
    for i in sorted(idx):
        if out and out[-1][1] == i:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1])
    return out


def chunk_fields(params: dict) -> tuple:
    if int(params["route"]) == 1:
        return ROUTE1_CHUNK_FIELDS
    if run_state(params) == "Y":
        from run.route2_stim import CHUNK_FIELDS_Y
        return CHUNK_FIELDS_Y
    from run.route2_magna import CHUNK_FIELDS
    return CHUNK_FIELDS


def nondeterministic_fields(params: dict) -> tuple:
    """The chunk fields excluded from bitwise comparison: only the route-2 T per-shot timings
    (route2_magna.NONDETERMINISTIC_FIELDS)."""
    if int(params["route"]) == 2 and run_state(params) == "T":
        from run.route2_magna import NONDETERMINISTIC_FIELDS
        return NONDETERMINISTIC_FIELDS
    return ()


def load_chunk_arrays(f: Path) -> dict:
    """Reads all arrays of one chunk npz (forced decompression; a corrupt file raises)."""
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


def chunk_problem(arr: dict, i: int, params: dict, fields: tuple) -> str | None:
    """Checks the fields and sample count of chunk i: returns a problem description (None = pass). The sample
    count = chunk, the last chunk = shots − (n_chunks−1)·chunk; for route 2 T the row count of
    acc_dets_packed = the accepted count."""
    if set(arr) != set(fields):
        return f"fields {sorted(arr)} != expected {sorted(fields)}"
    n = min(int(params["chunk"]), int(params["shots"]) - i * int(params["chunk"]))
    for k, a in arr.items():
        want = int(np.asarray(arr["accepted"]).sum()) if k == "acc_dets_packed" else n
        if a.ndim == 0 or a.shape[0] != want:
            return f"field {k} has row count {a.shape[:1]}, expected {want}"
    return None


def same_chunk(a: dict, b: dict, skip=()) -> bool:
    """Two chunks have bitwise-identical array contents (dtype, shape, bytes; the timing fields in skip are not
    compared). The npz file bytes are not compared (a zip carries timestamps)."""
    if set(a) != set(b):
        return False
    return all(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and a[k].tobytes() == b[k].tobytes()
               for k in a if k not in skip)


def merge_common(man: dict) -> dict:
    """The part of the manifest that every shard (and the merged directory) must share item by item: all
    top-level keys except run_id, created, workers, and the shard sections (shard / sharded) (params, circuit,
    code_sha256, relay_kwargs, relay, magna, semantics, ...); params drops run_dir; env keeps only the
    resume-comparison keys (ENV_CHECK_KEYS, route 2 T adds magna; node, platform, and other node information
    are not compared)."""
    out = {k: v for k, v in man.items() if k not in ("run_id", "created", "workers", "shard", "sharded", "env")}
    out["params"] = {k: v for k, v in man["params"].items() if k != "run_dir"}
    keys = ENV_CHECK_KEYS_ROUTE2 if int(man["params"]["route"]) == 2 and run_state(man["params"]) == "T" else ENV_CHECK_KEYS
    out["env"] = {k: man.get("env", {}).get(k) for k in keys}
    return out


_MISSING = "<missing>"


def shard_identity(man: dict) -> dict:
    """Shard identity = merge_common(man) (params minus run_dir, plus all common top-level keys such as circuit,
    code_sha256, relay, relay_kwargs, magna, semantics; env keeps only ENV_CHECK_KEYS / ENV_CHECK_KEYS_ROUTE2)
    + the partition plan (SHARD_PLAN_KEYS; a shard takes man["shard"], a merged directory takes
    man["sharded"]). Normalized through one JSON round-trip (tuple -> list), so a manifest built in memory and
    one read back from disk yield the same value. Merging (merge_shards), the preflight (--preflight /
    --preflight-compare), and --expect-fingerprint all use this single identity."""
    ident = json.loads(json.dumps(merge_common(man), ensure_ascii=False))
    sh = man.get("shard") or man.get("sharded") or {}
    ident["shard_plan"] = {k: sh.get(k) for k in SHARD_PLAN_KEYS}
    return ident


def identity_digest(ident: dict) -> str:
    """Identity digest: the first 16 hex digits of the sha256 of the canonical JSON (sort_keys, compact
    separators, UTF-8). Node information (node, workers, ...) is not part of the identity."""
    blob = json.dumps(ident, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _flatten(d, prefix: str = "") -> dict:
    """A nested dict -> {dotted key: leaf value} (non-dict values such as lists are leaves as a whole)."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def identity_key_diffs(labeled: list[tuple[str, dict]]) -> list[str]:
    """Lists the per-key differences of the identities: one line per disagreeing dotted key, with each node's
    (label's) value. Empty = all agree."""
    flats = [(lab, _flatten(ident)) for lab, ident in labeled]
    keys = sorted(set().union(*(f.keys() for _, f in flats)), key=str)
    out = []
    for k in keys:
        vals = [f.get(k, _MISSING) for _, f in flats]
        if all(v == vals[0] for v in vals[1:]):
            continue
        out.append(f"{k}: " + "; ".join(f"{lab} = {json.dumps(v, ensure_ascii=False)[:160]}"
                                        for (lab, _), v in zip(flats, vals)))
    return out


def check_shard_identities(entries: list[tuple[str, dict, dict]]) -> list[str]:
    """Identity verification of the shards (shared by merge and preflight, one single set of comparison keys).
    entries = [(label, shard_identity(...), {"index", "range"}), ...]. Checks: (1) the identities agree key by
    key (identity_key_diffs); (2) every shard's partition plan equals the one recomputed from weights / shots /
    chunk / base_run_id (including count = len(weights)); (3) this shard's index lies in [0, count) and its
    range = ranges[index]. Returns the problem list (empty = pass)."""
    probs = identity_key_diffs([(lab, ident) for lab, ident, _ in entries]) if len(entries) > 1 else []
    for lab, ident, sh in entries:
        plan = ident.get("shard_plan") or {}
        try:
            again = shard_plan(ident["params"]["shots"], ident["params"]["chunk"], plan["weights"], plan["base_run_id"])
        except (ValueError, KeyError, TypeError) as e:
            again = {"error": str(e)}
        if again != plan:
            probs.append(f"{lab}: the partition plan does not match the one recomputed from weights / shots / chunk: {again}")
            continue
        idx = sh.get("index")
        if not (isinstance(idx, int) and 0 <= idx < plan["count"] and sh.get("range") == plan["ranges"][idx]):
            probs.append(f"{lab}: this shard's index {idx} / range {sh.get('range')} does not match the partition plan")
    return probs


def merge_shards(total: Path, shard_dirs: list[Path]) -> int:
    """Merges the shard directories into the total run directory (single-writer, re-entrant): verifies the
    manifests -> copies the chunks shard by shard (an existing index is compared by array content) -> copies
    each shard's run.log / timing.jsonl / manifest.json to shards/ -> settles; _COMPLETE is written only when
    the indices are complete and the total sample count equals shots. Returns the exit code: 0 = merged
    (complete or partial), 2 = refused or an error found (_COMPLETE not written)."""
    import filecmp
    import shutil
    total = Path(total)
    shard_dirs = [Path(d) for d in shard_dirs]
    errs: list[str] = []
    mans: list[tuple[Path, dict]] = []
    for d in shard_dirs:
        if d.resolve() == total.resolve():
            errs.append(f"{d}: a shard directory cannot also be the merge target")
        elif not (d / "manifest.json").exists():
            errs.append(f"{d}: no manifest.json")
        else:
            m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            if "shard" not in m:
                errs.append(f"{d}: not a shard directory (manifest has no shard section)")
            else:
                mans.append((d, m))
    if errs:
        print("[abort] " + "\n  ".join(errs))
        return 2
    d0, m0 = mans[0]
    common, plan = merge_common(m0), {k: m0["shard"][k] for k in SHARD_PLAN_KEYS}
    P = m0["params"]
    ident0 = shard_identity(m0)
    errs = check_shard_identities([(str(d), shard_identity(m), m["shard"]) for d, m in mans])
    if errs:
        print("[abort] shard manifest verification failed (nothing written):\n  " + "\n  ".join(errs))
        return 2
    n_chunks, N = plan["n_chunks"], plan["count"]
    merged: set[int] = set()
    created = datetime.now().astimezone().isoformat(timespec="seconds")
    if total.exists():
        tf = total / "manifest.json"
        tman = json.loads(tf.read_text(encoding="utf-8")) if tf.exists() else None
        if tman is None or "sharded" not in tman:
            print(f"[abort] {total} already exists but is not a merge directory (manifest missing or without a sharded section); not merging")
            return 2
        diffs = identity_key_diffs([(str(total), shard_identity(tman)), (str(d0), ident0)])
        if diffs:
            print(f"[abort] the merge directory {total} disagrees with the shards:\n  " + "\n  ".join(diffs))
            return 2
        if (total / "_COMPLETE").exists():
            print(f"[skip] {total} already has _COMPLETE; nothing to do")
            return 0
        merged, created = set(tman["sharded"].get("merged", [])), tman.get("created", created)
    (total / "chunks").mkdir(parents=True, exist_ok=True)
    (total / "shards").mkdir(exist_ok=True)

    def write_total_manifest():
        man = {"run_id": total.name, "created": created}
        for k, v in m0.items():
            if k in ("run_id", "created", "workers", "shard"):
                continue
            if k == "params":
                v = {**v, "run_dir": str(total)}
            elif k == "env":
                v = {**common["env"], "note": "full env for each node (including node and platform) is in shards/shard<K>of<N>.manifest.json"}
            man[k] = v
        man["sharded"] = {**plan, "merged": sorted(merged),
                          "files": "shards/shard<K>of<N>.manifest.json / .run.log / .timing.jsonl (per-shard workers, node, "
                                   "env, logs, and timing)",
                          "semantics": "chunk i depends only on (i, seed), independent of node, workers, and order; merge only copies chunks and settles like a single-machine batch"}
        tmp = total / "manifest.json.tmp"
        tmp.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
        os.replace(tmp, total / "manifest.json")

    write_total_manifest()
    from run.settle import chunk_files
    fields, skip = chunk_fields(P), nondeterministic_fields(P)
    for d, m in mans:
        sh = m["shard"]
        k, (lo, hi) = sh["index"], sh["range"]
        tag = f"shard{k}of{N}"
        bad, copied, same = [], 0, 0
        for f in chunk_files(d):
            i = int(f.stem.split("_")[1])
            if not lo <= i < hi:
                bad.append(f"{f.name}: index {i} is outside this shard's range [{lo}, {hi})")
                continue
            try:
                a = load_chunk_arrays(f)
            except Exception as e:                       # noqa: BLE001 (a corrupt npz: BadZipFile, EOFError, ValueError, ...)
                bad.append(f"{f.name}: unreadable ({type(e).__name__}: {e})")
                continue
            why = chunk_problem(a, i, P, fields)
            if why:
                bad.append(f"{f.name}: {why}")
                continue
            dst = total / "chunks" / f.name
            if dst.exists():
                if filecmp.cmp(f, dst, shallow=False):
                    same += 1
                    continue
                try:
                    b = load_chunk_arrays(dst)
                except Exception as e:                   # noqa: BLE001
                    bad.append(f"the total directory's existing {f.name} is unreadable ({type(e).__name__}: {e})")
                    continue
                if not same_chunk(a, b, skip):
                    bad.append(f"{f.name}: array contents differ from the same-index chunk already in the total directory")
                    continue
                same += 1
                continue
            tmp = dst.with_suffix(".tmp.npz")
            shutil.copyfile(f, tmp)
            os.replace(tmp, dst)
            copied += 1
        for name in ("manifest.json", "run.log", "timing.jsonl"):
            if (d / name).exists():
                shutil.copyfile(d / name, total / "shards" / f"{tag}.{name}")
        if bad:
            errs += [f"{d}: {x}" for x in bad]
        else:
            merged.add(k)
        print(f"[merge] {tag} <- {d}: newly copied {copied}, already present and identical {same}" + (f", errors {len(bad)}" if bad else ""), flush=True)
    write_total_manifest()
    if errs:
        print("[abort] errors found while merging (no settlement, no _COMPLETE):\n  " + "\n  ".join(errs))
        return 2
    present = {int(f.stem.split("_")[1]) for f in chunk_files(total)}
    outside = sorted(present - set(range(n_chunks)))
    if outside:
        print(f"[abort] the total directory has out-of-range chunk indices {chunk_ranges(outside)} (must be in [0, {n_chunks})); not settling")
        return 2
    missing = sorted(set(range(n_chunks)) - present)
    extra = None if not missing else {"merge": {"missing_chunks": len(missing), "missing_chunk_ranges": chunk_ranges(missing),
                                                "merged_shards": sorted(merged), "shard_count": N}}
    s = write_summary(total, extra=extra)
    if missing:
        print(f"[partial] {total.name}: missing {len(missing)} chunks {chunk_ranges(missing)}; merged shards {sorted(merged)}/{N}"
              "; only a partial summary is written, no _COMPLETE", flush=True)
        return 0
    if s["N"] != int(P["shots"]) or s["chunks_done"] != n_chunks or s["partial"]:
        print(f"[abort] after the merge the sample count {s['N']} / chunk count {s['chunks_done']} does not match shots {P['shots']} / {n_chunks}; no _COMPLETE")
        return 2
    (total / "_COMPLETE").write_text(f"{total.name} complete {datetime.now().astimezone().isoformat()}"
                                     f"(merge {N} shards)\n", encoding="utf-8", newline="\n")
    print(f"[done] {total.name}: {N} shards merged, N = {s['N']}, _COMPLETE written", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------
# Preflight before starting: --preflight / --preflight-compare / --expect-fingerprint
# ---------------------------------------------------------------------------------------------
PREFLIGHT_KIND = "bc_switching_shard_preflight"
PREFLIGHT_VERSION = 1


def node_info(workers) -> dict:
    """Node information (recorded only; not part of the identity or the digest)."""
    try:
        aff = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        aff = None
    return {"node": platform.node(), "system": platform.system(), "machine": platform.machine(),
            "platform": platform.platform(), "python_executable": sys.executable, "workers": workers,
            "cpu_count": os.cpu_count(), "cpu_affinity": aff}


def out_root_problem(out_root: Path) -> str | None:
    """Whether a shard directory can be created under the output root (no directory is created): the nearest
    existing ancestor must be a writable directory."""
    q = Path(out_root).absolute()
    while not q.exists() and q != q.parent:
        q = q.parent
    if not q.is_dir():
        return f"the nearest existing ancestor {q} of the output root {out_root} is not a directory"
    if not os.access(q, os.W_OK | os.X_OK):
        return f"the output root {out_root} is not writable ({q} lacks write permission)"
    return None


def seed_scan_roots(out_root: Path) -> list[Path]:
    """The roots scanned for seed intervals: when the out-root is named T / Y (the default results/<state>/),
    both T/ and Y/ under its parent are scanned, otherwise only the out-root."""
    out_root = Path(out_root)
    if out_root.name in STATES:
        return [out_root.parent / st for st in STATES]
    return [out_root]


def seed_interval(params: dict) -> tuple[int, int]:
    """The seed interval [seed, seed + n_chunks) occupied by one batch (chunk i's seed = seed + i)."""
    n_chunks = -(-int(params["shots"]) // int(params["chunk"]))
    return int(params["seed"]), int(params["seed"]) + n_chunks


#: The parameter keys that determine the circuit (i.e. "the same model configuration"): only two batches whose
#: keys all match are required to have non-overlapping seed intervals. Different circuits (T vs Y, different
#: p_init, etc.) are independent experiments - overlapping seed streams are harmless (the four route-1 5e8
#: batches used adjacent seed streams); only same-configuration batches (a pilot vs a formal batch, or several
#: batches to be pooled statistically) make the samples non-independent when overlapping.
SEED_CONFIG_KEYS = ("route", "state", "noise", "l", "p", "p_init", "rounds", "check")


def seed_config_key(params: dict) -> tuple:
    """params -> the model-configuration key (a missing key counts as None; manifests without a state key are
    all T)."""
    return tuple((params.get(k, "T") if k == "state" else params.get(k)) for k in SEED_CONFIG_KEYS)


def existing_seed_intervals(out_root: Path) -> list[tuple[str, str, int, int, tuple]]:
    """Scans the manifests of the run directories under the scan roots (shard and merged directories included)
    -> [(directory, base_run_id, lo, hi, configuration key)]. Unreadable manifests or ones missing keys are
    skipped."""
    out = []
    for root in seed_scan_roots(out_root):
        if not root.is_dir():
            continue
        for d in sorted(root.iterdir()):
            f = d / "manifest.json"
            if not f.is_file():
                continue
            try:
                man = json.loads(f.read_text(encoding="utf-8"))
                lo, hi = seed_interval(man["params"])
            except (OSError, ValueError, KeyError, TypeError):
                continue
            sh = man.get("shard") or man.get("sharded") or {}
            out.append((str(d), str(sh.get("base_run_id") or man.get("run_id") or d.name), lo, hi,
                        seed_config_key(man["params"])))
    return out


def seed_conflicts(out_root: Path, params: dict, base_run_id: str) -> tuple[list[str], int]:
    """Overlaps of the new batch's seed interval with existing same-configuration batches (all SEED_CONFIG_KEYS
    equal) -> (the list of conflict descriptions, the smallest non-conflicting seed >= this batch's seed).
    Entries with the same base_run_id (shard / merged directories of the same batch) do not count."""
    lo, hi = seed_interval(params)
    n = hi - lo
    key = seed_config_key(params)
    others = [x for x in existing_seed_intervals(out_root) if x[1] != base_run_id and x[4] == key]
    conf = [f"{d}: seed interval [{a}, {b}) overlaps this batch's [{lo}, {hi})" for d, _, a, b, _ in others if a < hi and lo < b]
    s = lo
    moved = True
    while moved:
        moved = False
        for _, _, a, b, _ in others:
            if a < s + n and s < b:
                s, moved = b, True
    return conf, s


def preflight_default_path(base_id: str, k: int, n: int, node: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", node or "node")
    return Path.cwd() / f"preflight_{base_id}_shard{k}of{n}_{safe}.json"


def load_fingerprint(path) -> dict:
    fp = json.loads(Path(path).read_text(encoding="utf-8"))
    if fp.get("kind") != PREFLIGHT_KIND:
        raise ValueError(f"{path} is not a preflight fingerprint (kind = {fp.get('kind')!r})")
    return fp


def _fp_label(path, fp: dict) -> str:
    sh = fp.get("shard") or {}
    return f"{Path(path).name} ({(fp.get('node_info') or {}).get('node')}, shard {sh.get('index')}/{sh.get('count')})"


def preflight_compare(paths: list) -> int:
    """Compares the preflight fingerprints of the nodes: the identities agree key by key
    (check_shard_identities, the same keys as --merge), every node is ready, and the shard cover is complete
    (the K values distinct and covering 0..N−1; N and the weights agreeing is verified by recomputing the
    partition plan). All pass -> print the common digest and exit 0; otherwise list the differing keys and exit
    2."""
    probs, entries, rows = [], [], []
    for f in paths:
        try:
            fp = load_fingerprint(f)
        except (OSError, ValueError) as e:
            probs.append(f"{f}: cannot read the fingerprint: {e}")
            continue
        lab = _fp_label(f, fp)
        ni, sh = fp.get("node_info") or {}, fp.get("shard") or {}
        rows.append(f"  {lab}: range {sh.get('range')}, workers {ni.get('workers')}, cpu {ni.get('cpu_count')}, "
                    f"digest {fp.get('digest')}, {'ready' if fp.get('ready') else 'not ready'}")
        if not fp.get("ready"):
            probs.append(f"{lab}: this node is not ready: " + "; ".join(fp.get("problems") or ["(unspecified)"]))
        ident = fp.get("identity")
        if ident is None:
            probs.append(f"{lab}: the fingerprint has no identity field (manifest construction failed at preflight)")
            continue
        if identity_digest(ident) != fp.get("digest"):
            probs.append(f"{lab}: the recorded digest {fp.get('digest')} does not match the {identity_digest(ident)} recomputed from the identity fields (file modified?)")
        entries.append((lab, ident, sh))
    probs += check_shard_identities(entries)
    if entries:
        count = (entries[0][1].get("shard_plan") or {}).get("count")
        idx = [sh.get("index") for _, _, sh in entries]
        dup = sorted({k for k in idx if idx.count(k) > 1}, key=str)
        if dup:
            probs.append(f"duplicate shard indices: {dup}")
        if isinstance(count, int):
            missing = sorted(set(range(count)) - set(idx))
            if missing:
                probs.append(f"missing shards: {missing} (N = {count})")
    print("[preflight-compare] nodes:\n" + "\n".join(rows))
    if probs:
        print("[mismatch] preflight comparison failed (these differences would equally be refused at merge):\n  " + "\n  ".join(probs))
        return 2
    dig = identity_digest(entries[0][1])
    print(f"[ok] {len(entries)} shard identities agree key by key and cover 0..{entries[0][1]['shard_plan']['count'] - 1}; common digest = {dig}\n"
          f"     every node's start command adds --expect-fingerprint {dig}")
    return 0


def expect_fingerprint_problem(expect: str, man: dict) -> str | None:
    """--expect-fingerprint: the identity digest of this (starting or resuming) shard must equal the expected
    value. expect is a digest, or the path of a preflight fingerprint JSON (with a path, the identity
    differences between this node and it are listed key by key). Returns the abort reason (None = match)."""
    ident = shard_identity(man)
    dig = identity_digest(ident)
    if Path(expect).is_file():
        try:
            fp = load_fingerprint(expect)
        except (OSError, ValueError) as e:
            return f"--expect-fingerprint {expect} is unreadable: {e}"
        if fp.get("digest") == dig:
            return None
        diffs = identity_key_diffs([("local", ident), (f"expected ({Path(expect).name})", fp.get("identity") or {})])
        return (f"the local identity digest {dig} != the expected {fp.get('digest')} ({expect}); identity field differences:\n  " + "\n  ".join(diffs))
    if expect.strip().lower() == dig:
        return None
    return (f"the local identity digest {dig} != the expected {expect}. Only a digest was given, so per-key differences cannot be listed: "
            "run the same command with --preflight on this node first and pass the fingerprint JSON together with the "
            "other nodes' to --preflight-compare (or pass the expected node's fingerprint JSON path to --expect-fingerprint)")


def write_preflight(path: Path, man: dict | None, shard: dict, workers, problems: list[str], argv) -> dict:
    ident = shard_identity(man) if man is not None else None
    fp = {"kind": PREFLIGHT_KIND, "version": PREFLIGHT_VERSION,
          "created": datetime.now().astimezone().isoformat(timespec="seconds"),
          "digest": identity_digest(ident) if ident is not None else None,
          "ready": not problems, "problems": problems,
          "shard": {"index": shard["index"], "count": shard["count"], "range": shard["range"]},
          "run_dir": man["params"]["run_dir"] if man is not None else None,
          "node_info": node_info(workers), "argv": list(argv),
          "digest_rule": "sha256(JSON(identity, sort_keys, compact, UTF-8))[:16]; identity = shard_identity(manifest), "
                         "keys checked against --merge are identical; node_info is excluded from the digest",
          "identity": ident}
    path.write_text(json.dumps(fp, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    return fp


def run_baseline(args) -> int:
    """The full-hard-postselection baseline: kept = no detector triggered at all; failure = the raw obs (the
    any / weighted conventions), Wilson 95%."""
    from run.settle import failure_metrics_wide
    from acceptance_curve import wilson_interval

    run_dir_tmp = Path(args.out_root) if args.out_root is not None else default_out_root(run_state(args))
    P = make_params(args, run_dir_tmp)
    P["min_layer"] = P["rounds"] + 1
    run_id = args.run_id or f"hard_baseline_{default_run_id({**P, 'relay_backend': 'fast'})}"   # the baseline decodes nothing; the name carries no backend
    run_dir = run_dir_tmp / run_id
    if run_dir.exists():
        print(f"[abort] run directory already exists: {run_dir}")
        return 2
    sw = build_circuit(P)
    info = circuit_info(sw)
    k = info["num_observables"]
    run_dir.mkdir(parents=True)
    sampler = sw.circuit.compile_detector_sampler(seed=P["seed"])
    chunk = max(P["chunk"], 100_000)
    kept, f_any, f_w, flips, done, t0 = 0, 0, 0.0, np.zeros(k, np.int64), 0, time.time()
    while done < P["shots"]:
        n = min(chunk, P["shots"] - done)
        dets, obs = sampler.sample(n, separate_observables=True, bit_packed=True)
        keep = ~dets.any(axis=1)
        o = np.unpackbits(obs[keep], axis=1, count=k, bitorder="little")
        fm = failure_metrics_wide(pack_mask(o), k, info["ring_pairs"], state=P["state"])
        kept += int(keep.sum())
        f_any += int(fm["any"].sum())
        f_w += float(fm["weighted"].sum())
        flips += o.sum(axis=0).astype(np.int64)
        done += n
    res = {"run_id": run_id,
           "params": {x: P[x] for x in ("route", "state", "l", "p", "p_init", "rounds", "shots", "seed", "noise")},
           "W": P["rounds"] + 1, "circuit": {x: info[x] for x in ("code", "num_detectors", "num_observables", "sha256")},
           "kept": kept, "retention": kept / P["shots"], "retention_ci95": list(wilson_interval(kept, P["shots"])),
           "any": {"fail_count": f_any, "err": f_any / max(1, kept), "err_ci95": list(wilson_interval(f_any, kept))},
           "weighted": {"fail_weight": f_w, "err": f_w / max(1, kept), "err_ci95": list(wilson_interval(f_w, kept))},
           "obs_flip_counts": flips.tolist(), "code_sha256": code_sha256(P["route"]), "env": environment(),
           "wall_s": round(time.time() - t0, 1)}
    (run_dir / "baseline.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    (run_dir / "_COMPLETE").write_text(f"{run_id} complete\n", encoding="utf-8", newline="\n")
    print(json.dumps({x: res[x] for x in ("kept", "retention", "any", "weighted", "wall_s")}, ensure_ascii=False))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    """The CLI parser (a standalone function: the tests unit-test argument parsing directly). All defaults are
    None; the effective defaults are in CLI_DEFAULTS and the route constants."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--route", type=int, choices=(1, 2), default=None,
                    help="route (required for new batches): 1 = megaquop (stim); 2 = gigaquop BC(5,7) -> double check -> BC(5,13) (magna true T)")
    ap.add_argument("--l", type=int, default=None, help="ℓ (route 1 default 3; route 2 default 5)")
    ap.add_argument("--rounds", type=int, default=None, help="number of noisy rounds R (route 1 default 3; route 2 = the BC13 round count rounds13, default 7)")
    ap.add_argument("--state", choices=STATES, default=None,
                    help="target state (default T): T = true-T version; Y = |Y⟩ variant (route 1: the T circuit with the |Y⟩ p_init; the settlement weights and the any criterion change; route 2 = H3p2 + stim, no magna needed, not in the paper)")
    ap.add_argument("--check", choices=("catm3z", "single", "H3p2"), default=None,
                    help="route 2 only: the double-check scheme (T default catm3z, only ℓ=5; single is only a small test example, not for formal batches; Y has only H3p2, which is the default)")
    ap.add_argument("--p", type=float, default=None, help="physical error rate (default 1e-3)")
    ap.add_argument("--noise", choices=("uniform",), default=None,
                    help="noise model (uniform only: the standard per-step writing with idle noise and full-rate single-qubit gates; default uniform)")
    ap.add_argument("--p-init", type=float, default=None,
                    help="T default = routes.route1.P_INIT_STEANE_CULTIVATION = 3.356e-7 (other values may be passed explicitly); "
                         "Y default = P_INIT_Y = 1.409e-7 (measured by the stage-1 Y formal batch)")
    ap.add_argument("--min-layer", type=int, default=None,
                    help="decode only shots with first_layer > min-layer (default = route 1 DEFAULT_POSTSELECT_LAYERS = 1, hard window W=1; "
                         "route 2 fixes 3, any other value exits 2)")
    ap.add_argument("--relay-alpha", type=float, default=None,
                    help="Relay-BP alpha (defaults: route 1 BC(3,7) = 1.15 from RELAY_KWARGS_ROUTE1, other codes = production_relay_kwargs(code name); "
                         "route 2 = the final RELAY_KWARGS_ROUTE2 value 0.85). An explicit value overrides and is recorded in relay_params_status")
    ap.add_argument("--seed", type=int, default=None,
                    help="required for new batches (chunk i's stim seed = seed + i; the Relay run-level seed = seed)")
    ap.add_argument("--shots", type=int, default=None, help="required for new batches; once recorded in the manifest it cannot be extended")
    ap.add_argument("--chunk", type=int, default=None, help="shots per chunk (default 20000)")
    ap.add_argument("--relay-backend", choices=RELAY_BACKENDS, default=None,
                    help="Relay backend; kept for command-line compatibility - fast (relay_bp_bc, seeded per syndrome) is the only backend")
    ap.add_argument("--row-cache-size", type=int, default=None,
                    help="whole-row LRU cache entries per worker (default 200000, about 50 MB; 0 = off). Does not affect output; may be changed on resume")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--start-method", choices=START_METHODS, default=None,
                    help="multiprocessing start method (default auto: fork on Linux, spawn on Windows); scheduling only, no effect on output, not recorded in the manifest, may be changed on resume")
    ap.add_argument("--run-id", default=None, help="default route<r>_<state>_l<ℓ>_p<p>_R<R>[suffix]_N<N>_seed<seed>")
    ap.add_argument("--out-root", default=None,
                    help="parent directory of the run directories (default switching/results/<state>/, i.e. results/T/ or results/Y/)")
    ap.add_argument("--resume", default=None, help="resume an existing run directory")
    ap.add_argument("--summarize", default=None, help="settle an existing run directory only")
    ap.add_argument("--baseline", action="store_true",
                    help="run only the full-hard-postselection baseline (W = R+1, pure stim sampling, no decoding); the result is written to <out-root>/<run-id>/baseline.json")
    ap.add_argument("--shard", default=None, metavar="K/N",
                    help="multi-node sharding: this node runs shard K of N (0 <= K < N) and writes <out-root>/<run-id>_shard<K>of<N>/; "
                         "the command lines of all nodes must be identical except for --shard and --workers; shards are not settled and do not write _COMPLETE; copy back and --merge")
    ap.add_argument("--shard-weights", default=None, metavar="w0,w1,...",
                    help="shard weights (length = N, positive; default equal weights); the chunk indices are split into contiguous ranges by weights (e.g. per-node core counts 64,32,48); "
                         "on resume, if given, they must match the shard manifest's plan or the resume is refused (no re-splitting)")
    ap.add_argument("--merge", nargs="+", default=None, metavar="DIR",
                    help="merge: --merge <total run dir> <shard dir> [...]. Verifies the manifests, copies the chunks (existing indices compared by array content), "
                         "copies each shard's logs to shards/, settles; _COMPLETE only when all indices are present, otherwise a partial summary. Re-entrant")
    ap.add_argument("--preflight", action="store_true",
                    help="preflight before starting (requires --shard, all other parameters exactly as at start): builds this shard's manifest in memory (no directories, no chunks), "
                         "writes a fingerprint JSON (identity fields + digest + node info) and checks local readiness; exit 0 = ready")
    ap.add_argument("--preflight-out", default=None, metavar="FILE",
                    help="output file of the preflight fingerprint (default ./preflight_<run_id>_shard<K>of<N>_<node>.json)")
    ap.add_argument("--preflight-compare", nargs="+", default=None, metavar="JSON",
                    help="compare the preflight fingerprints of the nodes: identities agree key by key (the same keys as --merge), the K values are distinct and cover 0..N−1; "
                         "on success the common digest is printed and the exit code is 0, otherwise the differing keys are listed and the exit code is 2")
    ap.add_argument("--allow-seed-overlap", action="store_true",
                    help="skip the seed-interval overlap check (only for intentional reproduction: bitwise-equivalence tests, single-machine shard reconciliation; formal and pilot batches must not have overlapping seed intervals)")
    ap.add_argument("--expect-fingerprint", default=None, metavar="DIGEST|JSON",
                    help="gate for shard start / resume: the local identity digest must equal this value (or the digest of the given preflight fingerprint JSON), otherwise exit 2 before creating any directory")
    return ap


def route2_gate(state: str = "T") -> str | None:
    """The hard gate before creating / resuming a route-2 run; returns the abort reason (None = pass).
    Only the magna gate remains, and only for the T variant (the Y variant samples with stim and needs no
    magna). Manifests with a different relay_params_status are refused on resume by resume_diffs."""
    if state == "Y":
        return None
    from run.route2_magna import MagnaUnavailable, require_magna
    try:
        require_magna()
    except MagnaUnavailable as e:
        return str(e)
    return None


def resume_shard_problem(args, man: dict) -> str | None:
    """The shard checks for a resume: a shard directory resumes per its manifest["shard"] plan (the single
    authority, no re-splitting); a --shard / --shard-weights given on the command line must match it. These
    two arguments are not accepted for non-shard directories. Returns the abort reason (None = pass)."""
    sh = man.get("shard")
    if sh is None:
        return "this run is not a shard directory; --shard / --shard-weights are not accepted on resume" if (args.shard or args.shard_weights) else None
    try:
        if args.shard is not None and parse_shard(args.shard) != (sh["index"], sh["count"]):
            return f"--shard {args.shard} differs from the shard manifest's {sh['index']}/{sh['count']}"
        if args.shard_weights is not None and \
                normalized_weights(parse_shard_weights(args.shard_weights, sh["count"])) != normalized_weights(sh["weights"]):
            return (f"--shard-weights {args.shard_weights} differs from the shard manifest's weights {','.join(sh['weights'])}"
                    " (a resume follows the manifest's partition plan, no re-splitting)")
        P = man["params"]
        again = shard_plan(P["shots"], P["chunk"], sh["weights"], sh["base_run_id"])
    except (ValueError, KeyError) as e:
        return f"invalid shard parameters or manifest partition plan: {e}"
    if again != {k: sh.get(k) for k in SHARD_PLAN_KEYS} or sh.get("range") != again["ranges"][sh["index"]]:
        return "the shard manifest's partition plan does not match the one recomputed from weights / shots / chunk (manifest modified?)"
    return None


def main(argv=None, circuit_factory=None) -> int:
    """The CLI main function. circuit_factory is for test injection only (not part of the CLI)."""
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.summarize:
        s = write_summary(Path(args.summarize))
        print(json.dumps({W: {"hard_retention": r["hard_retention"]} for W, r in s["windows"].items()}))
        return 0

    if args.preflight_compare:
        return preflight_compare(args.preflight_compare)

    if args.merge:
        if len(args.merge) < 2:
            ap.error("--merge <total run dir> <shard dir> [<shard dir> ...]")
        return merge_shards(Path(args.merge[0]), [Path(x) for x in args.merge[1:]])

    if args.resume:
        if args.preflight:
            print("[abort] --preflight is only for starting a new shard; a resume may carry --expect-fingerprint")
            return 2
        run_dir = Path(args.resume)
        man = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        if args.noise is not None and args.noise != man["params"].get("noise"):
            print(f"[abort] param noise: CLI {args.noise!r} != manifest {man['params'].get('noise')!r}")
            return 2
        if "sharded" in man:
            print(f"[abort] {run_dir} is a --merge merged directory and cannot be --resumed; resume the shard directories, then --merge")
            return 2
        shard = man.get("shard")
        why = resume_shard_problem(args, man)
        if why:
            print(f"[abort] {why}; not resuming")
            return 2
        if (run_dir / "_COMPLETE").exists():
            print(f"[skip] {run_dir} already has _COMPLETE; nothing to do")
            return 0
        if man["params"]["route"] not in IMPLEMENTED_ROUTES:
            print(f"[abort] manifest route {man['params']['route']} is not implemented")
            return 2
        if int(man["params"]["route"]) == 2:
            why = route2_gate(run_state(man["params"]))
            if why:
                print(f"[abort] {why}; not resuming")
                return 2
        diffs = resume_diffs(args, man, circuit_factory)
        if diffs:
            print("[abort] resume consistency check failed (not resuming):\n  " + "\n  ".join(diffs))
            return 2
        if args.expect_fingerprint is not None:
            why = ("--expect-fingerprint is only for shard directories" if shard is None
                   else expect_fingerprint_problem(args.expect_fingerprint, man))
            if why:
                print(f"[abort] {why}; not resuming")
                return 2
        params = man["params"]
        if args.row_cache_size is not None:          # saves time only, does not change output: may be changed on resume, the manifest is not rewritten
            print(f"[resume] row_cache_size {params.get('row_cache_size')} -> {args.row_cache_size} (for this execution)")
            params = {**params, "row_cache_size": int(args.row_cache_size)}
        execute(run_dir, params, args.workers, circuit_factory, args.start_method, shard=shard)
        return 0

    problems: list[str] = []          # --preflight only: why this node is not ready (does not abort; recorded in the fingerprint)
    if args.route is None:
        ap.error("--route is required")
    if args.route not in IMPLEMENTED_ROUTES:
        print(f"[abort] --route {args.route} is not implemented; no directory created")
        return 2
    if args.route != 2 and args.check is not None:
        print("[abort] --check is for route 2 only; no directory created")
        return 2
    if args.route == 2:
        from run.route2_magna import ROUTE2_MIN_LAYER
        y = run_state(args) == "Y"
        bad = ("--baseline is not supported for route 2" if args.baseline else
               "route 2 Y supports only --check H3p2" if y and args.check not in (None, "H3p2") else
               "--check H3p2 is only for --state Y" if not y and args.check == "H3p2" else
               "route 2 supports only --relay-backend fast" if args.relay_backend not in (None, "fast") else
               f"route 2 has --min-layer fixed at {ROUTE2_MIN_LAYER}" if args.min_layer not in (None, ROUTE2_MIN_LAYER) else
               None)
        gate = None if bad else route2_gate(run_state(args))
        if bad or (gate and not args.preflight):
            print(f"[abort] {bad or gate}; no directory created")
            return 2
        if gate:
            problems.append(gate)
    if args.shots is None or args.seed is None:
        ap.error("--shots and --seed are required (a new batch must be given an explicitly fresh seed)")
    shard_kn = None
    if args.shard is not None or args.shard_weights is not None:
        try:
            if args.shard is None:
                raise ValueError("--shard-weights must be given together with --shard (on resume it may be given alone, for verification)")
            if args.baseline:
                raise ValueError("--baseline does not support sharding")
            shard_kn = parse_shard(args.shard)
            weights = parse_shard_weights(args.shard_weights, shard_kn[1])
        except ValueError as e:
            print(f"[abort] {e}; no directory created")
            return 2
    if (args.preflight or args.expect_fingerprint is not None) and shard_kn is None:
        print("[abort] --preflight / --expect-fingerprint must be given together with --shard; no directory created")
        return 2
    if args.baseline:
        return run_baseline(args)

    if args.row_cache_size is not None and args.row_cache_size < 0:
        ap.error("--row-cache-size >= 0")
    out_root = Path(args.out_root) if args.out_root is not None else default_out_root(run_state(args))
    P0 = make_params(args, out_root)
    base_id = args.run_id or default_run_id(P0)
    shard = None
    if shard_kn is not None:
        try:
            plan = shard_plan(P0["shots"], P0["chunk"], weights, base_id)
        except ValueError as e:
            print(f"[abort] partitioning failed: {e}; no directory created")
            return 2
        shard = {"index": shard_kn[0], **plan, "range": plan["ranges"][shard_kn[0]]}
        base_id = shard_dir_name(base_id, *shard_kn)
    run_dir = out_root / base_id
    if run_dir.exists():
        if not args.preflight:
            print(f"[abort] run directory already exists: {run_dir} (use --resume to continue)")
            return 2
        problems.append(f"the target shard directory already exists: {run_dir} (use --resume {run_dir})")
    if not args.allow_seed_overlap:
        conf, free = seed_conflicts(out_root, P0, shard["base_run_id"] if shard is not None else base_id)
        if conf:
            msg = ("the seed interval overlaps an existing batch (chunk i's seed = seed + i; overlapping intervals make the two batches' samples non-independent): " + "; ".join(conf)
                   + f"; usable seed (the smallest non-conflicting value >= {P0['seed']}): --seed {free}")
            if not args.preflight:
                print(f"[abort] {msg}; no directory created")
                return 2
            problems.append(msg)
    from _vendor.relay_fast import EXPECTED_VERSION
    bc_ver, _ = relay_bc_installed()
    if bc_ver != EXPECTED_VERSION:
        msg = f"the fast backend requires relay-bp-bc {EXPECTED_VERSION} (found {bc_ver}; installation: switching/RUN.md)"
        if not args.preflight:
            print(f"[abort] {msg}; no directory created")
            return 2
        problems.append(msg)
    if args.preflight:
        why = out_root_problem(out_root)
        if why:
            problems.append(why)
        try:
            man = new_manifest(args, run_dir, circuit_factory)
            man["shard"] = shard
        except Exception as e:                      # noqa: BLE001 — preflight only records, never aborts
            man = None
            problems.append(f"manifest construction failed: {type(e).__name__}: {e}")
        if man is not None and args.expect_fingerprint is not None:
            why = expect_fingerprint_problem(args.expect_fingerprint, man)
            if why:
                problems.append(why)
        fpath = Path(args.preflight_out) if args.preflight_out else \
            preflight_default_path(shard["base_run_id"], shard["index"], shard["count"], platform.node())
        if not fpath.parent.is_dir():
            print(f"[abort] the preflight fingerprint's directory {fpath.parent} does not exist (preflight creates no directories)")
            return 2
        fp = write_preflight(fpath, man, shard, args.workers, problems, sys.argv[1:] if argv is None else argv)
        print(f"[preflight] shard {shard['index']}/{shard['count']} range {shard['range']} -> {run_dir}\n"
              f"  digest = {fp['digest']}; fingerprint written to {fpath}")
        if problems:
            print("[preflight] this node is not ready:\n  " + "\n  ".join(problems))
            return 2
        print("[preflight] this node is ready (no directories created); copy all nodes' fingerprints to one place and run --preflight-compare")
        return 0
    man = new_manifest(args, run_dir, circuit_factory)
    if shard is not None:
        man["shard"] = shard
    if args.expect_fingerprint is not None:
        why = expect_fingerprint_problem(args.expect_fingerprint, man)
        if why:
            print(f"[abort] {why}; no directory created")
            return 2
    (run_dir / "chunks").mkdir(parents=True)
    (run_dir / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    execute(run_dir, man["params"], args.workers, circuit_factory, args.start_method, shard=shard)
    return 0


if __name__ == "__main__":
    utf8_stdio()
    sys.exit(main())
