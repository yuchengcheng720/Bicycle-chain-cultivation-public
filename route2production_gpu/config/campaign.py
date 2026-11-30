"""Campaign-layer constants (seed chain, two-level identity, env whitelist, bench entry).

Each constant carries the value the production run used with no environment set. The constants are
aggregated by ``config/defaults.py`` and all enter the constant digest of the A-layer
identity (campaign/identity.py). Operational parameters (poll intervals, timeouts) are not
constants and do not live here.


"""
from .driver import RUNTIME_ENV_WHITELIST as _ENV_WHITELIST

#: Wave seed chain (fixed): the seed of plan wave ``wave_id`` is ``seed_base + wave_id``.
WAVE_SEED_RULE = "seed = seed_base + wave_id"

#: Makeup seed offset (fixed): makeup seed = seed_base + MAKEUP_SEED_OFFSET + counter.
MAKEUP_SEED_OFFSET = 1_000_000

#: Per-machine segmentation of the makeup counter: machine ``slot`` counts from slot*STRIDE
#: up to (slot+1)*STRIDE; the formula stays seed_base + MAKEUP_SEED_OFFSET + counter.
MAKEUP_SLOT_STRIDE = 10_000

#: Makeup wave id = seed - seed_base (same id domain as plan waves; no cross-machine clash).
MAKEUP_WAVE_ID_RULE = "wave_id = seed - seed_base"

#: Default instances per GPU (throughput only; not part of the A-layer seed domain).
INSTANCES_PER_GPU_DEFAULT = 2

#: Iteration-counting basis (part of the A-layer counting basis).
ITER_COUNT_BASIS = "megakernel"

#: Schema version of the A-layer identity record.
IDENTITY_SCHEMA = "r2p-algo-identity/1"

#: Schema version of the B-layer build fingerprint.
BUILD_SCHEMA = "r2p-build-fingerprint/1"

#: Extensions and excluded directories covered by package_code_sha.
PACKAGE_CODE_EXTS = (".py", ".cu", ".cpp", ".h", ".sh")
# The value equals the one in the identity records (`algo.defaults`); the
# "gates/_src_unported/" entry names a directory of the production version that this
# package does not contain.
PACKAGE_CODE_EXCLUDE = ("docs/", "tests/", "campaign/tests/", "gates/_src_unported/")
# Directories pruned by name at any depth: build outputs and caches.
PACKAGE_CODE_PRUNE_DIRS = ("__pycache__", "_build")

#: Assets excluded from the A-layer asset digests (paths relative to assets/); empty here,
#: since this package ships no check-record assets.
IDENTITY_ASSET_EXCLUDE = ()

#: Name of the identity sidecar file written next to each wave directory.
IDENTITY_SIDECAR = "identity.json"

#: Production bench entry module (launched as ``python -m <module>``).
BENCH_MODULE = "route2production_gpu.seam.bench_twopass_fullgpu"

#: Bench subprocess command template.
BENCH_ARGV_TEMPLATE = ("{python}", "-m", BENCH_MODULE,
                       "--seed", "{seed}", "--n-total", "{shots}", "--chunk", "{chunk}",
                       "--production-out", "{run_dir}", "--store", "{store}")

#: Storage options: ``reduced`` writes only the per-wave file; ``full`` additionally writes
#: complete chunk files. The choice does not affect the algorithm and is not in the A layer.
STORE_MODES = ("reduced", "full")
STORE_DEFAULT = "reduced"

#: Per-wave unique products (written into a private directory under --production-out).
WAVE_REDUCED_NAME = "wave_reduced.npz"

#: Wave completion marker. The campaign's wave runner (not shipped) wrote it last, after the
#: wave file passed its self-checks; the archived production waves carry it. This bench does
#: not write it: rollup accepts a wave either with this marker or with a passing bench result
#: (_work/result.npz).
WAVE_COMPLETE_MARKER = "_COMPLETE"

#: Number of first_layer histogram columns (values 0..63).
FIRST_LAYER_HIST_COLS = 64

#: Environment names recorded by the ledger (recorded, never injected): the concrete
#: variable names of the five whitelisted classes (device / engine-cache dir / log level /
#: MPS / NUMA pinning), flattened from config.driver.RUNTIME_ENV_WHITELIST. Seeds and
#: product directories always go through the bench CLI; R2P_SEED preset is refused.
#
ENV_RECORD_KEYS = tuple(k for _cls in _ENV_WHITELIST.values() for k in _cls)

#: The three constants below (SCHEDULER_FORBIDDEN_ENV, LEGACY_ALGO_ENV, RESERVED_SEED_INTERVALS)
#: are recorded to match the production identity records; they are not read by this build.
#: Variables that the wave scheduler kept out of the launch environment (seed is wave-derived).
SCHEDULER_FORBIDDEN_ENV = ("R2P_SEED",)

#: Algorithm env names as recorded in the production identity records (kept to match them;
#: not read by this build).
LEGACY_ALGO_ENV = ("RELAY_ITER_CAP", "RELAY_MSG_INT8", "RELAY_MSG_FP32", "BP_MSG_ENC",
                   "GE_RESIDENT", "RS_GRAPHS", "OSD_TIE_DEV", "RS_VSTG", "RS_FCC_BLOCKRED",
                   "MAGNA_SHOTPAR", "RELAY_GAMMA_SEED", "BP_FORCED_MERGE", "OSD_ASYNC_MERGE",
                   "MAGNA_PIPE_CORR_BATCH", "MAGNA_PIPE_PASS3_BATCH", "MAGNA_OUT_PASSTHROUGH",
                   "MAGNA_PIPE_DECODE_THREAD", "MAGNA_PIPE_PREFETCH", "MAGNA_TORCH_THREADS",
                   "MAGNA_CAMPAIGN_CODE_ROOT")

#: Model keys read back from manifest.params and compared in the A layer.
MANIFEST_MODEL_KEYS = ("route", "state", "l", "p", "p_init", "rounds", "min_layer", "chunk",
                       "task_seed", "decode_backend", "sampler", "inproc", "relay_params_status",
                       "aug_c_status")

#: Occupied / reserved seed intervals, half-open [lo, hi), as checked by the wave scheduler of
#: the production version (the plan segment and all makeup segments of a campaign must not
#: intersect them; entries owned by the campaign's own seed_base are skipped). The names are
#: the interval labels of the production records; recorded to match the production identity
#: records, not read by this build.
RESERVED_SEED_INTERVALS = (
    # plan segment of a test campaign (32 waves)
    {"name": "8card_test_plan", "owner_seed_base": 647_000_000, "lo": 647_000_000, "hi": 647_000_032},
    # makeup segment of the same test campaign
    {"name": "8card_test_makeup", "owner_seed_base": 647_000_000, "lo": 648_000_000, "hi": 649_000_000},
    # reference-generation batches (five campaigns) merged into one conservative interval;
    # each covers [seed, seed+30)
    {"name": "G-PF_refgen", "owner_seed_base": 646_112_000, "lo": 646_100_000, "hi": 646_124_030},
    # single-seed double-run bench campaign: exactly one seed is occupied, [x, x+1),
    # because per-chunk streams are separated via PhiloxRng(seed, gid0+i)
    {"name": "G-PF_pf2", "owner_seed_base": 646_200_000, "lo": 646_200_000, "hi": 646_200_001},
)
