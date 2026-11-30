"""Driver-section constants (sampling / bench driver).

Discipline:

- Every constant is the value the production run used with no environment set.
- Upper-case constants enter the canonical JSON digest of ``campaign.identity``. Package
  paths are written relative to the package root and resolved through ``pkg_path()``; the
  only absolute path is ``NVRTC_CUDA_HOMES``, the standard CUDA install location used as a
  fixed fallback for libnvrtc.
- Reading ``os.environ`` is allowed only inside ``runtime_env()``: the five whitelisted
  classes (device, engine-cache dir, log level, MPS, NUMA pinning) plus the two resource
  toggles R2P_LOW_VRAM and R2P_NO_CUDA_GRAPHS (parsed alongside, kept out of
  RUNTIME_ENV_WHITELIST so that this constant equals the value in the identity records).
- Seeds enter only through the bench CLI ``--seed``; R2P_SEED preset is refused (BENCH_FORBIDDEN_ENV).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    # circuit / run constants
    "CIRCUIT_ROUTE", "CIRCUIT_STATE", "CIRCUIT_L", "CIRCUIT_P", "CIRCUIT_P_INIT", "CIRCUIT_ROUNDS",
    "CIRCUIT_MIN_LAYER", "CIRCUIT_CHECK", "CIRCUIT_NOISE", "ROW_CACHE_SIZE", "AUG_ITER_PENALTY_C_EXPECT",
    "RELAY_BACKEND", "TASK_SEED", "NSYN", "LEAK_BITS", "SEAM_DECODE_VERSION",
    # shape constants (env switches of the development code, frozen)
    "CORR_BATCH", "PASS3_BATCH", "OUT_PASSTHROUGH", "DECODE_THREAD", "CHAIN_OVERLAP", "PREFETCH",
    "TORCH_NUM_THREADS", "PASS3_GATE_VERIFY_ALL", "PASS3_GATE_SELFCHECK_SEED", "CUDA_GRAPHS",
    "SETTLE_GRAPH", "ENGINE_CACHE", "PASS1_HOSTDIFF_CHUNK0",
    # native-sampler contract
    "CAPTURE_MANY_BASE", "CAPTURE_STREAM_VERSIONS", "MAGNA_CORE_RELDIR",
    # build recipe of the decode native extensions (in-package sources, private build dir)
    "KERNEL_ARCH", "KERNEL_BUILD_RELDIR", "KERNEL_SPECS",
    # assets
    "RELAY_OUT_RELDIR", "ASSET_SCHEDULE", "ASSET_PRESCREEN", "ASSET_WORD_ROWS", "ASSET_PRESCREEN_ROWS",
    "ENGINE_CACHE_RELDIR", "NVRTC_CUDA_HOMES",
    # product layout
    "CHUNK_NAME_FMT", "WORK_SUBDIR",
    # storage
    # (WAVE_REDUCED_NAME / STORE_MODES / STORE_DEFAULT / FIRST_LAYER_HIST_COLS live in config/campaign.py)
    "HIST_LO", "HIST_HI", "HIST_STEP", "HIST_NBINS", "CHUNKS_SUBDIR",
    # runtime env whitelist
    "RUNTIME_ENV_WHITELIST", "RETIRED_ALGO_ENV", "BENCH_FORBIDDEN_ENV",
]

# ===================================================================================
# 1. Circuit / run constants (route-2 T-block production).
# ===================================================================================
CIRCUIT_ROUTE = 2
CIRCUIT_STATE = "T"   # route 2 samples T blocks only
CIRCUIT_L = 5
CIRCUIT_P = 1e-3   # physical error rate of the route-2 campaign
CIRCUIT_P_INIT = 3.356e-7   # injected-state error after stage 1 (zflag + reshuffle)
CIRCUIT_ROUNDS = 7
CIRCUIT_MIN_LAYER = 3   # route-2 true-T convention: layers <= 3 are hard post-selected
CIRCUIT_CHECK = "catm3z"   # route-2 double check = CATM3_Z
CIRCUIT_NOISE = "uniform"
ROW_CACHE_SIZE = 200_000
AUG_ITER_PENALTY_C_EXPECT = 2.4   # assertion value; the authority is decoder AUG_ITER_PENALTY_C
RELAY_BACKEND = "fast"   # relay base: relay_bp_bc fast1
TASK_SEED = 777   # the --task-seed default of the development bench; feeds only build_params' relay_seed, which the GPU path does not consume
NSYN = 1103   # detectors per shot
LEAK_BITS = (40,) + tuple(range(145, 169))   # leakage space {40} U [145..168]
SEAM_DECODE_VERSION = 1   # pipeline-side SEAM version; handshakes with decode_seam

# ===================================================================================
# 2. Shape constants (env switches of the development code, frozen at their zero-env values)
# ===================================================================================
CORR_BATCH = True   # frozen at its default (on)
PASS3_BATCH = True   # frozen at its default (on)
OUT_PASSTHROUGH = True   # frozen on: pass outputs are handed over in memory (the disk path is not carried over)
DECODE_THREAD = True   # frozen on (production form: in-process GPU decode on a dedicated thread, no statistics gates)
CHAIN_OVERLAP = False   # frozen off (the PhaseWorker overlap path is not carried over)
PREFETCH = False   # frozen off: the decode thread covers this role
TORCH_NUM_THREADS = 1   # torch.set_num_threads(1)
PASS3_GATE_VERIFY_ALL = False   # only chunk 0 is double-run by the PASS3 self-check
PASS3_GATE_SELFCHECK_SEED = 20261028   # seed of the PASS3 self-check
CUDA_GRAPHS = True   # graphs on; a capture failure raises (R2P_NO_CUDA_GRAPHS opts out at run time, bitwise-neutral)
SETTLE_GRAPH = False   # frozen off: settlement never uses CUDA graphs
ENGINE_CACHE = True   # content-addressed engine cache on
PASS1_HOSTDIFF_CHUNK0 = True   # chunks with gid0==0 get the kernel<->host bitwise hard gate

# ===================================================================================
# 3. Native sampler (magna bc.selmany3 core) contract
# ===================================================================================
CAPTURE_MANY_BASE = "bc.selmany3.capture-many-supplied"
CAPTURE_STREAM_VERSIONS = (1, 2)   # /1 serial /2 shot-parallel; native picks
MAGNA_CORE_RELDIR = "sampler/_build/core"   # deployment puts the patched core here
# (The patch series itself is owned by vendor/magna; only the loading contract lives here.)
#

# torch cpp_extension recipe for the decode native extensions
# (relay_sched_native / ge_micro_native). The arch is passed to nvcc explicitly via
# -gencode, so the TORCH_CUDA_ARCH_LIST env never influences the build.
KERNEL_ARCH = "8.0"   # arch hard-wired to sm_80
KERNEL_BUILD_RELDIR = "_build/kernels"   # package-private build directory
KERNEL_SPECS = {   # ext name -> (in-package source dir, extra nvcc flags); base flag "-O3"
    "ge_micro_native": ("kernels/ge_micro", ()),
    "relay_sched_native": ("kernels/relay_sched", ("-std=c++17",)),
}

# ===================================================================================
# 4. Assets (relative to the package root; digests in assets/MANIFEST.sha256)
# ===================================================================================
RELAY_OUT_RELDIR = "assets/relay_out"   # shipped fixtures (digests in assets/MANIFEST.sha256)
ASSET_SCHEDULE = "schedule.npz"
ASSET_PRESCREEN = "_route2_prescreen.npz"
ASSET_WORD_ROWS = "philox_word_rows.npz"
ASSET_PRESCREEN_ROWS = "philox_prescreen_rows.npz"
ENGINE_CACHE_RELDIR = "_build/engine_cache"   # content-addressed; shareable across instances
NVRTC_CUDA_HOMES = ("/usr/local/cuda",)   # fixed fallback location of libnvrtc (no env CUDA_HOME); the pip/torch NVRTC is preferred

# ===================================================================================
# 5. Product layout
# ===================================================================================
CHUNK_NAME_FMT = "chunk_{i:06d}.npz"   # zero-padded chunk file names
WORK_SUBDIR = "_work"   # instance-private work dir under --production-out
CHUNKS_SUBDIR = "chunks"   # full-store chunk files live here

# ===================================================================================
# 5b. Storage (A-layer constants)
#     g_eff histogram, 9218 bins: 0 = non-finite (treated as -inf by settle) or < HIST_LO;
#     1..9216 = [HIST_LO+(k-1)*STEP, HIST_LO+k*STEP); 9217 = >= HIST_HI; accepted only.
# ===================================================================================
HIST_LO = -48.0
HIST_HI = 96.0
HIST_STEP = 1 / 64
HIST_NBINS = int(round((HIST_HI - HIST_LO) / HIST_STEP)) + 2

# ===================================================================================
# 6. Runtime env whitelist (five classes; recording / device pick / placement only).
#    R2P_LOW_VRAM and R2P_NO_CUDA_GRAPHS are parsed in runtime_env() as resource-management
#    toggles and are not added to the whitelist constant, which keeps the recorded value.
#    The "output_dir" key name is the recorded one; its variable sets the engine-cache directory.
# ===================================================================================
RUNTIME_ENV_WHITELIST = {
    "device": ("CUDA_VISIBLE_DEVICES",),
    "output_dir": ("R2P_ENGINE_CACHE_DIR",),
    "log_level": ("R2P_LOG_LEVEL",),
    "mps": ("CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY", "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"),
    "numa": ("R2P_NUMA_NODE",),
}

#: Env names that make the production process refuse to start (values are never read).
#: Seeds enter only through the bench CLI ``--seed``.
BENCH_FORBIDDEN_ENV = ("R2P_SEED",)

#: Retired algorithm env names: if any of them is set, the process refuses to run
RETIRED_ALGO_ENV = (
    "MAGNA_SHOTPAR",            # native self-read; both stream versions accepted via CAPTURE_STREAM_VERSIONS
    "MAGNA_PIPE_CORR_BATCH", "MAGNA_PIPE_PASS3_BATCH", "MAGNA_OUT_PASSTHROUGH",
    "MAGNA_PIPE_DECODE_THREAD", "MAGNA_PIPE_PREFETCH", "CHAIN_OVERLAP", "MAGNA_TORCH_THREADS",
    "MAGNA_PASS3_GATE_VERIFY", "MAGNA_GPU_NO_GRAPH", "MAGNA_BC_ENGINE_CACHE",
    "MAGNA_BC_ENGINE_CACHE_DIR", "MAGNA_BC_LOCAL_CORE",
)

_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


class RuntimeEnvError(ValueError):
    """Invalid whitelisted env value, or a retired algorithm env is set."""


@dataclass(frozen=True)
class RuntimeEnv:
    """Parsed result of the whitelisted env classes plus the low-VRAM toggle (optional; None = unset)."""
    cuda_visible_devices: str | None = None
    engine_cache_dir: Path | None = None
    log_level: str = "INFO"
    mps: dict = field(default_factory=dict)
    numa_node: int | None = None
    #: low-VRAM resource toggle (R2P_LOW_VRAM); never part of the algorithm identity
    low_vram: bool = False
    #: CUDA-graph opt-out (R2P_NO_CUDA_GRAPHS); resource-only, never part of the algorithm identity
    no_cuda_graphs: bool = False

    def record(self) -> dict:
        """JSON-serialisable snapshot for manifests / logs (not part of algo_identity).
        ``no_cuda_graphs`` is recorded only when set, so the record of a default run has no such key."""
        rec = {"cuda_visible_devices": self.cuda_visible_devices,
               "engine_cache_dir": None if self.engine_cache_dir is None else str(self.engine_cache_dir),
               "log_level": self.log_level, "mps": dict(self.mps),
               "numa_node": self.numa_node, "low_vram": self.low_vram}
        if self.no_cuda_graphs:
            rec["no_cuda_graphs"] = True
        return rec


def runtime_env(environ=None, *, refuse_retired: bool = True) -> RuntimeEnv:
    """Read the five whitelisted env classes and the two resource toggles -> RuntimeEnv. The
    only place on the production path that reads ``os.environ``.

    - ``environ`` defaults to ``os.environ`` (tests may inject a dict).
    - If ``BENCH_FORBIDDEN_ENV`` (``R2P_SEED``) is set, raise RuntimeEnvError regardless of
      ``refuse_retired``; the value is never read.
    - ``refuse_retired``: if any name in ``RETIRED_ALGO_ENV`` is set, raise RuntimeEnvError
      (default True; tests may pass False).
    """
    env = os.environ if environ is None else environ
    forbidden = sorted(k for k in BENCH_FORBIDDEN_ENV if k in env)
    if forbidden:
        raise RuntimeEnvError(
            f"forbidden env {forbidden} is set; seeds enter only via CLI --seed; refusing")
    if refuse_retired:
        bad = sorted(k for k in RETIRED_ALGO_ENV if k in env)
        if bad:
            raise RuntimeEnvError(
                f"retired algorithm env still set: {bad}; the production shape is frozen in "
                "config/driver.py constants - remove them from the launch environment")

    cvd = env.get("CUDA_VISIBLE_DEVICES")

    ecd_s = env.get("R2P_ENGINE_CACHE_DIR")
    ecd = None
    if ecd_s is not None and ecd_s.strip():
        ecd = Path(ecd_s.strip()).expanduser()
        if not ecd.is_absolute():
            raise RuntimeEnvError(f"R2P_ENGINE_CACHE_DIR must be an absolute path: {ecd_s!r}")

    lvl = (env.get("R2P_LOG_LEVEL") or "INFO").strip().upper()
    if lvl not in _LOG_LEVELS:
        raise RuntimeEnvError(f"R2P_LOG_LEVEL must be one of {_LOG_LEVELS}: {lvl!r}")

    mps = {k: env[k] for k in RUNTIME_ENV_WHITELIST["mps"] if k in env}
    if "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE" in mps:
        try:
            pct = int(mps["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"])
        except ValueError:
            raise RuntimeEnvError("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE must be an integer") from None
        if not 1 <= pct <= 100:
            raise RuntimeEnvError(f"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE must be in 1..100: {pct}")

    numa = None
    numa_s = env.get("R2P_NUMA_NODE")
    if numa_s is not None and numa_s.strip():
        try:
            numa = int(numa_s.strip(), 10)
        except ValueError:
            raise RuntimeEnvError(f"R2P_NUMA_NODE must be an integer: {numa_s!r}") from None
        if numa < 0:
            raise RuntimeEnvError(f"R2P_NUMA_NODE must be non-negative: {numa_s!r}")

    # Low-VRAM resource toggle: release cached torch allocator blocks before the big
    # NVRTC-side device allocations. Off by default; zero-env identity unchanged.
    low_vram = _env_bool(env, "R2P_LOW_VRAM")

    # CUDA-graph opt-out: the PASS1 kernel and the EVAL engine launch per call instead of
    # replaying captured graphs. Graph replay and per-call launch run the same kernels in the
    # same stream order and give bitwise-identical results (seam/gpu_driver/cuda_graph.py);
    # only device memory and launch overhead change. Off by default (graphs on).
    no_cuda_graphs = _env_bool(env, "R2P_NO_CUDA_GRAPHS")

    return RuntimeEnv(cuda_visible_devices=cvd, engine_cache_dir=ecd, log_level=lvl,
                      mps=mps, numa_node=numa, low_vram=low_vram, no_cuda_graphs=no_cuda_graphs)


def _env_bool(env, name: str) -> bool:
    """Boolean resource toggle: unset or blank -> False; 1/true/yes/on -> True; 0/false/no/off -> False;
    anything else raises RuntimeEnvError."""
    s = env.get(name)
    if s is None or not s.strip():
        return False
    v = s.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise RuntimeEnvError(f"{name} must be a boolean (1/0/true/false): {s!r}")


def cuda_graphs_enabled(renv: RuntimeEnv | None = None) -> bool:
    """Whether the PASS1 kernel and the EVAL engine replay CUDA graphs: the frozen CUDA_GRAPHS
    constant unless R2P_NO_CUDA_GRAPHS opts out (the constant itself is never changed)."""
    return bool(CUDA_GRAPHS) and not (renv is not None and renv.no_cuda_graphs)


def pkg_path(rel: str) -> Path:
    """Relative-to-package path constant -> absolute path (package root = two levels up)."""
    return Path(__file__).resolve().parents[1] / rel


def relay_asset(name: str) -> Path:
    """Absolute path of assets/relay_out/<name>."""
    return pkg_path(RELAY_OUT_RELDIR) / name


def engine_cache_dir(renv: RuntimeEnv | None = None) -> Path:
    """Engine-cache root: the whitelisted env R2P_ENGINE_CACHE_DIR wins, else the in-package _build/engine_cache."""
    if renv is not None and renv.engine_cache_dir is not None:
        return renv.engine_cache_dir
    return pkg_path(ENGINE_CACHE_RELDIR)
