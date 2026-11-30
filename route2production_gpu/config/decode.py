"""Decode-stack constants (relay / sector BP / OSD / seam).

Discipline:

- Every constant is the value the production run used with no environment set; values the
  production run injected at start are frozen here as constants instead.
- Upper-case constants enter the canonical JSON digest of ``campaign.identity``: only
  values that canonical() can serialise are allowed.
- This module reads no env and exports no modules (``__all__`` lists constants only).
"""
from __future__ import annotations

__all__ = [
    # Relay-BP full graph (relay/relay_gpu.py, relay/relay_native.py)
    "RELAY_PROD_KW", "RELAY_GAMMA_SEED", "RELAY_TABLE_BLOCK", "RELAY_FMA_MODE", "RELAY_WTREE",
    "RELAY_WARPS_PER_BLOCK", "RELAY_VAR_THREADS", "RELAY_SYNC_EVERY", "RELAY_COMPACT_AT",
    "RELAY_ITER_CAP",
    # OSD (osd/osd_gpu.py, osd/osd_tie_dev.py)
    "OSD_ORDER", "OSD_GE_THREADS", "OSD_GE_NATIVE_CHK", "OSD_ASYNC_SLOTS", "OSD_TB2_V2_GW",
    "OSD_TB2_RWS", "OSD_TB2_V2_WARPS", "OSD_CAND_DEV_CAP", "OSD_GRAPH_BMAX", "OSD_TD_WARPS",
    # Soft-filter BP (sector/)
    "SECTOR_BP_DTYPE",
    # Pipeline composition (seam/pipeline_gpu.py)
    "PIPE_AUG_ITER_PENALTY_C", "PIPE_AUG_ITER_PENALTY_EXP",
    # SEAM backend (seam/decode_seam.py)
    "SEAM_BACKEND_VERSION", "SEAM_SUB_BATCH", "SEAM_N_OBS", "SEAM_MAX_ROWS", "SEAM_WARMUP_SHOTS",
]

# ===================================================================================
# 1. Relay-BP full graph
# ===================================================================================
#: Production seven parameters + dtype (same basis as the production relay_fast; GPU table dtype).
RELAY_PROD_KW = dict(gamma0=0.2, pre_iter=60, num_sets=500, set_max_iter=60,
                     gamma_dist_interval=(-0.24, 0.48), stop_nconv=5, alpha=0.85,
                     dtype="float32")   # production Relay-BP parameters
RELAY_GAMMA_SEED = 12345   # fixed gamma-table seed; bitwise-deterministic reruns
RELAY_TABLE_BLOCK = 256
RELAY_FMA_MODE = 3   # value the production run injected at start, frozen as a constant
RELAY_WTREE = 0   # value the production run injected at start, frozen as a constant
RELAY_WARPS_PER_BLOCK = 8
RELAY_VAR_THREADS = 256
RELAY_SYNC_EVERY = 64
RELAY_COMPACT_AT = 16   # liveness-compaction threshold; default compact "1" -> 16
#: Execution-layer iteration cap: iter_cap = min(RELAY_ITER_CAP, cap_iters),
#: cap_iters = 60+500*60+16 = 30076; 0/None or >= 30076 = full budget; do not pick 30060-30075.
RELAY_ITER_CAP = 10000   # early-stop cap

# ===================================================================================
# 2. OSD-CS (42 sub-problems)
# ===================================================================================
OSD_ORDER = 30
OSD_GE_THREADS = 512   # thread count picked by the production probe
OSD_GE_NATIVE_CHK = 32   # check-block size the production pipeline injected at start, frozen as a constant
OSD_ASYNC_SLOTS = 2
OSD_TB2_V2_GW = 8
OSD_TB2_RWS = 8
OSD_TB2_V2_WARPS = 1
OSD_CAND_DEV_CAP = 32768
OSD_GRAPH_BMAX = 256   # = production chunk_rows
OSD_TD_WARPS = 1   # single warp; nw=2 tie winner randomly flipped

# ===================================================================================
# 3. Soft-filter BP (42 sub-problems, lockstep)
# ===================================================================================
SECTOR_BP_DTYPE = "float32"

# ===================================================================================
# 4. Pipeline composition (g_eff_aug iteration penalty c*log1p(it)^exp)
# ===================================================================================
PIPE_AUG_ITER_PENALTY_C = 2.4   # = decoder AUG_ITER_PENALTY_C
PIPE_AUG_ITER_PENALTY_EXP = 0.9

# ===================================================================================
# 5. SEAM backend (GpuDecodeBackend)
# ===================================================================================
SEAM_BACKEND_VERSION = 1   # backend-side SEAM version; handshakes with driver.SEAM_DECODE_VERSION
SEAM_SUB_BATCH = 512   # decode sub-batch size (S <= 512)
SEAM_N_OBS = 20   # predicted row width 4l=20
SEAM_MAX_ROWS = 1_000_000   # numeric bound on predicted rows per call
SEAM_WARMUP_SHOTS = 8   # warmup takes the first 8 shots of data.npz dets

