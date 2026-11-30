# -*- coding: utf-8 -*-
"""NVRTC single-kernel engine: the 13 exact queries as one CUDA launch.

MODE-2 (``exact_query``), in the style of the CUDA sampler of magna PR #5
(https://github.com/itpyi/magna/pull/5): the host pre-generates every
step/offset/index/tag table from the exported schedule (the ``GpuDerive``
symbolic synthesis, the ``HistoryBatch`` closed form and the ``torch_engine``
network tables, all as flat CSR/packed arrays), NVRTC compiles a generated
CUDA source (the NVRTC library loaded via ctypes — no nvcc), and the
driver API launches ONE kernel per batch: one thread per shot, serial
in-register/local execution across the three phases —

  D  derive   — noise gather + GF(2) form evaluation (CSR) + world-B tail +
                target-frame continuation (the derivation of mgexperiment.derive_state);
  H  history  — the batched ``mass_committed`` closed form (session init,
                telescoped phase rows, elimination replay, boundary factor);
  N  networks — the 12 query networks (acceptance/fidelity fixed-certificate
                path, 10 moments reduce+staged-absorb), mod-8 phase and
                Z[omega] 4x int64 arithmetic exactly as the torch engine.

Batch width is a template placeholder (``@BATCH@``) instantiated at
{256, 1024, 4096, 16384}; the launch picks the smallest instance >= B.

Per-lane dynamic branches (history ``matches`` rebuilds, moment staged-absorb
misses, fixed-path pullback/upper/parity gate failures) keep the CPU
reference fallback and are counted per query in ``out["fallbacks"]`` — the
same semantics as the torch engine's per-lane fallback.
"""
from __future__ import annotations

import ctypes
import os
import sys
import time

import numpy as np

BATCH_INSTANCES = (256, 1024, 4096, 16384)
BLOCK = 128


def low_vram_cache_clear() -> None:
    """Release cached torch allocator blocks before big device allocations (low-VRAM
    replay support, R2P_LOW_VRAM=1; no-op at zero env). Call sites: the cold NVRTC
    compile and the table upload in ``NvrtcProgram.__init__``."""
    from route2production_gpu.config.driver import runtime_env
    if not runtime_env().low_vram:
        return
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class NvrtcUnavailable(RuntimeError):
    """The NVRTC/driver channel could not be established."""


# ------------------------------------------------------------------------------
# ctypes channel: torch-bundled NVRTC + CUDA driver API
# ------------------------------------------------------------------------------
class _Channel:
    _instance = None

    def __init__(self):
        import torch

        try:
            torch.cuda.init()
        except Exception:
            pass
        libdir = os.path.join(os.path.dirname(torch.__file__), "lib")
        if sys.platform == "win32":
            os.add_dll_directory(libdir)
            candidates = sorted(
                f for f in os.listdir(libdir) if f.startswith("nvrtc64_") and f.endswith(".dll")
            )
            if not candidates:
                raise NvrtcUnavailable(f"no nvrtc64_*.dll under {libdir}")
            driver_names = ("nvcuda.dll",)
        else:
            # Linux: search libnvrtc.so* in order torch/lib → pip nvidia-cuda-nvrtc-cu12 package
            # dir (nvidia/cuda_nvrtc/lib) → <d>/lib64 for d in NVRTC_CUDA_HOMES; the first
            # directory with a match wins. The driver comes from the system libcuda.so.1
            cand_dirs = [libdir]
            _sp = os.path.dirname(os.path.dirname(libdir))
            _nv = os.path.join(_sp, "nvidia", "cuda_nvrtc", "lib")
            if os.path.isdir(_nv):
                cand_dirs.append(_nv)
            from route2production_gpu.config import defaults as _D

            for _ch in _D.NVRTC_CUDA_HOMES:   # a constant list; CUDA_HOME is not read here
                if _ch and os.path.isdir(os.path.join(_ch, "lib64")):
                    cand_dirs.append(os.path.join(_ch, "lib64"))
            candidates = []
            for _d in cand_dirs:
                candidates += sorted(
                    f for f in os.listdir(_d)
                    if f.startswith("libnvrtc") and (f.endswith(".so") or ".so." in f)
                )
                if candidates:
                    libdir = _d
                    break
            if not candidates:
                raise NvrtcUnavailable(f"no libnvrtc.so* under any of {cand_dirs}")
            driver_names = ("libcuda.so.1", "libcuda.so")
        self.nvrtc_path = os.path.join(libdir, candidates[-1])
        self.nvrtc = ctypes.CDLL(self.nvrtc_path)
        self.cu = None
        for dn in driver_names:
            try:
                self.cu = ctypes.CDLL(dn)
                break
            except OSError:
                continue
        if self.cu is None:
            raise NvrtcUnavailable(f"no CUDA driver lib among {driver_names}")
        rc = self.cu.cuInit(0)
        if rc != 0:
            raise NvrtcUnavailable(f"cuInit rc={rc}")
        dev = ctypes.c_int(-1)
        self.cu.cuDeviceGet(ctypes.byref(dev), 0)
        self.device = dev.value
        caps = torch.cuda.get_device_capability(0)
        self.arch = f"compute_{caps[0]}{caps[1]}"       # PTX fallback target
        self.arch_bin = f"sm_{caps[0]}{caps[1]}"        # primary CUBIN target (precompiled artifact)
        pctx = ctypes.c_void_p()
        rc = self.cu.cuDevicePrimaryCtxRetain(ctypes.byref(pctx), dev)
        if rc != 0:
            raise NvrtcUnavailable(f"cuDevicePrimaryCtxRetain rc={rc}")
        self.ctx = pctx
        rc = self.cu.cuCtxSetCurrent(pctx)
        if rc != 0:
            raise NvrtcUnavailable(f"cuCtxSetCurrent rc={rc}")
        self.builtins_dir = libdir

    @classmethod
    def get(cls) -> "_Channel":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def compile(self, source: str, name: str):
        """NVRTC compile → CUBIN (sm_XX; the binary form persisted by the precompile),
        degrading to PTX (compute_XX, driver JIT) when CUBIN is unavailable. Returns
        (module, funcs, image_bytes, kind)."""
        nvrtc = self.nvrtc
        src = source.encode("utf-8")
        prog = ctypes.c_void_p()
        rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, name.encode(), 0, None, None)
        if rc != 0:
            raise NvrtcUnavailable(f"nvrtcCreateProgram rc={rc}")
        opts = [
            f"--gpu-architecture={self.arch_bin}".encode(),
            b"--std=c++17",
            b"-default-device",
            b"--generate-line-info",
        ]
        opts_a = [ctypes.c_char_p(o) for o in opts]
        arr = (ctypes.c_char_p * len(opts_a))(*opts_a)
        rc = nvrtc.nvrtcCompileProgram(prog, len(opts), arr)
        size = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
        log = ctypes.create_string_buffer(max(size.value, 1))
        nvrtc.nvrtcGetProgramLog(prog, log)
        if rc != 0:
            tail = log.value.decode("utf-8", "replace")[-4000:]
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise NvrtcUnavailable(f"nvrtcCompileProgram rc={rc}\n{tail}")
        # CUBIN (sm_XX target); failure → PTX (compute_XX; byte string with trailing NUL)
        rc = nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(size))
        if rc == 0:
            image = ctypes.create_string_buffer(size.value)
            rc2 = nvrtc.nvrtcGetCUBIN(prog, image)
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            if rc2 == 0:
                blob, kind = image.raw[: size.value], "cubin"
            else:
                blob, kind = None, None
        else:
            blob, kind = None, None
        if blob is None:  # fallback: recompile as compute_XX PTX
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            return (*self._compile_ptx(src, name), )
        module, funcs = self._module_from_bytes(blob, name)
        return module, funcs, blob, kind

    def _compile_ptx(self, src: bytes, name: str):
        nvrtc = self.nvrtc
        prog = ctypes.c_void_p()
        rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, name.encode(), 0, None, None)
        if rc != 0:
            raise NvrtcUnavailable(f"nvrtcCreateProgram rc={rc}")
        opts = [
            f"--gpu-architecture={self.arch}".encode(),
            b"--std=c++17",
            b"-default-device",
            b"--generate-line-info",
        ]
        opts_a = [ctypes.c_char_p(o) for o in opts]
        arr = (ctypes.c_char_p * len(opts_a))(*opts_a)
        rc = nvrtc.nvrtcCompileProgram(prog, len(opts), arr)
        size = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
        log = ctypes.create_string_buffer(max(size.value, 1))
        nvrtc.nvrtcGetProgramLog(prog, log)
        if rc != 0:
            tail = log.value.decode("utf-8", "replace")[-4000:]
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise NvrtcUnavailable(f"nvrtcCompileProgram(ptx) rc={rc}\n{tail}")
        nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(size))
        ptx = ctypes.create_string_buffer(size.value)
        nvrtc.nvrtcGetPTX(prog, ptx)
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        blob, kind = ptx.raw[: size.value - 1], "ptx"
        module, funcs = self._module_from_bytes(blob, name)
        return module, funcs, blob, kind

    def _module_from_bytes(self, blob: bytes, name: str):
        """CUBIN/PTX image → (module, funcs{batch}); shared by cold compile and cached hot load."""
        module = ctypes.c_void_p()
        rc = self.cu.cuModuleLoadDataEx(
            ctypes.byref(module), blob, 0, None, None
        )
        if rc != 0:
            raise NvrtcUnavailable(f"cuModuleLoadDataEx rc={rc}")
        funcs = {}
        for batch in BATCH_INSTANCES:
            fn = ctypes.c_void_p()
            rc = self.cu.cuModuleGetFunction(
                ctypes.byref(fn), module, f"{name}_{batch}".encode()
            )
            if rc != 0:
                raise NvrtcUnavailable(f"cuModuleGetFunction({name}_{batch}) rc={rc}")
            funcs[batch] = fn
        return module, funcs

    def load_artifact(self, blob: bytes, name: str):
        """Cached hot path: load a precompiled image directly via cuModuleLoadData (no compilation)."""
        return self._module_from_bytes(blob, name)

    @staticmethod
    def _slot(v):
        return ctypes.cast(ctypes.pointer(v), ctypes.c_void_p)

    def launch(self, fn, grid: int, block: int, args: list, stream=None):
        """stream=None → the legacy default stream; graph capture
        passes the capturing stream (CUstream handle, int) -- used only by cuda_graph.GraphSeq."""
        arr = (ctypes.c_void_p * len(args))(*[self._slot(a) for a in args])
        rc = self.cu.cuLaunchKernel(
            ctypes.c_void_p(fn.value), grid, 1, 1, block, 1, 1, 0,
            ctypes.c_void_p(stream) if stream is not None else None, arr, None
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel rc={rc}")

    def sync(self):
        import torch

        torch.cuda.synchronize()



# ------------------------------------------------------------------------------
# table packing helpers
# ------------------------------------------------------------------------------
def _pack_words_u64(rows_words, words: int) -> np.ndarray:
    out = np.zeros((max(len(rows_words), 0), words), dtype=np.uint64)
    for i, w in enumerate(rows_words):
        w = np.asarray(w.w if hasattr(w, "w") else w, dtype=np.uint64)
        if w.size:
            out[i, : min(w.size, words)] = w[:words]
    return out


def _bits_row_u64(bits, words: int) -> np.ndarray:
    w = bits.w if hasattr(bits, "w") else np.asarray(bits, dtype=np.uint64)
    out = np.zeros(words, dtype=np.uint64)
    if len(w):
        out[: min(len(w), words)] = w[:words]
    return out


def _csr_from_rows(row_idx) -> tuple[np.ndarray, np.ndarray]:
    row_idx = list(row_idx)
    ptr = np.zeros(len(row_idx) + 1, dtype=np.int32)
    total = 0
    for i, row in enumerate(row_idx):
        total += len(row)
        ptr[i + 1] = total
    idx = (
        np.concatenate([np.asarray(r, dtype=np.int32) for r in row_idx])
        if row_idx
        else np.zeros(0, dtype=np.int32)
    )
    return ptr, idx


def _csr_from_matrix_bits(mat: np.ndarray):
    """(n, kw) u64 packed rows -> CSR over bit indices (LSB-first)."""
    n = mat.shape[0]
    if n == 0 or mat.shape[1] == 0:
        return np.zeros(n + 1, np.int32), np.zeros(0, np.int32)
    bytes_ = mat.astype("<u8").view(np.uint8)
    bits = np.unpackbits(bytes_, axis=1, bitorder="little")[:, : mat.shape[1] * 64]
    rows, cols = np.nonzero(bits)
    counts = np.bincount(rows, minlength=n)
    ptr = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(counts, out=ptr[1:])
    return ptr.astype(np.int32), cols.astype(np.int32)


def _csr_from_bits_rows(rows, width_bits: int):
    return _csr_from_rows([[j for j in r.indices() if j < width_bits] for r in rows])


def _csr_from_u8_rows(rows: np.ndarray):
    """(n, w) u8 0/1 matrix -> CSR of set-bit indices."""
    if rows.size == 0:
        return _csr_from_rows([])
    return _csr_from_rows([np.nonzero(rows[j])[0].tolist() for j in range(rows.shape[0])])


def _row_above_words(row, j: int, words: int):
    """torch_engine._row_above_words mirror: bits strictly above j."""
    out = [0] * words
    wj = j >> 6
    for w in range(words):
        v = int(row.w[w]) if w < row.w.size else 0
        if w < wj:
            v = 0
        elif w == wj:
            v &= (~((1 << ((j & 63) + 1)) - 1)) & 0xFFFFFFFFFFFFFFFF
        out[w] = v
    return out


class _Blob:
    """Growable typed blob with named chunk offsets."""

    def __init__(self, dtype):
        self.dtype = dtype
        self.chunks: list[np.ndarray] = []
        self.size = 0

    def add(self, arr: np.ndarray) -> int:
        arr = np.ascontiguousarray(arr, dtype=self.dtype)
        off = self.size
        self.chunks.append(arr)
        self.size += arr.size
        return off

    def flat(self) -> np.ndarray:
        if not self.chunks:
            return np.zeros(1, dtype=self.dtype)
        return np.concatenate([np.ravel(c) for c in self.chunks])


# ------------------------------------------------------------------------------
# step machines (CliffordContraction replay — precompiled steps, MODE-2)
# ------------------------------------------------------------------------------
class _StepMachine:
    """Flat step arrays for one CliffordContraction.

    Layout (i32 blob): h[nsteps], p[nsteps], odd[nsteps], idxp[nsteps+1],
    idx[nnz], sj[nnz], nj[nnz], parity[dim], keep[nkeep]; u64 blob:
    col[nsteps][base_words] (history machines only), upper[nkeep][uw].
    """

    def __init__(self, blob_i: _Blob, blob_u: _Blob, clifford, dim: int, base_words: int = 0,
                 upper_words: int = 0):
        self.dim = dim
        self.nsteps = len(clifford.steps)
        self.nkeep = len(clifford.keep)
        self.base_words = base_words
        h = np.zeros(self.nsteps, np.int32)
        p = np.zeros(self.nsteps, np.int32)
        odd = np.zeros(self.nsteps, np.int32)
        idx_rows = []
        sjv: list[int] = []
        njv: list[int] = []
        cols = []
        for s in range(self.nsteps):
            st = clifford.steps[s]
            h[s] = st.h
            p[s] = st.p
            if st.odd:
                odd[s] = 1
                js = list(st.neighbors.indices())
                sjv.extend([0] * len(js))
                njv.extend([0] * len(js))
            else:
                js = sorted(set(st.support.indices()) | set(st.neighbors.indices()))
                sjv.extend([1 if st.support.bit(j) else 0 for j in js])
                njv.extend([1 if st.neighbors.bit(j) else 0 for j in js])
            idx_rows.append(js)
            if base_words:
                cw = (st.column.size() + 63) // 64 or 1
                row = np.zeros(base_words, np.uint64)
                if st.column.size():
                    n = min(st.column.w.size, base_words)
                    row[:n] = st.column.w[:n]
                cols.append(row)
        ptr, idx = _csr_from_rows(idx_rows)
        self.off_h = blob_i.add(h)
        self.off_p = blob_i.add(p)
        self.off_odd = blob_i.add(odd)
        self.off_idxp = blob_i.add(ptr)
        self.off_idx = blob_i.add(idx)
        self.off_sj = blob_i.add(np.array(sjv, np.int32))
        self.off_nj = blob_i.add(np.array(njv, np.int32))
        self.off_par = blob_i.add(np.array(clifford.parity, np.int32))
        self.off_keep = blob_i.add(np.array(clifford.keep, np.int32))
        self.has_base = bool(base_words) and self.nsteps > 0
        self.off_col = blob_u.add(_pack_words_u64(cols, base_words)) if self.has_base else -1
        uw = upper_words or ((self.nkeep + 63) // 64 or 1)
        self.upper_words = uw
        if len(clifford.upper) not in (0, self.nkeep):
            raise NvrtcUnavailable(
                f"contraction upper rows {len(clifford.upper)} != keep {self.nkeep}")
        self.off_upper = blob_u.add(_pack_words_u64(clifford.upper, uw))


# ------------------------------------------------------------------------------
# the program: tables + generated source + compiled module
# ------------------------------------------------------------------------------
class NvrtcProgram:
    # Live objects / device handles of __dict__ that are never persisted (rebuilt after a
    # program-table cache restore). tab/ti/tl are the packing scaffolding of _build_tables
    # (_Blob.chunks, ~950 small arrays); kept alongside the flattened products tab_u64/ti_flat/tl_flat
    # they double program.pkl to ~237MB -- dropping them brings it down to ~115MB. Nothing reads
    # them after the build (only _build_tables internally via self); no rebuild is needed on cache restore, the flattened arrays are the runtime truth; pkls carrying the three keys still load via setattr
    _VOLATILE_ATTRS = ("schedule", "gd", "channel", "module", "funcs",
                       "tab", "ti", "tl",
                       "tab_t", "ti_t", "tl_t", "source", "compile_seconds",
                       "_gstate")

    def __init__(self, schedule):
        from . import engine_cache
        from .derive_gpu import GpuDerive

        self.schedule = schedule
        self._gstate: dict = {}        # capacity → graphed-launch state (static buffers)
        gd = getattr(schedule, "_gpu_derive", None)
        if gd is None:
            gd = schedule._gpu_derive = GpuDerive(schedule)
        self.gd = gd
        self.channel = _Channel.get()
        # ---- constructed tables: cache hit → deserialize; miss → _build_tables + persist ----
        fp = getattr(schedule, "_engine_cache_key", None)
        state = None
        if fp and engine_cache.enabled():
            state = engine_cache.load_pickle(engine_cache.cache_root() / f"{fp}.program.pkl")
        if state is not None:
            for k, v in state.items():
                setattr(self, k, v)
        else:
            self._build_tables()
            if fp and engine_cache.enabled():
                st = {k: v for k, v in self.__dict__.items() if k not in self._VOLATILE_ATTRS}
                engine_cache.save_pickle(engine_cache.cache_root() / f"{fp}.program.pkl", st)
        self.source = self._generate_source()
        t0 = time.perf_counter()
        image = (engine_cache.load_kernel_artifact(self.source, self.channel.arch_bin)
                 if engine_cache.enabled() else None)
        if image is not None:
            blob, kind = image                       # load the precompiled image directly, no compile
            self.module, self.funcs = self.channel.load_artifact(blob, "bc_eval")
        else:
            low_vram_cache_clear()          # release cached blocks before the cold compile
            self.module, self.funcs, blob, kind = self.channel.compile(self.source, "bc_eval")
            if engine_cache.enabled():
                engine_cache.save_kernel_artifact(self.source, self.channel.arch_bin, blob, kind)
        self.compile_seconds = time.perf_counter() - t0
        low_vram_cache_clear()              # ... and before the table upload (8 GB-class cards)
        self._upload()

    # ------------------------------------------------------------------ tables
    def _build_tables(self):
        from .history_batch import HistoryBatch
        from .mgbits import unit as _unit

        sched = self.schedule
        gd = self.gd
        self.W = (gd.width + 63) // 64
        self.WIDTH = gd.width
        self.KW = gd.space.kw
        self.N_OUT = gd.M.shape[0]
        self.TAIL_START = gd.alt_tail_start
        self.M2_ROWS = 0 if gd.M2 is None else gd.M2.shape[0]
        self.NDEC = gd.n_dec
        self.WD = gd.Wd
        self.SCOL = gd.Wd + gd.width
        self.DCOL = gd.Wd + gd.width + gd.sector_dim
        self.CONST_BIT = gd.space.const_bit
        self.NACT = gd.noise.x_tab.shape[0] - 1
        self.has_m2 = gd.M2 is not None

        tab = _Blob(np.uint64)
        ti = _Blob(np.int32)
        tl = _Blob(np.int64)
        self.tab, self.ti, self.tl = tab, ti, tl

        # ---- phase D tables ----------------------------------------------------
        self.off_xtab = tab.add(gd.noise.x_tab[:, : self.W].copy())
        self.off_ztab = tab.add(gd.noise.z_tab[:, : self.W].copy())
        self.off_pfx = tab.add(_pack_words_u64([f.x.w for f in gd.protocol_by_decision], self.W))
        self.off_pfz = tab.add(_pack_words_u64([f.z.w for f in gd.protocol_by_decision], self.W))
        self.off_fbx = tab.add(_bits_row_u64(sched.transport.feedback_constant.x, self.W))
        self.off_fbz = tab.add(_bits_row_u64(sched.transport.feedback_constant.z, self.W))
        cont = sched.target_continuation
        if cont is not None:
            self.WT = cont.target_physical + cont.source_magic
            self.WT_W = (self.WT + 63) // 64
            self.N_CONT_X = min(len(cont.x), gd.width)
            self.N_CONT_Z = min(len(cont.z), gd.width)
            self.off_cxx = tab.add(_pack_words_u64([f.x.w for f in cont.x], self.WT_W))
            self.off_cxz = tab.add(_pack_words_u64([f.z.w for f in cont.x], self.WT_W))
            self.off_czx = tab.add(_pack_words_u64([f.x.w for f in cont.z], self.WT_W))
            self.off_czz = tab.add(_pack_words_u64([f.z.w for f in cont.z], self.WT_W))
            self.CONT_SP = cont.source_physical
            self.CONT_SM = cont.source_magic
            self.CONT_TP = cont.target_physical
        else:
            self.WT = gd.width
            self.WT_W = self.W
            self.N_CONT_X = self.N_CONT_Z = 0
            self.off_cxx = self.off_cxz = self.off_czx = self.off_czz = 0
            self.CONT_SP = self.CONT_SM = self.CONT_TP = 0

        m_ptr, m_idx = _csr_from_matrix_bits(gd.M)
        self.off_m_ptr = ti.add(m_ptr)
        self.off_m_idx = ti.add(m_idx)
        self.m_nnz = int(m_idx.size)
        self.off_m2_ptr = self.off_m2_idx = -1
        if gd.M2 is not None:
            m2_ptr, m2_idx = _csr_from_matrix_bits(gd.M2)
            self.off_m2_ptr = ti.add(m2_ptr)
            self.off_m2_idx = ti.add(m2_idx)

        # derive output slices (engine derive_batch semantics)
        self.known_slice = gd.known_slice
        self.obs_slice = gd.obs_slice
        self.caps_acc_slice = gd.caps_acc_slice
        self.caps_fid_slice = gd.caps_fid_slice
        self.contra_slice = gd.contra_slice
        self.rhs_all_slice = gd.rhs_all_slice
        self.outcomes_all_slice = gd.outcomes_all_slice
        self.closed_slice = gd.closed_slice
        self.expr_counts = list(gd.expr_counts)
        self.n_known = gd.known_slice[1] - gd.known_slice[0]
        self.n_closed = gd.closed_slice[1] - gd.closed_slice[0]
        self.n_caps_acc = gd.caps_acc_slice[1] - gd.caps_acc_slice[0]
        self.n_caps_fid = gd.caps_fid_slice[1] - gd.caps_fid_slice[0]

        # ---- phase H tables ------------------------------------------------------
        hb = HistoryBatch(sched, "cpu")
        self.hb = hb
        hb._ensure_events(gd)
        prep = hb.prep
        n_ref = prep.parent.reference
        n_coord = hb.n_coord
        sector_rows = [
            [i for i in range(n_coord) if sched.sector_support.columns[i].bit(j)]
            for j in range(hb.sector_w)
        ]
        self.off_sec_ptr, self.off_sec_idx = _csr_from_rows(sector_rows)
        self.off_sec_ptr = ti.add(self.off_sec_ptr)
        self.off_sec_idx = ti.add(self.off_sec_idx)
        self.SECTOR_W = hb.sector_w
        self.RHS_DIM = hb.rhs_dim
        self.RHS_W = (hb.rhs_dim + 63) // 64
        self.off_sec_base = ti.add(hb.sector_base.astype(np.int32))
        self.off_ref_out = ti.add(hb.ref_outcomes.astype(np.int32))
        z1_ptr, z1_idx = _csr_from_bits_rows(n_ref.event_support.factor.zeros, hb.rhs_dim)
        self.off_z1_ptr = ti.add(z1_ptr)
        self.off_z1_idx = ti.add(z1_idx)
        self.Z1_N = len(n_ref.event_support.factor.zeros)
        f1 = n_ref.event_support.factor
        cols1 = [f1.solve(_unit(a)) for a in range(hb.rhs_dim)]
        self.SHIFT_W = hb.shift_w
        self.SHIFT_WW = (hb.shift_w + 63) // 64
        solve1_rows = [
            [a for a in range(hb.rhs_dim) if cols1[a].bit(j)] for j in range(hb.shift_w)
        ]
        ptr, idx = _csr_from_rows(solve1_rows)
        self.off_solve1_ptr = ti.add(ptr)
        self.off_solve1_idx = ti.add(idx)
        self.off_pull_lin = ti.add(hb.pulled_linear.astype(np.int32))
        self.Q_DIM = hb.q_dim
        ss_ptr, ss_idx = _csr_from_u8_rows(hb.sector_signs)
        self.off_ss_ptr = ti.add(ss_ptr)
        self.off_ss_idx = ti.add(ss_idx)
        br_ptr, br_idx = _csr_from_u8_rows(hb.base_rows)
        self.off_baserow_ptr = ti.add(br_ptr)
        self.off_baserow_idx = ti.add(br_idx)
        self.KEEP_N = hb.keep_n
        self.BASE_W = (hb.keep_n + 63) // 64 or 1
        self.off_base_init = ti.add(hb.base_init.astype(np.int32))
        kr_ptr, kr_idx = _csr_from_bits_rows(n_ref.boundary.keep, self.WIDTH)
        self.off_keeprow_ptr = ti.add(kr_ptr)
        self.off_keeprow_idx = ti.add(kr_idx)
        bm_ptr, bm_idx = _csr_from_u8_rows(hb.bra_magic)
        km_ptr, km_idx = _csr_from_u8_rows(hb.ket_magic)
        self.off_bra_ptr = ti.add(bm_ptr)
        self.off_bra_idx = ti.add(bm_idx)
        self.off_ket_ptr = ti.add(km_ptr)
        self.off_ket_idx = ti.add(km_idx)
        self.off_bra_off = ti.add((hb.bra_offsets != 0).astype(np.int32))
        self.off_ket_off = ti.add((hb.ket_offsets != 0).astype(np.int32))
        self.off_ref_exp = ti.add(hb.reference_exponents.astype(np.int32))
        self.MAGIC = hb.magic
        self.off_traced_l1 = ti.add(hb.traced_l1.astype(np.int32))
        self.off_traced_l2 = ti.add(hb.traced_l2.astype(np.int32))
        tu_ptr, tu_idx = _csr_from_u8_rows(hb.traced_upper)
        self.off_tu_ptr = ti.add(tu_ptr)
        self.off_tu_idx = ti.add(tu_idx)
        self.off_plan_magic = ti.add(np.array(sched.plan_magic, np.int32))
        phase_rows_idx = []
        for j, side, _shared in hb.row_info:
            phase_rows_idx.append(
                list((prep.bra_phase if side == 0 else prep.ket_phase)[j].indices())
            )
        pr_ptr, pr_idx = _csr_from_rows(phase_rows_idx)
        self.off_pr_ptr = ti.add(pr_ptr)
        self.off_pr_idx = ti.add(pr_idx)
        self.N_ROWS = hb.n_rows
        self.off_row_meta = ti.add(
            np.array([(j, side, 1 if shared else 0) for j, side, shared in hb.row_info], np.int32)
        )
        self.WU = hb.wu
        self.off_mut = (
            tab.add(hb.mut_masks.reshape(-1).copy()) if hb.n_rows else -1
        )
        self.off_pulled_upper = tab.add(hb.pulled_upper_packed.reshape(-1).copy())
        el = prep.contraction.clifford
        self.elim = _StepMachine(ti, tab, el, hb.q_dim, base_words=self.BASE_W)
        self.off_el_parity = ti.add(hb.el_parity.astype(np.int32))
        self.off_const0 = ti.add(np.array([hb.const0], np.int32))
        self.off_rpower = tl.add(np.array([hb.restricted_power], np.int64))
        coeff = hb.coeff
        if coeff is not None and not (coeff.c == (0, 0, 0, 0) and coeff.power == 0):
            self.off_hcoeff = tl.add(np.array(list(coeff.c) + [coeff.power], np.int64))
        else:
            self.off_hcoeff = -1
        ops = hb.static_ops
        self.HB_EV = len(ops["events"])
        ev_ptr, ev_idx = _csr_from_u8_rows(ops["events"])
        self.off_hbev_ptr = ti.add(ev_ptr)
        self.off_hbev_idx = ti.add(ev_idx)
        z2_ptr, z2_idx = _csr_from_u8_rows(ops["zeros2"])
        self.off_z2_ptr = ti.add(z2_ptr)
        self.off_z2_idx = ti.add(z2_idx)
        self.Z2_N = len(ops["zeros2"])
        self.SHIFT2_W = ops["shift2_w"]
        self.N_COLS = ops["n_cols"]
        solve2_rows = [
            [e for e in range(self.HB_EV) if ops["solve2"][e, j]]
            for j in range(self.SHIFT2_W)
        ]
        ptr, idx = _csr_from_rows(solve2_rows)
        self.off_solve2_ptr = ti.add(ptr)
        self.off_solve2_idx = ti.add(idx)
        ku_ptr, ku_idx = _csr_from_u8_rows(ops["k_upper"])
        self.off_ku_ptr = ti.add(ku_ptr)
        self.off_ku_idx = ti.add(ku_idx)
        self.KUPPER_R = ops["k_upper"].shape[0]
        self.KUPPER_W = ops["k_upper"].shape[1]
        self.off_outcomes_sel = -1  # outcomes come from the derive out bits

        # ---- phase N tables --------------------------------------------------------
        self.nets = []
        self._build_net("acc", sched.acceptance.reference, "fixed")
        self._build_net("fid", sched.fidelity.reference, "fixed")
        for r in range(len(sched.moment_networks)):
            self._build_net(f"mom{r}", sched.moment_networks[r], "moment")
        self._verify_shapes()
        self.tab_u64 = tab.flat()
        self.ti_flat = ti.flat()
        self.tl_flat = tl.flat()

    def _verify_shapes(self):
        """Structural gates for the simplified single-kernel paths.

        Anything the real schedule violates raises NvrtcUnavailable (the
        caller decides whether to fall back to the torch engine); all gates
        below mirror checks the torch batched path itself makes per lane,
        hoisted to build time because the kernel replays them structurally."""
        from .mgbits import Bits
        from .mgcontraction import CliffordContraction
        from .mgalgebra import Quadratic
        from .mgnetwork import Frame

        for ent in self.nets:
            tag = ent["tag"]
            net = self._net_of(tag)
            if len(net.boundary.keep):
                raise NvrtcUnavailable(f"{tag}: keep rows present")
            if ent["kind"] == "fixed" and ent["dim"] != ent["n_r"]:
                raise NvrtcUnavailable(f"{tag}: fixed cert dim != restricted dim")
            cert = net.fixed_certificate() if ent["kind"] == "fixed" else net.joint
            if ent["kind"] == "fixed":
                terms = net.evaluate_fixed(
                    cert, Frame(), net.reference_exponents, net.reference_outcomes, None
                ).terms
            else:
                terms = net.evaluate(Frame(), net.reference_exponents, net.reference_outcomes).terms
            if len(terms) != 1:
                raise NvrtcUnavailable(f"{tag}: reference terms != 1")
            ket = terms[0][1]
            gauss = CliffordContraction(
                [Bits(0) for _ in ket.columns],
                Quadratic(0, list(ket.linear), [Bits(u) for u in ket.upper]),
            )
            if len(gauss.steps) != 0 or len(gauss.keep) != 0:
                raise NvrtcUnavailable(
                    f"{tag}: boundary gaussian is non-trivial ({len(gauss.steps)} steps)")
            if ent["kind"] == "moment":
                stages = ent["stages"]
                if not stages:
                    raise NvrtcUnavailable(f"{tag}: no absorb stages")
                prev = ent["n_r"]
                for s in stages:
                    if s["dim"] != prev:
                        raise NvrtcUnavailable(f"{tag}: absorb stage dim chain broken")
                    if s["words_c"] > 1 or s["steps"].upper_words > 1:
                        raise NvrtcUnavailable(f"{tag}: absorb stage wider than 64 bits")
                    prev = s["steps"].nkeep
                if prev != ent["dim"]:
                    raise NvrtcUnavailable(f"{tag}: final absorb dim != joint dim")
            if ent["words_c"] > 1:
                raise NvrtcUnavailable(f"{tag}: certificate wider than 64 bits")
        if self.Q_DIM > 4096 or self.SHIFT_W > 4096:
            raise NvrtcUnavailable("history dimensions exceed local budget")

    # per-network tables
    def _build_net(self, tag, net, kind):
        from .mgbits import unit as _unit

        tab, ti, tl = self.tab, self.ti, self.tl
        sched = self.schedule
        n_ev = len(net.boundary.events)
        n = net.event_support.n
        n_r = len(net.event_support.factor.kernel)
        words_r = (n_r + 63) // 64 or 1
        phys = net.physical
        magic = len(net.magic)
        ent = {
            "tag": tag, "kind": kind, "n_ev": n_ev, "n": n, "n_r": n_r,
            "words_r": words_r, "phys": phys, "magic": magic,
            "ev_w": (n_ev + 63) // 64, "n_w": (n + 63) // 64,
        }
        ev_ptr, ev_idx = _csr_from_bits_rows(net.boundary.events, phys)
        ent["ev_ptr"] = ti.add(ev_ptr)
        ent["ev_idx"] = ti.add(ev_idx)
        ent["ref_out"] = ti.add(
            np.array([net.traced.clifford.boundary[j][1] for j in range(n_ev)], np.int32)
        )
        zr_ptr, zr_idx = _csr_from_bits_rows(net.event_support.factor.zeros, n_ev)
        ent["z_ptr"] = ti.add(zr_ptr)
        ent["z_idx"] = ti.add(zr_idx)
        ent["z_n"] = len(net.event_support.factor.zeros)
        S_cols = [net.event_support.factor.solve(_unit(a)) for a in range(n_ev)]
        s_rows = [[a for a in range(n_ev) if S_cols[a].bit(j)] for j in range(n)]
        ptr, idx = _csr_from_rows(s_rows)
        ent["s_ptr"] = ti.add(ptr)
        ent["s_idx"] = ti.add(idx)
        ep_ptr, ep_idx = _csr_from_bits_rows(net.maps.event_polar, n)
        ent["ep_ptr"] = ti.add(ep_ptr)
        ent["ep_idx"] = ti.add(ep_idx)
        ent["traced_lin"] = ti.add(np.array(net.traced.clifford.linear[:n], np.int32))
        ju, ku = [], []
        for j in range(n):
            for k in net.traced.clifford.upper[j].indices():
                if k < n:
                    ju.append(j)
                    ku.append(k)
        ent["qv_n"] = len(ju)
        ent["qv_ju"] = ti.add(np.array(ju, np.int32))
        ent["qv_ku"] = ti.add(np.array(ku, np.int32))
        ent["spec_x"] = ti.add(
            np.array([j for j in net.boundary.x.indices() if j < phys], np.int32))
        ent["spec_z"] = ti.add(
            np.array([j for j in net.boundary.z.indices() if j < phys], np.int32))
        bm_ptr, bm_idx = _csr_from_bits_rows(net.maps.bra_magic, n)
        km_ptr, km_idx = _csr_from_bits_rows(net.maps.ket_magic, n)
        ent["bm_ptr"] = ti.add(bm_ptr)
        ent["bm_idx"] = ti.add(bm_idx)
        ent["km_ptr"] = ti.add(km_ptr)
        ent["km_idx"] = ti.add(km_idx)
        ent["bra_off"] = ti.add(np.array([1 if v else 0 for v in net.bra_offsets], np.int32))
        ent["ket_off"] = ti.add(np.array([1 if v else 0 for v in net.ket_offsets], np.int32))
        ent["ref_exp"] = ti.add(np.array(net.reference_exponents, np.int32))
        ent["merged"] = ti.add(
            np.array(
                [1 if net.maps.bra_reduced[j] == net.maps.ket_reduced[j] else 0
                 for j in range(magic)], np.int32))
        ent["phase_const"] = int(net.phase_constant)
        ent["restricted_const"] = int(net.restricted.clifford.constant)
        ent["restricted_power"] = tl.add(
            np.array([int(net.restricted.clifford.power)], np.int64))
        ent["restricted_lin"] = ti.add(np.array(net.restricted.clifford.linear[:n_r], np.int32))
        ent["restricted_upper"] = tab.add(
            _pack_words_u64(net.restricted.clifford.upper[:n_r], words_r))
        # phase_add_even increments: one entry per (magic j, which) row
        incr_rows: list[list[int]] = []
        incr_above: list = []
        owner: list[tuple[int, int]] = []
        for j in range(magic):
            rows = [(0, net.maps.bra_reduced[j])]
            if net.maps.bra_reduced[j] != net.maps.ket_reduced[j]:
                rows.append((1, net.maps.ket_reduced[j]))
            for which, row in rows:
                idxs = [t for t in row.indices() if t < n_r]
                for t in idxs:
                    incr_above.append(np.array(_row_above_words(row, t, words_r), np.uint64))
                incr_rows.append(idxs)
                owner.append((j, which))
        ptr, idx = _csr_from_rows(incr_rows)
        ent["inc_ptr"] = ti.add(ptr)
        ent["inc_idx"] = ti.add(idx)
        ent["inc_above"] = (
            tab.add(_pack_words_u64(incr_above, words_r)) if incr_above else -1
        )
        owner_flat = [v for pair in owner for v in pair]
        ent["inc_owner"] = ti.add(np.array(owner_flat, np.int32))
        ent["inc_n"] = len(owner)

        if kind == "fixed":
            cert = net.fixed_certificate()
            if cert is None:
                raise ValueError(f"{tag}: no fixed certificate")
            self._build_cert(ent, cert)
            ent["use_common"] = 1 if (tag == "acc" or sched.fidelity_common) else 0
        else:
            self._build_cert(ent, net.joint)
            ent["use_common"] = 0
            ent["stages"] = [self._build_stage(c) for c in net.reduction_algebra]

        if tag == "acc":
            ent["sel"] = ti.add(np.array(list(sched.acceptance.selection), np.int32))
            ent["n_sel"] = len(sched.acceptance.selection)
            ent["caps_start"] = self.caps_acc_slice[0]
            ent["n_caps"] = self.n_caps_acc
        elif tag == "fid":
            ent["sel"] = ti.add(np.array(list(sched.fidelity.selection), np.int32))
            ent["n_sel"] = len(sched.fidelity.selection)
            ent["caps_start"] = self.caps_fid_slice[0]
            ent["n_caps"] = self.n_caps_fid
        else:
            ent["sel"] = ti.add(np.array(list(sched.moment_selection_outcomes), np.int32))
            ent["n_sel"] = len(sched.moment_selection_outcomes)
            ent["caps_start"] = self.known_slice[0]
            ent["n_caps"] = self.n_known
        self.nets.append(ent)

    def _build_cert(self, ent, cert):
        tab, ti, tl = self.tab, self.ti, self.tl
        ref = cert.reference
        if ref.contraction is None:
            ent["cpu_only"] = True  # torch _Fallback: whole net on the CPU lane
            return
        ent["cpu_only"] = False
        dim = cert.dimension
        ent["dim"] = dim
        ent["words_c"] = (dim + 63) // 64 or 1
        ent["q_lin"] = ti.add(np.array(ref.quotient.linear[:dim], np.int32))
        ent["q_upper"] = tab.add(_pack_words_u64(ref.quotient.upper[:dim], ent["words_c"]))
        ent["c_lin"] = ti.add(np.array(cert.linear[:dim], np.int32))
        ent["c_upper"] = tab.add(_pack_words_u64(cert.upper[:dim], ent["words_c"]))
        ent["pulled_lin"] = ti.add(
            np.array(ref.contraction.pulled_reference.linear[:dim], np.int32))
        ch_ptr, ch_idx = _csr_from_bits_rows(ref.contraction.change, dim)
        ent["ch_ptr"] = ti.add(ch_ptr)
        ent["ch_idx"] = ti.add(ch_idx)
        ent["ch_n"] = len(ref.contraction.change)
        coupled = np.zeros(dim, np.int32)
        pulled = ref.contraction.pulled_reference
        for j in range(min(dim, len(pulled.upper))):
            if pulled.upper[j].size() or (pulled.linear[j] & 1):
                coupled[j] = 1
            for h in pulled.upper[j].indices():
                if h < dim:
                    coupled[h] = 1
        ent["coupled"] = ti.add(coupled)
        ent["col_empty"] = ti.add(
            np.array([1 if c.empty() else 0 for c in ref.contraction.columns[:dim]], np.int32))
        ent["steps"] = _StepMachine(ti, tab, ref.contraction.clifford, dim)
        entries = cert.reference.entries
        ent["entry_coeff"] = -1
        if entries:
            co = entries[0].coefficient
            if not (co.c == (0, 0, 0, 0) and co.power == 0):
                ent["entry_coeff"] = tl.add(np.array(list(co.c) + [co.power], np.int64))

    def _build_stage(self, cert):
        st = {}
        tab, ti, tl = self.tab, self.ti, self.tl
        ref = cert.reference
        dim = cert.dimension
        st["dim"] = dim
        st["words_c"] = (dim + 63) // 64 or 1
        st["q_lin"] = ti.add(np.array(ref.quotient.linear[:dim], np.int32))
        st["q_upper"] = tab.add(_pack_words_u64(ref.quotient.upper[:dim], st["words_c"]))
        st["c_lin"] = ti.add(np.array(cert.linear[:dim], np.int32))
        st["c_upper"] = tab.add(_pack_words_u64(cert.upper[:dim], st["words_c"]))
        from .mgcontraction import CliffordContraction
        from .mgalgebra import Quadratic
        from .mgbits import Bits

        q = ref.quotient
        cliff = CliffordContraction(
            [Bits(0) for _ in range(dim)],
            Quadratic(0, list(q.linear[:dim]), [Bits(u) for u in q.upper[:dim]]),
        )
        st["steps"] = _StepMachine(ti, tab, cliff, dim, upper_words=st["words_c"])
        return st

    # ------------------------------------------------------------------ source
    def _generate_source(self) -> str:
        parts = [_CUDA_HEAD]
        for q, ent in enumerate(self.nets):
            if not ent.get("cpu_only"):
                parts.append(self._emit_net(q, ent))
        parts.append(self._emit_derive())
        parts.append(self._emit_history())
        shared = "\n".join(parts)
        entries = []
        for batch in BATCH_INSTANCES:
            entries.append(
                self._emit_entry().replace("@BLOCK@", str(BLOCK)).replace("@BATCH@", str(batch))
            )
        return shared + "\n" + "\n".join(entries)

    def _emit_derive(self) -> str:
        p = self
        return _render(_CUDA_DERIVE, dict(
            KW=p.KW, W=p.W, WIDTH=p.WIDTH, N_OUT=p.N_OUT, TAIL_START=p.TAIL_START,
            M2_ROWS=p.M2_ROWS, NDEC=p.NDEC, WD=p.WD, SCOL=p.SCOL, DCOL=p.DCOL,
            NACT=p.NACT, OUTW64=(p.N_OUT + 63) // 64,
            WT_W=p.WT_W, WT=p.WT, N_CONT_X=p.N_CONT_X, N_CONT_Z=p.N_CONT_Z,
            CXX=p.off_cxx, CXZ=p.off_cxz, CZX=p.off_czx, CZZ=p.off_czz,
            CONT_SP=p.CONT_SP, CONT_SM=p.CONT_SM, CONT_TP=p.CONT_TP,
            XTAB=p.off_xtab, ZTAB=p.off_ztab, PFX=p.off_pfx, PFZ=p.off_pfz,
            FBX=p.off_fbx, FBZ=p.off_fbz, M_PTR=p.off_m_ptr, M_IDX=p.off_m_idx,
            M2_PTR=p.off_m2_ptr, M2_IDX=p.off_m2_idx,
            PHYS=p.schedule.physical, MAGIC=p.MAGIC,
            PLAN_MAGIC=p.off_plan_magic, HAS_M2=1 if p.has_m2 else 0,
        ))

    def _emit_history(self) -> str:
        p = self
        e = p.elim
        return _render(_CUDA_HISTORY, dict(
            W=p.W, WT_W=p.WT_W, KW=p.KW,
            SECTOR_W=p.SECTOR_W,
            SEC_PTR=p.off_sec_ptr, SEC_IDX=p.off_sec_idx, SEC_BASE=p.off_sec_base,
            SCOL=p.SCOL,
            RHS_DIM=p.RHS_DIM, RHS_WW=p.RHS_W, REF_OUT=p.off_ref_out,
            Z1_PTR=p.off_z1_ptr, Z1_IDX=p.off_z1_idx, Z1_N=p.Z1_N,
            S1_PTR=p.off_solve1_ptr, S1_IDX=p.off_solve1_idx,
            SHIFT_W=p.SHIFT_W, SHIFT_WW=p.SHIFT_WW,
            PULL=p.off_pull_lin, Q_DIM=p.Q_DIM,
            SS_PTR=p.off_ss_ptr, SS_IDX=p.off_ss_idx,
            BROW_PTR=p.off_baserow_ptr, BROW_IDX=p.off_baserow_idx,
            KEEP_N=p.KEEP_N, BASE_W=p.BASE_W, BASE_INIT=p.off_base_init,
            KROW_PTR=p.off_keeprow_ptr, KROW_IDX=p.off_keeprow_idx,
            BM_PTR=p.off_bra_ptr, BM_IDX=p.off_bra_idx,
            KM_PTR=p.off_ket_ptr, KM_IDX=p.off_ket_idx,
            BRA_OFF=p.off_bra_off, KET_OFF=p.off_ket_off,
            REF_EXP=p.off_ref_exp, MAGIC=p.MAGIC, PLAN_MAGIC=p.off_plan_magic,
            TL1=p.off_traced_l1, TL2=p.off_traced_l2,
            TU_PTR=p.off_tu_ptr, TU_IDX=p.off_tu_idx,
            PR_PTR=p.off_pr_ptr, PR_IDX=p.off_pr_idx, N_ROWS=p.N_ROWS,
            ROW_META=p.off_row_meta, WU=p.WU, MUT=p.off_mut,
            CONST0=p.off_const0, RPOWER=p.off_rpower, HCOEFF=p.off_hcoeff,
            EL_H=e.off_h, EL_P=e.off_p, EL_ODD=e.off_odd, EL_IDXP=e.off_idxp,
            EL_IDX=e.off_idx, EL_SJ=e.off_sj, EL_NJ=e.off_nj,
            EL_KEEP=e.off_keep, EL_COL=e.off_col, EL_NSTEPS=e.nsteps,
            EL_DIM=e.dim, EL_NKEEP=e.nkeep, EL_BW=e.base_words,
            EL_PAR=p.off_el_parity,
            HBEV_PTR=p.off_hbev_ptr, HBEV_IDX=p.off_hbev_idx, HB_EV=p.HB_EV,
            HB_EV_W=(p.HB_EV + 63) // 64,
            Z2_PTR=p.off_z2_ptr, Z2_IDX=p.off_z2_idx, Z2_N=p.Z2_N,
            S2_PTR=p.off_solve2_ptr, S2_IDX=p.off_solve2_idx, SHIFT2_W=p.SHIFT2_W,
            SHIFT2_WW=(p.SHIFT2_W + 63) // 64,
            N_COLS=p.N_COLS, KU_PTR=p.off_ku_ptr, KU_IDX=p.off_ku_idx,
            KU_R=p.KUPPER_R, KU_W=p.KUPPER_W,
            CONTRA_START=p.contra_slice[0], CONTRA_N=p.contra_slice[1] - p.contra_slice[0],
            OUTC_START=p.outcomes_all_slice[0],
        ))

    def _emit_net(self, q: int, ent: dict) -> str:
        p = self
        e = ent["steps"]
        st = ent.get("stages") or []
        stage_src = ""
        for si, s in enumerate(st):
            sm = s["steps"]
            nxt = st[si + 1] if si + 1 < len(st) else None
            if sm.nsteps == 0 and s["dim"] == 0 and sm.nkeep == 0:
                continue  # fully-empty stage is a semantic no-op
            stage_src += _render(_CUDA_STAGE, dict(
                SI=si, DIM=s["dim"], DIM1=max(s["dim"], 1), WC=s["words_c"],
                QLIN=s["q_lin"], QUP=s["q_upper"], CLIN=s["c_lin"], CUP=s["c_upper"],
                H=sm.off_h, PP=sm.off_p, ODD=sm.off_odd, IDXP=sm.off_idxp,
                IDX=sm.off_idx, SJ=sm.off_sj, NJ=sm.off_nj, KEEP=sm.off_keep,
                NSTEPS=sm.nsteps, SDIM=sm.dim, NKEEP=sm.nkeep, NKEEP1=max(sm.nkeep, 1),
                STUP=sm.off_upper,
            ))
        if ent["kind"] == "moment":
            pre_gates = "stage_ok"
            stage_decl = ""
        else:
            pre_gates = "1"
            stage_decl = ""
        stage_zero_term = "0" if ent["kind"] != "moment" else "(stage_ok && stage_zero)"
        if ent["kind"] == "moment":
            lin_base = "TI[@RES_LIN@ + j]"
            up_init = ent["restricted_upper"]
        else:
            lin_base = "TI[@QLIN@ + j]"
            up_init = ent["q_upper"]
        return _render(_CUDA_NET, dict(
            TAG=ent["tag"], KIND=ent["kind"], Q=q,
            N_EV=ent["n_ev"], EV_W=ent["ev_w"], N=ent["n"], N_W=ent["n_w"],
            NR=ent["n_r"], WR=ent["words_r"], PHYS=ent["phys"], MAGIC=ent["magic"],
            EV_PTR=ent["ev_ptr"], EV_IDX=ent["ev_idx"], REF_OUT=ent["ref_out"],
            Z_PTR=ent["z_ptr"], Z_IDX=ent["z_idx"], Z_N=ent["z_n"],
            S_PTR=ent["s_ptr"], S_IDX=ent["s_idx"],
            EP_PTR=ent["ep_ptr"], EP_IDX=ent["ep_idx"],
            TRLIN=ent["traced_lin"], QVN=ent["qv_n"], QVJU=ent["qv_ju"], QVKU=ent["qv_ku"],
            SPECX=ent["spec_x"], SPECXN=len(self._spec_idx(ent, "x")),
            SPECZ=ent["spec_z"], SPECZN=len(self._spec_idx(ent, "z")),
            BM_PTR=ent["bm_ptr"], BM_IDX=ent["bm_idx"],
            KM_PTR=ent["km_ptr"], KM_IDX=ent["km_idx"],
            BRA_OFF=ent["bra_off"], KET_OFF=ent["ket_off"],
            REF_EXP=ent["ref_exp"], MERGED=ent["merged"],
            RCONST=ent["restricted_const"], PHCONST=ent["phase_const"],
            RPOWER=ent["restricted_power"],
            RES_LIN=ent["restricted_lin"], RES_UP=ent["restricted_upper"],
            PLAN_MAGIC=p.off_plan_magic,
            INC_PTR=ent["inc_ptr"], INC_IDX=ent["inc_idx"], INC_ABOVE=ent["inc_above"],
            INC_OWNER=ent["inc_owner"], INC_N=ent["inc_n"],
            DIM=ent["dim"], WC=ent["words_c"],
            QLIN=ent["q_lin"], QUP=ent["q_upper"], CLIN=ent["c_lin"], CUP=ent["c_upper"],
            PULLED=ent["pulled_lin"], CH_PTR=ent["ch_ptr"], CH_IDX=ent["ch_idx"],
            CH_N=ent["ch_n"], COUPLED=ent["coupled"], COLEMPTY=ent["col_empty"],
            ST_H=e.off_h, ST_P=e.off_p, ST_ODD=e.off_odd, ST_IDXP=e.off_idxp,
            ST_IDX=e.off_idx, ST_SJ=e.off_sj, ST_NJ=e.off_nj, ST_KEEP=e.off_keep,
            ST_NSTEPS=e.nsteps, ST_DIM=e.dim, ST_NKEEP=e.nkeep,
            ENTRY_COEFF=ent["entry_coeff"],
            USE_COMMON=ent["use_common"],
            PRE_GATES=pre_gates, STAGE_SRC=stage_src, STAGE_DECL=stage_decl,
            LIN_INIT_BASE=lin_base, UP_INIT=up_init,
            STAGE_ZERO_TERM=stage_zero_term,
            DIM1=max(ent["dim"], 1), ST_DIM1=max(e.dim, 1), ST_NKEEP1=max(e.nkeep, 1),
            ST_PAR=e.off_par,
            OUTCOME_EXPR=self._outcome_expr(ent),
            FRAME_OFF=(2 * self.W if ent["tag"] == "fid" else 0),
            FRAME_W=(self.WT_W if ent["tag"] == "fid" else self.W),
        ))

    def _spec_idx(self, ent, which):
        net = self._net_of(ent["tag"])
        bits = net.boundary.x if which == "x" else net.boundary.z
        return [j for j in bits.indices() if j < net.physical]

    def _net_of(self, tag):
        if tag == "acc":
            return self.schedule.acceptance.reference
        if tag == "fid":
            return self.schedule.fidelity.reference
        return self.schedule.moment_networks[int(tag[3:])]

    def _outcome_expr(self, ent) -> str:
        if ent["tag"] in ("acc", "fid"):
            return (
                f"((a < {ent['n_sel']} ? (TI[{ent['sel']} + a] & 1) "
                f": (OUTB[(size_t)({ent['caps_start']} + a - {ent['n_sel']}) * n + tid] & 1)) & 1)"
            )
        return (
            f"((a < {self.n_known} ? (OUTB[(size_t)({ent['caps_start']} + a) * n + tid] & 1) "
            f": (TI[{ent['sel']} + a - {self.n_known}] & 1)) & 1)"
        )

    def _emit_entry(self) -> str:
        p = self
        calls = ["    eval_history(tid, n, TAB, TI, TL, OUTW, OUTB, OUTC, OUTK, OUTS);"]
        for ent in p.nets:
            calls.append(
                f"    eval_net_{ent['tag']}(tid, n, TAB, TI, TL, OUTW, OUTC, OUTB, OUTK, OUTS);"
            )
        nets = "\n".join(calls)
        return _render(_CUDA_ENTRY, dict(NETS=nets))

    # ------------------------------------------------------------------ runtime
    def _upload(self):
        import torch

        if not torch.cuda.is_available():
            raise NvrtcUnavailable("CUDA unavailable")
        self.tab_t = torch.from_numpy(self.tab_u64.view(np.int64)).to("cuda")
        self.ti_t = torch.from_numpy(np.ascontiguousarray(self.ti_flat)).to("cuda")
        self.tl_t = torch.from_numpy(np.ascontiguousarray(self.tl_flat)).to("cuda")

    def _lanes_host(self, snapshots):
        """The per-shot lane words (KW u64 each) minus the noise bits (which
        the kernel gathers itself): round words at their offsets, sector
        coordinates, decision bits, const lane."""
        gd = self.gd
        n = len(snapshots)
        big = np.zeros((n, self.KW * 64), np.uint8)
        big[:, self.CONST_BIT] = 1
        roff = gd.round_offsets()
        for r, width in enumerate(gd.round_widths):
            if width == 0:
                continue
            maxw = 0
            for snap in snapshots:
                if r < len(snap.words) and snap.words[r].w.size > maxw:
                    maxw = snap.words[r].w.size
            if maxw == 0:
                continue
            mat = np.zeros((n, maxw), np.uint64)
            for b, snap in enumerate(snapshots):
                if r < len(snap.words):
                    w = snap.words[r].w
                    if w.size:
                        mat[b, : w.size] = w
            bits = np.unpackbits(
                mat.astype("<u8").view(np.uint8).reshape(n, -1), axis=1, bitorder="little"
            )
            if bits.shape[1] < width:  # short words: the tail stays zero
                bits = np.concatenate(
                    [bits, np.zeros((n, width - bits.shape[1]), np.uint8)], axis=1
                )
            big[:, roff[r] : roff[r] + width] = bits[:, :width]
        # sector coordinates (sector_dim bits)
        maxw = 0
        for snap in snapshots:
            if snap.sector_coordinates.w.size > maxw:
                maxw = snap.sector_coordinates.w.size
        if maxw:
            mat = np.zeros((n, maxw), np.uint64)
            for b, snap in enumerate(snapshots):
                if snap.sector_coordinates.w.size:
                    mat[b, : snap.sector_coordinates.w.size] = snap.sector_coordinates.w
            bits = np.unpackbits(
                mat.astype("<u8").view(np.uint8).reshape(n, -1), axis=1, bitorder="little"
            )
            if bits.shape[1] < gd.sector_dim:
                bits = np.concatenate(
                    [bits, np.zeros((n, gd.sector_dim - bits.shape[1]), np.uint8)], axis=1
                )
            big[:, self.SCOL : self.SCOL + gd.sector_dim] = bits[:, : gd.sector_dim]
        # protocol decisions
        dec = np.zeros((n, self.NDEC), np.uint8)
        for b, snap in enumerate(snapshots):
            for t in range(min(len(snap.protocol_decisions), self.NDEC)):
                if snap.protocol_decisions[t]:
                    dec[b, t] = 1
        big[:, self.DCOL : self.DCOL + self.NDEC] = dec
        lanes = np.packbits(big, axis=1, bitorder="little").view("<u8").reshape(n, self.KW)
        return np.ascontiguousarray(lanes)

    def run(self, snapshots, keep_outs: bool = False, graph: bool = False) -> dict:
        """Launch the single kernel for the whole batch; returns raw outputs.

        keep_outs=True additionally returns the device int64 OUTS tensor
        (13*5*n, [q][coeff][shot]) so the device settlement kernel can consume
        it in place — no per-shot host round-trip for the aggregation.

        graph=True takes the CUDA Graph path: same kernel, same parameter
        slots, whole-graph replay on the legacy default stream, with only n updated in place
        via SetParams; inputs go through capacity-filled pinned staging (the padding tail is
        never read by an active lane). The return values are bitwise-identical to the
        per-launch path; keep_outs returns a slice of the cross-replay static buffer (it must
        be consumed before the next same-capacity replay). GraphBounce (a single capacity overflow) → per-launch this time; other capture/replay failures propagate (no eager fallback)."""
        import torch

        from .cuda_graph import device_sync

        n = len(snapshots)
        lanes = self._lanes_host(snapshots)
        off = np.zeros(n + 1, np.int32)
        parts = []
        for b, snap in enumerate(snapshots):
            off[b + 1] = off[b] + len(snap.selected_actions)
            parts.append(np.asarray(snap.selected_actions, dtype=np.int32))
        ini = np.concatenate([off] + parts) if parts else off
        ini = np.ascontiguousarray(ini)

        batch = min((b for b in BATCH_INSTANCES if b >= n), default=BATCH_INSTANCES[-1])
        if graph:
            from .cuda_graph import GraphBounce

            try:
                return self._run_graph(lanes, ini, n, batch, keep_outs)
            except GraphBounce as e:  # single capacity overflow (data-dependent): per-launch this time; the graph path stays
                print(f"[cuda_graph] bc_eval bounce: {e}", file=sys.stderr, flush=True)
            # any other capture/replay failure (GraphError etc.) propagates as-is (no permanent eager fallback)
        grid = batch // BLOCK
        dev = "cuda"
        in_t = torch.from_numpy(lanes.view(np.int64)).to(dev)
        ini_t = torch.from_numpy(ini).to(dev)
        outb_t = torch.empty(self.N_OUT * n, dtype=torch.uint8, device=dev)
        outw_t = torch.empty((2 * self.W + 2 * self.WT_W + self.KW) * n, dtype=torch.int64, device=dev)
        outc_t = torch.empty(self.MAGIC * n, dtype=torch.uint8, device=dev)
        outs_t = torch.empty(13 * 5 * n, dtype=torch.int64, device=dev)
        outk_t = torch.empty(13 * n, dtype=torch.uint8, device=dev)

        ch = self.channel
        t0 = time.perf_counter()
        args = [
            ctypes.c_void_p(int(self.tab_t.data_ptr())),
            ctypes.c_void_p(int(self.ti_t.data_ptr())),
            ctypes.c_void_p(int(self.tl_t.data_ptr())),
            ctypes.c_void_p(int(in_t.data_ptr())),
            ctypes.c_void_p(int(ini_t.data_ptr())),
            ctypes.c_void_p(int(outb_t.data_ptr())),
            ctypes.c_void_p(int(outw_t.data_ptr())),
            ctypes.c_void_p(int(outc_t.data_ptr())),
            ctypes.c_void_p(int(outs_t.data_ptr())),
            ctypes.c_void_p(int(outk_t.data_ptr())),
            ctypes.c_int(n),
        ]
        ch.launch(self.funcs[batch], grid, BLOCK, args)
        device_sync()          # mutually exclusive with the capture window (still a device-level sync)
        kernel_s = time.perf_counter() - t0

        out_bits = outb_t.cpu().numpy().reshape(self.N_OUT, n)
        out_words = outw_t.cpu().numpy().view(np.uint64).reshape(
            2 * self.W + 2 * self.WT_W + self.KW, n
        )
        common = outc_t.cpu().numpy().reshape(self.MAGIC, n)
        scalars = outs_t.cpu().numpy().reshape(13, 5, n)
        ok = outk_t.cpu().numpy().reshape(13, n)
        out = {
            "n": n,
            "out_bits": out_bits,
            "out_words": out_words,
            "common": common,
            "scalars": scalars,
            "ok": ok,
            "kernel_seconds": kernel_s,
        }
        if keep_outs:
            out["outs_tensor"] = outs_t
        return out

    # ------------------------------------------------- CUDA Graph path
    def _graph_state(self, batch: int) -> dict:
        """Graphed-launch state for one batch-template capacity (static buffers, resident across replays).

        The layout mirrors the per-launch path; graph body = [capacity-filled H2D (in/ini, pinned
        staging) → kernel]; n is the only mutable parameter (updated via SetParams). The ini capacity
        bound = selected_actions <= 128 per shot (the pass1 OUT_ACT record cap); an overflow is
        handled by the caller via GraphBounce falling back to per-launch."""
        import torch

        from .cuda_graph import GraphSeq, Launch

        dev = "cuda"
        ini_cap = (batch + 1) + batch * 128
        st = {
            "in": torch.empty(batch * self.KW, dtype=torch.int64, device=dev),
            "ini": torch.empty(ini_cap, dtype=torch.int32, device=dev),
            "outb": torch.empty(self.N_OUT * batch, dtype=torch.uint8, device=dev),
            "outw": torch.empty((2 * self.W + 2 * self.WT_W + self.KW) * batch,
                                dtype=torch.int64, device=dev),
            "outc": torch.empty(self.MAGIC * batch, dtype=torch.uint8, device=dev),
            "outs": torch.empty(13 * 5 * batch, dtype=torch.int64, device=dev),
            "outk": torch.empty(13 * batch, dtype=torch.uint8, device=dev),
            "pin_in": torch.empty(batch * self.KW, dtype=torch.int64, pin_memory=True),
            "pin_ini": torch.empty(ini_cap, dtype=torch.int32, pin_memory=True),
            "ini_cap": ini_cap,
        }
        args = [
            ctypes.c_void_p(int(self.tab_t.data_ptr())),
            ctypes.c_void_p(int(self.ti_t.data_ptr())),
            ctypes.c_void_p(int(self.tl_t.data_ptr())),
            ctypes.c_void_p(int(st["in"].data_ptr())),
            ctypes.c_void_p(int(st["ini"].data_ptr())),
            ctypes.c_void_p(int(st["outb"].data_ptr())),
            ctypes.c_void_p(int(st["outw"].data_ptr())),
            ctypes.c_void_p(int(st["outc"].data_ptr())),
            ctypes.c_void_p(int(st["outs"].data_ptr())),
            ctypes.c_void_p(int(st["outk"].data_ptr())),
            ctypes.c_int(1),  # n (updated via SetParams on every replay)
        ]
        L0 = Launch(self.funcs[batch], batch // BLOCK, BLOCK, args)

        def pre(_sh):
            st["in"].copy_(st["pin_in"], non_blocking=True)     # capacity-filled H2D
            st["ini"].copy_(st["pin_ini"], non_blocking=True)

        st["seq"] = GraphSeq(f"bc_eval_{batch}").capture([L0], pre=pre)
        return st

    def _run_graph(self, lanes, ini, n, batch, keep_outs):
        import torch

        from .cuda_graph import GraphBounce, device_sync

        st = self._gstate.get(batch)
        if st is None:
            st = self._gstate[batch] = self._graph_state(batch)
        if len(ini) > st["ini_cap"]:
            raise GraphBounce(f"ini len {len(ini)} > cap {st['ini_cap']}")
        # host → pinned staging (pure host memcpy, zero submissions); the stale padding tail is never read
        st["pin_in"][: n * self.KW].copy_(
            torch.from_numpy(np.ascontiguousarray(lanes).view(np.int64).reshape(-1)))
        st["pin_ini"][: len(ini)].copy_(torch.from_numpy(ini))
        t0 = time.perf_counter()
        st["seq"].replay({0: [(10, n)]})
        device_sync()          # mutually exclusive with the capture window
        kernel_s = time.perf_counter() - t0
        wrows = 2 * self.W + 2 * self.WT_W + self.KW
        out = {
            "n": n,
            "out_bits": st["outb"][: self.N_OUT * n].cpu().numpy().reshape(self.N_OUT, n),
            "out_words": (st["outw"][: wrows * n].cpu().numpy()
                          .view(np.uint64).reshape(wrows, n)),
            "common": st["outc"][: self.MAGIC * n].cpu().numpy().reshape(self.MAGIC, n),
            "scalars": st["outs"][: 13 * 5 * n].cpu().numpy().reshape(13, 5, n),
            "ok": st["outk"][: 13 * n].cpu().numpy().reshape(13, n),
            "kernel_seconds": kernel_s,
        }
        if keep_outs:
            # static slice (same base address); must be consumed before the next same-capacity replay (the set-membership ordering guarantees this)
            out["outs_tensor"] = st["outs"][: 13 * 5 * n]
        return out
# scalar-slot layout: 0=acceptance, 1=fidelity, 2..11=moments, 12=history
def _torch_fixed_rescue(schedule, net, vals, frame_fn, outcome_row, use_common, common, dout, tag):
    """Re-run the None lanes of a fixed-certificate query through the
    torch batched fixed path (GPU) instead of per-lane CPU references.

    Returns (vals, gpu_lanes, cpu_lanes, reason_note); the torch path's own
    per-lane residual (if any) is what remains on the CPU and is reported
    honestly."""
    import torch

    from .torch_engine import NetworkKernel, evaluate_network_batch

    idx = [b for b in range(len(vals)) if vals[b] is None]
    if not idx:
        return vals, len(vals), 0, ""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    kernel = getattr(schedule, f"_torch_fixed_kernel_{tag}", None)
    if kernel is None:
        kernel = NetworkKernel(net, dev)
        setattr(schedule, f"_torch_fixed_kernel_{tag}", kernel)
    frames = [frame_fn(b) for b in idx]
    outcomes = [outcome_row(b) for b in idx]
    common_l = [common[b].tolist() if use_common else None for b in idx]
    src_x = dout["target_x"] if tag == "fidelity" else dout["frame_x"]
    src_z = dout["target_z"] if tag == "fidelity" else dout["frame_z"]
    ft = (
        torch.from_numpy(np.ascontiguousarray(src_x[idx])).to(device=dev, dtype=torch.float32),
        torch.from_numpy(np.ascontiguousarray(src_z[idx])).to(device=dev, dtype=torch.float32),
    )
    scalars, fb = evaluate_network_batch(
        kernel, frames, outcomes, schedule.plan_magic, common_l,
        device=dev, reference_only=True, frame_tensors=ft,
        outcomes_tensor=torch.tensor(outcomes, dtype=torch.int64, device=dev),
        common_tensor=(torch.tensor(common_l, dtype=torch.int64, device=dev)
                       if use_common and common_l else None),
    )
    for t, b in enumerate(idx):
        vals[b] = scalars[t]
    cpu = int(fb.get("cpu_lanes", 0))
    gpu = len(vals) - len(idx) + (len(idx) - cpu)
    note = ("" if not cpu else
            f"; torch fixed-path residual {cpu} lane(s) on per-lane CPU reference")
    return vals, gpu, cpu, note


def _scalar_list(raw_scalars, q: int, ok_row, n: int, fallback_fn):
    """Kernel scalars per lane with per-lane CPU fallback.

    Lanes whose gate rejects the batched path AND lanes whose coefficients
    exceed the int64 fast-path safety bound (|c| >= 2^40) route to the exact
    per-lane Python reference instead of raising: a value-level guard must
    never abort the whole batch (one draw must not abort a whole run)."""
    from .mgscalar import Scalar

    out: list = [None] * n
    good = 0
    bad = 0
    for b in range(n):
        c = tuple(int(v) for v in raw_scalars[q, :4, b])
        if ok_row[b] and all(abs(v) < (1 << 40) for v in c):
            out[b] = Scalar(c, int(raw_scalars[q, 4, b]))
            good += 1
        else:
            out[b] = fallback_fn(b)
            bad += 1
    return out, good, bad


def _words_to_bits(words: np.ndarray, width: int) -> np.ndarray:
    """(B, W) u64 words -> (B, width) u8 bits, LSB-first."""
    b = words.shape[0]
    bits = np.unpackbits(
        np.ascontiguousarray(words).astype("<u8").view(np.uint8).reshape(b, -1),
        axis=1, bitorder="little",
    )
    out = np.zeros((b, width), np.uint8)
    out[:, : min(bits.shape[1], width)] = bits[:, :width]
    return out


def evaluate_batch_nvrtc(schedule, snapshots, device: str = "cuda", timings=None,
                         return_raw: bool = False, graph: bool = False):
    """The 13 queries for a batch via the single-kernel NVRTC engine.

    Output contract identical to ``gpu_driver.engine.evaluate_batch`` (the
    torch engine): per-shot Scalar lists for history/acceptance/error/
    target_success/moments plus contradictions/observed/fallbacks.  Per-lane
    dynamic branches keep the CPU reference fallback and are counted.

    return_raw=True additionally returns the raw kernel scalars (13,5,n)
    numpy and the per-chunk device OUTS tensors (keep_outs) — the device
    settlement kernel consumes those in place; lanes replaced by the hybrid
    (history closed-form/rescue) must be scattered back by the caller before
    settlement so the device reads the FINAL values.

    graph=True → the CUDA Graph path (bitwise-isomorphic; see NvrtcProgram.run).
    When B exceeds the single-graph capacity (>16384, needing multi-graph splicing where the static
    outs slices would be overwritten by later replays) it automatically degrades to per-launch, preserving the per-batch-independent semantics of outs_tensors."""
    import time as _time

    from .mgscalar import Scalar
    from .mgnetwork import Frame, boundary_sum as cpu_boundary_sum, ReferenceTransform
    from .derive_gpu import _bits_from_bits

    if device != "cuda":
        raise NvrtcUnavailable(f"nvrtc engine requires device=cuda (got {device!r})")
    B = len(snapshots)
    if B == 0:
        out = {
            "history": [], "acceptance": [], "error": [], "target_success": [],
            "moments": [[] for _ in schedule.observables],
            "contradictions": [], "observed": [], "fallbacks": {},
        }
        if return_raw:
            out["raw"] = {"scalars": np.zeros((13, 5, 0), np.int64), "outs_tensors": []}
        return out
    prog = getattr(schedule, "_nvrtc_program", None)
    if prog is None:
        prog = schedule._nvrtc_program = NvrtcProgram(schedule)
    gd = prog.gd

    t0 = _time.perf_counter()
    # large batches chunk at the biggest template instantiation
    max_b = BATCH_INSTANCES[-1]
    use_graph = bool(graph) and B <= max_b
    raws = [prog.run(snapshots[i : i + max_b], keep_outs=return_raw, graph=use_graph)
            for i in range(0, B, max_b)]

    def cat(axis, key):
        return np.concatenate([r[key] for r in raws], axis=axis)

    n = B
    out_bits = cat(1, "out_bits")  # (N_OUT, n)
    out_words = cat(1, "out_words")  # (2W+2WT_W, n)
    common_bits = cat(1, "common")  # (MAGIC, n)
    scalars = cat(2, "scalars")  # (13, 5, n)
    ok = cat(1, "ok")  # (13, n)
    kernel_seconds = sum(r["kernel_seconds"] for r in raws)
    if timings is not None:
        timings["derive"] = timings.get("derive", 0.0) + _time.perf_counter() - t0
        timings["nvrtc_kernel"] = kernel_seconds

    # ---- dout (engine derive_batch dict shape) --------------------------------
    W, WT_W = prog.W, prog.WT_W
    frame_x = _words_to_bits(out_words[0:W].T, prog.WIDTH)
    frame_z = _words_to_bits(out_words[W : 2 * W].T, prog.WIDTH)
    target_x = _words_to_bits(out_words[2 * W : 2 * W + WT_W].T, prog.WT)
    target_z = _words_to_bits(out_words[2 * W + WT_W :].T, prog.WT)
    common = common_bits.T.astype(np.int64)
    known = out_bits[prog.known_slice[0] : prog.known_slice[1]].T
    observed_bits = out_bits[prog.obs_slice[0] : prog.obs_slice[1]].T
    observed = []
    pos = 0
    for cnt in prog.expr_counts:
        observed.append(observed_bits[:, pos : pos + cnt].tolist())
        pos += cnt
    caps_acc = out_bits[prog.caps_acc_slice[0] : prog.caps_acc_slice[1]].T
    caps_fid = out_bits[prog.caps_fid_slice[0] : prog.caps_fid_slice[1]].T
    contra = out_bits[prog.contra_slice[0] : prog.contra_slice[1]].T.sum(axis=1)
    dout = {
        "frame_x": frame_x, "frame_z": frame_z, "known": known, "observed": observed,
        "caps_acc": caps_acc, "caps_fid": caps_fid,
        "contradictions": contra.astype(np.int64),
        "actual_closed": out_bits[prog.closed_slice[0] : prog.closed_slice[1]].T,
        "common": common,
        "target_x": target_x, "target_z": target_z,
        "rhs_all": out_bits[prog.rhs_all_slice[0] : prog.rhs_all_slice[1]].T.astype(np.int64),
        "outcomes_all": out_bits[prog.outcomes_all_slice[0] : prog.outcomes_all_slice[1]].T.astype(np.int64),
    }
    out = {
        "history": [], "acceptance": [], "error": [], "target_success": [],
        "moments": [[] for _ in schedule.observables],
        "contradictions": dout["contradictions"].tolist(),
        "observed": [[observed[r][b] for r in range(len(observed))] for b in range(B)],
        "fallbacks": {},
    }

    # ---- history (slot 12) -------------------------------------------------------
    t0 = _time.perf_counter()
    fb_hist = {"gpu_lanes": 0, "cpu_lanes": 0, "reason": ""}

    # lanes the single-kernel closed form's gate rejects take the round-4
    # batched closed form (torch HistoryBatch: closed-form + grouped rebuild
    # contraction + batched Gaussian; bitwise-exact reference, 0 fallbacks on
    # the real capture) instead of ~30 ms/lane of per-lane lean sessions
    hist_vals = [None] * B
    good = 0
    for b in range(B):
        c = tuple(int(v) for v in scalars[12, :4, b])
        if ok[12][b] and all(abs(v) < (1 << 40) for v in c):
            hist_vals[b] = Scalar(c, int(scalars[12, 4, b]))
            good += 1
    bad_lanes = [b for b in range(B) if hist_vals[b] is None]
    cpu_count = 0
    if bad_lanes:
        from .history_batch import HistoryBatch

        hb = getattr(schedule, "_history_batch", None)
        if hb is None:
            hb = schedule._history_batch = HistoryBatch(schedule, "cuda")
        coords = np.zeros((B, gd.sector_dim), np.uint8)
        for b, snap in enumerate(snapshots):
            data = (
                np.unpackbits(snap.sector_coordinates.w.astype("<u8").view(np.uint8), bitorder="little")
                if snap.sector_coordinates.w.size else np.zeros(0, np.uint8)
            )
            nb = min(len(data), gd.sector_dim)
            coords[b, :nb] = data[:nb]
        try:
            hb_vals, hb_fb = hb.evaluate(gd, dout, dout["frame_x"], dout["common"], coords)
        except Exception:  # noqa: BLE001 — batch path unavailable: per-lane reference
            hb_vals, hb_fb = None, bad_lanes
        if hb_vals is not None:
            for b in bad_lanes:
                if hb_vals[b] is not None:
                    hist_vals[b] = hb_vals[b]
        # HistoryBatch's own residual dynamic branches keep the per-lane
        # lean-session fallback (exact reference replay) — those are the only
        # CPU lanes; gate-reject lanes routed through the batched closed form
        # run on the GPU and count as gpu lanes (lane accounting).
        for b in hb_fb if hb_vals is not None else bad_lanes:
            if hist_vals[b] is None:
                sess, fr = gd.history_session(snapshots[b], dout, b)
                hist_vals[b] = sess.mass_committed(fr)
                cpu_count += 1
        if hb_vals is None:
            for b in bad_lanes:
                if hist_vals[b] is None:
                    sess, fr = gd.history_session(snapshots[b], dout, b)
                    hist_vals[b] = sess.mass_committed(fr)
                    cpu_count += 1
    fb_hist["gpu_lanes"] = B - cpu_count
    fb_hist["cpu_lanes"] = cpu_count
    fb_hist["reason"] = (
        "single-kernel closed form; torch batched closed form for gate-reject "
        "lanes; per-lane lean-session only on residual (counted as CPU lanes)"
    )
    out["history"] = hist_vals
    out["fallbacks"]["history"] = fb_hist
    if timings is not None:
        timings["history"] = timings.get("history", 0.0) + _time.perf_counter() - t0
    t0 = _time.perf_counter()

    # ---- networks (slots 0=acc, 1=fid, 2..11=moments) -----------------------------
    # frames/outcomes/common per lane are built lazily: only CPU-fallback lanes
    # ever need them, and building them for every GPU lane dominated the query
    # layer at bench scale
    plan_magic = list(schedule.plan_magic)
    _frame_cache: dict = {}
    _tframe_cache: dict = {}

    def frame_at(b):
        fr = _frame_cache.get(b)
        if fr is None:
            fr = Frame()
            fr.x = _bits_from_bits(frame_x[b])
            fr.z = _bits_from_bits(frame_z[b])
            _frame_cache[b] = fr
        return fr

    def tframe_at(b):
        fr = _tframe_cache.get(b)
        if fr is None:
            fr = Frame()
            fr.x = _bits_from_bits(target_x[b])
            fr.z = _bits_from_bits(target_z[b])
            _tframe_cache[b] = fr
        return fr

    def make_fb(net, frame_fn, outcome_row, use_common, reference_only):
        def fb(b):
            cm = ReferenceTransform(common[b].tolist()) if use_common else None
            result = net.evaluate(
                frame_fn(b), plan_magic, outcome_row(b), False,
                reference_only=reference_only, common=cm,
            )
            return cpu_boundary_sum(result.terms, [], [])

        return fb

    acc_sel = list(schedule.acceptance.selection)
    fid_sel = list(schedule.fidelity.selection)
    mom_sel = list(schedule.moment_selection_outcomes)

    def acc_out(b):
        return acc_sel + caps_acc[b].tolist()

    def fid_out(b):
        return fid_sel + caps_fid[b].tolist()

    def mom_out(b):
        return known[b].tolist() + mom_sel

    net_specs = [
        (0, "acceptance", schedule.acceptance.reference, frame_at, acc_out, True, True),
        (1, "fidelity", schedule.fidelity.reference, tframe_at, fid_out,
         bool(schedule.fidelity_common), True),
    ] + [
        (2 + r, f"moment{r}", net, frame_at, mom_out, False, False)
        for r, net in enumerate(schedule.moment_networks)
    ]
    net_results = {}
    for q, tag, net, frame_fn, outcome_row, use_common, reference_only in net_specs:
        vals, good, bad = _scalar_list(
            scalars, q, ok[q], B, make_fb(net, frame_fn, outcome_row, use_common, reference_only)
        )
        if bad and reference_only:
            # Not-ok lanes of the fixed-certificate queries route to the
            # torch batched fixed path on the GPU (grouped dynamic-lane rebuilds
            # of the native restrict_q/matches branches) — per-lane CPU
            # reference only if that path itself cannot finish a lane.
            vals, good, bad, note = _torch_fixed_rescue(
                schedule, net, vals, frame_fn, outcome_row, use_common, common, dout, tag
            )
            reason_extra = note
        else:
            reason_extra = ""
        net_results[tag] = vals
        out["fallbacks"][tag] = {
            "gpu_lanes": good, "cpu_lanes": bad,
            "reason": ("" if not bad else "per-lane CPU reference (dynamic branch)")
            + reason_extra,
        }
    if timings is not None:
        timings["networks"] = timings.get("networks", 0.0) + _time.perf_counter() - t0

    out["acceptance"] = net_results["acceptance"]
    fid_out = net_results["fidelity"]
    out["target_success"] = [
        v * Scalar((1, 0, 0, 0), schedule.traced_count) for v in fid_out
    ]
    neg = Scalar((-1, 0, 0, 0), 0)
    out["error"] = [
        a * schedule.target_normalization + t * neg
        for a, t in zip(out["acceptance"], out["target_success"])
    ]
    for r in range(len(schedule.moment_networks)):
        out["moments"][r] = net_results[f"moment{r}"]
    if return_raw:
        out["raw"] = {
            "scalars": np.concatenate([r["scalars"] for r in raws], axis=2),
            "outs_tensors": [r["outs_tensor"] for r in raws],
        }
    return out

# ------------------------------------------------------------------------------
# CUDA source templates (@TOKEN@ replacement; @BATCH@/@BLOCK@ instantiated last)
# ------------------------------------------------------------------------------
def _render(tpl: str, mapping: dict) -> str:
    out = tpl
    for _pass in range(2):  # second pass resolves tokens nested in values
        for k, v in mapping.items():
            out = out.replace(f"@{k}@", str(v))
    if "@" in out.replace("@BATCH@", "").replace("@BLOCK@", ""):
        leftovers = [t for t in out.split("@") if t and t.isidentifier() and not t.isdigit()]
        raise ValueError(f"unresolved template tokens: {sorted(set(leftovers))[:10]}")
    return out


_CUDA_HEAD = r"""
typedef unsigned long long u64;
typedef long long i64;
typedef unsigned char u8;

__device__ __forceinline__ int bitw(const u64* v, int i) {
    return (int)((v[i >> 6] >> (i & 63)) & 1ULL);
}
__device__ __forceinline__ void setb(u64* v, int i) {
    v[i >> 6] |= (1ULL << (i & 63));
}
__device__ __forceinline__ void xorbit(u64* v, int i) {
    v[i >> 6] ^= (1ULL << (i & 63));
}
// XOR of bits of a packed vector at CSR indices [s, e)
__device__ __forceinline__ int csr_parity(const int* idx, int s, int e, const u64* vec) {
    int acc = 0;
    for (int t = s; t < e; ++t) {
        int c = idx[t];
        acc ^= (int)((vec[c >> 6] >> (c & 63)) & 1ULL);
    }
    return acc;
}
// same, indices biased by bitoff into vec
__device__ __forceinline__ int csr_parity_off(const int* idx, int s, int e,
                                              const u64* vec, int bitoff) {
    int acc = 0;
    for (int t = s; t < e; ++t) {
        int c = idx[t] + bitoff;
        acc ^= (int)((vec[c >> 6] >> (c & 63)) & 1ULL);
    }
    return acc;
}
__device__ __forceinline__ int ctz64(u64 v) {
    return __popcll((v & (~v + 1)) - 1);  // tz of nonzero v (== (v&-v)-1 popcount)
}

struct StepM {
    const int* h; const int* p; const int* odd; const int* idxp; const int* idx;
    const int* sj; const int* nj; const int* keep; const u64* col;
    int nsteps; int dim; int nkeep; int bw;
};

// batched CliffordContraction::evaluate replay (torch_engine.StepSchedule.evaluate)
__device__ __forceinline__ void steps_eval(const StepM& m, int* l, i64& power, int& phase,
                                           u64* base, int& zero, int* lkeep) {
    for (int s = 0; s < m.nsteps; ++s) {
        if (m.odd[s]) {
            int lh = l[m.h[s]];
            int sign = (lh == 1) ? -1 : 1;
            for (int t = m.idxp[s]; t < m.idxp[s + 1]; ++t) {
                int j = m.idx[t];
                l[j] = (l[j] + sign) & 3;
            }
            power += 1;
            phase += (lh == 1) ? 1 : -1;
        } else {
            power += 2;
            int lh = l[m.h[s]];
            int rhs = lh >> 1;
            if (m.p[s] >= m.dim) {
                zero |= (rhs != 0);
                continue;
            }
            int lp = l[m.p[s]];
            phase += 2 * rhs * lp;
            for (int t = m.idxp[s]; t < m.idxp[s + 1]; ++t) {
                int j = m.idx[t];
                int sj = m.sj[t];
                int nj = m.nj[t];
                int delta = lp * sj + 2 * sj * nj + 2 * rhs * (nj ^ ((lp & 1) * sj));
                l[j] = (l[j] + delta) & 3;
            }
            if (base != nullptr) {
                const u64* col = m.col + (size_t)s * m.bw;
                if (rhs) {
                    for (int w = 0; w < m.bw; ++w) base[w] ^= col[w];
                }
            }
        }
    }
    for (int j = 0; j < m.nkeep; ++j) lkeep[j] = l[m.keep[j]];
}

__device__ __forceinline__ StepM mk_machine(const int* TI, const u64* TAB,
                                            int oh, int op, int oodd, int oidxp, int oidx,
                                            int osj, int onj, int okeep, long long ocol,
                                            int nsteps, int dim, int nkeep, int bw) {
    StepM m;
    m.h = TI + oh; m.p = TI + op; m.odd = TI + oodd;
    m.idxp = TI + oidxp; m.idx = TI + oidx;
    m.sj = TI + osj; m.nj = TI + onj; m.keep = TI + okeep;
    m.col = (ocol < 0) ? nullptr : (TAB + ocol);
    m.nsteps = nsteps; m.dim = dim; m.nkeep = nkeep; m.bw = bw;
    return m;
}

// omega^phase * 2^power (sqrt2 fold on odd powers), then * coeff — the exact
// torch_engine._omega_batch + _scalar_mul_batch arithmetic
__device__ __forceinline__ void omega_val(i64 phase, i64 power, const i64* coeff, i64* out5) {
    int ph = (int)(phase & 7);
    i64 c[4] = {0, 0, 0, 0};
    c[ph & 3] = (ph < 4) ? 1 : -1;
    i64 p = (power - (power & 1)) >> 1;
    if (power & 1) {
        const i64 s4[4] = {0, 1, 0, -1};
        i64 prod[4] = {0, 0, 0, 0};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) {
                i64 t = c[i] * s4[j];
                if (i + j >= 4) t = -t;
                prod[(i + j) & 3] += t;
            }
        for (int i = 0; i < 4; ++i) c[i] = prod[i];
    }
    if (coeff != nullptr) {
        i64 prod[4] = {0, 0, 0, 0};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) {
                i64 t = c[i] * coeff[j];
                if (i + j >= 4) t = -t;
                prod[(i + j) & 3] += t;
            }
        for (int i = 0; i < 4; ++i) out5[i] = prod[i];
        out5[4] = p + coeff[4];
    } else {
        for (int i = 0; i < 4; ++i) out5[i] = c[i];
        out5[4] = p;
    }
}

__device__ __forceinline__ void put_scalar(i64* OUTS, int q, int tid, int n,
                                           i64 c0, i64 c1, i64 c2, i64 c3, i64 pw) {
    i64* base = OUTS + (size_t)q * 5 * n + tid;
    base[0] = c0;
    base[1 * n] = c1;
    base[2 * n] = c2;
    base[3 * n] = c3;
    base[4 * n] = pw;
}
"""

_CUDA_DERIVE = r"""
// ---- phase D: S1 -> derived state (GpuDerive.derive_batch on one lane) -------
__device__ void eval_derive(int tid, int n, const u64* TAB, const int* TI, const i64* TL,
                            const u64* IN, const int* INI,
                            u8* OUTB, u64* OUTW, u8* OUTC)
{
    u64 outloc[@OUTW64@];
    for (int w = 0; w < @OUTW64@; ++w) outloc[w] = 0ULL;
    u64 lanes[@KW@];
    u64 fx[@W@], fz[@W@], tx[@WT_W@], tz[@WT_W@];
    u8 common[@MAGIC@];
    for (int w = 0; w < @KW@; ++w) lanes[w] = IN[(size_t)tid * @KW@ + w];
    // ---- pure-noise frame gather (selected action rows) ----------------------
    u64 nx[@W@], nz[@W@];
    for (int w = 0; w < @W@; ++w) { nx[w] = 0ULL; nz[w] = 0ULL; }
    const int* nidx = INI + (n + 1);
    for (int j = INI[tid]; j < INI[tid + 1]; ++j) {
        int a = nidx[j];
        const u64* xr = TAB + @XTAB@ + (size_t)a * @W@;
        const u64* zr = TAB + @ZTAB@ + (size_t)a * @W@;
        for (int w = 0; w < @W@; ++w) { nx[w] ^= xr[w]; nz[w] ^= zr[w]; }
    }
    // ---- final frame + world-B flag -----------------------------------------
    int g = 1;
    for (int w = 0; w < @W@; ++w) {
        fx[w] = TAB[@FBX@ + w] ^ nx[w];
        fz[w] = TAB[@FBZ@ + w] ^ nz[w];
        if (nx[w] != TAB[@FBX@ + w]) g = 0;
    }
    for (int t = 0; t < @NDEC@; ++t) {
        if (bitw(lanes, @DCOL@ + t)) {
            const u64* px = TAB + @PFX@ + (size_t)t * @W@;
            const u64* pz = TAB + @PFZ@ + (size_t)t * @W@;
            for (int w = 0; w < @W@; ++w) { fx[w] ^= px[w]; fz[w] ^= pz[w]; }
        }
    }
    // noise bits into lanes[@WD@ .. @WD@+@WIDTH@) (unaligned bit offset)
    {
        int bw = @WD@ >> 6, bb = @WD@ & 63;
        for (int w = 0; w < @W@; ++w) {
            u64 v = nx[w];
            if (bb == 0) {
                lanes[bw + w] |= v;
            } else {
                lanes[bw + w] |= (v << bb);
                if (bw + w + 1 < @KW@) lanes[bw + w + 1] |= (v >> (64 - bb));
            }
        }
    }
    // ---- GF(2) form evaluation (CSR) -> out bits ------------------------------
    const int* mp = TI + @M_PTR@;
    const int* mi = TI + @M_IDX@;
    for (int i = 0; i < @TAIL_START@; ++i) {
        int acc = 0;
        for (int t = mp[i]; t < mp[i + 1]; ++t) {
            int c = mi[t];
            acc ^= (int)((lanes[c >> 6] >> (c & 63)) & 1ULL);
        }
        OUTB[(size_t)i * n + tid] = (u8)acc;
        if (acc) outloc[i >> 6] |= (1ULL << (i & 63));
    }
    if (g) {
        const int* p2 = TI + @M2_PTR@;
        const int* i2 = TI + @M2_IDX@;
        for (int i = 0; i < @M2_ROWS@; ++i) {
            int acc = 0;
            for (int t = p2[i]; t < p2[i + 1]; ++t) {
                int c = i2[t];
                acc ^= (int)((lanes[c >> 6] >> (c & 63)) & 1ULL);
            }
            OUTB[(size_t)(@TAIL_START@ + i) * n + tid] = (u8)acc;
            if (acc) outloc[(@TAIL_START@ + i) >> 6] |= (1ULL << ((@TAIL_START@ + i) & 63));
        }
    } else {
        for (int i = @TAIL_START@; i < @N_OUT@; ++i) {
            int acc = 0;
            for (int t = mp[i]; t < mp[i + 1]; ++t) {
                int c = mi[t];
                acc ^= (int)((lanes[c >> 6] >> (c & 63)) & 1ULL);
            }
            OUTB[(size_t)i * n + tid] = (u8)acc;
            if (acc) outloc[i >> 6] |= (1ULL << (i & 63));
        }
    }
    // ---- session common exponents ---------------------------------------------
    for (int j = 0; j < @MAGIC@; ++j) {
        int mx = bitw(fx, @PHYS@ + j);
        int mz = bitw(fz, @PHYS@ + j);
        int pm = TI[@PLAN_MAGIC@ + j];
        u8 v = (u8)(((mx ? -pm : pm) + 4 * mz) & 7);
        common[j] = v;
        OUTC[(size_t)j * n + tid] = v;
    }
    // ---- target frames (continuation generators over set bits) ----------------
#if @N_CONT_X@ == 0
    for (int w = 0; w < @WT_W@; ++w) { tx[w] = fx[w]; tz[w] = fz[w]; }
#else
    for (int w = 0; w < @WT_W@; ++w) { tx[w] = 0ULL; tz[w] = 0ULL; }
    for (int j = 0; j < @N_CONT_X@; ++j) {
        if (bitw(fx, j)) {
            const u64* r1 = TAB + @CXX@ + (size_t)j * @WT_W@;
            const u64* r2 = TAB + @CXZ@ + (size_t)j * @WT_W@;
            for (int t = 0; t < @WT_W@; ++t) { tx[t] ^= r1[t]; tz[t] ^= r2[t]; }
        }
    }
    for (int j = 0; j < @N_CONT_Z@; ++j) {
        if (bitw(fz, j)) {
            const u64* r1 = TAB + @CZX@ + (size_t)j * @WT_W@;
            const u64* r2 = TAB + @CZZ@ + (size_t)j * @WT_W@;
            for (int t = 0; t < @WT_W@; ++t) { tx[t] ^= r1[t]; tz[t] ^= r2[t]; }
        }
    }
    for (int j = 0; j < @CONT_SM@; ++j) {
        if (@CONT_SP@ + j < @W@ * 64 && @CONT_TP@ + j < @WT_W@ * 64) {
            if (bitw(fx, @CONT_SP@ + j)) xorbit(tx, @CONT_TP@ + j);
            if (bitw(fz, @CONT_SP@ + j)) xorbit(tz, @CONT_TP@ + j);
        }
    }
#endif
    // ---- frame words out (layout [fx | fz | tx | tz | lanes][words][n]) --------
    u64* wx = OUTW;
    u64* wz = OUTW + (size_t)@W@ * n;
    u64* wtx = OUTW + (size_t)2 * @W@ * n;
    u64* wtz = OUTW + (size_t)(2 * @W@ + @WT_W@) * n;
    u64* wln = OUTW + (size_t)(2 * @W@ + 2 * @WT_W@) * n;
    for (int w = 0; w < @W@; ++w) { wx[(size_t)w * n + tid] = fx[w]; wz[(size_t)w * n + tid] = fz[w]; }
    for (int w = 0; w < @WT_W@; ++w) { wtx[(size_t)w * n + tid] = tx[w]; wtz[(size_t)w * n + tid] = tz[w]; }
    for (int w = 0; w < @KW@; ++w) wln[(size_t)w * n + tid] = lanes[w];
}
"""

_CUDA_HISTORY = r"""
// ---- phase H: history (Q1 mass_committed closed form, HistoryBatch.evaluate) --
__device__ void eval_history(int tid, int n, const u64* TAB, const int* TI, const i64* TL,
                             const u64* OUTW, const u8* OUTB, const u8* OUTC,
                             u8* OUTK, i64* OUTS)
{
    // phase inputs re-read from the derive write-back: cross-phase state flows
    // only through the OUT* buffers (frame/lanes words, common bytes, out bits)
    u64 lanes[@KW@];
    for (int w = 0; w < @KW@; ++w)
        lanes[w] = OUTW[(size_t)(2 * @W@ + 2 * @WT_W@ + w) * n + tid];
    u64 fx[@W@];
    for (int w = 0; w < @W@; ++w) fx[w] = OUTW[(size_t)w * n + tid];
    // ---- session init: sector / rhs / shift ------------------------------------
    u8 sector[@SECTOR_W@];
    for (int j = 0; j < @SECTOR_W@; ++j) {
        sector[j] = (u8)(TI[@SEC_BASE@ + j]
                         ^ csr_parity_off(TI + @SEC_IDX@, TI[@SEC_PTR@ + j], TI[@SEC_PTR@ + j + 1],
                                          lanes, @SCOL@));
    }
    u64 rhs_w[@RHS_WW@];
    for (int w = 0; w < @RHS_WW@; ++w) rhs_w[w] = 0ULL;
    for (int j = 0; j < @RHS_DIM@; ++j) {
        int b = (j < @SECTOR_W@ ? sector[j] : 0) ^ TI[@REF_OUT@ + j];
        if (b & 1) setb(rhs_w, j);
    }
    int zero_session = 0;
    for (int r = 0; r < @Z1_N@; ++r)
        if (csr_parity(TI + @Z1_IDX@, TI[@Z1_PTR@ + r], TI[@Z1_PTR@ + r + 1], rhs_w))
            zero_session = 1;
    u64 shift_w[@SHIFT_WW@];
    for (int w = 0; w < @SHIFT_WW@; ++w) shift_w[w] = 0ULL;
    for (int j = 0; j < @SHIFT_W@; ++j)
        if (csr_parity(TI + @S1_IDX@, TI[@S1_PTR@ + j], TI[@S1_PTR@ + j + 1], rhs_w))
            setb(shift_w, j);
    // ---- linear / base ----------------------------------------------------------
    int lin[@Q_DIM@];
    for (int j = 0; j < @Q_DIM@; ++j)
        lin[j] = (TI[@PULL@ + j]
                  + 2 * csr_parity(TI + @SS_IDX@, TI[@SS_PTR@ + j], TI[@SS_PTR@ + j + 1],
                                   shift_w)) & 3;
    u64 base_w[@BASE_W@];
    for (int w = 0; w < @BASE_W@; ++w) base_w[w] = 0ULL;
    for (int j = 0; j < @KEEP_N@; ++j) {
        int b = TI[@BASE_INIT@ + j]
                ^ csr_parity(TI + @BROW_IDX@, TI[@BROW_PTR@ + j], TI[@BROW_PTR@ + j + 1], shift_w)
                ^ csr_parity(TI + @KROW_IDX@, TI[@KROW_PTR@ + j], TI[@KROW_PTR@ + j + 1], fx);
        if (b & 1) base_w[j >> 6] |= (1ULL << (j & 63));
    }
    // ---- magic loop (bra/ket coefficients + telescoped constants) ----------------
    u8 vb[@MAGIC@], vk[@MAGIC@], vbu[@MAGIC@], vku[@MAGIC@];
    int const_ = TI[@CONST0@];
    int value_odd = 0;
    for (int j = 0; j < @MAGIC@; ++j) {
        int bb = TI[@BRA_OFF@ + j]
                 ^ csr_parity(TI + @BM_IDX@, TI[@BM_PTR@ + j], TI[@BM_PTR@ + j + 1], shift_w);
        int kb = TI[@KET_OFF@ + j]
                 ^ csr_parity(TI + @KM_IDX@, TI[@KM_PTR@ + j], TI[@KM_PTR@ + j + 1], shift_w);
        int re = TI[@REF_EXP@ + j];
        int bo = TI[@BRA_OFF@ + j], ko = TI[@KET_OFF@ + j];
        // v_bra = (-re * (sgn(bra_i) - sgn(bo))) % 8 ; v_ket likewise
        vb[j] = (u8)(((-re * ((bb ? -1 : 1) - (bo ? -1 : 1)))) & 7);
        vk[j] = (u8)(((re * ((kb ? -1 : 1) - (ko ? -1 : 1)))) & 7);
        const_ += re * (kb - ko - bb + bo);
        int delta = ((OUTC[(size_t)j * n + tid] & 7) - TI[@PLAN_MAGIC@ + j]) & 7;
        vbu[j] = (u8)(((-delta * (bb ? -1 : 1))) & 7);
        vku[j] = (u8)(((delta * (kb ? -1 : 1))) & 7);
        const_ += delta * (kb - bb);
        if ((vb[j] | vk[j] | vbu[j] | vku[j]) & 1) value_odd = 1;
    }
    // traced quadratic part: qvalue(shift, traced.linear, traced.upper)
    int part_lin = 0;
    for (int j = 0; j < @SHIFT_W@; ++j)
        if (bitw(shift_w, j)) part_lin += TI[@TL1@ + j] + 2 * TI[@TL2@ + j];
    part_lin &= 3;
    int part_quad = 0;
    for (int j = 0; j < @SHIFT_W@; ++j) {
        int vm = csr_parity(TI + @TU_IDX@, TI[@TU_PTR@ + j], TI[@TU_PTR@ + j + 1], shift_w);
        if (vm & bitw(shift_w, j)) part_quad ^= 1;
    }
    const_ = (const_ + 2 * ((part_lin + 2 * part_quad) & 3)) & 7;
    // ---- phase rows (c_init/c_upd) + net upper mutation ---------------------------
    u64 net_mut[@Q_DIM@ * @WU@];
    for (int t = 0; t < @Q_DIM@ * @WU@; ++t) net_mut[t] = 0ULL;
    int ladd[@Q_DIM@];
    for (int j = 0; j < @Q_DIM@; ++j) ladd[j] = 0;
    for (int r = 0; r < @N_ROWS@; ++r) {
        int j = TI[@ROW_META@ + 3 * r];
        int side = TI[@ROW_META@ + 3 * r + 1];
        int shared = TI[@ROW_META@ + 3 * r + 2];
        int cb0 = (vb[j] >> 1) & 3, cb1 = (vbu[j] >> 1) & 3;
        int ck0 = (vk[j] >> 1) & 3, ck1 = (vku[j] >> 1) & 3;
        int c_init, c_upd;
        if (side == 0) {
            if (shared) { c_init = (cb0 + ck0) & 3; c_upd = (cb1 + ck1) & 3; }
            else { c_init = cb0; c_upd = cb1; }
        } else { c_init = ck0; c_upd = ck1; }
        int c_all = (c_init + c_upd) & 3;
        if (c_all) {
            for (int t = TI[@PR_PTR@ + r]; t < TI[@PR_PTR@ + r + 1]; ++t)
                ladd[TI[@PR_IDX@ + t]] += c_all;
        }
        if ((c_init & 1) ^ (c_upd & 1)) {
            const u64* mrow = TAB + @MUT@ + (size_t)r * @Q_DIM@ * @WU@;
            for (int t = 0; t < @Q_DIM@ * @WU@; ++t) net_mut[t] ^= mrow[t];
        }
    }
    for (int j = 0; j < @Q_DIM@; ++j) lin[j] = (lin[j] + ladd[j]) & 3;
    int upper_eq = 1;
    for (int t = 0; t < @Q_DIM@ * @WU@; ++t) if (net_mut[t]) { upper_eq = 0; break; }
    int parity_ok = 1;
    for (int j = 0; j < @Q_DIM@; ++j)
        if ((lin[j] & 1) != (TI[@EL_PAR@ + j] & 1)) { parity_ok = 0; break; }
    // ---- classification ------------------------------------------------------------
    int contradictions = 0;
    for (int i = 0; i < @CONTRA_N@; ++i) contradictions += OUTB[(size_t)(@CONTRA_START@ + i) * n + tid] & 1;
    int hard_zero = zero_session || (contradictions != 0);
    int match_ok = upper_eq && parity_ok && !value_odd;
    u8* okp = OUTK + (size_t)12 * n + tid;
    if (hard_zero) {
        put_scalar(OUTS, 12, tid, n, 0, 0, 0, 0, 0);
        *okp = 1;
        return;
    }
    if (!match_ok) { *okp = 0; return; }  // CPU lane: matches() rebuild
    // ---- elimination replay ----------------------------------------------------------
    StepM m = mk_machine(TI, TAB, @EL_H@, @EL_P@, @EL_ODD@, @EL_IDXP@, @EL_IDX@,
                         @EL_SJ@, @EL_NJ@, @EL_KEEP@, @EL_COL@,
                         @EL_NSTEPS@, @EL_DIM@, @EL_NKEEP@, @EL_BW@);
    i64 power = TL[@RPOWER@];
    int phase = const_;
    int zero = 0;
    int lkeep[@EL_NKEEP@];
    steps_eval(m, lin, power, phase, base_w, zero, lkeep);
    // ---- boundary stage --------------------------------------------------------------
    u64 rhs2_w[@HB_EV_W@];
    for (int w = 0; w < @HB_EV_W@; ++w) rhs2_w[w] = 0ULL;
    for (int e = 0; e < @HB_EV@; ++e) {
        int b = (OUTB[(size_t)(@OUTC_START@ + e) * n + tid] & 1)
                ^ csr_parity(TI + @HBEV_IDX@, TI[@HBEV_PTR@ + e], TI[@HBEV_PTR@ + e + 1], base_w);
        if (b & 1) setb(rhs2_w, e);
    }
    int inconsistent = 0;
    for (int r = 0; r < @Z2_N@; ++r)
        if (csr_parity(TI + @Z2_IDX@, TI[@Z2_PTR@ + r], TI[@Z2_PTR@ + r + 1], rhs2_w))
            inconsistent = 1;
    u64 shift2_w[@SHIFT2_WW@];
    for (int w = 0; w < @SHIFT2_WW@; ++w) shift2_w[w] = 0ULL;
    for (int j = 0; j < @SHIFT2_W@; ++j)
        if (csr_parity(TI + @S2_IDX@, TI[@S2_PTR@ + j], TI[@S2_PTR@ + j + 1], rhs2_w))
            setb(shift2_w, j);
    int a_lin = 0;
    for (int j = 0; j < @N_COLS@; ++j) {
        int s = (j < @SHIFT2_W@) ? bitw(shift2_w, j) : 0;
        if (s && j < @EL_NKEEP@) a_lin += (lkeep[j] & 1) + 2 * ((lkeep[j] >> 1) & 1);
    }
    a_lin &= 3;
    int a_quad = 0;
    for (int j = 0; j < @KU_R@; ++j) {
        int vm = csr_parity(TI + @KU_IDX@, TI[@KU_PTR@ + j], TI[@KU_PTR@ + j + 1], shift2_w);
        int s = (j < @N_COLS@ && j < @SHIFT2_W@) ? bitw(shift2_w, j) : 0;
        if (vm & s) a_quad ^= 1;
    }
    int q_const = (a_lin + 2 * a_quad) & 3;
    int phase2 = ((phase & 7) + 2 * q_const) & 7;
    if (zero || inconsistent) {
        put_scalar(OUTS, 12, tid, n, 0, 0, 0, 0, 0);
        *okp = 1;
        return;
    }
    i64 out5[5];
    omega_val(phase2, power, (@HCOEFF@ >= 0) ? (TL + @HCOEFF@) : nullptr, out5);
    put_scalar(OUTS, 12, tid, n, out5[0], out5[1], out5[2], out5[3], out5[4]);
    *okp = 1;
}
"""

_CUDA_STAGE_DECL = r"""@STAGES@"""

_CUDA_STAGE = r"""
    // ---- absorb stage @SI@ (dim @DIM@): transport gate + step replay ---------------
    {
        StepM m@SI@ = mk_machine(TI, TAB, @H@, @PP@, @ODD@, @IDXP@, @IDX@,
                                 @SJ@, @NJ@, @KEEP@, -1, @NSTEPS@, @SDIM@, @NKEEP@, 0);
        int ql@SI@[@DIM1@];
        for (int j = 0; j < @DIM@; ++j) ql@SI@[j] = (TI[@QLIN@ + j] + lin[j] - TI[@CLIN@ + j]) & 3;
        for (int j = 0; j < @DIM@; ++j) {
            if ((ql@SI@[j] & 1) != (TI[@QLIN@ + j] & 1)) stage_ok = 0;
            for (int w = 0; w < @WC@; ++w) {
                u64 q = upper[(size_t)j * @WC@ + w] ^ TAB[@QUP@ + (size_t)j * @WC@ + w]
                        ^ TAB[@CUP@ + (size_t)j * @WC@ + w];
                if (q != TAB[@QUP@ + (size_t)j * @WC@ + w]) stage_ok = 0;
            }
        }
        i64 sp@SI@ = power;
        int sph@SI@ = constant;
        int sz@SI@ = 0;
        int l@SI@[@NKEEP1@];
        steps_eval(m@SI@, ql@SI@, sp@SI@, sph@SI@, nullptr, sz@SI@, l@SI@);
        stage_zero |= sz@SI@;
        power = sp@SI@;
        constant = sph@SI@;
        for (int j = 0; j < @NKEEP@; ++j) lin[j] = l@SI@[j];
        for (int j = 0; j < @NKEEP@; ++j)
            for (int w = 0; w < @WC@; ++w)
                upper[(size_t)j * @WC@ + w] = TAB[@STUP@ + (size_t)j * @WC@ + w];
    }
"""

_CUDA_NET = r"""
// ---- phase N: one query network @TAG@ (@KIND@ path) ------------------------------
__device__ void eval_net_@TAG@(int tid, int n, const u64* TAB, const int* TI, const i64* TL,
                               const u64* OUTW, const u8* OUTC, const u8* OUTB,
                               u8* OUTK, i64* OUTS)
{
    // frame copy-in from the derive write-back (fidelity reads the target
    // frame rows; every other network reads the protocol frame rows)
    u64 fx[@FRAME_W@], fz[@FRAME_W@];
    #pragma unroll
    for (int w = 0; w < @FRAME_W@; ++w) {
        fx[w] = OUTW[(size_t)(@FRAME_OFF@ + w) * n + tid];
        fz[w] = OUTW[(size_t)(@FRAME_OFF@ + @FRAME_W@ + w) * n + tid];
    }
    // ---- rhs / consistency / shift ------------------------------------------------
    u64 rhs_w[@EV_W@];
    for (int w = 0; w < @EV_W@; ++w) rhs_w[w] = 0ULL;
    for (int a = 0; a < @N_EV@; ++a) {
        int b = (TI[@REF_OUT@ + a] ^ (@OUTCOME_EXPR@))
                ^ csr_parity(TI + @EV_IDX@, TI[@EV_PTR@ + a], TI[@EV_PTR@ + a + 1], fx);
        if (b & 1) setb(rhs_w, a);
    }
    int consistent = 1;
    for (int r = 0; r < @Z_N@; ++r)
        if (csr_parity(TI + @Z_IDX@, TI[@Z_PTR@ + r], TI[@Z_PTR@ + r + 1], rhs_w))
            consistent = 0;
    u64 shift_w[@N_W@];
    for (int w = 0; w < @N_W@; ++w) shift_w[w] = 0ULL;
    for (int j = 0; j < @N@; ++j)
        if (csr_parity(TI + @S_IDX@, TI[@S_PTR@ + j], TI[@S_PTR@ + j + 1], rhs_w))
            setb(shift_w, j);
    // ---- reduce -------------------------------------------------------------------
    int lin[@NR@];
    for (int j = 0; j < @NR@; ++j) {
        int base = (@LIN_INIT_BASE@);
        lin[j] = (base + 2 * csr_parity(TI + @EP_IDX@, TI[@EP_PTR@ + j], TI[@EP_PTR@ + j + 1],
                                        shift_w)) & 3;
    }
    u64 upper[@NR@ * @WR@];
    for (int j = 0; j < @NR@; ++j)
        for (int w = 0; w < @WR@; ++w)
            upper[(size_t)j * @WR@ + w] = TAB[@UP_INIT@ + (size_t)j * @WR@ + w];
    int lin_sum = 0;
    for (int j = 0; j < @N@; ++j)
        if (bitw(shift_w, j)) lin_sum += TI[@TRLIN@ + j];
    int qv = 0;
    for (int t = 0; t < @QVN@; ++t)
        qv += bitw(shift_w, TI[@QVJU@ + t]) & bitw(shift_w, TI[@QVKU@ + t]);
    int px = 0;
    for (int t = 0; t < @SPECXN@; ++t) px ^= bitw(fz, TI[@SPECX@ + t]);
    int pz = 0;
    for (int t = 0; t < @SPECZN@; ++t) pz ^= bitw(fx, TI[@SPECZ@ + t]);
    int constant = (@RCONST@ + @PHCONST@ + 2 * lin_sum + 4 * (qv & 1) + 4 * (px ^ pz)) & 7;
    i64 power = TL[@RPOWER@];
    // ---- magic loop ------------------------------------------------------------------
    u8 bra_v[@MAGIC@], ket_v[@MAGIC@];
    int const_extra = 0;
    for (int j = 0; j < @MAGIC@; ++j) {
        int actual;
        if (@USE_COMMON@) {
            actual = OUTC[(size_t)j * n + tid] & 7;
        } else {
            int xb = bitw(fx, @PHYS@ + j), zb = bitw(fz, @PHYS@ + j);
            actual = ((xb ? -TI[@PLAN_MAGIC@ + j] : TI[@PLAN_MAGIC@ + j]) + 4 * zb) & 7;
        }
        int reference = TI[@REF_EXP@ + j];
        int before_bra = TI[@BRA_OFF@ + j], before_ket = TI[@KET_OFF@ + j];
        int after_bra = before_bra
                        ^ csr_parity(TI + @BM_IDX@, TI[@BM_PTR@ + j], TI[@BM_PTR@ + j + 1], shift_w);
        int after_ket = before_ket
                        ^ csr_parity(TI + @KM_IDX@, TI[@KM_PTR@ + j], TI[@KM_PTR@ + j + 1], shift_w);
        int sab = actual * (after_bra ? -1 : 1);
        int sak = actual * (after_ket ? -1 : 1);
        int bra = (-(sab - reference * (before_bra ? -1 : 1))) & 7;
        int ket = (sak - reference * (before_ket ? -1 : 1)) & 7;
        const_extra += -(actual * after_bra - reference * before_bra)
                       + (actual * after_ket - reference * before_ket);
        if (TI[@MERGED@ + j]) { bra_v[j] = (u8)((bra + ket) & 7); ket_v[j] = 0; }
        else { bra_v[j] = (u8)bra; ket_v[j] = (u8)ket; }
    }
    constant = (constant + const_extra) & 7;
    // ---- phase_add_even increments ------------------------------------------------------
    for (int e = 0; e < @INC_N@; ++e) {
        int j = TI[@INC_OWNER@ + 2 * e];
        int which = TI[@INC_OWNER@ + 2 * e + 1];
        int c = which ? ket_v[j] : bra_v[j];
        int c4 = (c & 7) >> 1;
        for (int t = TI[@INC_PTR@ + e]; t < TI[@INC_PTR@ + e + 1]; ++t) {
            int q = TI[@INC_IDX@ + t];
            lin[q] = (lin[q] + c4) & 3;
            if (c4 & 1) {
                const u64* ab = TAB + @INC_ABOVE@ + (size_t)t * @WR@;
                for (int w = 0; w < @WR@; ++w) upper[(size_t)q * @WR@ + w] ^= ab[w];
            }
        }
    }
    // ---- staged absorb (moment path) ----------------------------------------------------
    int stage_ok = 1;
    int stage_zero = 0;
@STAGE_DECL@
@STAGE_SRC@
    // ---- phase_states gates + transport (dim @DIM@) --------------------------------------
    int upper_eq = 1, even = 1;
    for (int j = 0; j < @DIM@; ++j) {
        for (int w = 0; w < @WC@; ++w)
            if (upper[(size_t)j * @WC@ + w] != TAB[@QUP@ + (size_t)j * @WC@ + w]) upper_eq = 0;
        int delta = (lin[j] - TI[@QLIN@ + j]) & 3;
        if (delta & 1) even = 0;
    }
    int plin[@DIM1@];
    for (int j = 0; j < @DIM@; ++j) plin[j] = TI[@PULLED@ + j];
    for (int r = 0; r < @CH_N@; ++r) {
        int acc = 0;
        for (int t = TI[@CH_PTR@ + r]; t < TI[@CH_PTR@ + r + 1]; ++t) {
            int j = TI[@CH_IDX@ + t];
            int delta = (lin[j] - TI[@QLIN@ + j]) & 3;
            if (delta == 2) acc ^= 1;
        }
        if (acc && r < @DIM@) plin[r] = (plin[r] + 2) & 3;
    }
    int matches = 1;
    for (int j = 0; j < @DIM@; ++j)
        if ((plin[j] & 1) != (TI[@ST_PAR@ + j] & 1)) matches = 0;
    int ok = (@PRE_GATES@) && upper_eq && even && matches;
    for (int j = 0; j < @DIM@; ++j)
        if (!TI[@COUPLED@ + j] && TI[@COLEMPTY@ + j] && plin[j] == 2) ok = 0;
    // ---- contraction steps + boundary Gaussian (empty rows) -------------------------------
    StepM m = mk_machine(TI, TAB, @ST_H@, @ST_P@, @ST_ODD@, @ST_IDXP@, @ST_IDX@,
                         @ST_SJ@, @ST_NJ@, @ST_KEEP@, -1, @ST_NSTEPS@, @ST_DIM@, @ST_NKEEP@, 0);
    int l2[@ST_DIM1@];
    for (int j = 0; j < @ST_DIM@; ++j) l2[j] = plin[j];
    int zero1 = 0;
    int lkeep[@ST_NKEEP1@];
    steps_eval(m, l2, power, constant, nullptr, zero1, lkeep);
    // gauss schedule: compiled for the reference term; verified at build to have
    // zero steps (matches is vacuous, evaluate is the identity)
    int resolved_zero = (!consistent) || (ok && zero1) || (@STAGE_ZERO_TERM@);
    u8* okp = OUTK + (size_t)@Q@ * n + tid;
    if (resolved_zero) {
        put_scalar(OUTS, @Q@, tid, n, 0, 0, 0, 0, 0);
        *okp = 1;
        return;
    }
    if (!ok) { *okp = 0; return; }  // CPU lane
    i64 out5[5];
    omega_val(constant & 7, power, (@ENTRY_COEFF@ >= 0) ? (TL + @ENTRY_COEFF@) : nullptr, out5);
    put_scalar(OUTS, @Q@, tid, n, out5[0], out5[1], out5[2], out5[3], out5[4]);
    *okp = 1;
}
"""

_CUDA_ENTRY = r"""
// ---- one launch per batch: one thread per shot, all three phases serial ------
extern "C" __global__ void __launch_bounds__(@BLOCK@)
bc_eval_@BATCH@(const u64* TAB, const int* TI, const i64* TL,
                const u64* IN, const int* INI,
                unsigned char* OUTB, u64* OUTW, unsigned char* OUTC,
                i64* OUTS, unsigned char* OUTK, int n)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    eval_derive(tid, n, TAB, TI, TL, IN, INI, OUTB, OUTW, OUTC);
@NETS@
}
"""
