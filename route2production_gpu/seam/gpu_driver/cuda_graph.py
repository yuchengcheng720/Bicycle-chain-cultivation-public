# -*- coding: utf-8 -*-
"""CUDA Graph replay: a fixed launch sequence captured once, replayed per chunk (removes the per-launch WDDM overhead).

The structural
basis for bitwise-unchanged semantics (not a hope, a structural guarantee):

1. **The graph body = exactly the same kernel as the per-launch path**: same module, same CUfunction,
   same parameter-slot layout; the mutable scalars (n / gid0 / seed / fid_shift) are updated in place
   before each replay via ``cuGraphExecKernelNodeSetParams`` -- the parameter slots (ctypes objects)
   keep their addresses across replays, so the update only changes values;
2. **Replay issues ``cuGraphLaunch`` on the legacy default stream**: the same stream as the per-launch
   path; the in-graph node order = the stream order at capture time, so the GPU sees the same
   operation sequence node by node ⇒ every buffer's final value is bitwise identical;
3. **Capacity-templated batches**: the grid takes the smallest BATCH_INSTANCES ≥ n (the same
   selection expression as the per-launch path); when n < capacity the extra threads early-exit at
   the kernel head on ``tid >= n`` and write no memory (pass1's OUT_ACT is the sole partially-written
   buffer -- a memset node zeroes it ahead of each replay, matching the ``torch.zeros`` semantics of the per-launch path);
4. **In-graph copies are fixed-length only**: the capacity-padded H2D inputs (pinned static
   staging; the padding tail is never read by an active lane) and the fixed-length D2H (settle's
   23×3 doubles + 1 flag byte). The variable-length D2H (the query engine's 5 outputs) stays outside
   the graph, reading precise slices via ``.cpu()`` as the per-launch path always did;
5. **Failures raise**: a failure at any capture / instantiate /
   update step raises ``GraphError`` and the caller re-raises as-is -- no permanent fallback to
   per-launch. The graph path is on by default (config.driver.CUDA_GRAPHS); the resource toggle
   ``R2P_NO_CUDA_GRAPHS=1`` selects the per-launch path at run time for the PASS1 kernel and the
   EVAL engine, which by points 1-4 gives bitwise-identical results. The only retained per-launch branch is ``GraphBounce`` (a single call exceeding the graph capacity / pointer binding -- a data-dependent normal path).

Known boundary (callers must honor it): device tensors returned by the graph path are slices of
cross-replay resident static buffers (e.g. OUTS) and must be fully consumed before the next
same-capacity replay -- the bench_twopass_fullgpu PASS1→EVAL→Settle ordering satisfies this constraint.
"""
from __future__ import annotations

import ctypes
import functools
import threading


class GraphError(RuntimeError):
    """Capture/instantiate/update failure — caller re-raises."""


class GraphBounce(Exception):
    """A single call exceeding the graph capacity bound (e.g. ini over cap): per-launch this time; the graph path stays on."""


# CUgraphNodeType: KERNEL = 0x00, MEMCPY = 0x01, MEMSET = 0x02, ...
_NODE_KERNEL = 0
# CUstreamCaptureMode: GLOBAL = 0, THREAD_LOCAL = 1, RELAXED = 2
_CAPTURE_THREAD_LOCAL = 1

# ---- capture-lifecycle guardrails (zero semantic change) ---------------------- #
# Measured behavior (CUDA 12.1, one device):
#   (a) two threads capturing in the same window always invalidate each other -- for every
#      ("operation failed due to a previous error during capture" /
#      "operation not permitted when stream is capturing");
#   (b) another thread's cudaDeviceSynchronize inside the capture window returns 900 and poisons the in-flight capture;
#   (c) another thread's cudaStreamSynchronize / cudaEventSynchronize is legal and does not poison;
#   (d) another thread's ordinary launches onto the legacy stream are legal and do not poison.
# Hence: every capture window (GraphSeq and torch.cuda.graph alike) exclusively takes this lock;
# every device-level sync that could overlap a capture window goes through device_sync() (same lock;
# the RLock allows same-thread re-entry). The lock only serializes the "window" and never changes what is recorded inside it ⇒ the graph body and its replays stay bitwise unchanged.
_CAPTURE_LOCK = threading.RLock()


def capture_locked(fn):
    """Decorator form (zero indentation changes): the decorated function runs entirely inside the capture-exclusive window."""
    @functools.wraps(fn)
    def _wrapped(*args, **kwargs):
        with _CAPTURE_LOCK:
            return fn(*args, **kwargs)
    return _wrapped


def device_sync() -> None:
    """Device-level sync, but mutually exclusive with capture windows (another thread's device

    sync poisons in-flight captures). Semantics = ``torch.cuda.synchronize()`` (still device-level,
    still same order, still full); the only difference: if another thread is capturing, this call waits for that window to close before synchronizing."""
    import torch

    with _CAPTURE_LOCK:
        torch.cuda.synchronize()


class _KernelParams(ctypes.Structure):
    """CUDA_KERNEL_NODE_PARAMS: func sits in the first field (driver header layout; verified on
    CUDA 13.04 against the raw bytes of cuGraphKernelNodeGetParams: func@0 / grid@8 /
    block@20 / shmem@32+pad / kernelParams@40 / extra@48, 56 bytes total)."""

    _fields_ = [
        ("func", ctypes.c_void_p),
        ("gridDimX", ctypes.c_uint), ("gridDimY", ctypes.c_uint),
        ("gridDimZ", ctypes.c_uint), ("blockDimX", ctypes.c_uint),
        ("blockDimY", ctypes.c_uint), ("blockDimZ", ctypes.c_uint),
        ("sharedMemBytes", ctypes.c_uint),
        ("kernelParams", ctypes.POINTER(ctypes.c_void_p)),
        ("extra", ctypes.c_void_p),
    ]


class Launch:
    """Static description of one kernel launch (fn/grid/block/parameter slots).

    The parameter slots = the same ctypes object list as ``_Channel.launch`` (c_void_p pointers +
    c_uint64/c_int scalars); object addresses never change across replays and ``set`` only changes
    values, so the kernelParams pointer array built at capture is reused as-is by SetParams."""

    __slots__ = ("fn", "grid", "block", "args", "params", "_kptr")

    def __init__(self, fn, grid: int, block: int, args: list):
        self.fn = fn
        self.grid = grid
        self.block = block
        self.args = args
        self._kptr = (ctypes.c_void_p * len(args))(
            *[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args])
        self.params = _KernelParams(
            ctypes.c_void_p(fn.value), grid, 1, 1, block, 1, 1, 0,
            self._kptr, None)

    def set(self, idx: int, value) -> None:
        self.args[idx].value = value


class GraphSeq:
    """Captured body of one fixed launch sequence (single-threaded use; one per capacity, resident in the torch subprocess)."""

    _cap_stream = None  # module-level shared capture stream (capture only; replays go to the legacy default stream)
    _tls = threading.local()   # per-thread current-context binding state

    def __init__(self, name: str):
        from .nvrtc_engine import _Channel

        self.name = name
        self.ch = _Channel.get()
        self.exec_ = None
        self.launches: list[Launch] = []
        self._nodes: list = []
        self._graph = None

    # ------------------------------------------------------------------ capture
    @capture_locked                      # capture-exclusive window (see the module header)
    def capture(self, launches: list, pre=None, post=None) -> "GraphSeq":
        """Capture one launch sequence.

        launches: a list of ``Launch`` (capture order = stream order); the kernel-node count in the
        graph must equal it (memcpy/memset nodes are unconstrained).
        pre/post: callbacks executed inside the capture window, taking the capture stream handle
        (c_void_p). torch copies (``pinned.copy_(dev, non_blocking=True)``) record as memcpy nodes;
        zeroing uses ``cuMemsetD8Async`` (a memset node) -- **never ``zero_()``** (it records a
        torch fill kernel node and breaks the kernel-node↔launch one-to-one correspondence).
        No allocation or synchronization inside the window (the caller pre-creates all static buffers)."""
        import torch

        cu = self.ch.cu
        if GraphSeq._cap_stream is None:
            GraphSeq._cap_stream = torch.cuda.Stream()
        st = GraphSeq._cap_stream
        torch.cuda.synchronize()
        g = ctypes.c_void_p()
        with torch.cuda.stream(st):
            sh = ctypes.c_void_p(st.cuda_stream)
            rc = cu.cuStreamBeginCapture(sh, ctypes.c_int(_CAPTURE_THREAD_LOCAL))
            if rc != 0:
                raise GraphError(f"{self.name}: cuStreamBeginCapture rc={rc}")
            try:
                if pre is not None:
                    pre(sh)
                for L in launches:
                    self.ch.launch(L.fn, L.grid, L.block, L.args,
                                   stream=st.cuda_stream)  # int handle; launch wraps it in c_void_p uniformly
                if post is not None:
                    post(sh)
            except Exception:
                # an aborted capture must EndCapture to restore the stream state (product discarded)
                try:
                    dead = ctypes.c_void_p()
                    cu.cuStreamEndCapture(sh, ctypes.byref(dead))
                except Exception:  # noqa: BLE001
                    pass
                raise
            rc = cu.cuStreamEndCapture(sh, ctypes.byref(g))
        if rc != 0 or not g.value:
            raise GraphError(f"{self.name}: cuStreamEndCapture rc={rc}")
        ex = ctypes.c_void_p()
        # On the dev driver (CUDA 13.04, nvcuda.dll) a direct ctypes cuGraphInstantiate
        # access-violates inside the driver; cuGraphInstantiateWithFlags (CUDA 11.4+, same
        # 3-arg shape) returned rc=0 in live probing -- use the latter.
        rc = cu.cuGraphInstantiateWithFlags(ctypes.byref(ex), g, ctypes.c_ulonglong(0))
        if rc != 0 or not ex.value:
            raise GraphError(f"{self.name}: cuGraphInstantiateWithFlags rc={rc}")
        # kernel nodes are checked one-by-one against launches in topological order (double check:
        # func pointer + position; a single-stream linear chain's topological order = capture order)
        nnodes = ctypes.c_size_t()
        rc = cu.cuGraphGetNodes(g, None, ctypes.byref(nnodes))
        if rc != 0:
            raise GraphError(f"{self.name}: cuGraphGetNodes(count) rc={rc}")
        buf = (ctypes.c_void_p * nnodes.value)()
        rc = cu.cuGraphGetNodes(g, buf, ctypes.byref(nnodes))
        if rc != 0:
            raise GraphError(f"{self.name}: cuGraphGetNodes rc={rc}")
        nodes = []
        for i in range(nnodes.value):
            h = ctypes.c_void_p(buf[i])  # int handles must be explicitly wrapped in c_void_p to prevent 32-bit truncation
            t = ctypes.c_int()
            rc2 = cu.cuGraphNodeGetType(h, ctypes.byref(t))
            if rc2 != 0:
                raise GraphError(f"{self.name}: cuGraphNodeGetType rc={rc2}")
            if t.value == _NODE_KERNEL:
                pp = _KernelParams()
                rc3 = cu.cuGraphKernelNodeGetParams(h, ctypes.byref(pp))
                if rc3 != 0:
                    raise GraphError(f"{self.name}: cuGraphKernelNodeGetParams rc={rc3}")
                nodes.append((pp.func, h))
        if len(nodes) != len(launches) or any(
                nodes[i][0] != L.fn.value for i, L in enumerate(launches)):
            raise GraphError(
                f"{self.name}: kernel-node/launch mapping mismatch "
                f"({len(nodes)} nodes vs {len(launches)} launches)")
        self.launches = launches
        self._nodes = [h for _, h in nodes]  # c_void_p instances (used directly by SetParams)
        self.exec_ = ex
        self._graph = g
        return self

    def _ensure_context(self) -> None:
        """Bind the calling thread to the process's primary context (once per thread).

        The driver API's "current context" is per-thread TLS: _Channel.__init__ only calls
        cuCtxSetCurrent on the constructing (main) thread. On another thread (e.g. a worker that replays
        the PASS1 graph) the TLS is empty on first touch, and cuGraphExecKernelNodeSetParams/cuGraphLaunch
        return 201 (CUDA_ERROR_INVALID_CONTEXT; on Windows an in-driver access violation reading 0x0,
        surfaced by ctypes as OSError). This method reuses the
        same primary-context handle _Channel already retained (no new reference; bind once per thread; already-bound threads see zero state change).

        Neither torch.cuda.init() nor set_device(current_device())
        suffices to bind (the former only counts devices, the latter is short-circuited by torch's redundant check); cuCtxSetCurrent works exactly."""
        ctx = self.ch.ctx
        if getattr(GraphSeq._tls, "ctx", None) is ctx:
            return
        rc = self.ch.cu.cuCtxSetCurrent(ctx)
        if rc != 0:
            raise GraphError(f"{self.name}: cuCtxSetCurrent rc={rc}")
        GraphSeq._tls.ctx = ctx

    # ------------------------------------------------------------------ replay
    def replay(self, updates: dict | None = None) -> None:
        """Update the mutable scalars in place, then launch the whole graph on the legacy default stream.

        updates = {launch index: [(parameter index, new value), ...]}; unlisted launches
        keep their previous values (this pipeline's fixed input pointers never change across replays)."""
        cu = self.ch.cu
        self._ensure_context()      # a worker thread's first touch must bind the current context first
        if self.exec_ is None:
            raise GraphError(f"{self.name}: replay before capture")
        if updates:
            for li in sorted(updates):
                L = self.launches[li]
                for ai, v in updates[li]:
                    L.set(ai, v)
                rc = cu.cuGraphExecKernelNodeSetParams(
                    self.exec_, self._nodes[li], ctypes.byref(L.params))
                if rc != 0:
                    raise GraphError(f"{self.name}: SetParams(launch {li}) rc={rc}")
        rc = cu.cuGraphLaunch(self.exec_, None)  # legacy default stream: same stream as the per-launch path
        if rc != 0:
            raise GraphError(f"{self.name}: cuGraphLaunch rc={rc}")
