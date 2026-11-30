# KERNEL_INTERFACE — pybind interface of the two native extensions

This document is the authoritative interface of the two native extensions whose
sources are in `kernels/`. It lists every Python binding they define.

| extension (`ce.load(name=…)`) | source files |
|---|---|
| `relay_sched_native` | `kernels/relay_sched/{kernel.cu,bind.cpp}` |
| `ge_micro_native` | `kernels/ge_micro/{kernel.cu,bind.cpp}` |

## Common conventions

- **Tensor arguments**: unless noted otherwise, must be CUDA tensors and contiguous
  (checked by `RS_CHK_CUDA`).
- **Shape notation**: S = shot slots, E = edges, N = bits, C = checks.
- **`stream`**: an int64 `cudaStream_t` handle; 0 means the legacy default stream.
- **`A_mirror_ptr`**: raw pointer of pinned int32 host memory (UVA).
- **Errors**: return values are `None` everywhere except `gph_end` and
  `gph_instantiate`, which return int64 handles. A non-zero launcher code always
  raises `RuntimeError` (TORCH_CHECK); there is no silent fallback.
- **Message buffers `mu`/`nu`**: always `float32 (S,E)`; the int8 message arm has no
  compiled instance (its only remaining text is the uninstantiated `MSG_FP == 0` path of
  the `rs_init_kernel` / `rs_msg_put` templates in `kernel.cu`, checked by
  `tests/test_init_kernel_static.py`).
- **Selection parameters**: parameters marked "only X" below keep their positions in
  the signature, but only the listed value has a compiled kernel instance. Passing
  another value fails the bind-layer TORCH_CHECK and the launcher returns
  `RS_ERR_SHAPE (-2)` — two lines of defence.

## relay_sched_native

Python signatures in `py::arg` order. `= default` marks a default value; everything
else is required.

```text
rs_init(mu, M, best_eh, best_w, leg, it, n_it, nconv, legs_run, iters_run,
        mism, active, act, A_dev, A_mirror_ptr: int, lam, ebit,
        pre_iter: int, stream: int = 0, leg_reset: Tensor = Tensor()) -> None
    mu f32 (S,E); M/best_eh f32 (S,N); best_w f32 (S,);
    leg/it/n_it/nconv/legs_run/iters_run/mism i32 (S,); active u8 (S,);
    act i32 (S,); A_dev i32 (1,); lam f32 (N,); ebit i32 (E,);
    leg_reset empty -> nullptr, else i32 (S,)

rs_check(mu, nu, cedge, deg, syn, act, A_dev, ms: float, MAXDEG_C: int,
         grid_blocks: int, warps_per_block: int, stream: int = 0) -> None
    mu/nu f32 (S,E); cedge i32 (C,MAXDEG_C); deg i32 (C,); syn u8 (S,C)

rs_var_csr(mu, nu, M, lam, gamma_all, bptr, bedges, leg, act, A_dev,
           fma_mode: int, splitk: int, grid_blocks: int,
           threads_per_block: int, stream: int, vstg: int) -> None
    fma_mode only 3; splitk only 1; vstg only 1 (VCAP 16) or 2 (VCAP 32)
    stream and vstg have no default
    gamma_all f32 (n_legs,N); bptr i32 (N+1,); bedges i32 (E,); leg i32 (S,)

rs_fused_cc(mu, nu, cedge, cbit, deg, syn, M, mism, act, A_dev, ms: float,
            MAXDEG_C: int, grid_blocks: int, warps_per_block: int,
            stream: int = 0, blockred: int = 0) -> None
    blockred only 0; cbit i32 (C,MAXDEG_C); M f32 (S,N); mism i32 (S,)

rs_capture(M, wllr, best_eh, best_w, w_dbg, mism, active, wtree: int,
           act, A_dev, use_act: int, grid_blocks: int,
           stream: int = 0) -> None                         # single overload
    wtree only 0; use_act only 1; grid_blocks >= 1; w_dbg empty or f32 (S,)

rs_control(leg, it, n_it, nconv, legs_run, iters_run, mism, active, act,
           A_dev, A_mirror_ptr: int, hist, iter_dev, n_legs: int,
           pre_iter: int, set_max_iter: int, stop_nconv: int, iter_idx: int,
           stream: int = 0, leg_reset: Tensor = Tensor()) -> None   # single overload
    S <= 1024; hist empty or i32; iter_dev empty or i32 (1,)

rs_leg_reset(mu, nu, lam, ebit, cedge, deg, syn, leg_reset, act, A_dev,
             ms: float, MAXDEG_C: int, grid_blocks: int,
             warps_per_block: int, stream: int = 0) -> None
    mu/nu f32 (S,E); leg_reset i32 (S,)

rs_capture_ctrl(M, wllr, best_eh, best_w, w_dbg, mism, active, act, A_dev,
                grid_blocks: int, leg, it, n_it, nconv, legs_run, iters_run,
                A_mirror_ptr: int, hist, iter_dev, n_legs: int, pre_iter: int,
                set_max_iter: int, stop_nconv: int, iter_idx: int, ctr,
                wtree: int, stream: int = 0,
                leg_reset: Tensor = Tensor()) -> None
    wtree only 0; ctr i32 (1,)

gph_begin(stream: int) -> None
gph_end(stream: int) -> int                  # cudaGraph_t handle
gph_instantiate(graph: int) -> int           # cudaGraphExec_t handle
gph_launch(exec: int, stream: int) -> None
gph_destroy(graph: int, exec: int) -> None
```

### Scope of the relay_sched_native bindings

- Messages are fp32 only: no binding takes a `msg_fp` argument, and the mu/nu dtype
  checks require `kFloat32`.
- The var segment is bound only as `rs_var_csr`; the conv segment runs only inside
  `rs_fused_cc`. There is no non-CSR var binding and no standalone conv binding.
- `rs_capture` and `rs_control` have one overload each (the signatures above).
- `rs_var_csr` has no default for `stream` and `vstg`: the unstaged kernel (`vstg = 0`)
  has no instance.
- Accepted selector values: `fma_mode` 3, `splitk` 1, `vstg` 1 or 2, `blockred` 0,
  `use_act` 1, `wtree` 0. Any other value fails the bind-layer TORCH_CHECK.

Argument counts must match the signatures above: an extra trailing integer argument
makes pybind raise `TypeError` (argument count), and an integer passed in the
`leg_reset: Tensor` position of `rs_init` also raises `TypeError`.

## ge_micro_native

```text
ge_elim_res_v10f(A, pi, used, piv_col, threads: int, grid_blocks: int) -> None
    A i64 (B,m,W) contiguous; pi i64 (B,n); used (B,m) CUDA contiguous
    (dtype unchecked; the caller passes .view(torch.int8) of a bool tensor);
    piv_col i64 (B,m)
    windows: m <= 512, W <= 159, n <= 10000 (TORCH_CHECK; the launcher returns -44
    for W > 159)
    threads a multiple of 32 in 32..1024; 0 <= grid_blocks <= B (0 means grid = B)
    stream: c10::cuda::getCurrentCUDAStream()
```

**Positional calls only**: `bind.cpp` defines `m.def("ge_elim_res_v10f", ...)`
without `py::arg`, so the parameter names above are documentation only; the Python
side cannot use keyword arguments (the call site in `osd/osd_gpu.py` is positional).

### Scope of the ge_micro_native bindings

`ge_elim_res_v10f` is the only binding, and it is the only GE call of the production
path. The extension reads no environment variable. There is no fallback for W > 159:
out-of-range shapes raise.

## extern "C" launcher ABI (between bind.cpp and kernel.cu, internal)

| launcher | notes |
|---|---|
| `launch_rs_init(…, cudaStream_t stream, const void *leg_reset)` | fp32 messages (no `msg_fp` parameter) |
| `launch_rs_leg_reset(…, cudaStream_t stream)` | fp32 messages |
| `launch_rs_check(…, cudaStream_t stream)` | fp32 messages |
| `launch_rs_var_csr(…, cudaStream_t stream, int vstg)` | fp32 messages; launches only `rs_var_step_csr_vstg<3,1,16>` (vstg 1) or `<3,1,32>` (vstg 2); other values return -2 |
| `launch_rs_fused_cc(…, cudaStream_t stream, int blockred)` | fp32 messages; blockred != 0 returns -2 |
| `launch_rs_capture` | launches only `rs_capture_act<0>`; use_act != 1 or wtree != 0 returns -2 |
| `launch_rs_capture_ctrl` | launches only `rs_capture_ctrl<0>`; wtree != 0 returns -2 |
| `launch_rs_control`, `launch_rs_gph_*` | |
| `launch_ge_elim_res_v10f_on` | |

The `extern "C"` declarations in each `bind.cpp` must match the definitions in the
corresponding `kernel.cu` parameter for parameter; C linkage does not check the types.
