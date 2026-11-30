// Relay native scheduling -- host-side torch bindings.
// ONLY this file includes torch/extension.h; the
// extern "C" declarations match kernel.cu exactly. ASCII-only comments.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>   // cudaStream_t / cudaGraph*_t (ge_micro precedent)
#include <cstddef>

// Production subset of the relay_sched bindings (signatures:
// docs/KERNEL_INTERFACE.md):
//   - there is no msg_fp parameter; message buffers mu/nu must be float32;
//   - there are no rs_var (non-CSR var) or rs_conv (standalone conv)
//     bindings;
//   - selector parameters accept ONLY the production value, the only
//     instance compiled in kernel.cu: rs_var_csr fma_mode == 3, splitk == 1,
//     vstg in {1, 2} (vstg and the stream before it have no defaults);
//     rs_fused_cc blockred == 0; rs_capture use_act == 1; wtree == 0 in
//     rs_capture / rs_capture_ctrl.
//
// RS_GRAPHS: every launcher has a cudaStream_t parameter (0 = the
// legacy default stream); rs_capture takes (act, A_dev, use_act,
// grid_blocks) for the A-bucketed variant; rs_control takes iter_dev
// (device iteration counter for the graph path, empty -> hist[iter_idx]).
// RS_VSTG: rs_var_csr vstg selects the register-staged
// rs_var_step_csr_vstg instance (1 = VCAP 16, 2 = VCAP 32, host-selected by
// the A upper bound).
extern "C" int launch_rs_init(void *mu, void *M, void *best_eh, void *best_w,
                              void *leg, void *it, void *n_it, void *nconv,
                              void *legs_run, void *iters_run, void *mism,
                              void *active, void *act, void *A_dev,
                              void *A_mirror, const void *lam, const void *ebit,
                              int S, int E, int N, int pre_iter,
                              cudaStream_t stream,
                              const void *leg_reset);
extern "C" int launch_rs_leg_reset(
    void *mu, void *nu, const void *lam, const void *ebit,
    const void *cedge, const void *deg, const void *syn,
    const void *leg_reset, const void *act, const void *A_dev, float ms,
    int E, int C, int MAXDEG_C, int grid_blocks, int warps_per_block,
    cudaStream_t stream);
extern "C" int launch_rs_check(const void *mu, void *nu, const void *cedge,
                               const void *deg, const void *syn,
                               const void *act, const void *A_dev, float ms,
                               int E, int C, int MAXDEG_C,
                               int grid_blocks, int warps_per_block,
                               cudaStream_t stream);
extern "C" int launch_rs_var_csr(
    void *mu, const void *nu, void *M, const void *lam,
    const void *gamma_all, const void *bptr, const void *bedges,
    const void *leg, const void *act, const void *A_dev, int E, int N,
    int fma_mode, int splitk, int grid_blocks, int threads_per_block,
    cudaStream_t stream, int vstg);
extern "C" int launch_rs_fused_cc(
    const void *mu, void *nu, const void *cedge, const void *cbit,
    const void *deg, const void *syn, const void *M, void *mism,
    const void *act, const void *A_dev, float ms, int E, int N, int C,
    int MAXDEG_C, int grid_blocks, int warps_per_block,
    cudaStream_t stream, int blockred);
extern "C" int launch_rs_capture(const void *M, const void *wllr,
                                 void *best_eh, void *best_w, void *w_dbg,
                                 const void *mism, const void *active, int S,
                                 int N, int wtree, const void *act,
                                 const void *A_dev, int use_act,
                                 int grid_blocks, cudaStream_t stream);
extern "C" int launch_rs_control(void *leg, void *it, void *n_it, void *nconv,
                                 void *legs_run, void *iters_run, void *mism,
                                 void *active, void *act, void *A_dev,
                                 void *A_mirror, void *hist, void *iter_dev,
                                 int S, int n_legs, int pre_iter,
                                 int set_max_iter, int stop_nconv,
                                 int iter_idx, cudaStream_t stream,
                                 void *leg_reset);
// RS_CTRL_FOLD: merged capture(act)+control launch (one launch in place of
// the capture and control pair; see kernel.cu rs_capture_ctrl).
extern "C" int launch_rs_capture_ctrl(
    const void *M, const void *wllr, void *best_eh, void *best_w, void *w_dbg,
    void *mism, const void *active, const void *act, const void *A_dev,
    int S, int N, int wtree, int grid_blocks, void *leg, void *it, void *n_it,
    void *nconv, void *legs_run, void *iters_run, void *A_mirror, void *hist,
    void *iter_dev, int n_legs, int pre_iter, int set_max_iter,
    int stop_nconv, int iter_idx, void *ctr, cudaStream_t stream,
    void *leg_reset);
// Graph control (runtime API; handles are passed back to Python as
// int64). rc != 0 raises in the wrappers below.
extern "C" int launch_rs_gph_begin(cudaStream_t stream);
extern "C" int launch_rs_gph_end(cudaStream_t stream, cudaGraph_t *g);
extern "C" int launch_rs_gph_instantiate(cudaGraph_t g, cudaGraphExec_t *ex);
extern "C" int launch_rs_gph_launch(cudaGraphExec_t ex, cudaStream_t stream);
extern "C" int launch_rs_gph_destroy(cudaGraph_t g, cudaGraphExec_t ex);

#define RS_CHK_CUDA(x) TORCH_CHECK((x).is_cuda() && (x).is_contiguous(), \
                                    #x " must be contiguous CUDA")
#define RS_CHK_T(x, dt, ...) TORCH_CHECK(true, #x)   // shapes checked below

// rs_init: mu (S,E) f32, M/best_eh (S,N) f32,
// best_w (S,) f32, scalars (S,) i32, active (S,) u8, act (S,) i32,
// A_dev (1,) i32, A_mirror = raw host pointer (pinned int32, UVA),
// lam (N,) f32, ebit (E,) i32.
void rs_init(torch::Tensor mu, torch::Tensor M, torch::Tensor best_eh,
             torch::Tensor best_w, torch::Tensor leg, torch::Tensor it,
             torch::Tensor n_it, torch::Tensor nconv, torch::Tensor legs_run,
             torch::Tensor iters_run, torch::Tensor mism, torch::Tensor active,
             torch::Tensor act, torch::Tensor A_dev, int64_t A_mirror_ptr,
             torch::Tensor lam, torch::Tensor ebit, int64_t pre_iter,
             int64_t stream, torch::Tensor leg_reset) {
    RS_CHK_CUDA(mu); RS_CHK_CUDA(M); RS_CHK_CUDA(best_eh); RS_CHK_CUDA(best_w);
    RS_CHK_CUDA(leg); RS_CHK_CUDA(it); RS_CHK_CUDA(n_it); RS_CHK_CUDA(nconv);
    RS_CHK_CUDA(legs_run); RS_CHK_CUDA(iters_run); RS_CHK_CUDA(mism);
    RS_CHK_CUDA(active); RS_CHK_CUDA(act); RS_CHK_CUDA(A_dev);
    RS_CHK_CUDA(lam); RS_CHK_CUDA(ebit);
    int S = (int)mu.size(0), E = (int)mu.size(1), N = (int)M.size(1);
    TORCH_CHECK(mu.scalar_type() == torch::kFloat32, "mu (S,E) fp32");
    TORCH_CHECK(M.scalar_type() == torch::kFloat32 && M.size(0) == S,
                "M fp32 (S,N)");
    TORCH_CHECK(best_eh.sizes() == M.sizes(), "best_eh (S,N) fp32");
    for (auto *t : {&leg, &it, &n_it, &nconv, &legs_run, &iters_run})
        TORCH_CHECK(t->scalar_type() == torch::kInt32 && t->numel() == S,
                    "scalar arrays (S,) int32");
    TORCH_CHECK(mism.scalar_type() == torch::kInt32 && mism.numel() == S,
                "mism (S,) int32");
    TORCH_CHECK(active.scalar_type() == torch::kUInt8 && active.numel() == S,
                "active (S,) uint8");
    TORCH_CHECK(act.scalar_type() == torch::kInt32 && act.numel() == S,
                "act (S,) int32");
    TORCH_CHECK(A_dev.scalar_type() == torch::kInt32 && A_dev.numel() == 1,
                "A_dev (1,) int32");
    TORCH_CHECK(lam.scalar_type() == torch::kFloat32 && lam.numel() == N,
                "lam (N,) fp32");
    TORCH_CHECK(ebit.scalar_type() == torch::kInt32 && ebit.numel() == E,
                "ebit (E,) int32");
    int rc = launch_rs_init(mu.data_ptr(), M.data_ptr(), best_eh.data_ptr(),
                            best_w.data_ptr(), leg.data_ptr(), it.data_ptr(),
                            n_it.data_ptr(), nconv.data_ptr(),
                            legs_run.data_ptr(), iters_run.data_ptr(),
                            mism.data_ptr(), active.data_ptr(), act.data_ptr(),
                            A_dev.data_ptr(), (void *)(intptr_t)A_mirror_ptr,
                            lam.data_ptr(), ebit.data_ptr(), S, E, N,
                            (int)pre_iter, (cudaStream_t)(intptr_t)stream,
                            leg_reset.numel() ? leg_reset.data_ptr()
                                              : nullptr);
    TORCH_CHECK(rc == 0, "rs_init launch failed: cuda error ", rc);
}

// Leg-boundary reset: resets mu<-init(lam)
// and nu<-f(lam) for flagged shots (leg_reset[s]!=0, set by rs_control /
// rs_capture_ctrl at the leg rollover). Must be launched after control and
// before the next iteration's check/var (relay_native places it there; the
// graphs path captures it inside the per-iteration node sequence).
void rs_leg_reset(torch::Tensor mu, torch::Tensor nu, torch::Tensor lam,
                  torch::Tensor ebit, torch::Tensor cedge, torch::Tensor deg,
                  torch::Tensor syn, torch::Tensor leg_reset,
                  torch::Tensor act, torch::Tensor A_dev, double ms,
                  int64_t MAXDEG_C, int64_t grid_blocks,
                  int64_t warps_per_block, int64_t stream) {
    RS_CHK_CUDA(mu); RS_CHK_CUDA(nu); RS_CHK_CUDA(lam); RS_CHK_CUDA(ebit);
    RS_CHK_CUDA(cedge); RS_CHK_CUDA(deg); RS_CHK_CUDA(syn);
    RS_CHK_CUDA(leg_reset); RS_CHK_CUDA(act); RS_CHK_CUDA(A_dev);
    int S = (int)mu.size(0), E = (int)mu.size(1), C = (int)cedge.size(0);
    auto mdt = torch::kFloat32;
    TORCH_CHECK(mu.scalar_type() == mdt && nu.scalar_type() == mdt,
                "mu/nu (S,E) fp32");
    TORCH_CHECK(leg_reset.scalar_type() == torch::kInt32
                && leg_reset.numel() == S, "leg_reset (S,) int32");
    TORCH_CHECK(syn.scalar_type() == torch::kUInt8
                && syn.size(0) == S && syn.size(1) == C, "syn (S,C) u8");
    TORCH_CHECK(cedge.scalar_type() == torch::kInt32
                && cedge.size(1) == MAXDEG_C, "cedge (C,MAXDEG_C) int32");
    TORCH_CHECK(deg.scalar_type() == torch::kInt32 && deg.numel() == C,
                "deg (C,) int32");
    TORCH_CHECK(lam.scalar_type() == torch::kFloat32
                && ebit.scalar_type() == torch::kInt32,
                "lam fp32 / ebit int32");
    int rc = launch_rs_leg_reset(mu.data_ptr(), nu.data_ptr(),
                                 lam.data_ptr(), ebit.data_ptr(),
                                 cedge.data_ptr(), deg.data_ptr(),
                                 syn.data_ptr(), leg_reset.data_ptr(),
                                 act.data_ptr(), A_dev.data_ptr(), (float)ms,
                                 E, C, (int)MAXDEG_C, (int)grid_blocks,
                                 (int)warps_per_block,
                                 (cudaStream_t)(intptr_t)stream);
    TORCH_CHECK(rc == 0, "rs_leg_reset launch failed: cuda error ", rc);
}

void rs_check(torch::Tensor mu, torch::Tensor nu, torch::Tensor cedge,
              torch::Tensor deg, torch::Tensor syn, torch::Tensor act,
              torch::Tensor A_dev, double ms, int64_t MAXDEG_C,
              int64_t grid_blocks, int64_t warps_per_block, int64_t stream) {
    RS_CHK_CUDA(mu); RS_CHK_CUDA(nu); RS_CHK_CUDA(cedge); RS_CHK_CUDA(deg);
    RS_CHK_CUDA(syn); RS_CHK_CUDA(act); RS_CHK_CUDA(A_dev);
    int S = (int)mu.size(0), E = (int)mu.size(1), C = (int)cedge.size(0);
    auto mdt = torch::kFloat32;
    TORCH_CHECK(mu.scalar_type() == mdt && nu.sizes() == mu.sizes()
                && nu.scalar_type() == mdt,
                "mu/nu (S,E) fp32");
    TORCH_CHECK(cedge.scalar_type() == torch::kInt32
                && cedge.size(1) == MAXDEG_C, "cedge (C,MAXDEG_C) int32");
    TORCH_CHECK(deg.scalar_type() == torch::kInt32 && deg.numel() == C,
                "deg (C,) int32");
    TORCH_CHECK(syn.scalar_type() == torch::kUInt8
                && syn.size(0) == S && syn.size(1) == C, "syn (S,C) u8");
    TORCH_CHECK(act.scalar_type() == torch::kInt32, "act int32");
    TORCH_CHECK(A_dev.scalar_type() == torch::kInt32 && A_dev.numel() == 1,
                "A_dev (1,) int32");
    int rc = launch_rs_check(mu.data_ptr(), nu.data_ptr(), cedge.data_ptr(),
                             deg.data_ptr(), syn.data_ptr(), act.data_ptr(),
                             A_dev.data_ptr(), (float)ms, E, C,
                             (int)MAXDEG_C, (int)grid_blocks,
                             (int)warps_per_block,
                             (cudaStream_t)(intptr_t)stream);
    TORCH_CHECK(rc == 0, "rs_check launch failed: cuda error ", rc);
}

// rs_var_csr: RELAY_VAR_CSR variant of the var segment. Tensor contract =
// rs_var with the (MAXDEG_B,N) bedgeT tensor replaced by a compact CSR
// pair: bptr (N+1,) int32 (row offsets, ptr[N+1] == E) + bedges (E,) int32
// (global edge ids, per-bit k-ascending). Math bitwise-identical to
// rs_var of the same (fma_mode, splitk) by construction (address stream
// only; see kernel.cu RELAY_VAR_CSR header).
// RS_VSTG: vstg (required, 1 or 2) selects the register-staged rs_var_step_csr_vstg instance -- 1 = VCAP 16,
// 2 = VCAP 32
// (host policy: A_ub <= 4 -> 2, else 1); bitwise-identical math by
// construction (load forwarding only; see the RS_VSTG kernel.cu header).
void rs_var_csr(torch::Tensor mu, torch::Tensor nu, torch::Tensor M,
                torch::Tensor lam, torch::Tensor gamma_all,
                torch::Tensor bptr, torch::Tensor bedges, torch::Tensor leg,
                torch::Tensor act, torch::Tensor A_dev, int64_t fma_mode,
                int64_t splitk, int64_t grid_blocks,
                int64_t threads_per_block, int64_t stream, int64_t vstg) {
    RS_CHK_CUDA(mu); RS_CHK_CUDA(nu); RS_CHK_CUDA(M); RS_CHK_CUDA(lam);
    RS_CHK_CUDA(gamma_all); RS_CHK_CUDA(bptr); RS_CHK_CUDA(bedges);
    RS_CHK_CUDA(leg); RS_CHK_CUDA(act); RS_CHK_CUDA(A_dev);
    int S = (int)mu.size(0), E = (int)mu.size(1), N = (int)M.size(1);
    auto mdt = torch::kFloat32;
    TORCH_CHECK(mu.scalar_type() == mdt && nu.sizes() == mu.sizes()
                && nu.scalar_type() == mdt,
                "mu/nu (S,E) fp32");
    TORCH_CHECK(M.scalar_type() == torch::kFloat32 && M.size(0) == S,
                "M fp32 (S,N)");
    TORCH_CHECK(lam.scalar_type() == torch::kFloat32 && lam.numel() == N,
                "lam (N,) fp32");
    TORCH_CHECK(gamma_all.scalar_type() == torch::kFloat32
                && gamma_all.size(1) == N, "gamma_all (n_legs,N) fp32");
    TORCH_CHECK(bptr.scalar_type() == torch::kInt32 && bptr.numel() == N + 1,
                "bptr (N+1,) int32");
    TORCH_CHECK(bedges.scalar_type() == torch::kInt32
                && bedges.numel() == E, "bedges (E,) int32");
    TORCH_CHECK(leg.scalar_type() == torch::kInt32 && leg.numel() == S,
                "leg (S,) int32");
    TORCH_CHECK(act.scalar_type() == torch::kInt32, "act int32");
    TORCH_CHECK(A_dev.scalar_type() == torch::kInt32 && A_dev.numel() == 1,
                "A_dev (1,) int32");
    TORCH_CHECK(fma_mode == 3, "fma_mode must be 3 (the only compiled FMA mode)");
    TORCH_CHECK(splitk == 1, "splitk must be 1 (serial accumulation only)");
    TORCH_CHECK(vstg == 1 || vstg == 2,
                "vstg in {1,2} (RS_VSTG VCAP 16/32)");
    int rc = launch_rs_var_csr(mu.data_ptr(), nu.data_ptr(), M.data_ptr(),
                               lam.data_ptr(), gamma_all.data_ptr(),
                               bptr.data_ptr(), bedges.data_ptr(),
                               leg.data_ptr(), act.data_ptr(),
                               A_dev.data_ptr(), E, N, (int)fma_mode,
                               (int)splitk, (int)grid_blocks,
                               (int)threads_per_block,
                               (cudaStream_t)(intptr_t)stream, (int)vstg);
    TORCH_CHECK(rc == 0, "rs_var_csr launch failed: cuda error ", rc);
}

// RS_FUSED_CC (default OFF): conv(i) + check(i+1) in ONE launch. Warps
// [0,A*C) conv, [A*C,2A*C) check; grid = ceil(2*A*C / warps_per_block).
// Tensor contract = rs_check + rs_conv combined (mu/nu, cedge AND cbit,
// deg/syn shared, M for conv, mism out).
// blockred is kept for positional compatibility and must be 0 (no
// block-reduced instance is built).
void rs_fused_cc(torch::Tensor mu, torch::Tensor nu, torch::Tensor cedge,
                 torch::Tensor cbit, torch::Tensor deg, torch::Tensor syn,
                 torch::Tensor M, torch::Tensor mism, torch::Tensor act,
                 torch::Tensor A_dev, double ms, int64_t MAXDEG_C,
                 int64_t grid_blocks, int64_t warps_per_block,
                 int64_t stream, int64_t blockred) {
    RS_CHK_CUDA(mu); RS_CHK_CUDA(nu); RS_CHK_CUDA(cedge); RS_CHK_CUDA(cbit);
    RS_CHK_CUDA(deg); RS_CHK_CUDA(syn); RS_CHK_CUDA(M); RS_CHK_CUDA(mism);
    RS_CHK_CUDA(act); RS_CHK_CUDA(A_dev);
    int S = (int)mu.size(0), E = (int)mu.size(1), N = (int)M.size(1);
    int C = (int)cedge.size(0);
    auto mdt = torch::kFloat32;
    TORCH_CHECK(mu.scalar_type() == mdt && nu.sizes() == mu.sizes()
                && nu.scalar_type() == mdt,
                "mu/nu (S,E) fp32");
    TORCH_CHECK(cedge.scalar_type() == torch::kInt32
                && cedge.size(1) == MAXDEG_C, "cedge (C,MAXDEG_C) int32");
    TORCH_CHECK(cbit.scalar_type() == torch::kInt32
                && cbit.size(0) == C && cbit.size(1) == MAXDEG_C,
                "cbit (C,MAXDEG_C) int32");
    TORCH_CHECK(deg.scalar_type() == torch::kInt32 && deg.numel() == C,
                "deg (C,) int32");
    TORCH_CHECK(syn.scalar_type() == torch::kUInt8
                && syn.size(0) == S && syn.size(1) == C, "syn (S,C) u8");
    TORCH_CHECK(M.scalar_type() == torch::kFloat32 && M.size(0) == S
                && M.size(1) == N, "M fp32 (S,N)");
    TORCH_CHECK(mism.scalar_type() == torch::kInt32 && mism.numel() == S,
                "mism (S,) int32");
    TORCH_CHECK(act.scalar_type() == torch::kInt32, "act int32");
    TORCH_CHECK(A_dev.scalar_type() == torch::kInt32 && A_dev.numel() == 1,
                "A_dev (1,) int32");
    TORCH_CHECK(blockred == 0,
                "blockred must be 0 (no block-reduced kernel is built)");
    int rc = launch_rs_fused_cc(mu.data_ptr(), nu.data_ptr(),
                                cedge.data_ptr(), cbit.data_ptr(),
                                deg.data_ptr(), syn.data_ptr(), M.data_ptr(),
                                mism.data_ptr(), act.data_ptr(),
                                A_dev.data_ptr(), (float)ms, E, N, C,
                                (int)MAXDEG_C, (int)grid_blocks,
                                (int)warps_per_block,
                                (cudaStream_t)(intptr_t)stream,
                                (int)(blockred != 0));
    TORCH_CHECK(rc == 0, "rs_fused_cc launch failed: cuda error ", rc);
}

// w_dbg / hist may be undefined (empty) tensors -> nullptr.
// RS_GRAPHS: use_act=1 (graph path only) switches to the A-bucketed
// rs_capture_act variant; act (S,) int32 + A_dev (1,) int32 + grid_blocks
// (host A upper bound / bucket ceiling) are then required. use_act must
// be 1 (only the A-bucketed capture kernel is built).
void rs_capture(torch::Tensor M, torch::Tensor wllr, torch::Tensor best_eh,
                torch::Tensor best_w, torch::Tensor w_dbg, torch::Tensor mism,
                torch::Tensor active, int64_t wtree, torch::Tensor act,
                torch::Tensor A_dev, int64_t use_act, int64_t grid_blocks,
                int64_t stream) {
    RS_CHK_CUDA(M); RS_CHK_CUDA(wllr); RS_CHK_CUDA(best_eh); RS_CHK_CUDA(best_w);
    RS_CHK_CUDA(mism); RS_CHK_CUDA(active);
    int S = (int)M.size(0), N = (int)M.size(1);
    TORCH_CHECK(M.scalar_type() == torch::kFloat32, "M fp32 (S,N)");
    TORCH_CHECK(wllr.scalar_type() == torch::kFloat32 && wllr.numel() == N,
                "wllr (N,) fp32");
    TORCH_CHECK(best_eh.sizes() == M.sizes(), "best_eh (S,N) fp32");
    TORCH_CHECK(best_w.scalar_type() == torch::kFloat32 && best_w.numel() == S,
                "best_w (S,) fp32");
    TORCH_CHECK(w_dbg.numel() == 0
                || (w_dbg.scalar_type() == torch::kFloat32
                    && w_dbg.numel() == S && w_dbg.is_contiguous()),
                "w_dbg empty or (S,) fp32");
    TORCH_CHECK(mism.scalar_type() == torch::kInt32 && mism.numel() == S,
                "mism (S,) int32");
    TORCH_CHECK(active.scalar_type() == torch::kUInt8 && active.numel() == S,
                "active (S,) uint8");
    TORCH_CHECK(wtree == 0, "wtree must be 0 (the only compiled capture tree)");
    TORCH_CHECK(use_act == 1,
                "use_act must be 1 (only the A-bucketed capture kernel is built)");
    if (use_act) {
        RS_CHK_CUDA(act); RS_CHK_CUDA(A_dev);
        TORCH_CHECK(act.scalar_type() == torch::kInt32
                    && act.numel() >= S, "act (S,) int32 (use_act=1)");
        TORCH_CHECK(A_dev.scalar_type() == torch::kInt32
                    && A_dev.numel() == 1, "A_dev (1,) int32 (use_act=1)");
        TORCH_CHECK(grid_blocks >= 1,
                    "grid_blocks >= 1 required (use_act=1)");
    }
    void *dbg = w_dbg.numel() ? w_dbg.data_ptr() : nullptr;
    int rc = launch_rs_capture(M.data_ptr(), wllr.data_ptr(),
                               best_eh.data_ptr(), best_w.data_ptr(), dbg,
                               mism.data_ptr(), active.data_ptr(), S, N,
                               (int)wtree,
                               use_act ? act.data_ptr() : nullptr,
                               use_act ? A_dev.data_ptr() : nullptr,
                               (int)use_act, (int)grid_blocks,
                               (cudaStream_t)(intptr_t)stream);
    TORCH_CHECK(rc == 0, "rs_capture launch failed: cuda error ", rc);
}

// iter_dev may be an undefined (empty) tensor -> nullptr (hist[iter_idx]
// write); non-empty (1,) int32 -> device iteration counter (graph
// path; see kernel.cu rs_control header).
void rs_control(torch::Tensor leg, torch::Tensor it, torch::Tensor n_it,
                torch::Tensor nconv, torch::Tensor legs_run,
                torch::Tensor iters_run, torch::Tensor mism,
                torch::Tensor active, torch::Tensor act, torch::Tensor A_dev,
                int64_t A_mirror_ptr, torch::Tensor hist,
                torch::Tensor iter_dev, int64_t n_legs,
                int64_t pre_iter, int64_t set_max_iter, int64_t stop_nconv,
                int64_t iter_idx, int64_t stream, torch::Tensor leg_reset) {
    RS_CHK_CUDA(leg); RS_CHK_CUDA(it); RS_CHK_CUDA(n_it); RS_CHK_CUDA(nconv);
    RS_CHK_CUDA(legs_run); RS_CHK_CUDA(iters_run); RS_CHK_CUDA(mism);
    RS_CHK_CUDA(active); RS_CHK_CUDA(act); RS_CHK_CUDA(A_dev);
    int S = (int)leg.numel();
    TORCH_CHECK(S <= 1024, "control supports S <= 1024 (got ", S, ")");
    for (auto *t : {&leg, &it, &n_it, &nconv, &legs_run, &iters_run, &act})
        TORCH_CHECK(t->scalar_type() == torch::kInt32, "int32 arrays");
    TORCH_CHECK(mism.scalar_type() == torch::kInt32, "mism int32");
    TORCH_CHECK(active.scalar_type() == torch::kUInt8 && active.numel() == S,
                "active (S,) uint8");
    TORCH_CHECK(A_dev.scalar_type() == torch::kInt32 && A_dev.numel() == 1,
                "A_dev (1,) int32");
    TORCH_CHECK(hist.numel() == 0
                || (hist.scalar_type() == torch::kInt32 && hist.is_contiguous()),
                "hist empty or int32 contiguous");
    void *hp = hist.numel() ? hist.data_ptr() : nullptr;
    TORCH_CHECK(iter_dev.numel() == 0
                || (iter_dev.scalar_type() == torch::kInt32
                    && iter_dev.numel() == 1 && iter_dev.is_contiguous()),
                "iter_dev empty or (1,) int32");
    void *idp = iter_dev.numel() ? iter_dev.data_ptr() : nullptr;
    int rc = launch_rs_control(leg.data_ptr(), it.data_ptr(), n_it.data_ptr(),
                               nconv.data_ptr(), legs_run.data_ptr(),
                               iters_run.data_ptr(), mism.data_ptr(),
                               active.data_ptr(), act.data_ptr(),
                               A_dev.data_ptr(), (void *)(intptr_t)A_mirror_ptr,
                               hp, idp, S, (int)n_legs, (int)pre_iter,
                               (int)set_max_iter, (int)stop_nconv,
                               (int)iter_idx, (cudaStream_t)(intptr_t)stream,
                               leg_reset.numel() ? leg_reset.data_ptr()
                                                 : nullptr);
    TORCH_CHECK(rc == 0, "rs_control launch failed: cuda error ", rc);
}

// RS_CTRL_FOLD: capture(act variant)+control in ONE launch; control
// runs in the last-finishing block (kernel.cu rs_capture_ctrl for the
// ordering proof). grid_blocks = the same A upper bound rs_capture's act
// variant takes (bucket ceiling graph-side, stale A_host eager-side).
void rs_capture_ctrl(torch::Tensor M, torch::Tensor wllr,
                     torch::Tensor best_eh, torch::Tensor best_w,
                     torch::Tensor w_dbg, torch::Tensor mism,
                     torch::Tensor active, torch::Tensor act,
                     torch::Tensor A_dev, int64_t grid_blocks,
                     torch::Tensor leg, torch::Tensor it, torch::Tensor n_it,
                     torch::Tensor nconv, torch::Tensor legs_run,
                     torch::Tensor iters_run, int64_t A_mirror_ptr,
                     torch::Tensor hist, torch::Tensor iter_dev,
                     int64_t n_legs, int64_t pre_iter, int64_t set_max_iter,
                     int64_t stop_nconv, int64_t iter_idx, torch::Tensor ctr,
                     int64_t wtree, int64_t stream, torch::Tensor leg_reset) {
    RS_CHK_CUDA(M); RS_CHK_CUDA(wllr); RS_CHK_CUDA(best_eh); RS_CHK_CUDA(best_w);
    RS_CHK_CUDA(mism); RS_CHK_CUDA(active); RS_CHK_CUDA(act); RS_CHK_CUDA(A_dev);
    RS_CHK_CUDA(leg); RS_CHK_CUDA(it); RS_CHK_CUDA(n_it); RS_CHK_CUDA(nconv);
    RS_CHK_CUDA(legs_run); RS_CHK_CUDA(iters_run); RS_CHK_CUDA(ctr);
    int S = (int)M.size(0), N = (int)M.size(1);
    TORCH_CHECK(M.scalar_type() == torch::kFloat32, "M fp32 (S,N)");
    TORCH_CHECK(wllr.scalar_type() == torch::kFloat32 && wllr.numel() == N,
                "wllr (N,) fp32");
    TORCH_CHECK(best_eh.sizes() == M.sizes(), "best_eh (S,N) fp32");
    TORCH_CHECK(best_w.scalar_type() == torch::kFloat32 && best_w.numel() == S,
                "best_w (S,) fp32");
    TORCH_CHECK(w_dbg.numel() == 0
                || (w_dbg.scalar_type() == torch::kFloat32
                    && w_dbg.numel() == S && w_dbg.is_contiguous()),
                "w_dbg empty or (S,) fp32");
    TORCH_CHECK(mism.scalar_type() == torch::kInt32 && mism.numel() == S,
                "mism (S,) int32");
    TORCH_CHECK(active.scalar_type() == torch::kUInt8 && active.numel() == S,
                "active (S,) uint8");
    TORCH_CHECK(act.scalar_type() == torch::kInt32 && act.numel() >= S,
                "act (S,) int32");
    TORCH_CHECK(A_dev.scalar_type() == torch::kInt32 && A_dev.numel() == 1,
                "A_dev (1,) int32");
    TORCH_CHECK(grid_blocks >= 1, "grid_blocks >= 1 required");
    for (auto *t : {&leg, &it, &n_it, &nconv, &legs_run, &iters_run, &act})
        TORCH_CHECK(t->scalar_type() == torch::kInt32, "int32 arrays");
    TORCH_CHECK(leg.numel() == (int64_t)S, "control arrays (S,)");
    TORCH_CHECK(ctr.scalar_type() == torch::kInt32 && ctr.numel() == 1,
                "ctr (1,) int32");
    TORCH_CHECK(wtree == 0, "wtree must be 0 (the only compiled capture tree)");
    TORCH_CHECK(hist.numel() == 0
                || (hist.scalar_type() == torch::kInt32 && hist.is_contiguous()),
                "hist empty or int32 contiguous");
    void *hp = hist.numel() ? hist.data_ptr() : nullptr;
    TORCH_CHECK(iter_dev.numel() == 0
                || (iter_dev.scalar_type() == torch::kInt32
                    && iter_dev.numel() == 1 && iter_dev.is_contiguous()),
                "iter_dev empty or (1,) int32");
    void *idp = iter_dev.numel() ? iter_dev.data_ptr() : nullptr;
    void *dbg = w_dbg.numel() ? w_dbg.data_ptr() : nullptr;
    int rc = launch_rs_capture_ctrl(
        M.data_ptr(), wllr.data_ptr(), best_eh.data_ptr(), best_w.data_ptr(),
        dbg, mism.data_ptr(), active.data_ptr(), act.data_ptr(),
        A_dev.data_ptr(), S, N, (int)wtree, (int)grid_blocks, leg.data_ptr(),
        it.data_ptr(), n_it.data_ptr(), nconv.data_ptr(), legs_run.data_ptr(),
        iters_run.data_ptr(), (void *)(intptr_t)A_mirror_ptr, hp, idp,
        (int)n_legs, (int)pre_iter, (int)set_max_iter, (int)stop_nconv,
        (int)iter_idx, ctr.data_ptr(), (cudaStream_t)(intptr_t)stream,
        leg_reset.numel() ? leg_reset.data_ptr() : nullptr);
    TORCH_CHECK(rc == 0, "rs_capture_ctrl launch failed: cuda error ", rc);
}

// ------------------------- RS_GRAPHS graph control wrappers ----------------
// Handles cross the Python boundary as int64. Any nonzero rc raises
// (the host propagates the error; no eager fallback).
void gph_begin(int64_t stream) {
    int rc = launch_rs_gph_begin((cudaStream_t)(intptr_t)stream);
    TORCH_CHECK(rc == 0, "gph_begin (cudaStreamBeginCapture) rc=", rc);
}

int64_t gph_end(int64_t stream) {
    cudaGraph_t g = nullptr;
    int rc = launch_rs_gph_end((cudaStream_t)(intptr_t)stream, &g);
    TORCH_CHECK(rc == 0, "gph_end (cudaStreamEndCapture) rc=", rc);
    TORCH_CHECK(g != nullptr, "gph_end returned null graph (capture "
                "invalidated)");
    return (int64_t)(intptr_t)g;
}

int64_t gph_instantiate(int64_t graph) {
    cudaGraphExec_t ex = nullptr;
    int rc = launch_rs_gph_instantiate((cudaGraph_t)(intptr_t)graph, &ex);
    TORCH_CHECK(rc == 0, "gph_instantiate rc=", rc);
    TORCH_CHECK(ex != nullptr, "gph_instantiate returned null exec");
    return (int64_t)(intptr_t)ex;
}

void gph_launch(int64_t exec_, int64_t stream) {
    int rc = launch_rs_gph_launch((cudaGraphExec_t)(intptr_t)exec_,
                                  (cudaStream_t)(intptr_t)stream);
    TORCH_CHECK(rc == 0, "gph_launch (cudaGraphLaunch) rc=", rc);
}

void gph_destroy(int64_t graph, int64_t exec_) {
    int rc = launch_rs_gph_destroy((cudaGraph_t)(intptr_t)graph,
                                   (cudaGraphExec_t)(intptr_t)exec_);
    TORCH_CHECK(rc == 0, "gph_destroy rc=", rc);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // The Python-visible surface is documented in docs/KERNEL_INTERFACE.md
    // (authoritative).
    namespace py = pybind11;
    m.def("rs_init", &rs_init, "lockstep scheduler init (reference semantics)",
          py::arg("mu"), py::arg("M"), py::arg("best_eh"), py::arg("best_w"),
          py::arg("leg"), py::arg("it"), py::arg("n_it"), py::arg("nconv"),
          py::arg("legs_run"), py::arg("iters_run"), py::arg("mism"),
          py::arg("active"), py::arg("act"), py::arg("A_dev"),
          py::arg("A_mirror_ptr"), py::arg("lam"), py::arg("ebit"),
          py::arg("pre_iter"), py::arg("stream") = 0, py::arg("leg_reset") = torch::Tensor());
    m.def("rs_check", &rs_check, "check segment, warp-per-(active shot,check)",
          py::arg("mu"), py::arg("nu"), py::arg("cedge"), py::arg("deg"),
          py::arg("syn"), py::arg("act"), py::arg("A_dev"), py::arg("ms"),
          py::arg("MAXDEG_C"), py::arg("grid_blocks"),
          py::arg("warps_per_block"), py::arg("stream") = 0);
    m.def("rs_var_csr", &rs_var_csr,
          "RELAY_VAR_CSR var segment: compact bptr/bedges edge index; "
          "fma_mode must be 3, splitk 1; vstg=1|2 selects the "
          "register-staged instance (VCAP 16/32)",
          py::arg("mu"), py::arg("nu"), py::arg("M"), py::arg("lam"),
          py::arg("gamma_all"), py::arg("bptr"), py::arg("bedges"),
          py::arg("leg"), py::arg("act"), py::arg("A_dev"),
          py::arg("fma_mode"), py::arg("splitk"), py::arg("grid_blocks"),
          py::arg("threads_per_block"), py::arg("stream"),
          py::arg("vstg"));
    m.def("rs_fused_cc", &rs_fused_cc,
          "RS_FUSED_CC: conv(i)+check(i+1) fused, one launch; "
          "blockred must be 0",
          py::arg("mu"), py::arg("nu"), py::arg("cedge"), py::arg("cbit"),
          py::arg("deg"), py::arg("syn"), py::arg("M"), py::arg("mism"),
          py::arg("act"), py::arg("A_dev"), py::arg("ms"),
          py::arg("MAXDEG_C"), py::arg("grid_blocks"),
          py::arg("warps_per_block"), py::arg("stream") = 0,
          py::arg("blockred") = 0);
    m.def("rs_capture", &rs_capture,
          "first-convergence capture, reference weight tree, graph-path "
          "A-bucketed variant only (use_act must be 1, wtree must be 0)",
          py::arg("M"), py::arg("wllr"), py::arg("best_eh"),
          py::arg("best_w"), py::arg("w_dbg"), py::arg("mism"),
          py::arg("active"), py::arg("wtree"), py::arg("act"),
          py::arg("A_dev"), py::arg("use_act"), py::arg("grid_blocks"),
          py::arg("stream") = 0);
    m.def("rs_control", &rs_control,
          "per-shot state machine + ordered compaction; iter_dev non-empty "
          "switches the hist write to the device-side iteration counter "
          "(graph path)",
          py::arg("leg"), py::arg("it"), py::arg("n_it"), py::arg("nconv"),
          py::arg("legs_run"), py::arg("iters_run"), py::arg("mism"),
          py::arg("active"), py::arg("act"), py::arg("A_dev"),
          py::arg("A_mirror_ptr"), py::arg("hist"), py::arg("iter_dev"),
          py::arg("n_legs"), py::arg("pre_iter"), py::arg("set_max_iter"),
          py::arg("stop_nconv"), py::arg("iter_idx"),
          py::arg("stream") = 0, py::arg("leg_reset") = torch::Tensor());
    // Leg-boundary reset (kernel.cu rs_leg_reset_step).
    m.def("rs_leg_reset", &rs_leg_reset,
          "leg-boundary reset: mu<-init(lam), nu<-f(lam) for flagged shots (must "
          "launch after control, before next check/var)",
          py::arg("mu"), py::arg("nu"), py::arg("lam"), py::arg("ebit"),
          py::arg("cedge"), py::arg("deg"), py::arg("syn"),
          py::arg("leg_reset"), py::arg("act"), py::arg("A_dev"),
          py::arg("ms"), py::arg("MAXDEG_C"), py::arg("grid_blocks"),
          py::arg("warps_per_block"), py::arg("stream") = 0);
    // RS_CTRL_FOLD: the merged launch exists here unconditionally so the
    // module surface is flag-independent.
    m.def("rs_capture_ctrl", &rs_capture_ctrl,
          "capture(act variant)+control merged launch; control runs in the "
          "last-finishing block; outputs bitwise equal to the "
          "separate-launch pair",
          py::arg("M"), py::arg("wllr"), py::arg("best_eh"), py::arg("best_w"),
          py::arg("w_dbg"), py::arg("mism"), py::arg("active"), py::arg("act"),
          py::arg("A_dev"), py::arg("grid_blocks"), py::arg("leg"),
          py::arg("it"), py::arg("n_it"), py::arg("nconv"),
          py::arg("legs_run"), py::arg("iters_run"), py::arg("A_mirror_ptr"),
          py::arg("hist"), py::arg("iter_dev"), py::arg("n_legs"),
          py::arg("pre_iter"), py::arg("set_max_iter"), py::arg("stop_nconv"),
          py::arg("iter_idx"), py::arg("ctr"), py::arg("wtree"),
          py::arg("stream") = 0, py::arg("leg_reset") = torch::Tensor());
    // Graph control (names deliberately NOT rs_-prefixed, so the rs_*
    // function set stays exactly the scheduling kernels).
    m.def("gph_begin", &gph_begin,
          "begin THREAD_LOCAL stream capture (records, does not execute)",
          py::arg("stream"));
    m.def("gph_end", &gph_end, "end capture, return cudaGraph_t handle",
          py::arg("stream"));
    m.def("gph_instantiate", &gph_instantiate,
          "instantiate graph, return cudaGraphExec_t handle", py::arg("graph"));
    m.def("gph_launch", &gph_launch, "cudaGraphLaunch(exec, stream)",
          py::arg("exec"), py::arg("stream"));
    m.def("gph_destroy", &gph_destroy,
          "destroy graph exec + graph (nullptr-safe per handle)",
          py::arg("graph"), py::arg("exec"));
}
