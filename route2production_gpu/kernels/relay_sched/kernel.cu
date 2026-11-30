// Derived from tridec (https://github.com/bledden/tridec), Copyright (c) the
// tridec authors (Blake Ledden), licensed under the Apache License, Version 2.0;
// see THIRD_PARTY_LICENSES/LICENSE.tridec. Modified: the Relay-BP Triton
// megakernel of a patched tridec snapshot (preceding tridec 0.2.2) was
// re-expressed in CUDA C++ as a batch lockstep scheduler with device-side
// per-shot control, then reduced to the production instances (see below).
// ===================== production subset ===================================
// Production subset of the full relay_sched kernel file. Messages are float
// (S,E) buffers; FMA_MODE 3, SPLITK 1 and WTREE 0 are the only compiled
// instances. Device function bodies use the float-message (MSG_FP==1)
// branch. The int8 message arm has no compiled instance; the only int8 text
// left is the uninstantiated MSG_FP==0 path of the rs_init_kernel /
// rs_msg_put templates ("int8 remnant kept for the template" below).
// This file has no non-CSR or unstaged CSR var kernel, no standalone conv
// kernel, no block-reduced fused kernel and no per-shot (s = blockIdx.x)
// capture kernel. Some notes below also describe template branches
// (FMA_MODE 0-2, SPLITK > 1) that have no compiled instance.
// ============================================================================
// Relay native scheduling -- batch lockstep segmented scheduler.
// Device side only; this file includes ONLY
// cuda_runtime.h, all torch/host code lives in bind.cpp. ASCII-only comments
// (zh-CN locale Windows: host preprocessor reads UTF-8 as GBK, trailing 0x5C
// can splice lines).
//
// Semantics: the Relay-BP decode of the reference Triton megakernel
// _relay_megakernel of the patched tridec backend (mega_v3 "base":
// while_leg=1, EARLY_EXIT=1, conv_every=1, m_int16=0, two_wave=0,
// block=256/warps=8, fp32 DT), with fp32 messages: the compiled branch
// stores mu/nu as float and has no quantize/dequantize step (the
// reference's int8_msg=1 setting is not used; see "RELAY_MSG (fp32 only)"
// below). It is re-expressed as a per-global-iteration batch schedule with
// device-side per-shot control.
// Logical segments of one global iteration:
//
//     check   -- warp-per-(active shot, check)
//     var     -- lane-per-(active shot, bit),
//                gamma row = gamma_all[leg[shot]*N + b] (GLOBAL leg)
//     conv    -- warp-per-(active shot, check), atomicAdd into mism[shot]
//     capture -- 256 threads per shot; mism==0 only: weight tree
//                replicating the reference BLOCK=256 tl.sum order,
//                improve = w < best_w -> best_eh/best_w update
//     control -- thread-per-shot state machine:
//                while-leg break / it budget / leg rollover /
//                nconv>=stop retire / counters / ordered compaction
//                (act[] + A_dev) + pinned host mirror + hist[t]=A
//                + mism re-zero for the next iteration
//
// Production launches (relay/relay_native.py): rs_check_step once for
// check(0), then per iteration rs_var_step_csr_vstg -> rs_fused_cc (conv(t)
// + check(t+1)) -> rs_capture_ctrl (capture + control) -> rs_leg_reset_step.
//
// The per-shot iteration sequence follows the reference's in-CTA leg loop
// step by step (shots are buffer-independent).
//
// FMA caliber: the modes fix how Eq4 lam_bias = (1-g)*lam + g*mprev is
// contracted. Compile-time candidates:
//   MODE 0: non-contracted everywhere (matches numpy)
//   MODE 1: fmaf(g, mprev, (1-g)*lam) only
//   MODE 2: fmaf((1-g), lam, g*mprev) only
//   MODE 3: the compiled mode; lam_bias as in MODE 2. In the reference's
//           int8 arm MODE 3 also fuses the dequant multiply into the
//           incoming accumulation and the write-back; with fp32 messages
//           these links are a plain __fadd_rn / __fsub_rn in every mode
//           (see "RELAY_MSG (fp32 only)" below).
//
// SPLITK>1 (no compiled instance): the var incoming accumulation would
// relax from the k-ascending SERIAL chain (bitwise with the reference) to
// SPLITK independent chains walking k ROUND-ROBIN (k = p + kk*SPLITK) and
// merged pairwise in a FIXED order -- deterministic, but a different
// summation order from the reference, so not bitwise equal to it.
//
// rs_fused_cc: conv(i) and check(i+1) both depend only on
// the post-var(i) state (conv reads M, check reads mu; neither writes what
// the other reads), so one launch covers both: warps [0, A*C) do the conv
// work, warps [A*C, 2*A*C) the check work, same warp-per-(shot,check)
// decomposition and identical per-warp bodies as the standalone forms
// (shared __device__ functions -> bitwise-identical math by construction).
// The host runs a standalone check(0) before iteration 0; from iteration t
// on, the fused launch computes conv(t) with act(t-1) (same list a separate
// conv(t) would use) and check(t+1) with act(t-1) -- one-control-stale:
// shots retiring at control(t) get one extra (never-read) nu write. Shot
// buffers are private, var/capture/control only touch act(t) shots, so no
// observable state changes; output is bitwise identical to running the
// segments separately.
//
// RELAY_VAR_CSR: address-stream form of the var segment, reading a compact
// per-bit adjacency pair bptr[N+1] + bedges[E] instead of a
// (MAXDEG_B, N) bedgeT table (which pads every bit's edge list to 53
// slots: at N=59635 / E=584559 the padded table is 12.6 MB vs 2.6 MB
// compact, 81% padding). bedges[ptr[b] .. ptr[b+1]) holds the SAME global
// edge ids in the SAME k-ascending original order (host-side numpy build
// from _bedge_np; per-row TRAILING padding asserted, so compact slot j ==
// padded slot k for every valid entry). Only the address stream changes:
// every arithmetic op and the k-ascending serial FMA chain are copied
// op-for-op -> bitwise-identical output by construction.
//
// ===================== RS_GRAPHS (bucketed CUDA Graph) =====================
// Production runs the graph path; the kernels here are graph-agnostic.
// Launch-structure-only; every arithmetic op of the decode is untouched.
// Three pieces touch this file:
//
// 1. cudaStream_t parameter on ALL launchers, used as the 3rd
//    triple-bracket launch argument. 0 is the legacy default stream; graph
//    capture passes a side capture stream, graph replay stays on the
//    caller's current stream.
// 2. rs_control device-side iteration counter iter_dev (graph path;
//    nullptr -> hist[iter_idx] write). A captured graph would re-bake the
//    scalar iter_idx into every replay (all in-graph control nodes writing
//    the SAME hist slot); instead the control kernel increments a device
//    counter and writes hist[iter_dev]: one slot per control invocation,
//    overshoot iterations write acc=0 exactly like the eager path's
//    stale-grid iterations -> hist semantics preserved, zero decode-output
//    impact.
// 3. rs_capture_act: A-bucketed capture (launcher use_act=1).
//    Block i enumerates the live active list (s = act[i]); blocks with
//    i >= *A_dev return without touching memory -- same shot, same
//    arithmetic; retired shots would have returned early anyway (capture
//    returns at !active[s] / mism[s]!=0). Under a captured graph the grid
//    is frozen at the pow2 bucket ceiling; kernels read the LIVE A_dev /
//    act[] at execution time, so an over-sized grid is a no-op overshoot,
//    as on the eager path with its stale A_host grid.
// Plus runtime-API graph control launchers (launch_rs_gph_* extern "C"
// below): THREAD_LOCAL side-stream capture (capture records, does not
// execute).
//
// ============ RS_VSTG (var CSR ring-2 nu staging) ==========================
// (the launcher's trailing vstg=1|2 selects the rs_var_step_csr_vstg
// instance; graph capture/replay carries the flag and the graph key
// includes var_stg.)
//
// The unstaged CSR body's ring 2 (the mu write-back loop) re-reads
// nu_s[erow[k]] for every k < d -- the SAME scattered gathers ring 1
// (the incoming accumulation loop) already performed.
//
// Load forwarding into a REGISTER-staged array: ring 1 walks k as
// a FULLY UNROLLED guarded loop (k = 0..VCAP-1 with a k < d predicate,
// compile-time indices keep stg[] in registers -- no local-memory spill),
// staging stg[k] = nu_s[erow[k]] alongside the identical accumulation;
// slots k >= VCAP (only bits with degree > VCAP; production bit degree
// min/mean/med/p99/max = 1/9.80/8/28/53) fall back to a dynamic tail loop
// with plain global re-reads. Ring 2 reads stg[k] for k < min(d, VCAP),
// global for the tail. Two VCAP instantiations, selected HOST-side by the
// A upper bound: VCAP=32 (vstg=2) for A_ub <= 4, VCAP=16 (vstg=1)
// otherwise. Both are bitwise identical to the unstaged body and to each
// other, so the selection is a pure performance choice (eager path uses
// the monotone stale A_host bound, graph path the pow2 bucket ceiling).
//
// Equivalence (bitwise, all FMA_MODE / SPLITK / d):
//   - Ring 1: the unrolled guarded loop executes exactly the arithmetic of
//     the dynamic k < d loop (same ops, same k-ascending order; a guard
//     being off == the loop bound skipping that k). stg[k] stores are dead
//     w.r.t. global state. SPLITK > 1: a global k-ascending walk dispatched
//     to part[k % SPLITK] gives every part chain its terms in ascending k
//     order -- identical to the round-robin k = p + kk*SPLITK per-part
//     order; the fixed-order merge is unchanged.
//   - Ring 2: stg[k] holds the value ring 1 loaded from nu_s[erow[k]] (same
//     address, one load, value forwarded); every subsequent op (the
//     write-back and the mu_s[erow[k]] store) is copied op-for-op.
//   - Hence mu / M outputs are bitwise identical for every shape.
//
// ============ div32 (fused_cc 64-bit gw/C -> int) ==========================
// (applies unconditionally -- no switch, no env.)
//
// The warp-index decomposition of rs_fused_cc uses int rather than
// long long (gw, AC, i, c, g2): gw is a
// global warp id bounded by the launch grid, gw < 2*A*C rounded up to the
// warps-per-block grain, and A <= S with S <= 1024 (rs_control hard bound),
// production C = 1103:  2*512*1103 = 1,129,472 < 2^31 = 2,147,483,648
// (margin x1901; int overflow would need S >= 973,475 -- three orders above
// the supported maximum; at S=1024 the bound is 2,258,944, margin x951).
// Non-negative integer division and remainder are IDENTICAL in the 32-bit
// and 64-bit domains for in-range operands (mathematical identity, not a
// statistical argument), so i = gw / C, c = gw - i*C return the same values
// as the 64-bit forms -> bitwise-equivalent by construction. Everything
// else (the 2*AC guard, conv/check half dispatch, act[i] indirection,
// rs_conv_warp / rs_check_warp bodies) is untouched. rs_check_step keeps
// its long long form (the same argument would cover it at gw < A*C).
//
// ======================= RELAY_MSG (fp32 only) =============================
// Route 2 production runs the fp32-message arm: mu/nu are float
// (S,E) buffers, messages are read and written directly with no quantize /
// dequantize step --
//   init:  mu = lam[ebit[e]]
//   check: v = mu_s[e];  nu_s[e] = nu_v
//   var:   incoming = incoming + nu  (__fadd_rn, MODE 3 and MODE 0-2 alike)
//          mu_s[e] = var_tot - nu    (__fsub_rn)
// Eq4 lam_bias / posterior / var_tot keep their FMA_MODE caliber (MODE 3 =
// __fmaf_rn(1-g, lam, g*mprev)). The int8 arm (x6 quantized storage, clip
// +-120, floor(+0.5)) has no compiled instance; its uninstantiated template
// text is described at "int8 remnant kept for the template".
#include <cuda_runtime.h>
#include <stddef.h>


#define RS_INF 1e30f

// ---------------------------------------------------------------- helpers

// ------------------------------------------------ fp32 message accessors --
// Each body is the MSG_FP==1 branch (float messages); these accessors take
// no MSG_FP template parameter and have no int8 path. The value forms keep
// their deduced T (= float).
__device__ __forceinline__ float rs_msg_get(const void *__restrict__ base,
                                            size_t idx) {
    return ((const float *__restrict__)base)[idx];
}
// MODE 0-2 incoming link: add(incoming, f32)
__device__ __forceinline__ float rs_msg_acc(float acc, const void *base,
                                            size_t idx) {
    return __fadd_rn(acc, ((const float *)base)[idx]);
}
// MODE 3 incoming link: add(incoming, f32)
__device__ __forceinline__ float rs_msg_acc3(float acc, const void *base,
                                             size_t idx) {
    return __fadd_rn(acc, ((const float *)base)[idx]);
}
// MODE 0-2 write-back link: var_tot - f32
__device__ __forceinline__ float rs_msg_sub(float var_tot, const void *base,
                                            size_t idx) {
    return __fsub_rn(var_tot, ((const float *)base)[idx]);
}
// MODE 3 write-back link: var_tot - f32
__device__ __forceinline__ float rs_msg_sub3(float var_tot, const void *base,
                                             size_t idx) {
    return __fsub_rn(var_tot, ((const float *)base)[idx]);
}
// mu/nu store: direct (f32), the MSG_FP==1 branch
__device__ __forceinline__ void rs_msg_put(void *__restrict__ base,
                                           size_t idx, float v) {
    { ((float *__restrict__)base)[idx] = v; return; }
}
// value forms (VSTG staged element; T = f32 word)
template <typename T>
__device__ __forceinline__ float rs_msg_accv(float acc, T v) {
    return __fadd_rn(acc, v);
}
template <typename T>
__device__ __forceinline__ float rs_msg_accv3(float acc, T v) {
    return __fadd_rn(acc, v);
}
template <typename T>
__device__ __forceinline__ float rs_msg_subv(float var_tot, T v) {
    return __fsub_rn(var_tot, v);
}
template <typename T>
__device__ __forceinline__ float rs_msg_subv3(float var_tot, T v) {
    return __fsub_rn(var_tot, v);
}

// Per-shot row pointer: the shot stride is ELEMENT-scaled (4-byte float
// stride).
__device__ __forceinline__ void *rs_msg_row(void *base, size_t row,
                                            size_t width) {
    return (float *)base + row * width;
}
__device__ __forceinline__ const void *rs_msg_row_const(const void *base,
                                                        size_t row,
                                                        size_t width) {
    return (const float *)base + row * width;
}
__device__ __forceinline__ void rs_two_min(float a, float &m1, float &m2) {
    bool lt = a < m1;
    m2 = lt ? m1 : fminf(m2, a);
    m1 = lt ? a : m1;
}

// ==== int8 remnant kept for the template ====
// rs_init_kernel keeps its template <int MSG_FP> form; the text below (typedef i8,
// rs_quant6, template rs_msg_put<MSG_FP>) lets that template definition compile.
// Only rs_init_kernel<1> is launched; the <0> (int8) path, including the tail of
// the "if (MSG_FP)" branch, is never instantiated (tests/test_init_kernel_static.py).
typedef signed char i8;
__device__ __forceinline__ i8 rs_quant6(float x) {
    float qi = fminf(fmaxf(__fmul_rn(x, 6.0f), -120.0f), 120.0f);
    return (i8)floorf(__fadd_rn(qi, 0.5f));
}
template <int MSG_FP>
__device__ __forceinline__ void rs_msg_put(void *__restrict__ base,
                                           size_t idx, float v) {
    if (MSG_FP) { ((float *__restrict__)base)[idx] = v; return; }
    ((i8 *__restrict__)base)[idx] = rs_quant6(v);
}

// ---------------------------------------------------------------- init
// One 256-thread block per shot; follows the megakernel init:
// mu = lam[ebit[e]] stored directly as fp32 (the reference's int8 arm stores
// quant6(lam[ebit[e]])), M = lam, best_eh = 0, best_w = INF(DT fp32),
// counters zero, leg=0, n_it=pre_iter, legs_run=1 (loop-top increment),
// act = identity, A_dev = S, host mirror = S.
template <int MSG_FP>
__global__ void rs_init_kernel(
    i8 *__restrict__ mu, float *__restrict__ M, float *__restrict__ best_eh,
    float *__restrict__ best_w, int *__restrict__ leg, int *__restrict__ it,
    int *__restrict__ n_it, int *__restrict__ nconv, int *__restrict__ legs_run,
    int *__restrict__ iters_run, int *__restrict__ mism,
    unsigned char *__restrict__ active, int *__restrict__ act,
    int *__restrict__ A_dev, int *__restrict__ A_mirror,
    const float *__restrict__ lam, const int *__restrict__ ebit,
    int *__restrict__ leg_reset,
    int S, int E, int N, int pre_iter) {
    int s = blockIdx.x;
    int t = threadIdx.x;
    size_t se = (size_t)s * (size_t)E;
    size_t sn = (size_t)s * (size_t)N;
    for (int e = t; e < E; e += 256) {
        rs_msg_put<MSG_FP>(mu, se + (size_t)e, lam[ebit[e]]);
    }
    for (int b = t; b < N; b += 256) {
        M[sn + b] = lam[b];
        best_eh[sn + b] = 0.0f;
    }
    if (t == 0) {
        best_w[s] = RS_INF;
        leg[s] = 0;
        it[s] = 0;
        n_it[s] = pre_iter;
        nconv[s] = 0;
        legs_run[s] = pre_iter > 0 ? 1 : 0;
        iters_run[s] = 0;
        mism[s] = 0;
        active[s] = 1;
        act[s] = s;
        if (leg_reset) leg_reset[s] = 0;    // leg-boundary reset flag pool
        if (s == 0) {
            A_dev[0] = S;
            *A_mirror = S;            // pinned host mirror (UVA zero-copy)
        }
    }
}

// ---------------------------------------------------------------- check
// warp-per-(active shot, check); lanes stride the (degree-sorted) edge list.
// Math = the megakernel check pass. Bound = A_dev*C; grid sized by host upper bound.
// rs_check_warp is the body factored out (shared verbatim by rs_check_step
// and the RS_FUSED_CC fused kernel -> identical math by construction).
// RELAY_MSG: MSG_FP=1 reads/writes f32 messages directly (accessors).
__device__ __forceinline__ void rs_check_warp(
    int s, int c, int lane, const float *__restrict__ mu, float *__restrict__ nu,
    const int *__restrict__ cedge, const int *__restrict__ deg,
    const unsigned char *__restrict__ syn, float ms, int E, int C,
    int MAXDEG_C) {
    int d = deg[c];
    const int *crow = cedge + (size_t)c * (size_t)MAXDEG_C;
    const void *mu_s = rs_msg_row_const(mu, (size_t)s, (size_t)E);
    float m1 = RS_INF, m2 = RS_INF;
    int par = 0;
    for (int k = lane; k < d; k += 32) {
        int e = crow[k];
        float v = rs_msg_get(mu_s, (size_t)e);
        par ^= (v < 0.0f) ? 1 : 0;
        rs_two_min(fabsf(v), m1, m2);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om1 = __shfl_xor_sync(0xffffffffu, m1, off);
        float om2 = __shfl_xor_sync(0xffffffffu, m2, off);
        int op = __shfl_xor_sync(0xffffffffu, par, off);
        par ^= op;
        float n1 = fminf(m1, om1);
        float n2 = fminf(fmaxf(m1, om1), fminf(m2, om2));
        m1 = n1;
        m2 = n2;
    }
    float min1 = m1, min2 = m2;
    int neg_par = par;
    float ssign = (syn[(size_t)s * C + c] == 0) ? 1.0f : -1.0f;
    float check_sign = (neg_par == 0) ? 1.0f : -1.0f;
    void *nu_s = rs_msg_row(nu, (size_t)s, (size_t)E);
    for (int k = lane; k < d; k += 32) {
        int e = crow[k];
        float v = rs_msg_get(mu_s, (size_t)e);
        float a = fabsf(v);
        float self_sign = (v >= 0.0f) ? 1.0f : -1.0f;
        float sign_others = check_sign * self_sign;
        float min_others = (a == min1) ? min2 : min1;
        min_others = (min_others >= RS_INF) ? 0.0f : min_others;
        float nu_v = ms * ssign * sign_others * min_others;
        rs_msg_put(nu_s, (size_t)e, nu_v);
    }
}

__global__ void rs_check_step(
    const float *__restrict__ mu, float *__restrict__ nu,
    const int *__restrict__ cedge, const int *__restrict__ deg,
    const unsigned char *__restrict__ syn, const int *__restrict__ act,
    const int *__restrict__ A_dev, float ms, int E, int C, int MAXDEG_C) {
    int A = *A_dev;
    long long gw = (long long)blockIdx.x * (long long)(blockDim.x >> 5)
                   + (threadIdx.x >> 5);
    if (gw >= (long long)A * (long long)C) return;
    int i = (int)(gw / C);
    int c = (int)(gw - (long long)i * (long long)C);
    rs_check_warp(act[i], c, threadIdx.x & 31, mu, nu, cedge, deg,
                          syn, ms, E, C, MAXDEG_C);
}

// ---------------------------------------------------------------- var
// lane-per-(active shot, bit); incoming accumulation caliber:
//   SPLITK=1 (default, OFF): k-ascending serial fp32 chain -- the bitwise
//       requirement (matches the Triton reference PTX link-for-link).
//   SPLITK>1 (RS_VAR_SPLITK, default OFF): split-k relaxation, see the
//       OPT SWITCHES header block. Both FMA calibers (MODE 3 PTX-exact and
//       MODE 0/1/2) get the same split treatment; every other op is
//       op-for-op the serial caliber of the same FMA_MODE.
// gamma row indexed by the shot's GLOBAL leg.
template <int P>
__device__ __forceinline__ float rs_split_merge(const float *part) {
    // FIXED-order pairwise merge (deterministic; NOT the reference's serial
    // order -- that divergence is the documented, by-design relaxation)
    if (P == 2) return __fadd_rn(part[0], part[1]);
    if (P == 3) return __fadd_rn(__fadd_rn(part[0], part[1]), part[2]);
    return __fadd_rn(__fadd_rn(part[0], part[1]),
                     __fadd_rn(part[2], part[3]));   // P == 4, balanced tree
}

// ------------------------------------------------------- var, CSR index
// RELAY_VAR_CSR: address-stream variant of the var
// segment. bptr (N+1) / bedges (E) compact per-bit adjacency replaces the
// (MAXDEG_B, N) bedgeT gather: erow = bedges + bptr[b], degree d =
// bptr[b+1] - bptr[b], and erow[k] == bedgeT[k*N + b] for every k < d
// (host build asserts trailing padding, so compact j == padded k; slots
// k >= d were -1 padding whose adds the serial chain skipped). Arithmetic
// is copied op-for-op from the bedgeT form of the same (FMA_MODE, SPLITK):
// the dequant-FMA accumulation links, Eq4 caliber, write-back FMA and
// quantizer are identical -> bitwise-identical output by construction.
// The compiled CSR form is the register-staged VSTG kernel below.

// ------------------------------------------------ var CSR, RS_VSTG
// Register-staged CSR var body (see the RS_VSTG header block for the
// mechanism, the A_ub -> VCAP selection and the equivalence argument).
template <int FMA_MODE, int SPLITK, int VCAP>
__device__ __forceinline__ void rs_var_body_csr_vstg(
    int s, int b, void *__restrict__ mu_s, const void *__restrict__ nu_s,
    float *__restrict__ M, const float *__restrict__ lam,
    const float *__restrict__ gam, const int *__restrict__ bptr,
    const int *__restrict__ bedges, int N) {
    int p0 = bptr[b];
    int d = bptr[b + 1] - p0;
    const int *erow = bedges + p0;
    float lam_v = lam[b];
    float gam_v = gam[b];
    float mprev = M[(size_t)s * (size_t)N + b];
    float incoming = 0.0f;
    // RELAY_MSG: the staged element is the raw f32 message word --
    // compile-time indices only -> registers.
    typedef float msg_t;
    msg_t stg[VCAP];
    if (SPLITK > 1) {
        float part[SPLITK];
#pragma unroll
        for (int p = 0; p < SPLITK; ++p) part[p] = 0.0f;
        // k-ascending global walk dispatched to part[k % SPLITK]: each part
        // chain visits its k's ascending -- the SAME per-part serial order
        // as the round-robin k = p + kk*SPLITK loop of the unstaged CSR body.
#pragma unroll
        for (int k = 0; k < VCAP; ++k) {
            if (k < d) {
                int e = erow[k];
                msg_t nv = ((const msg_t *)nu_s)[e];
                stg[k] = nv;
                if (FMA_MODE == 3)
                    part[k % SPLITK] = rs_msg_accv3(
                        part[k % SPLITK], nv);
                else
                    part[k % SPLITK] = rs_msg_accv(
                        part[k % SPLITK], nv);
            }
        }
        for (int k = VCAP; k < d; ++k) {            // tail (d > VCAP only)
            int e = erow[k];
            if (FMA_MODE == 3)
                part[k % SPLITK] = rs_msg_acc3(part[k % SPLITK],
                                                       nu_s, (size_t)e);
            else
                part[k % SPLITK] = rs_msg_acc(part[k % SPLITK],
                                                      nu_s, (size_t)e);
        }
        incoming = rs_split_merge<SPLITK>(part);
    } else {
        // SPLITK == 1 serial chain, unrolled-guard form of the k < d loop.
#pragma unroll
        for (int k = 0; k < VCAP; ++k) {
            if (k < d) {
                int e = erow[k];
                msg_t nv = ((const msg_t *)nu_s)[e];
                stg[k] = nv;
                if (FMA_MODE == 3)
                    incoming = rs_msg_accv3(incoming, nv);
                else
                    incoming = rs_msg_accv(incoming, nv);
            }
        }
        for (int k = VCAP; k < d; ++k) {            // tail (d > VCAP only)
            int e = erow[k];
            if (FMA_MODE == 3)
                incoming = rs_msg_acc3(incoming, nu_s, (size_t)e);
            else
                incoming = rs_msg_acc(incoming, nu_s, (size_t)e);
        }
    }
    float lam_bias;
    if (FMA_MODE == 0) {
        lam_bias = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, gam_v), lam_v),
                             __fmul_rn(gam_v, mprev));
    } else if (FMA_MODE == 1) {
        lam_bias = __fmaf_rn(gam_v, mprev,
                             __fmul_rn(__fsub_rn(1.0f, gam_v), lam_v));
    } else {
        // MODE 2 and the PTX-exact MODE 3 share this Eq4 caliber.
        lam_bias = __fmaf_rn(__fsub_rn(1.0f, gam_v), lam_v,
                             __fmul_rn(gam_v, mprev));
    }
    float posterior = __fadd_rn(lam_bias, incoming);
    float var_tot = __fadd_rn(lam_bias, incoming);   // Eq.(4) memory-bias prior Lambda=(1-g)*lam0+g*M
    M[(size_t)s * (size_t)N + b] = posterior;
    // Ring 2: read source swapped global gather -> stg[k] (same message
    // value, staged by THIS thread in ring 1); tail k >= VCAP keeps the
    // global re-read.
    if (FMA_MODE == 3) {
#pragma unroll
        for (int k = 0; k < VCAP; ++k) {
            if (k < d)
                rs_msg_put(mu_s, (size_t)erow[k],
                                   rs_msg_subv3(var_tot, stg[k]));
        }
        for (int k = VCAP; k < d; ++k) {
            int e = erow[k];
            rs_msg_put(mu_s, (size_t)e,
                               rs_msg_sub3(var_tot, nu_s, (size_t)e));
        }
        return;
    }
#pragma unroll
    for (int k = 0; k < VCAP; ++k) {
        if (k < d)
            rs_msg_put(mu_s, (size_t)erow[k],
                               rs_msg_subv(var_tot, stg[k]));
    }
    for (int k = VCAP; k < d; ++k) {
        int e = erow[k];
        rs_msg_put(mu_s, (size_t)e,
                           rs_msg_sub(var_tot, nu_s, (size_t)e));
    }
}

// RS_VSTG kernel: same lane-per-(active shot, bit) decomposition and
// gamma-row indexing as rs_var_step_csr; only the ring-1/ring-2 load source
// differs (see rs_var_body_csr_vstg).
template <int FMA_MODE, int SPLITK, int VCAP>
__global__ void rs_var_step_csr_vstg(
    float *__restrict__ mu, const float *__restrict__ nu, float *__restrict__ M,
    const float *__restrict__ lam, const float *__restrict__ gamma_all,
    const int *__restrict__ bptr, const int *__restrict__ bedges,
    const int *__restrict__ leg, const int *__restrict__ act,
    const int *__restrict__ A_dev, int E, int N) {
    int A = *A_dev;
    long long task = (long long)blockIdx.x * (long long)blockDim.x
                     + threadIdx.x;
    if (task >= (long long)A * (long long)N) return;
    int i = (int)(task / N);
    int b = (int)(task - (long long)i * (long long)N);
    int s = act[i];
    const int leg_s = __ldg(&leg[s]);            // warp-uniform for 32 conseq bits
    const float *gam = gamma_all + (size_t)leg_s * (size_t)N;
    rs_var_body_csr_vstg<FMA_MODE, SPLITK, VCAP>(
        s, b, rs_msg_row(mu, (size_t)s, (size_t)E),
        rs_msg_row_const(nu, (size_t)s, (size_t)E), M, lam, gam,
        bptr, bedges, N);
}

// ---------------------------------------------------------------- conv
// warp-per-(active shot, check): parity of hard(M<0) over the check's BIT
// slots (cbit table), residual = par ^ syn, atomicAdd into mism[s]
// (integer-exact). rs_conv_warp is the body
// factored out (shared verbatim by rs_conv_step and the RS_FUSED_CC fused
// kernel -> identical math by construction).
__device__ __forceinline__ void rs_conv_warp(
    int s, int c, int lane, const float *__restrict__ M,
    const int *__restrict__ cbit, const int *__restrict__ deg,
    const unsigned char *__restrict__ syn, int *__restrict__ mism,
    int N, int C, int MAXDEG_C) {
    int d = deg[c];
    const int *crow = cbit + (size_t)c * (size_t)MAXDEG_C;
    const float *m_s = M + (size_t)s * (size_t)N;
    int par = 0;
    for (int k = lane; k < d; k += 32) {
        int b = crow[k];
        par ^= (m_s[b] < 0.0f) ? 1 : 0;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        par ^= __shfl_xor_sync(0xffffffffu, par, off);
    }
    if (lane == 0) {
        int sy = syn[(size_t)s * C + c];
        atomicAdd(&mism[s], (par & 1) ^ (int)sy);
    }
}

// ------------------------------------------------------- fused conv+check
// rs_fused_cc: one launch computes conv(i) AND check(i+1)
// (both depend only on the post-var(i) state; see the rs_fused_cc header note).
// Warps [0, A*C) = conv (issued first: its mism atomicAdds gate the
// capture launch that follows), warps [A*C, 2*A*C) = check. Bodies are the
// SAME __device__ functions the standalone kernels use -- math unchanged,
// expected bitwise-identical to the unfused sequence (extra stale-act nu
// writes are never read; shot buffers are private).
__global__ void rs_fused_cc(
    const float *__restrict__ mu, float *__restrict__ nu,
    const int *__restrict__ cedge, const int *__restrict__ cbit,
    const int *__restrict__ deg, const unsigned char *__restrict__ syn,
    const float *__restrict__ M, int *__restrict__ mism,
    const int *__restrict__ act, const int *__restrict__ A_dev, float ms,
    int E, int N, int C, int MAXDEG_C) {
    int A = *A_dev;
    // div32: gw < 2*A*C <= 2*S*C = 2*512*1103 = 1,129,472 < 2^31
    // (x1.90 margin; overflow needs S >= 973,473 >> rs_control's 1024 cap)
    // -- non-negative int division identical in 32/64-bit domains.
    int gw = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int AC = A * C;
    if (gw >= 2 * AC) return;
    int lane = threadIdx.x & 31;
    if (gw < AC) {
        int i = gw / C;
        int c = gw - i * C;
        rs_conv_warp(act[i], c, lane, M, cbit, deg, syn, mism, N, C,
                     MAXDEG_C);
    } else {
        int g2 = gw - AC;
        int i = g2 / C;
        int c = g2 - i * C;
        rs_check_warp(act[i], c, lane, mu, nu, cedge, deg, syn, ms,
                              E, C, MAXDEG_C);
    }
}

// ---------------------------------------------------------------- capture
// 256 threads per shot (reference BLOCK); only active shots with mism==0.
// w_vec accumulation: thread t serially sums val(t + b0*256) over ascending
// b0 tiles -- element order identical to the reference's w_vec += per tile.
// Tree = WTREE=0 order (checked against a Triton tl.sum reference).
// improve = w < best_w (strict), then best_eh = negb (1.0/0.0 fp32).
// The A-bucketed rs_capture_act below carries the capture body.

// ------------------------------------------------ capture, A-bucketed act
// RS_GRAPHS (host selects via launcher use_act=1 ONLY on
// the graph path). Same per-shot body as rs_capture above, but the
// block enumerates the ACTIVE list: i = blockIdx.x, s = act[i]; blocks with
// i >= *A_dev return before touching any memory (the eager path sizes the
// grid with the stale A_host upper bound and gets the same kind of no-op
// overshoot; a captured graph freezes the grid at the pow2 bucket ceiling
// and the kernel reads the LIVE A_dev/act[] at execution time). Retired
// shots only lose their already-no-op early-return block (!active /
// mism != 0), so for every surviving shot the arithmetic is instruction-
// for-instruction the rs_capture body -> bitwise-neutral by construction.
// The body below the guard block is copied VERBATIM from rs_capture (the
// default-path kernel stays untouched; do not refactor one without the
// other).
template <int WTREE>
__global__ void rs_capture_act(
    const float *__restrict__ M, const float *__restrict__ wllr,
    float *__restrict__ best_eh, float *__restrict__ best_w,
    float *__restrict__ w_dbg, const int *__restrict__ mism,
    const unsigned char *__restrict__ active,
    const int *__restrict__ act, const int *__restrict__ A_dev,
    int S, int N) {
    int i = blockIdx.x;
    if (i >= *A_dev) return;                 // live active-list bound
    int s = act[i];
    if (s < 0 || s >= S) return;             // defensive (never taken)
    if (!active[s]) return;
    if (mism[s] != 0) return;
    const float *m_s = M + (size_t)s * (size_t)N;
    float part = 0.0f;
    for (int b = threadIdx.x; b < N; b += 256) {
        float v = (m_s[b] < 0.0f) ? wllr[b] : 0.0f;
        part = __fadd_rn(part, v);
    }
    // warp butterfly (xor 16..1) -- all lanes hold the warp total
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        part = __fadd_rn(part, __shfl_xor_sync(0xffffffffu, part, off));
    }
    __shared__ float wpart[8];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) wpart[warp] = part;
    __syncthreads();
    float w;
    if (WTREE == 0) {
        // butterfly over the 8 warp partials on lanes 0..7 of warp 0
        if (warp == 0) {
            float v = (lane < 8) ? wpart[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
            }
            if (lane == 0) wpart[0] = v;
        }
        __syncthreads();
        w = wpart[0];
    } else {
        if (threadIdx.x == 0) {
            float v = 0.0f;
            for (int i2 = 0; i2 < 8; ++i2) v = __fadd_rn(v, wpart[i2]);
            wpart[0] = v;
        }
        __syncthreads();
        w = wpart[0];
    }
    if (w_dbg != nullptr) w_dbg[s] = w;      // optional debug output
    bool improve = w < best_w[s];
    if (improve) {
        float *beh = best_eh + (size_t)s * (size_t)N;
        for (int b = threadIdx.x; b < N; b += 256)
            beh[b] = (m_s[b] < 0.0f) ? 1.0f : 0.0f;
        if (threadIdx.x == 0) best_w[s] = w;
    }
}

// ---------------------------------------------------------------- control
// ONE block, thread-per-shot (S <= 1024). Reference loop semantics
// (the corresponding megakernel control blocks):
//   iters_run += 1 (loop-top); leg_conv = (mism == 0);
//   leg ends iff mism==0 (while-leg break) or it+1 >= n_it (budget);
//   at leg end: nconv += leg_conv; leg += 1; retire if leg >= n_legs;
//     new n_it = set_max_iter (new leg >= 1), zeroed if nconv >= stop_nconv;
//     legs_run += (n_it > 0); it = 0; retire if n_it == 0.
//   Otherwise it += 1 (stay in leg).
// Then: mism re-zero (next iteration), ordered compaction of the active
// list (deterministic scan), A_dev + pinned mirror + hist[iter_idx].
// RS_GRAPHS: iter_dev (non-null) switches the hist write to a
// device-side counter -- hist[*iter_dev] = acc, then (*iter_dev)++. Used
// only by the graph path (a captured graph re-bakes the scalar iter_idx on
// every replay). iter_dev == nullptr -> the hist[iter_idx] write below
// (eager form).
__global__ void rs_control(
    int *__restrict__ leg, int *__restrict__ it, int *__restrict__ n_it,
    int *__restrict__ nconv, int *__restrict__ legs_run,
    int *__restrict__ iters_run, int *__restrict__ mism,
    unsigned char *__restrict__ active, int *__restrict__ act,
    int *__restrict__ A_dev, int *__restrict__ A_mirror,
    int *__restrict__ hist, int *__restrict__ iter_dev, int S, int n_legs,
    int pre_iter, int set_max_iter, int stop_nconv, int iter_idx,
    int *__restrict__ leg_reset) {
    __shared__ int wtot[33];
    __shared__ int boff[33];
    int t = threadIdx.x;
    int nw = blockDim.x >> 5;
    int keep = 0;
    // ONLY active shots advance (retired shots must not accumulate iters or
    // treat their zeroed mism as a convergence)
    if (leg_reset && t < S) leg_reset[t] = 0;  // leg reset: clear-then-set below (set wins)
    if (t < S && active[t]) {
        iters_run[t] += 1;
        int m = mism[t];
        int my_it = it[t];
        int my_nit = n_it[t];
        if (m == 0 || my_it + 1 >= my_nit) {
            if (m == 0) nconv[t] += 1;              // leg_conv
            int nl = leg[t] + 1;
            leg[t] = nl;
            if (nl >= n_legs) {
                active[t] = 0;                      // schedule exhausted
            } else {
                int nb = (nl == 0) ? pre_iter : set_max_iter;
                if (nconv[t] >= stop_nconv) nb = 0; // EARLY_EXIT retirement
                n_it[t] = nb;
                it[t] = 0;
                if (nb > 0) {
                    legs_run[t] += 1;
                    keep = 1;
                    if (leg_reset) leg_reset[t] = 1;  // leg reset: mu<-init(lam) at leg start
                } else {
                    active[t] = 0;
                }
            }
        } else {
            it[t] = my_it + 1;
            keep = 1;
        }
        mism[t] = 0;                                // ready for next conv
    }
    // ---- ordered compaction (all threads participate) ----
    unsigned bal = __ballot_sync(0xffffffffu, keep != 0);
    int lane = t & 31;
    int warp = t >> 5;
    int prefix = __popc(bal & ((lane == 31) ? 0xffffffffu
                                            : ((1u << (lane + 1)) - 1))) ;
    // exclusive prefix: lanes BELOW this lane
    prefix = prefix - (keep ? 1 : 0);
    if (lane == 0) wtot[warp] = __popc(bal);
    __syncthreads();
    if (t == 0) {
        int acc = 0;
        for (int w = 0; w < nw; ++w) {
            boff[w] = acc;
            acc += wtot[w];
        }
        boff[nw] = acc;
        A_dev[0] = acc;
        *A_mirror = acc;                            // pinned host mirror
        if (iter_dev != nullptr) {
            // graph path: device-side iteration counter (one hist slot
            // per control invocation; overshoot iterations write acc = 0
            // exactly like the eager path's stale-grid iterations).
            int ii = *iter_dev;
            if (hist != nullptr) hist[ii] = acc;
            *iter_dev = ii + 1;
        } else if (hist != nullptr && iter_idx >= 0) {
            hist[iter_idx] = acc;
        }
    }
    __syncthreads();
    if (keep) {
        act[boff[warp] + prefix] = t;
    }
}

// ---------------------------------------------- capture+control fold
// RS_CTRL_FOLD: one merged launch per iteration in place of the
// rs_capture_act + rs_control pair (the production per-iteration path).
// Kernel launches (graph nodes) per iteration: 4 (var, fused,
// capture+control, leg reset); the fold makes capture and control one launch.
//
// Ordering proof (why this is race-free without a grid barrier):
//   * control reads {leg, it, n_it, nconv, legs_run, iters_run, mism,
//     active} -- written by rs_init / rs_fused_cc of the SAME iteration
//     (stream-ordered, visible at kernel entry). It does NOT read any
//     capture output: capture writes {best_eh, best_w, w_dbg}, a set
//     disjoint from every control input.
//   * the hazard is control WRITING {act, A_dev, active, mism} while other
//     capture blocks still READ them. Resolved by the classic last-block
//     pattern: every block finishes its capture share (or skips it), then
//     __threadfence + atomicInc; ONLY the block that observes the final
//     count runs the control state machine. Early-exit capture blocks fall
//     through to the counter (they must be counted), they never spin --
//     retired blocks release their resources, so the pattern is
//     deadlock-free at ANY residency (MPS co-residency safe, unlike a
//     spin-on-all-blocks barrier).
//   * control's writes are consumed by the NEXT launch on the same stream
//     (kernel-boundary visibility). ctr[0] is reset to 0 by the last block,
//     so each merged launch leaves the counter zeroed for the next one; the
//     host additionally zeroes it once per decode_round (outside capture
//     windows).
//
// Control body = rs_control copied VERBATIM except: the <<<1,S>>> single
// pass becomes strided passes of blockDim.x (capture blocks are 256-thread,
// S can exceed blockDim; production S=512 -> 2 passes) with the compaction
// offset carried across passes in shared memory. Per-shot arithmetic is
// per-thread independent and identical; act[] content is written in the
// same global ascending shot order; A_dev/A_mirror/hist are written once by
// thread 0 of the last block after all passes. Outputs are bitwise equal to
// the separate-launch pair by construction (checked bitwise).
template <int WTREE>
__global__ void rs_capture_ctrl(
    const float *__restrict__ M, const float *__restrict__ wllr,
    float *__restrict__ best_eh, float *__restrict__ best_w,
    float *__restrict__ w_dbg, int *__restrict__ mism,
    unsigned char *__restrict__ active, int *__restrict__ act,
    int *__restrict__ A_dev, int S, int N, int *__restrict__ leg,
    int *__restrict__ it, int *__restrict__ n_it, int *__restrict__ nconv,
    int *__restrict__ legs_run, int *__restrict__ iters_run,
    int *__restrict__ A_mirror, int *__restrict__ hist,
    int *__restrict__ iter_dev, int n_legs, int pre_iter, int set_max_iter,
    int stop_nconv, int iter_idx, unsigned int *__restrict__ ctr,
    int *__restrict__ leg_reset) {
    // ---- capture part (rs_capture_act body, guards fall through) ----
    int i = blockIdx.x;
    if (i < *A_dev) {
        int s = act[i];
        if (s >= 0 && s < S && active[s] && mism[s] == 0) {
            const float *m_s = M + (size_t)s * (size_t)N;
            float part = 0.0f;
            for (int b = threadIdx.x; b < N; b += 256) {
                float v = (m_s[b] < 0.0f) ? wllr[b] : 0.0f;
                part = __fadd_rn(part, v);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                part = __fadd_rn(part, __shfl_xor_sync(0xffffffffu, part, off));
            }
            __shared__ float wpart[8];
            int warp = threadIdx.x >> 5;
            int lane = threadIdx.x & 31;
            if (lane == 0) wpart[warp] = part;
            __syncthreads();
            float w;
            if (WTREE == 0) {
                if (warp == 0) {
                    float v = (lane < 8) ? wpart[lane] : 0.0f;
#pragma unroll
                    for (int off = 4; off > 0; off >>= 1) {
                        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
                    }
                    if (lane == 0) wpart[0] = v;
                }
                __syncthreads();
                w = wpart[0];
            } else {
                if (threadIdx.x == 0) {
                    float v = 0.0f;
                    for (int i2 = 0; i2 < 8; ++i2) v = __fadd_rn(v, wpart[i2]);
                    wpart[0] = v;
                }
                __syncthreads();
                w = wpart[0];
            }
            if (w_dbg != nullptr) w_dbg[s] = w;
            bool improve = w < best_w[s];
            if (improve) {
                float *beh = best_eh + (size_t)s * (size_t)N;
                for (int b = threadIdx.x; b < N; b += 256)
                    beh[b] = (m_s[b] < 0.0f) ? 1.0f : 0.0f;
                if (threadIdx.x == 0) best_w[s] = w;
            }
        }
    }
    // ---- last-block barrier ----
    __threadfence();
    __syncthreads();
    __shared__ int am_last;
    if (threadIdx.x == 0) {
        unsigned int d = atomicInc(ctr, (unsigned int)gridDim.x);
        am_last = (d == (unsigned int)gridDim.x - 1u);
    }
    __syncthreads();
    if (!am_last) return;
    // ---- control part (rs_control body, strided passes, carried prefix) ----
    __shared__ int wtot[33];
    __shared__ int boff[33];
    __shared__ int carry;
    int nw = blockDim.x >> 5;
    if (threadIdx.x == 0) carry = 0;
    __syncthreads();
    for (int base = 0; base < S; base += (int)blockDim.x) {
        int t = base + (int)threadIdx.x;
        int keep = 0;
        if (leg_reset && t < S) leg_reset[t] = 0;  // leg reset: clear-then-set below
        // ONLY active shots advance (retired shots must not accumulate iters
        // or treat their zeroed mism as a convergence) -- verbatim
        if (t < S && active[t]) {
            iters_run[t] += 1;
            int m = mism[t];
            int my_it = it[t];
            int my_nit = n_it[t];
            if (m == 0 || my_it + 1 >= my_nit) {
                if (m == 0) nconv[t] += 1;          // leg_conv
                int nl = leg[t] + 1;
                leg[t] = nl;
                if (nl >= n_legs) {
                    active[t] = 0;                  // schedule exhausted
                } else {
                    int nb = (nl == 0) ? pre_iter : set_max_iter;
                    if (nconv[t] >= stop_nconv) nb = 0;  // EARLY_EXIT retire
                    n_it[t] = nb;
                    it[t] = 0;
                    if (nb > 0) {
                        legs_run[t] += 1;
                        keep = 1;
                        if (leg_reset) leg_reset[t] = 1;  // leg reset: leg rollover
                    } else {
                        active[t] = 0;
                    }
                }
            } else {
                it[t] = my_it + 1;
                keep = 1;
            }
            mism[t] = 0;                            // ready for next conv
        }
        // ---- ordered compaction (all threads participate) ----
        unsigned bal = __ballot_sync(0xffffffffu, keep != 0);
        int lane = threadIdx.x & 31;
        int warp = threadIdx.x >> 5;
        int prefix = __popc(bal & ((lane == 31) ? 0xffffffffu
                                                : ((1u << (lane + 1)) - 1)));
        prefix = prefix - (keep ? 1 : 0);
        if (lane == 0) wtot[warp] = __popc(bal);
        __syncthreads();
        if (threadIdx.x == 0) {
            int acc = carry;
            for (int w = 0; w < nw; ++w) {
                boff[w] = acc;
                acc += wtot[w];
            }
            boff[nw] = acc;
            carry = acc;
        }
        __syncthreads();
        if (keep) {
            act[boff[warp] + prefix] = t;
        }
        __syncthreads();   // reuse wtot/boff/carry on the next pass
    }
    if (threadIdx.x == 0) {
        A_dev[0] = carry;
        *A_mirror = carry;                          // pinned host mirror
        if (iter_dev != nullptr) {
            int ii = *iter_dev;
            if (hist != nullptr) hist[ii] = carry;
            *iter_dev = ii + 1;
        } else if (hist != nullptr && iter_idx >= 0) {
            hist[iter_idx] = carry;
        }
        ctr[0] = 0u;     // self-reset: next merged launch observes zero
    }
}

// ------------------------------------------------ leg-boundary reset
// (arXiv:2506.01779 Algorithm 1 line 3 and the reference Rust decoder's
// decode_inner(initialize=true) in relay.rs): at EVERY leg
// start the v->c messages restart from init(lambda0) and only the posterior M
// is carried across legs. Native mechanism: rs_control / rs_capture_ctrl set
// leg_reset[s] at the leg rollover; THIS kernel (launched once per iteration,
// right after control, before the next iteration's check/var) performs the
// reset for flagged shots: for every edge e of every check c,
//   mu_s[e] <- init(lam[ebit[e]])          (the Rust mu <- lambda0 reset)
//   nu_s[e] <- quantized check message computed FROM init(lambda) values
// (identical op sequence to rs_check_warp's math, same lane/butterfly order,
// bitwise-equal to what the leg's first check would produce; writing nu here
// makes the FUSED path exact -- its boundary check already ran inside
// fused_cc before control knew about the rollover). Clearing is done by
// control at the next iteration's entry (avoids intra-launch cross-warp
// clear races). Unflagged shots: warps return immediately.
__device__ __forceinline__ float rs_msg_init(float lam_b) {
    return lam_b;
}

__device__ __forceinline__ void rs_leg_reset_warp(
    int s, int c, int lane, void *__restrict__ mu, void *__restrict__ nu,
    const float *__restrict__ lam, const int *__restrict__ ebit,
    const int *__restrict__ cedge, const int *__restrict__ deg,
    const unsigned char *__restrict__ syn, float ms, int E, int C,
    int MAXDEG_C) {
    int d = deg[c];
    const int *crow = cedge + (size_t)c * (size_t)MAXDEG_C;
    void *mu_s = rs_msg_row(mu, (size_t)s, (size_t)E);
    void *nu_s = rs_msg_row(nu, (size_t)s, (size_t)E);
    float m1 = RS_INF, m2 = RS_INF;
    int par = 0;
    for (int k = lane; k < d; k += 32) {
        int e = crow[k];
        float v = rs_msg_init(lam[ebit[e]]);
        par ^= (v < 0.0f) ? 1 : 0;
        rs_two_min(fabsf(v), m1, m2);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om1 = __shfl_xor_sync(0xffffffffu, m1, off);
        float om2 = __shfl_xor_sync(0xffffffffu, m2, off);
        int op = __shfl_xor_sync(0xffffffffu, par, off);
        par ^= op;
        float n1 = fminf(m1, om1);
        float n2 = fminf(fmaxf(m1, om1), fminf(m2, om2));
        m1 = n1;
        m2 = n2;
    }
    float min1 = m1, min2 = m2;
    float ssign = (syn[(size_t)s * C + c] == 0) ? 1.0f : -1.0f;
    float check_sign = (par == 0) ? 1.0f : -1.0f;
    for (int k = lane; k < d; k += 32) {
        int e = crow[k];
        float v = rs_msg_init(lam[ebit[e]]);
        float a = fabsf(v);
        float self_sign = (v >= 0.0f) ? 1.0f : -1.0f;
        float sign_others = check_sign * self_sign;
        float min_others = (a == min1) ? min2 : min1;
        min_others = (min_others >= RS_INF) ? 0.0f : min_others;
        float nu_v = ms * ssign * sign_others * min_others;
        rs_msg_put(nu_s, (size_t)e, nu_v);
        rs_msg_put(mu_s, (size_t)e, rs_msg_init(lam[ebit[e]]));
    }
}

__global__ void rs_leg_reset_step(
    void *__restrict__ mu, void *__restrict__ nu,
    const float *__restrict__ lam, const int *__restrict__ ebit,
    const int *__restrict__ cedge, const int *__restrict__ deg,
    const unsigned char *__restrict__ syn, const int *__restrict__ leg_reset,
    const int *__restrict__ act, const int *__restrict__ A_dev, float ms,
    int E, int C, int MAXDEG_C) {
    int A = *A_dev;
    long long gw = (long long)blockIdx.x * (long long)(blockDim.x >> 5)
                   + (threadIdx.x >> 5);
    if (gw >= (long long)A * (long long)C) return;
    int i = (int)(gw / C);
    int c = (int)(gw - (long long)i * (long long)C);
    int s = act[i];
    if (!leg_reset[s]) return;
    rs_leg_reset_warp(s, c, threadIdx.x & 31, mu, nu, lam, ebit, cedge,
                              deg, syn, ms, E, C, MAXDEG_C);
}

// ---------------------------------------------------------------- launchers
// RS_GRAPHS: every launcher takes cudaStream_t (3rd triple-bracket
// argument). stream == 0 is the legacy default stream.
// There is no msg_fp argument (fp32 only). Selector arguments accept ONLY
// the production value; anything else returns -2 (the bind.cpp wrappers
// TORCH_CHECK the same values first, so -2 is a defensive second line).
// Bad values are never folded to a default.
#define RS_ERR_SHAPE (-2)
extern "C" int launch_rs_init(void *mu, void *M, void *best_eh, void *best_w,
                              void *leg, void *it, void *n_it, void *nconv,
                              void *legs_run, void *iters_run, void *mism,
                              void *active, void *act, void *A_dev,
                              void *A_mirror, const void *lam, const void *ebit,
                              int S, int E, int N, int pre_iter,
                              cudaStream_t stream, const void *leg_reset) {
    rs_init_kernel<1><<<(unsigned)S, 256, 0, stream>>>(
        (i8 *)mu, (float *)M, (float *)best_eh, (float *)best_w,
        (int *)leg, (int *)it, (int *)n_it, (int *)nconv,
        (int *)legs_run, (int *)iters_run, (int *)mism,
        (unsigned char *)active, (int *)act, (int *)A_dev,
        (int *)A_mirror, (const float *)lam, (const int *)ebit,
        (int *)leg_reset, S, E, N, pre_iter);
    return (int)cudaGetLastError();
}

extern "C" int launch_rs_check(const void *mu, void *nu, const void *cedge,
                               const void *deg, const void *syn,
                               const void *act, const void *A_dev, float ms,
                               int E, int C, int MAXDEG_C,
                               int grid_blocks, int warps_per_block,
                               cudaStream_t stream) {
    dim3 grid((unsigned)grid_blocks), blk(32 * warps_per_block);
    rs_check_step<<<grid, blk, 0, stream>>>(
        (const float *)mu, (float *)nu, (const int *)cedge, (const int *)deg,
        (const unsigned char *)syn, (const int *)act, (const int *)A_dev,
        ms, E, C, MAXDEG_C);
    return (int)cudaGetLastError();
}

// RELAY_VAR_CSR + RS_VSTG launcher, production instances only:
// fma_mode == 3 (PTX-exact caliber), splitk == 1 (serial chain), vstg in
// {1, 2} -> rs_var_step_csr_vstg<3, 1, 16> / <3, 1, 32> (host RelayNative
// picks 1|2 by the A upper bound; both bitwise-identical, perf heuristic).
extern "C" int launch_rs_var_csr(
    void *mu, const void *nu, void *M, const void *lam,
    const void *gamma_all, const void *bptr, const void *bedges,
    const void *leg, const void *act, const void *A_dev, int E, int N,
    int fma_mode, int splitk, int grid_blocks, int threads_per_block,
    cudaStream_t stream, int vstg) {
    dim3 grid((unsigned)grid_blocks), blk((unsigned)threads_per_block);
    if (fma_mode != 3 || splitk != 1) return RS_ERR_SHAPE;
#define RS_VC (float *)mu, (const float *)nu, (float *)M, (const float *)lam, \
    (const float *)gamma_all, (const int *)bptr, (const int *)bedges,     \
    (const int *)leg, (const int *)act, (const int *)A_dev, E, N
    if (vstg == 1) {
        rs_var_step_csr_vstg<3, 1, 16><<<grid, blk, 0, stream>>>(RS_VC);
    } else if (vstg == 2) {
        rs_var_step_csr_vstg<3, 1, 32><<<grid, blk, 0, stream>>>(RS_VC);
    } else {
        return RS_ERR_SHAPE;
    }
#undef RS_VC
    return (int)cudaGetLastError();
}

// Leg-boundary reset launcher: same grid contract as rs_check
// (warp-per-(active shot, check)).
extern "C" int launch_rs_leg_reset(
    void *mu, void *nu, const void *lam, const void *ebit,
    const void *cedge, const void *deg, const void *syn,
    const void *leg_reset, const void *act, const void *A_dev, float ms,
    int E, int C, int MAXDEG_C, int grid_blocks, int warps_per_block,
    cudaStream_t stream) {
    dim3 grid((unsigned)grid_blocks), blk(32 * warps_per_block);
    rs_leg_reset_step<<<grid, blk, 0, stream>>>(
        (void *)mu, (void *)nu, (const float *)lam, (const int *)ebit,
        (const int *)cedge, (const int *)deg,
        (const unsigned char *)syn, (const int *)leg_reset,
        (const int *)act, (const int *)A_dev, ms, E, C, MAXDEG_C);
    return (int)cudaGetLastError();
}

// RS_FUSED_CC launcher. blockred is kept positionally but only 0 is
// accepted (no block-reduced instance is built).
extern "C" int launch_rs_fused_cc(
    const void *mu, void *nu, const void *cedge, const void *cbit,
    const void *deg, const void *syn, const void *M, void *mism,
    const void *act, const void *A_dev, float ms, int E, int N, int C,
    int MAXDEG_C, int grid_blocks, int warps_per_block,
    cudaStream_t stream, int blockred) {
    if (blockred != 0) return RS_ERR_SHAPE;
    dim3 grid((unsigned)grid_blocks), blk(32 * warps_per_block);
    rs_fused_cc<<<grid, blk, 0, stream>>>(
        (const float *)mu, (float *)nu, (const int *)cedge, (const int *)cbit,
        (const int *)deg, (const unsigned char *)syn, (const float *)M,
        (int *)mism, (const int *)act, (const int *)A_dev, ms, E, N, C,
        MAXDEG_C);
    return (int)cudaGetLastError();
}

// Capture launcher: only the A-bucketed rs_capture_act<0> instance remains
// (use_act must be 1, wtree must be 0). Production calls it only from the graph
// warm-up (scratch buffers); the per-iteration path uses rs_capture_ctrl.
extern "C" int launch_rs_capture(const void *M, const void *wllr,
                                 void *best_eh, void *best_w, void *w_dbg,
                                 const void *mism, const void *active, int S,
                                 int N, int wtree, const void *act,
                                 const void *A_dev, int use_act,
                                 int grid_blocks, cudaStream_t stream) {
    if (use_act != 1 || wtree != 0) return RS_ERR_SHAPE;
    dim3 grid((unsigned)grid_blocks);
    rs_capture_act<0><<<grid, 256, 0, stream>>>(
        (const float *)M, (const float *)wllr, (float *)best_eh,
        (float *)best_w, (float *)w_dbg, (const int *)mism,
        (const unsigned char *)active, (const int *)act,
        (const int *)A_dev, S, N);
    return (int)cudaGetLastError();
}

// RS_CTRL_FOLD: merged capture(act variant)+control launch. Grid =
// the same A upper bound the caller passes rs_capture's act variant (bucket
// ceiling on the graph path, stale A_host on the eager tail). Only the
// WTREE=0 instance remains.
extern "C" int launch_rs_capture_ctrl(
    const void *M, const void *wllr, void *best_eh, void *best_w, void *w_dbg,
    void *mism, const void *active, const void *act, const void *A_dev,
    int S, int N, int wtree, int grid_blocks, void *leg, void *it, void *n_it,
    void *nconv, void *legs_run, void *iters_run, void *A_mirror, void *hist,
    void *iter_dev, int n_legs, int pre_iter, int set_max_iter,
    int stop_nconv, int iter_idx, void *ctr, cudaStream_t stream,
    void *leg_reset) {
    if (grid_blocks < 1) return -1;
    if (wtree != 0) return RS_ERR_SHAPE;
    dim3 grid((unsigned)grid_blocks);
    rs_capture_ctrl<0><<<grid, 256, 0, stream>>>(
        (const float *)M, (const float *)wllr, (float *)best_eh,
        (float *)best_w, (float *)w_dbg, (int *)mism,
        (unsigned char *)active, (int *)act,
        (int *)A_dev, S, N, (int *)leg, (int *)it, (int *)n_it,
        (int *)nconv, (int *)legs_run, (int *)iters_run, (int *)A_mirror,
        (int *)hist, (int *)iter_dev, n_legs, pre_iter, set_max_iter,
        stop_nconv, iter_idx, (unsigned int *)ctr, (int *)leg_reset);
    return (int)cudaGetLastError();
}

extern "C" int launch_rs_control(void *leg, void *it, void *n_it, void *nconv,
                                 void *legs_run, void *iters_run, void *mism,
                                 void *active, void *act, void *A_dev,
                                 void *A_mirror, void *hist, void *iter_dev,
                                 int S, int n_legs, int pre_iter,
                                 int set_max_iter, int stop_nconv,
                                 int iter_idx, cudaStream_t stream,
                                 void *leg_reset) {
    int threads = ((S + 31) / 32) * 32;
    if (threads > 1024) return -1;                  // S <= 1024 supported
    rs_control<<<1, (unsigned)threads, 0, stream>>>(
        (int *)leg, (int *)it, (int *)n_it, (int *)nconv, (int *)legs_run,
        (int *)iters_run, (int *)mism, (unsigned char *)active, (int *)act,
        (int *)A_dev, (int *)A_mirror, (int *)hist, (int *)iter_dev, S,
        n_legs, pre_iter, set_max_iter, stop_nconv, iter_idx,
        (int *)leg_reset);
    return (int)cudaGetLastError();
}

// --------------------------------------------- RS_GRAPHS graph control
// Runtime-API CUDA Graph control (host wrappers gph_* in bind.cpp). Capture
// happens on a SIDE stream in cudaStreamCaptureModeThreadLocal and records
// WITHOUT executing (no state pollution during capture); replay goes on the
// caller's current (legacy default) stream, so node order = capture order =
// the eager per-iteration launch order. Failure policy (as in
// seam/gpu_driver/cuda_graph.py): any nonzero rc propagates to the host
// wrapper which raises; RelayNative does not fall back to eager launches.
extern "C" int launch_rs_gph_begin(cudaStream_t stream) {
    return (int)cudaStreamBeginCapture(
        stream, cudaStreamCaptureModeThreadLocal);
}
extern "C" int launch_rs_gph_end(cudaStream_t stream, cudaGraph_t *g) {
    return (int)cudaStreamEndCapture(stream, g);
}
extern "C" int launch_rs_gph_instantiate(cudaGraph_t g, cudaGraphExec_t *ex) {
    return (int)cudaGraphInstantiate(ex, g, 0ULL);
}
extern "C" int launch_rs_gph_launch(cudaGraphExec_t ex, cudaStream_t stream) {
    return (int)cudaGraphLaunch(ex, stream);
}
extern "C" int launch_rs_gph_destroy(cudaGraph_t g, cudaGraphExec_t ex) {
    int rc = 0;
    if (ex != nullptr) rc = (int)cudaGraphExecDestroy(ex);
    if (rc == 0 && g != nullptr) rc = (int)cudaGraphDestroy(g);
    return rc;
}
