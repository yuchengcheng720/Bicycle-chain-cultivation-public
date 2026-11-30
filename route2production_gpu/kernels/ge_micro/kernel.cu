// OSD per-instance full sequential Gauss-Jordan elimination -- device side
// only, native CUDA port of the Triton _ge_elim_kernel of osd/osd_gpu.py.
// This file includes ONLY cuda_runtime.h; all torch/host code lives in
// bind.cpp. ASCII-only comments (zh-CN locale
// Windows: host preprocessor reads UTF-8 bytes as GBK, trailing 0x5C can
// splice lines).
// ---------------------------------------------------------------------------
// This file holds the GE kernel the production OSD path launches,
// ge_elim_res_v10f_kernel, with its helpers and its launcher.
// ---------------------------------------------------------------------------
//
// Problem (the final state of A / used / piv_col is bit-identical to that
// of the Triton kernel's sequential sweep):
//   state: A (B, m, W) int64 row-bit-packed words (word W-1 bit0 = aug),
//          pi (B, n) int64 column order, used (B, m) int8 (bool view),
//          piv_col (B, m) int64 (pre-filled -1 by the host).
//   reference sweep, for j in 0..n-1 (pi order): c = pi[b, j];
//     piv = min row index r with bit c of row r set and !used[r];
//     if a pivot exists: used[piv] = 1, piv_col[piv] = c, and every other
//     row with bit c set (a "hit row") is XORed with the pivot row
//     (aug word included).
//   Hit rows are mutually independent (each only xors the pivot row, which
//   itself is unchanged in that step), so any parallel decomposition of the
//   XORs reaches the same terminal state as the serial order.
//
// Shared-memory caps (static): GE_SM_M=512 rows, GE_SM_W=160 words. Real
// shapes: m = 465/456, W = 89. The binding (bind.cpp) TORCH_CHECKs
// m <= 512, W <= 159.
#include <cuda_runtime.h>

#define GE_BIGROW 0x3FFFFFFF
#define GE_SM_M 512
#define GE_SM_W 160

// Block-wide min with broadcast, ONE barrier: warp reduce, leaders park
// partials in shared, syncthreads, then every thread locally min-reduces
// the <=32 partials (identical result on all threads -- no second barrier).
// Requires blockDim.x % 32 == 0 and blockDim.x <= 1024 (nwarps <= 32).
// NOTE: the caller owns the scratch array -- two consecutive calls
// within one event MUST use different arrays (the read loop of call j and
// the leader write of call j+1 have no barrier between them; warps fully
// above m skip the interleaving scan loop and would race a shared array).
__device__ __forceinline__ int ge_block_min(int v, int *red, int lane,
                                            int warp, int nwarps) {
    v = (int)__reduce_min_sync(0xffffffffu, (unsigned)v);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    v = GE_BIGROW;
#pragma unroll 4
    for (int i = 0; i < nwarps; ++i) v = min(v, red[i]);
    return v;
}


// ---------------------------------------------------------------------------
// ge_elim_res_v10f_kernel: resident, event-driven elimination.
// grid = (B,) (or a persistent grid_blocks < B wave loop); one CTA owns one
// instance b for the whole sweep.
//
// Event-driven sweep: positions without a pivot change no state, so between
// pivot events the matrix is frozen and the next event position is a pure
// function of the frozen state:
//
//   fp[r] = first pi-position q >= j at which unused row r has a set M-bit
//           (min over set bits col of invb[col], aug word excluded)
//   next event position q* = min over unused rows of fp[r]   (block argmin)
//
//   invariant (induction over events): at the top of each iteration every
//   unused row's fp_s[r] is exactly its first set pi-position >= j, or
//   GE_BIGROW if none. Base: fp init with threshold 0. Step: (a) rows not
//   hit at event q have fp >= q by the argmin, and fp != q (a bit at pi[q]
//   means hit), so fp >= q+1 = new j and unchanged bits keep it exact;
//   (b) hit-unused rows are recomputed from their POST-XOR words with
//   threshold q+1; (c) the pivot row leaves the unused set.
//
//   termination: q* >= n <=> NO unused row has any set M-bit at any
//   remaining position <=> no future pivot event is possible <=> A / used /
//   piv_col are already at their full-sweep final values. This is exact
//   and state-neutral: from there on the reference sweep only performs
//   no-pivot steps (no writes).
//
//   event step: piv = min unused row with fp == q (exactly the row the
//   reference column scan would elect); scan + shared-atomic compaction
//   builds the hit list (rows with a bit at pi[q], pivot included); the
//   XOR pass walks the compacted list warp-round-robin, and hit-UNUSED rows
//   get their fp recomputed from the post-XOR words. Ledger (ub/pb/used_s)
//   by thread 0. A defensive fp-repair branch (recompute fp >= q+1 for
//   unused rows claiming q without a bit) restores the invariant if it ever
//   broke, keeping the loop live instead of hanging -- dead code in a
//   correct build.
//
//   inverse permutation: invb_s (dynamic shared memory) is scattered once
//   per instance from pi (race-free since pi is bijective), so the per-bit
//   rank lookups of the fp walk are shared-memory reads.
//
// Per-event design:
//   (a) PIVOT-ROW STAGING: the pivot row (W words, coalesced) is staged
//       into static shared pv_s before the barrier that already separates
//       the scan/ledger phase from the XOR phase -- no added barrier. The
//       XOR pass reads the pivot words from shared instead of re-reading
//       them from global once per hit row.
//   (b) FP REGISTER FUSION: the fp bit-scan (threshold q+1) runs on the
//       just-computed register value v = row[k] ^ pv[k] inside the XOR
//       loop, M-part words only (k < W-1), hit-UNUSED rows only (predicate
//       want_fp = !used_s[r]; the pivot row is excluded by r != piv). The
//       closing __reduce_min_sync + lane-0 fp_s[r] store run over the
//       lane->word partition (k = lane, lane+32, ...); the fp values never
//       leave the register, so the row is not read a second time.
//   (c) FP-DERIVED SCAN BIT: for UNUSED rows the hit-scan bit is the
//       shared-memory predicate bt = (fp_s[r] == q) instead of a strided
//       column-word gather. Exact under the fp invariant: at event q = min
//       fp over unused rows and sweep position j = q, every unused row's
//       fp_s[r] is exactly its first set pi-position >= j, so
//         (<=) fp_s[r] == q  => row r HAS a set bit at pi[q];
//         (=>) a set bit at pi[q] would give fp_s[r] <= q, and fp_s[r] < q
//              is impossible (q is the min over unused rows) => fp_s[r]==q.
//       USED rows (fp not maintained once used) gather the actual column
//       word. The hit list as a set is exact; only the atomicAdd
//       compaction order can vary, which is irrelevant (hit rows are
//       mutually independent pure GF(2) XORs). The argmin row derives
//       bt = 1 from its own claim, so the nh == 0 defensive branch is
//       unreachable.
//   (d) PADDED FP WALK (ge_fpwalk_pad): dynamic shared memory holds
//       (W-1)*64 ints and the pad columns n..(W-1)*64-1 are sentinel-filled
//       with GE_BIGROW once per instance, so the per-set-bit `col < n` guard
//       is not needed in the inner loop; the two range tests
//       (pos >= thr && pos < best) are one unsigned compare
//       (pos - thr) < (best - thr). Exact: only an integer min over set bits
//       is computed, the sentinel can never win (best - thr is at most the
//       sentinel's own value), and pos < thr wraps to a huge unsigned.
//
// Determinism: piv / q uniform across the CTA at every branch (broadcast by
// ge_block_min); cross-thread exchange only through __syncthreads and warp
// intrinsics on uniform values; want_fp is warp-uniform (shared read of the
// same r); the only atomic is the shared compaction counter; no floating
// point -- pure GF(2) word XOR.
//
// Dynamic smem: ((W-1)<<6)*4 B (production W=89: 22528 B); the launcher
// rejects W > 159, which keeps the padded table plus the static shared
// arrays inside the 48 KB default window.
// launch_bounds(512,3): compile-time register cap (no semantics); keeps
// 3 CTAs/SM so the serial per-event chain keeps cross-CTA latency hiding.
// ---------------------------------------------------------------------------
// ---- padded fp walk helper (exact: padded invb + single unsigned range test) ----
__device__ __forceinline__ int ge_fpwalk_pad(unsigned long long wv, int k,
                                           const int *invb, int best,
                                           int thr) {
    const int *base = invb + (k << 6);
    while (wv) {
        const int bit = __ffsll(wv) - 1;
        const int pos = base[bit];
        if ((unsigned)(pos - thr) < (unsigned)(best - thr)) best = pos;
        wv &= wv - 1;
    }
    return best;
}
// --------------------------------------------------------------------------
__global__ void __launch_bounds__(512, 3) ge_elim_res_v10f_kernel(
    unsigned long long *__restrict__ A,
    const long long *__restrict__ pi,
    signed char *__restrict__ used,
    long long *__restrict__ piv_col,
    int B, int m, int W, long long sa, int n) {
    __shared__ int used_s[GE_SM_M];
    __shared__ int fp_s[GE_SM_M];
    __shared__ int hitlist[GE_SM_M];
    __shared__ int red[32];
    __shared__ int hitcnt;
    __shared__ unsigned long long pv_s[GE_SM_W];
    extern __shared__ int invb_s[];             // (W-1)*64 int32 (dynamic)

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = (int)(blockDim.x >> 5);
    const int wm1 = W - 1;
    const int wpad = (W - 1) << 6;   // padded invb length

    // Persistent-wave option (grid == B is what the host passes by
    // default).
    for (int b = blockIdx.x; b < B; b += gridDim.x) {
    unsigned long long *Ab = A + (long long)b * sa;
    long long *pb = piv_col + (long long)b * m;
    signed char *ub = used + (long long)b * m;
    const long long *pib = pi + (long long)b * n;

    for (int r = tid; r < m; r += blockDim.x) used_s[r] = ub[r];
    for (int j = tid; j < n; j += blockDim.x)
        invb_s[(int)pib[j]] = j;                // smem scatter (pi bijective)
    // sentinel-fill the (W-1)*64 - n pad columns once per instance
    for (int c = n + tid; c < wpad; c += blockDim.x) invb_s[c] = GE_BIGROW;
    if (tid == 0) hitcnt = 0;     // first event's compaction base
    __syncthreads();               // used_s + invb_s + hitcnt ready

    // fp init: thread-per-row serial walk (one-time per instance; no
    // threshold; min over pi-positions of set bits, aug word
    // excluded by the wm1 bound).
    for (int r = tid; r < m; r += blockDim.x) {
        const unsigned long long *row = Ab + (long long)r * W;
        int best = GE_BIGROW;
        for (int k = 0; k < wm1; ++k) {
            unsigned long long wv = row[k];
            while (wv) {
                const int bit = __ffsll(wv) - 1;
                const int col = (k << 6) + bit;
                if (col < n && invb_s[col] < best) best = invb_s[col];
                wv &= wv - 1;
            }
        }
        fp_s[r] = best;
    }
    __syncthreads();

    for (;;) {
        // top-of-event barrier: orders the previous event's
        // global A row XORs / fp_s / used_s ledger writes against this
        // event's fp argmin reads and column scan.
        __syncthreads();
        // hitcnt is reset here, after the top-of-event barrier: a reset at
        // the loop tail would race other warps' `nh = hitcnt` reads with no
        // barrier in between (a preempted warp could read the reset 0 and
        // skip its hit-row XORs). The top-of-event barrier orders this
        // reset after the previous event's reads; ge_block_min's barrier
        // orders it before this event's atomicAdds.
        if (tid == 0) hitcnt = 0;
        // -- ONE lexicographic reduce over unused rows: key = fp*512 + r
        //    (yields q = key >> 9 and piv = key & 511) -- //
        int mykey = GE_BIGROW;
        for (int r = tid; r < m; r += blockDim.x)
            if (!used_s[r]) {
                const int f = fp_s[r];
                // dead rows carry fp = GE_BIGROW; shifting that would
                // overflow int, so fold any fp >= n to the sentinel
                const int k2 = (f >= n) ? GE_BIGROW : ((f << 9) | r);
                if (k2 < mykey) mykey = k2;
            }
        const int key = ge_block_min(mykey, red, lane, warp, nwarps);
        const int q = key >> 9;
        if (q >= n) break;          // terminal: no future pivot (uniform)
        const int piv = key & 511;

        // -- scan + compact with (c) fp-derived bits: unused rows derive
        //    bt = (fp_s[r] == q) from shared memory (exact under the fp
        //    invariant -- see header, (c)); only used rows gather the strided
        //    column word. Set bits append to the shared hit list via smem
        //    atomicAdd (order run-dependent, irrelevant -- hit rows are
        //    mutually independent, pure GF(2) XOR). -- //
        int nh = 0;
        if (piv < m) {
            const int c = (int)pib[q];          // uniform broadcast
            const int w = c >> 6;
            const int sh = c & 63;
            for (int r = tid; r < m; r += blockDim.x) {
                int bt;
                if (used_s[r]) {
                    const unsigned long long word = Ab[(long long)r * W + w];
                    bt = (int)((word >> sh) & 1ull);
                } else {
                    bt = (fp_s[r] == q) ? 1 : 0;
                }
                if (bt)
                    hitlist[atomicAdd(&hitcnt, 1)] = r;
            }
            // (a): stage the pivot row once per event; rides the barrier
            // below that already separates the scan/ledger phase from the
            // XOR phase (zero added barriers). The pivot row is read-only
            // for the rest of the event (hit rows exclude it).
            {
                const unsigned long long *prow = Ab + (long long)piv * W;
                for (int k = tid; k < W; k += blockDim.x) pv_s[k] = prow[k];
            }
            __syncthreads();       // hit list + hitcnt + pv_s ready
            nh = hitcnt;                        // uniform
            if (nh > 0) {
                if (tid == 0) {
                    ub[piv] = 1;
                    pb[piv] = (long long)c;
                    used_s[piv] = 1;
                }
                // -- (a)+(b): hit rows over the compacted list, warps
                //    round-robin; XOR reads pv_s (shared) and
                //    the fp scan is FUSED on the register value v (M-part
                //    words only, threshold q+1, hit-UNUSED rows only --
                //    want_fp is warp-uniform: same shared used_s[r] read).
                //    The closing warp min-reduce + lane-0 fp_s[r] store
                //    finish row r's fp; the row is not re-read. -- //
                const int thr = q + 1;
                for (int i = warp; i < nh; i += nwarps) {
                    const int r = hitlist[i];
                    if (r != piv) {
                        unsigned long long *row = Ab + (long long)r * W;
                        const bool want_fp = !used_s[r];
                        int loc = GE_BIGROW;
                        for (int k = lane; k < W; k += 32) {
                            unsigned long long v = row[k] ^ pv_s[k];
                            row[k] = v;
                            if (want_fp && k < wm1)
                                loc = ge_fpwalk_pad(v, k, invb_s, loc, thr);
                        }
                        if (want_fp) {
                            loc = (int)__reduce_min_sync(0xffffffffu,
                                                         (unsigned)loc);
                            if (lane == 0) fp_s[r] = loc;
                        }
                    }
                }
            }
        }
        if (nh == 0) {
            // defensive fp repair (unreachable while the fp invariant
            // holds; with (c) the argmin row also derives bt = 1 from its
            // own claim): unused
            // rows claiming q have no bit at pi[q] in the current state,
            // so their exact first-set >= q+1 restores the invariant.
            for (int r = tid; r < m; r += blockDim.x) {
                if (!used_s[r] && fp_s[r] == q) {
                    const unsigned long long *row = Ab + (long long)r * W;
                    int best = GE_BIGROW;
                    for (int k = 0; k < wm1; ++k) {
                        unsigned long long wv = row[k];
                        while (wv) {
                            const int bit = __ffsll(wv) - 1;
                            const int col = (k << 6) + bit;
                            if (col < n) {
                                const int pos = invb_s[col];
                                if (pos > q && pos < best) best = pos;
                            }
                            wv &= wv - 1;
                        }
                    }
                    fp_s[r] = best;
                }
            }
        }
        // loop back: the top-of-loop barrier orders this event's
        // A / fp_s / used_s writes against the next iteration's reads.
    }
    __syncthreads();               // instance boundary: reused shared state
    }
}
extern "C" int launch_ge_elim_res_v10f_on(const void *A, const void *pi,
                                         const void *used, void *piv_col,
                                         int B, int m, int W, long long sa,
                                         int n, int threads, int grid_blocks,
                                         cudaStream_t stream) {
    if (W > 159) return -44;   // padded invb + static shared must fit 48 KB
    dim3 blk((unsigned)threads);
    dim3 grid(grid_blocks > 0 ? (unsigned)grid_blocks : (unsigned)B);
    ge_elim_res_v10f_kernel<<<grid, blk, ((size_t)((W - 1) << 6) * 4), stream>>>(
        (unsigned long long *)A, (const long long *)pi,
        (signed char *)used, (long long *)piv_col, B, m, W, sa, n);
    return (int)cudaGetLastError();
}
