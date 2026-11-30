// OSD native GE elimination -- host-side torch bindings.
// ONLY this file includes torch/extension.h; the
// extern "C" declaration matches kernel.cu exactly. ASCII-only comments
// (zh-CN locale: MSVC reads UTF-8 bytes as GBK and can splice lines).
//
// The module binds one function, ge_elim_res_v10f (the kernel of the
// production OSD path). W <= 159 is a hard TORCH_CHECK here and a -44 in
// the launcher. Signatures: docs/KERNEL_INTERFACE.md.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

extern "C" int launch_ge_elim_res_v10f_on(const void *A, const void *pi,
                                           const void *used, void *piv_col,
                                           int B, int m, int W, long long sa,
                                           int n, int threads, int grid_blocks,
                                           cudaStream_t stream);


// Event-driven GE elimination in place on A / used / piv_col (see the
// kernel.cu header for the design).
void ge_elim_res_v10f(torch::Tensor A, torch::Tensor pi, torch::Tensor used,
                      torch::Tensor piv_col, int64_t threads,
                      int64_t grid_blocks) {
    TORCH_CHECK(A.is_cuda() && A.scalar_type() == torch::kInt64 &&
                    A.is_contiguous(), "A must be contiguous int64 CUDA");
    TORCH_CHECK(pi.is_cuda() && pi.scalar_type() == torch::kInt64 &&
                    pi.is_contiguous(), "pi must be contiguous int64 CUDA");
    TORCH_CHECK(used.is_cuda() && used.is_contiguous(), "used must be CUDA");
    TORCH_CHECK(piv_col.is_cuda() && piv_col.scalar_type() == torch::kInt64 &&
                    piv_col.is_contiguous(), "piv_col must be int64 CUDA");
    const int64_t B = A.size(0), m = A.size(1), W = A.size(2);
    const int64_t n = pi.size(1);
    TORCH_CHECK(pi.size(0) == B && used.size(0) == B && piv_col.size(0) == B,
                "batch mismatch");
    TORCH_CHECK(used.size(1) == m && piv_col.size(1) == m, "row count");
    TORCH_CHECK(m <= 512 && W <= 159 && n <= 10000, "shape window: m <= 512, W <= 159, n <= 10000");
    TORCH_CHECK(threads % 32 == 0 && threads >= 32 && threads <= 1024,
                "threads");
    TORCH_CHECK(grid_blocks >= 0 && grid_blocks <= B, "grid_blocks");
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    int rc = launch_ge_elim_res_v10f_on(
        A.data_ptr(), pi.data_ptr(), used.data_ptr(), piv_col.data_ptr(),
        (int)B, (int)m, (int)W, (long long)(m * W), (int)n, (int)threads,
        (int)grid_blocks, stream);
    TORCH_CHECK(rc == 0, "ge_elim_res_v10f launch failed: ", rc);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ge_elim_res_v10f", &ge_elim_res_v10f,
          "event-driven GF(2) Gauss-Jordan elimination (in place on A, used, piv_col)");
}
