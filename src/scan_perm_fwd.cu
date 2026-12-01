#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>

#include <cute/tensor.hpp>
#include <cute/algorithm/copy.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include "vision_deltanet_common.cuh"
#include "vision_deltanet_ops.cuh"

using namespace cute;

// ============================================================================
// Part 1: Device Helpers and Global Kernels
// ============================================================================

namespace vision_perm_fwd_detail {

template <int NUM_THREADS>
using RowTiledCopyHalf = decltype(make_tiled_copy(
    Copy_Atom<UniversalCopy<uint4>, cutlass::half_t>{},
    Layout<Shape<_1, Int<NUM_THREADS>>, Stride<Int<NUM_THREADS>, _1>>{},
    Layout<Shape<_1, _8>, Stride<_8, _1>>{}
));

// Builds 2B cumulative lengths tensor concatenating forward and reverse batches
__global__ void __launch_bounds__(256) kernel_vision_build_cu_seqlens_2b(
    const int32_t* __restrict__ cu_in,  // (B + 1,) [Int32] - Input cumulative lengths
    int32_t*       __restrict__ cu_out, // (2*B + 1,) [Int32] - Output concatenated cumulative lengths
    int64_t B,                          // scalar [int64] - Original batch size
    int32_t total_L                     // scalar [int32] - Total tokens across original batch
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx <= B) {
        cu_out[idx] = cu_in[idx];
    } else if (idx <= 2 * B) {
        cu_out[idx] = total_L + cu_in[idx - B];
    }
}

// Generates varlen forward/reverse permutation tables on device in O(1) per token
template <int SCAN_MODE, bool BIDIR>
__global__ void __launch_bounds__(256) kernel_vision_build_scan_perm(
    const int32_t* __restrict__ cu_seq_lens,  // (B + 1,) [Int32] - Sequence boundaries
    const int32_t* __restrict__ grid_hw,      // (B, 2) [Int32] - Per-image (H, W), nullable if SEQ mode
    int32_t*       __restrict__ perm,         // (total_L,) [Int32] - Forward scan-to-raster map
    int32_t*       __restrict__ inv_perm,     // (total_L,) [Int32] - Raster-to-forward-scan map
    int32_t*       __restrict__ perm_2b,      // (2 * total_L,) [Int32] - Bidirectional map (nullable)
    int32_t*       __restrict__ inv_perm_rev, // (total_L,) [Int32] - Raster-to-reverse-scan slot (nullable)
    int64_t B,                                // scalar [int64] - Batch size
    int32_t total_L                           // scalar [int32] - Total packed tokens
) {
    int64_t b = static_cast<int64_t>(blockIdx.x);
    if (b >= B) return;

    int32_t seq_start = cu_seq_lens[b];
    int32_t seq_end = cu_seq_lens[b + 1];
    int32_t L = seq_end - seq_start;
    if (L <= 0) return;

    int32_t H = 1;
    int32_t W = L;
    if constexpr (SCAN_MODE >= 2) {
        H = grid_hw[2 * b];
        W = grid_hw[2 * b + 1];
        if (H <= 0 || W <= 0) return;
    }

    int32_t tid_base = static_cast<int32_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    int32_t stride = static_cast<int32_t>(gridDim.y) * blockDim.x;

    for (int32_t local_r = tid_base; local_r < L; local_r += stride) {
        int32_t local_s = 0;
        if constexpr (SCAN_MODE == 0) {
            local_s = local_r;
        } else if constexpr (SCAN_MODE == 1) {
            local_s = (L - 1) - local_r;
        } else {
            int i = local_r / W;
            int j = local_r - i * W;
            local_s = compute_scan_pos_2d(i, j, H, W, SCAN_MODE);
        }

        int32_t global_r = seq_start + local_r;
        int32_t global_s = seq_start + local_s;

        perm[global_s] = global_r;
        inv_perm[global_r] = global_s;

        if constexpr (BIDIR) {
            int32_t global_s_rev = seq_start + ((L - 1) - local_s);
            perm_2b[global_s] = global_r;
            perm_2b[static_cast<int64_t>(total_L) + global_s_rev] = global_r;
            inv_perm_rev[global_r] = global_s_rev;
        }
    }
}

// Vectorized 128-bit row gather kernel with optional FP32 scaling
template <
    typename T,
    int NUM_THREADS,
    int TILE_D,
    bool HAS_SCALE,
    typename TiledCopyRow
>
__global__ void __launch_bounds__(NUM_THREADS) kernel_vision_gather_rows_fwd(
    const T*       __restrict__ src_ptr,  // (L_src, D) [FP16] - Source token matrix
    const int32_t* __restrict__ perm_ptr, // (L_dst,) [Int32] - Gather row indices
    T*             __restrict__ dst_ptr,  // (L_dst, D) [FP16] - Output token matrix
    int64_t L_dst,                        // scalar [int64] - Number of output rows
    int64_t D,                            // scalar [int64] - Row width (multiple of 8)
    float scale                           // scalar [float] - Multiplicative scale
) {
    // 1. Setup
    int64_t row = static_cast<int64_t>(blockIdx.x);
    int64_t col_tile = static_cast<int64_t>(blockIdx.y);
    int64_t col_base = col_tile * TILE_D;
    if (row >= L_dst || col_base >= D) return;

    int tid = threadIdx.x;
    const int64_t src_row = static_cast<int64_t>(perm_ptr[row]);
    const bool is_interior = (col_base + TILE_D <= D);

    // 2. Tiling & Partitioning
    auto gSrc = make_tensor(
        make_gmem_ptr(src_ptr + src_row * D),
        make_layout(make_shape(Int<1>{}, D), make_stride(D, Int<1>{}))
    );
    auto gDst = make_tensor(
        make_gmem_ptr(dst_ptr + row * D),
        make_layout(make_shape(Int<1>{}, D), make_stride(D, Int<1>{}))
    );

    auto gSrc_tile = local_tile(gSrc, make_shape(Int<1>{}, Int<TILE_D>{}), make_coord(Int<0>{}, col_tile));
    auto gDst_tile = local_tile(gDst, make_shape(Int<1>{}, Int<TILE_D>{}), make_coord(Int<0>{}, col_tile));

    TiledCopyRow tiled_copy;
    auto thr_copy = tiled_copy.get_slice(tid);
    auto tXgSrc = thr_copy.partition_S(gSrc_tile);
    auto tXgDst = thr_copy.partition_D(gDst_tile);

    auto tXrSrc = make_fragment_like(tXgSrc);
    auto tXp = make_fragment_like<bool>(tXgDst);

    // 3. Load & Scale & Store
    if (!is_interior) {
        auto cTile = make_identity_tensor(make_shape(Int<1>{}, Int<TILE_D>{}));
        auto tXcTile = thr_copy.partition_S(cTile);
        #pragma unroll
        for (int m = 0; m < size<1>(tXp); ++m) {
            #pragma unroll
            for (int n = 0; n < size<2>(tXp); ++n) {
                bool in_bounds = (col_base + static_cast<int64_t>(get<1>(tXcTile(Int<0>{}, m, n))) < D);
                #pragma unroll
                for (int v = 0; v < size<0>(tXp); ++v) {
                    tXp(v, m, n) = in_bounds;
                }
            }
        }
        clear(tXrSrc);
        cute::copy_if(tiled_copy, tXp, tXgSrc, tXrSrc);
    } else {
        cute::copy(tiled_copy, tXgSrc, tXrSrc);
    }

    if constexpr (HAS_SCALE) {
        auto tXrOut = make_fragment_like(tXgDst);
        #pragma unroll
        for (int i = 0; i < size(tXrSrc); ++i) {
            tXrOut(i) = float_to_out<T>(half_to_float(tXrSrc(i)) * scale);
        }
        if (!is_interior) {
            cute::copy_if(tiled_copy, tXp, tXrOut, tXgDst);
        } else {
            cute::copy(tiled_copy, tXrOut, tXgDst);
        }
    } else {
        if (!is_interior) {
            cute::copy_if(tiled_copy, tXp, tXrSrc, tXgDst);
        } else {
            cute::copy(tiled_copy, tXrSrc, tXgDst);
        }
    }
}

// Vectorized 128-bit dual-direction gather-add kernel: dst[r] = scale * (src_2b[inv_fwd[r]] + src_2b[L + inv_rev[r]])
template <
    typename T,
    int NUM_THREADS,
    int TILE_D,
    bool HAS_SCALE,
    typename TiledCopyRow
>
__global__ void __launch_bounds__(NUM_THREADS) kernel_vision_dual_gather_add_fwd(
    const T*       __restrict__ src_2b_ptr,  // (2 * total_L, D) [FP16] - Concatenated directional outputs
    const int32_t* __restrict__ inv_fwd_ptr, // (total_L,) [Int32] - Forward scan index per raster token
    const int32_t* __restrict__ inv_rev_ptr, // (total_L,) [Int32] - Reverse scan index per raster token
    T*             __restrict__ dst_ptr,     // (total_L, D) [FP16] - Merged raster output
    int64_t total_L,                         // scalar [int64] - Original raster token count
    int64_t D,                               // scalar [int64] - Row width (multiple of 8)
    float scale                              // scalar [float] - Merge scaling factor
) {
    // 1. Setup
    int64_t row = static_cast<int64_t>(blockIdx.x);
    int64_t col_tile = static_cast<int64_t>(blockIdx.y);
    int64_t col_base = col_tile * TILE_D;
    if (row >= total_L || col_base >= D) return;

    int tid = threadIdx.x;
    const int64_t row_fwd = static_cast<int64_t>(inv_fwd_ptr[row]);
    const int64_t row_rev = total_L + static_cast<int64_t>(inv_rev_ptr[row]);
    const bool is_interior = (col_base + TILE_D <= D);

    // 2. Tiling & Partitioning
    auto gFwd = make_tensor(
        make_gmem_ptr(src_2b_ptr + row_fwd * D),
        make_layout(make_shape(Int<1>{}, D), make_stride(D, Int<1>{}))
    );
    auto gRev = make_tensor(
        make_gmem_ptr(src_2b_ptr + row_rev * D),
        make_layout(make_shape(Int<1>{}, D), make_stride(D, Int<1>{}))
    );
    auto gDst = make_tensor(
        make_gmem_ptr(dst_ptr + row * D),
        make_layout(make_shape(Int<1>{}, D), make_stride(D, Int<1>{}))
    );

    auto gFwd_tile = local_tile(gFwd, make_shape(Int<1>{}, Int<TILE_D>{}), make_coord(Int<0>{}, col_tile));
    auto gRev_tile = local_tile(gRev, make_shape(Int<1>{}, Int<TILE_D>{}), make_coord(Int<0>{}, col_tile));
    auto gDst_tile = local_tile(gDst, make_shape(Int<1>{}, Int<TILE_D>{}), make_coord(Int<0>{}, col_tile));

    TiledCopyRow tiled_copy;
    auto thr_copy = tiled_copy.get_slice(tid);
    auto tXgFwd = thr_copy.partition_S(gFwd_tile);
    auto tXgRev = thr_copy.partition_S(gRev_tile);
    auto tXgDst = thr_copy.partition_D(gDst_tile);

    auto tXrFwd = make_fragment_like(tXgFwd);
    auto tXrRev = make_fragment_like(tXgRev);
    auto tXrOut = make_fragment_like(tXgDst);
    auto tXp = make_fragment_like<bool>(tXgDst);

    // 3. Load & FP32 Merge & Store
    if (!is_interior) {
        auto cTile = make_identity_tensor(make_shape(Int<1>{}, Int<TILE_D>{}));
        auto tXcTile = thr_copy.partition_S(cTile);
        #pragma unroll
        for (int m = 0; m < size<1>(tXp); ++m) {
            #pragma unroll
            for (int n = 0; n < size<2>(tXp); ++n) {
                bool in_bounds = (col_base + static_cast<int64_t>(get<1>(tXcTile(Int<0>{}, m, n))) < D);
                #pragma unroll
                for (int v = 0; v < size<0>(tXp); ++v) {
                    tXp(v, m, n) = in_bounds;
                }
            }
        }
        clear(tXrFwd);
        clear(tXrRev);
        cute::copy_if(tiled_copy, tXp, tXgFwd, tXrFwd);
        cute::copy_if(tiled_copy, tXp, tXgRev, tXrRev);
    } else {
        cute::copy(tiled_copy, tXgFwd, tXrFwd);
        cute::copy(tiled_copy, tXgRev, tXrRev);
    }

    #pragma unroll
    for (int i = 0; i < size(tXrOut); ++i) {
        float sum = half_to_float(tXrFwd(i)) + half_to_float(tXrRev(i));
        if constexpr (HAS_SCALE) {
            sum *= scale;
        }
        tXrOut(i) = float_to_out<T>(sum);
    }

    if (!is_interior) {
        cute::copy_if(tiled_copy, tXp, tXrOut, tXgDst);
    } else {
        cute::copy(tiled_copy, tXrOut, tXgDst);
    }
}

template <int SCAN_MODE>
inline void launch_build_scan_perm_dispatch(
    const int32_t* cu_ptr,
    const int32_t* grid_ptr,
    int32_t* perm_ptr,
    int32_t* inv_ptr,
    int32_t* perm_2b_ptr,
    int32_t* inv_rev_ptr,
    int64_t B,
    int32_t total_L,
    int64_t grid_t,
    bool bidirectional,
    cudaStream_t stream
) {
    dim3 grid(static_cast<unsigned int>(B), static_cast<unsigned int>(grid_t));
    dim3 block(256);
    if (bidirectional) {
        kernel_vision_build_scan_perm<SCAN_MODE, true><<<grid, block, 0, stream>>>(
            cu_ptr, grid_ptr, perm_ptr, inv_ptr, perm_2b_ptr, inv_rev_ptr, B, total_L
        );
    } else {
        kernel_vision_build_scan_perm<SCAN_MODE, false><<<grid, block, 0, stream>>>(
            cu_ptr, grid_ptr, perm_ptr, inv_ptr, nullptr, nullptr, B, total_L
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int NUM_THREADS, int TILE_D>
inline void launch_gather_rows_tile(
    const cutlass::half_t* src_ptr,
    const int32_t* perm_ptr,
    cutlass::half_t* dst_ptr,
    int64_t L_dst,
    int64_t D,
    float scale,
    bool has_scale,
    cudaStream_t stream
) {
    using TiledCopyRow = RowTiledCopyHalf<NUM_THREADS>;
    int64_t num_col_tiles = (D + TILE_D - 1) / TILE_D;
    dim3 grid(static_cast<unsigned int>(L_dst), static_cast<unsigned int>(num_col_tiles));
    dim3 block(NUM_THREADS);
    if (has_scale) {
        kernel_vision_gather_rows_fwd<cutlass::half_t, NUM_THREADS, TILE_D, true, TiledCopyRow>
            <<<grid, block, 0, stream>>>(src_ptr, perm_ptr, dst_ptr, L_dst, D, scale);
    } else {
        kernel_vision_gather_rows_fwd<cutlass::half_t, NUM_THREADS, TILE_D, false, TiledCopyRow>
            <<<grid, block, 0, stream>>>(src_ptr, perm_ptr, dst_ptr, L_dst, D, scale);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int NUM_THREADS, int TILE_D>
inline void launch_dual_gather_add_tile(
    const cutlass::half_t* src_2b_ptr,
    const int32_t* inv_fwd_ptr,
    const int32_t* inv_rev_ptr,
    cutlass::half_t* dst_ptr,
    int64_t total_L,
    int64_t D,
    float scale,
    bool has_scale,
    cudaStream_t stream
) {
    using TiledCopyRow = RowTiledCopyHalf<NUM_THREADS>;
    int64_t num_col_tiles = (D + TILE_D - 1) / TILE_D;
    dim3 grid(static_cast<unsigned int>(total_L), static_cast<unsigned int>(num_col_tiles));
    dim3 block(NUM_THREADS);
    if (has_scale) {
        kernel_vision_dual_gather_add_fwd<cutlass::half_t, NUM_THREADS, TILE_D, true, TiledCopyRow>
            <<<grid, block, 0, stream>>>(src_2b_ptr, inv_fwd_ptr, inv_rev_ptr, dst_ptr, total_L, D, scale);
    } else {
        kernel_vision_dual_gather_add_fwd<cutlass::half_t, NUM_THREADS, TILE_D, false, TiledCopyRow>
            <<<grid, block, 0, stream>>>(src_2b_ptr, inv_fwd_ptr, inv_rev_ptr, dst_ptr, total_L, D, scale);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace vision_perm_fwd_detail
using namespace vision_perm_fwd_detail;

// ============================================================================
// Part 2: Host Dispatch Functions
// ============================================================================

// Outputs: (perm, inv_perm, perm_2b, inv_perm_rev, cu_seq_lens_scan)
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
vision_build_scan_perm(
    const at::Tensor& cu_seq_lens,
    const std::optional<at::Tensor>& grid_hw,
    int64_t scan_mode,
    bool bidirectional
) {
    TORCH_CHECK(cu_seq_lens.is_cuda(), "cu_seq_lens must be a CUDA tensor");
    const c10::cuda::CUDAGuard device_guard(cu_seq_lens.device());

    TORCH_CHECK(scan_mode >= 0 && scan_mode <= 9, "scan_mode must be in [0, 9]");
    TORCH_CHECK(
        cu_seq_lens.dim() == 1 && cu_seq_lens.is_contiguous() && cu_seq_lens.size(0) >= 1 &&
        (cu_seq_lens.scalar_type() == at::ScalarType::Int || cu_seq_lens.scalar_type() == at::ScalarType::Long),
        "cu_seq_lens must be a contiguous 1D Int32/Int64 CUDA tensor"
    );

    int64_t B = cu_seq_lens.size(0) - 1;
    at::Tensor cu_i32 = (cu_seq_lens.scalar_type() == at::ScalarType::Int)
        ? cu_seq_lens
        : cu_seq_lens.to(at::kInt).contiguous();
    at::Tensor cu_cpu = cu_i32.cpu();
    const int32_t* h_cu = cu_cpu.data_ptr<int32_t>();

    TORCH_CHECK(h_cu[0] == 0, "cu_seq_lens[0] must be 0");
    int64_t max_L = 0;
    for (int64_t b = 0; b < B; ++b) {
        int32_t len = h_cu[b + 1] - h_cu[b];
        TORCH_CHECK(len >= 0, "cu_seq_lens must be non-decreasing");
        if (len > max_L) max_L = len;
    }

    int64_t total_L = static_cast<int64_t>(h_cu[B]);
    if (bidirectional) {
        TORCH_CHECK(
            total_L <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) / 2,
            "2 * total_L exceeds Int32 index range"
        );
    }

    at::Tensor grid_i32;
    if (scan_mode >= 2) {
        TORCH_CHECK(grid_hw.has_value() && grid_hw->defined(), "grid_hw is required for 2D zigzag scan modes");
        TORCH_CHECK(
            grid_hw->is_cuda() && grid_hw->device() == cu_seq_lens.device() &&
            grid_hw->dim() == 2 && grid_hw->is_contiguous() &&
            grid_hw->size(0) == B && grid_hw->size(1) == 2 &&
            (grid_hw->scalar_type() == at::ScalarType::Int || grid_hw->scalar_type() == at::ScalarType::Long),
            "grid_hw must be a contiguous Int32/Int64 CUDA tensor of shape (B, 2)"
        );
        grid_i32 = (grid_hw->scalar_type() == at::ScalarType::Int)
            ? *grid_hw
            : grid_hw->to(at::kInt).contiguous();
        at::Tensor grid_cpu = grid_i32.cpu();
        const int32_t* h_grid = grid_cpu.data_ptr<int32_t>();
        for (int64_t b = 0; b < B; ++b) {
            int64_t H = static_cast<int64_t>(h_grid[2 * b]);
            int64_t W = static_cast<int64_t>(h_grid[2 * b + 1]);
            int64_t len = static_cast<int64_t>(h_cu[b + 1] - h_cu[b]);
            TORCH_CHECK(H >= 0 && W >= 0 && H * W == len, "grid_hw H * W must equal sequence length");
        }
    }

    auto int_opts = at::TensorOptions().dtype(at::kInt).device(cu_seq_lens.device());
    if (B == 0 || total_L == 0) {
        at::Tensor empty_i32 = at::empty({0}, int_opts);
        int64_t cu_scan_len = (bidirectional ? 2 * B : B) + 1;
        at::Tensor cu_scan = torch::zeros({cu_scan_len}, int_opts);
        return std::make_tuple(empty_i32, empty_i32, empty_i32, empty_i32, cu_scan);
    }

    at::Tensor perm = torch::empty({total_L}, int_opts);
    at::Tensor inv_perm = torch::empty({total_L}, int_opts);
    at::Tensor perm_2b = bidirectional ? torch::empty({2 * total_L}, int_opts) : at::empty({0}, int_opts);
    at::Tensor inv_perm_rev = bidirectional ? torch::empty({total_L}, int_opts) : at::empty({0}, int_opts);
    at::Tensor cu_seq_lens_scan = bidirectional ? torch::empty({2 * B + 1}, int_opts) : cu_i32.clone();

    {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        const int32_t total_L_i32 = static_cast<int32_t>(total_L);

        if (bidirectional) {
            unsigned int cu_blocks = static_cast<unsigned int>((2 * B + 1 + 255) / 256);
            kernel_vision_build_cu_seqlens_2b<<<cu_blocks, 256, 0, stream>>>(
                cu_i32.data_ptr<int32_t>(),
                cu_seq_lens_scan.data_ptr<int32_t>(),
                B,
                total_L_i32
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }

        int64_t grid_t = (max_L > 0) ? ((max_L + 255) / 256) : 1;
        if (grid_t > 64) grid_t = 64;

        const int32_t* cu_ptr = cu_i32.data_ptr<int32_t>();
        const int32_t* grid_ptr = (scan_mode >= 2) ? grid_i32.data_ptr<int32_t>() : nullptr;
        int32_t* perm_ptr = perm.data_ptr<int32_t>();
        int32_t* inv_ptr = inv_perm.data_ptr<int32_t>();
        int32_t* perm_2b_ptr = bidirectional ? perm_2b.data_ptr<int32_t>() : nullptr;
        int32_t* inv_rev_ptr = bidirectional ? inv_perm_rev.data_ptr<int32_t>() : nullptr;

        switch (scan_mode) {
            case VISION_SCAN_SEQ_FWD:
                launch_build_scan_perm_dispatch<0>(cu_ptr, grid_ptr, perm_ptr, inv_ptr, perm_2b_ptr, inv_rev_ptr, B, total_L_i32, grid_t, bidirectional, stream);
                break;
            case VISION_SCAN_SEQ_REV:
                launch_build_scan_perm_dispatch<1>(cu_ptr, grid_ptr, perm_ptr, inv_ptr, perm_2b_ptr, inv_rev_ptr, B, total_L_i32, grid_t, bidirectional, stream);
                break;
            case VISION_SCAN_ZIGZAG_HORIZ_FWD:
                launch_build_scan_perm_dispatch<2>(cu_ptr, grid_ptr, perm_ptr, inv_ptr, perm_2b_ptr, inv_rev_ptr, B, total_L_i32, grid_t, bidirectional, stream);
                break;
            case VISION_SCAN_ZIGZAG_HORIZ_REV:
                launch_build_scan_perm_dispatch<3>(cu_ptr, grid_ptr, perm_ptr, inv_ptr, perm_2b_ptr, inv_rev_ptr, B, total_L_i32, grid_t, bidirectional, stream);
                break;
            case VISION_SCAN_ZIGZAG_VERT_FWD:
                launch_build_scan_perm_dispatch<4>(cu_ptr, grid_ptr, perm_ptr, inv_ptr, perm_2b_ptr, inv_rev_ptr, B, total_L_i32, grid_t, bidirectional, stream);
                break;
            case VISION_SCAN_ZIGZAG_VERT_REV:
                launch_build_scan_perm_dispatch<5>(cu_ptr, grid_ptr, perm_ptr, inv_ptr, perm_2b_ptr, inv_rev_ptr, B, total_L_i32, grid_t, bidirectional, stream);
                break;
            case VISION_SCAN_ZIGZAG_DIAG_MAIN_FWD:
                launch_build_scan_perm_dispatch<6>(cu_ptr, grid_ptr, perm_ptr, inv_ptr, perm_2b_ptr, inv_rev_ptr, B, total_L_i32, grid_t, bidirectional, stream);
                break;
            case VISION_SCAN_ZIGZAG_DIAG_MAIN_REV:
                launch_build_scan_perm_dispatch<7>(cu_ptr, grid_ptr, perm_ptr, inv_ptr, perm_2b_ptr, inv_rev_ptr, B, total_L_i32, grid_t, bidirectional, stream);
                break;
            case VISION_SCAN_ZIGZAG_DIAG_ANTI_FWD:
                launch_build_scan_perm_dispatch<8>(cu_ptr, grid_ptr, perm_ptr, inv_ptr, perm_2b_ptr, inv_rev_ptr, B, total_L_i32, grid_t, bidirectional, stream);
                break;
            case VISION_SCAN_ZIGZAG_DIAG_ANTI_REV:
                launch_build_scan_perm_dispatch<9>(cu_ptr, grid_ptr, perm_ptr, inv_ptr, perm_2b_ptr, inv_rev_ptr, B, total_L_i32, grid_t, bidirectional, stream);
                break;
            default:
                TORCH_CHECK(false, "Unsupported scan_mode");
        }
    }

    return std::make_tuple(perm, inv_perm, perm_2b, inv_perm_rev, cu_seq_lens_scan);
}

// Output: dst (L_dst, D) [FP16]
at::Tensor
vision_gather_rows_fwd(
    const at::Tensor& src,
    const at::Tensor& perm_idx,
    double scale
) {
    TORCH_CHECK(src.is_cuda(), "src must be a CUDA tensor");
    const c10::cuda::CUDAGuard device_guard(src.device());

    TORCH_CHECK(src.scalar_type() == at::ScalarType::Half, "src must be float16");
    TORCH_CHECK(src.dim() == 2 && src.is_contiguous(), "src must be a contiguous 2D tensor");
    TORCH_CHECK(
        perm_idx.is_cuda() && perm_idx.device() == src.device() &&
        perm_idx.scalar_type() == at::ScalarType::Int &&
        perm_idx.dim() == 1 && perm_idx.is_contiguous(),
        "perm_idx must be a contiguous 1D Int32 CUDA tensor on the same device as src"
    );

    int64_t L_src = src.size(0);
    int64_t D = src.size(1);
    int64_t L_dst = perm_idx.size(0);
    TORCH_CHECK(D > 0 && D % 8 == 0, "D must be positive and divisible by 8");

    if (L_dst == 0) {
        return torch::empty({0, D}, src.options());
    }
    TORCH_CHECK(L_src > 0, "src must be non-empty when perm_idx is non-empty");

    at::Tensor src_a = ensure_aligned16(src);
    at::Tensor dst = torch::empty({L_dst, D}, src.options());

    {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        const auto* src_ptr = reinterpret_cast<const cutlass::half_t*>(src_a.data_ptr<at::Half>());
        const int32_t* perm_ptr = perm_idx.data_ptr<int32_t>();
        auto* dst_ptr = reinterpret_cast<cutlass::half_t*>(dst.data_ptr<at::Half>());
        float scale_f = static_cast<float>(scale);
        bool has_scale = (std::abs(scale - 1.0) > 1e-7);

        if (D <= 256) {
            launch_gather_rows_tile<32, 256>(src_ptr, perm_ptr, dst_ptr, L_dst, D, scale_f, has_scale, stream);
        } else if (D <= 512) {
            launch_gather_rows_tile<64, 512>(src_ptr, perm_ptr, dst_ptr, L_dst, D, scale_f, has_scale, stream);
        } else {
            launch_gather_rows_tile<128, 1024>(src_ptr, perm_ptr, dst_ptr, L_dst, D, scale_f, has_scale, stream);
        }
    }

    return dst;
}

// Output: dst (total_L, D) [FP16]
at::Tensor
vision_dual_gather_add_fwd(
    const at::Tensor& src_2b,
    const at::Tensor& inv_perm_fwd,
    const at::Tensor& inv_perm_rev,
    int64_t total_L,
    double scale
) {
    TORCH_CHECK(src_2b.is_cuda(), "src_2b must be a CUDA tensor");
    const c10::cuda::CUDAGuard device_guard(src_2b.device());

    TORCH_CHECK(src_2b.scalar_type() == at::ScalarType::Half, "src_2b must be float16");
    TORCH_CHECK(src_2b.dim() == 2 && src_2b.is_contiguous(), "src_2b must be a contiguous 2D tensor");
    TORCH_CHECK(total_L >= 0 && src_2b.size(0) == 2 * total_L, "src_2b first dim must equal 2 * total_L");

    int64_t D = src_2b.size(1);
    TORCH_CHECK(D > 0 && D % 8 == 0, "D must be positive and divisible by 8");

    TORCH_CHECK(
        inv_perm_fwd.is_cuda() && inv_perm_fwd.device() == src_2b.device() &&
        inv_perm_fwd.scalar_type() == at::ScalarType::Int &&
        inv_perm_fwd.dim() == 1 && inv_perm_fwd.is_contiguous() &&
        inv_perm_fwd.size(0) == total_L,
        "inv_perm_fwd must be a contiguous 1D Int32 CUDA tensor of length total_L"
    );
    TORCH_CHECK(
        inv_perm_rev.is_cuda() && inv_perm_rev.device() == src_2b.device() &&
        inv_perm_rev.scalar_type() == at::ScalarType::Int &&
        inv_perm_rev.dim() == 1 && inv_perm_rev.is_contiguous() &&
        inv_perm_rev.size(0) == total_L,
        "inv_perm_rev must be a contiguous 1D Int32 CUDA tensor of length total_L"
    );

    if (total_L == 0) {
        return torch::empty({0, D}, src_2b.options());
    }

    at::Tensor src_a = ensure_aligned16(src_2b);
    at::Tensor dst = torch::empty({total_L, D}, src_2b.options());

    {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        const auto* src_ptr = reinterpret_cast<const cutlass::half_t*>(src_a.data_ptr<at::Half>());
        const int32_t* inv_fwd_ptr = inv_perm_fwd.data_ptr<int32_t>();
        const int32_t* inv_rev_ptr = inv_perm_rev.data_ptr<int32_t>();
        auto* dst_ptr = reinterpret_cast<cutlass::half_t*>(dst.data_ptr<at::Half>());
        float scale_f = static_cast<float>(scale);
        bool has_scale = (std::abs(scale - 1.0) > 1e-7);

        if (D <= 256) {
            launch_dual_gather_add_tile<32, 256>(src_ptr, inv_fwd_ptr, inv_rev_ptr, dst_ptr, total_L, D, scale_f, has_scale, stream);
        } else if (D <= 512) {
            launch_dual_gather_add_tile<64, 512>(src_ptr, inv_fwd_ptr, inv_rev_ptr, dst_ptr, total_L, D, scale_f, has_scale, stream);
        } else {
            launch_dual_gather_add_tile<128, 1024>(src_ptr, inv_fwd_ptr, inv_rev_ptr, dst_ptr, total_L, D, scale_f, has_scale, stream);
        }
    }

    return dst;
}
