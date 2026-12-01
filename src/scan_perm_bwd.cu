#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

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

namespace vision_perm_bwd_detail {

template <int NUM_THREADS>
using RowTiledCopyHalf = decltype(make_tiled_copy(
    Copy_Atom<UniversalCopy<uint4>, cutlass::half_t>{},
    Layout<Shape<_1, Int<NUM_THREADS>>, Stride<Int<NUM_THREADS>, _1>>{},
    Layout<Shape<_1, _8>, Stride<_8, _1>>{}
));

// Vectorized 128-bit backward row gather kernel with optional FP32 scaling
template <
    typename T,
    int NUM_THREADS,
    int TILE_D,
    bool HAS_SCALE,
    typename TiledCopyRow
>
__global__ void __launch_bounds__(NUM_THREADS) kernel_vision_gather_rows_bwd(
    const T*       __restrict__ src_ptr,  // (L_src, D) [FP16] - Upstream/scan gradient matrix
    const int32_t* __restrict__ perm_ptr, // (L_dst,) [Int32] - Gather row indices
    T*             __restrict__ dst_ptr,  // (L_dst, D) [FP16] - Scattered destination gradient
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

// Vectorized 128-bit bidirectional gradient accumulation: dst[r] = scale * (src_2b[inv_fwd[r]] + src_2b[L + inv_rev[r]])
template <
    typename T,
    int NUM_THREADS,
    int TILE_D,
    bool HAS_SCALE,
    typename TiledCopyRow
>
__global__ void __launch_bounds__(NUM_THREADS) kernel_vision_dual_gather_add_bwd(
    const T*       __restrict__ src_2b_ptr,  // (2 * total_L, D) [FP16] - Concatenated directional gradients
    const int32_t* __restrict__ inv_fwd_ptr, // (total_L,) [Int32] - Forward scan index per raster token
    const int32_t* __restrict__ inv_rev_ptr, // (total_L,) [Int32] - Reverse scan index per raster token
    T*             __restrict__ dst_ptr,     // (total_L, D) [FP16] - Merged raster gradient
    int64_t total_L,                         // scalar [int64] - Original raster token count
    int64_t D,                               // scalar [int64] - Row width (multiple of 8)
    float scale                              // scalar [float] - Gradient accumulation scale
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

    // 3. Load & FP32 Accumulate & Store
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

template <int NUM_THREADS, int TILE_D>
inline void launch_gather_rows_bwd_tile(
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
        kernel_vision_gather_rows_bwd<cutlass::half_t, NUM_THREADS, TILE_D, true, TiledCopyRow>
            <<<grid, block, 0, stream>>>(src_ptr, perm_ptr, dst_ptr, L_dst, D, scale);
    } else {
        kernel_vision_gather_rows_bwd<cutlass::half_t, NUM_THREADS, TILE_D, false, TiledCopyRow>
            <<<grid, block, 0, stream>>>(src_ptr, perm_ptr, dst_ptr, L_dst, D, scale);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int NUM_THREADS, int TILE_D>
inline void launch_dual_gather_add_bwd_tile(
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
        kernel_vision_dual_gather_add_bwd<cutlass::half_t, NUM_THREADS, TILE_D, true, TiledCopyRow>
            <<<grid, block, 0, stream>>>(src_2b_ptr, inv_fwd_ptr, inv_rev_ptr, dst_ptr, total_L, D, scale);
    } else {
        kernel_vision_dual_gather_add_bwd<cutlass::half_t, NUM_THREADS, TILE_D, false, TiledCopyRow>
            <<<grid, block, 0, stream>>>(src_2b_ptr, inv_fwd_ptr, inv_rev_ptr, dst_ptr, total_L, D, scale);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace vision_perm_bwd_detail
using namespace vision_perm_bwd_detail;

// ============================================================================
// Part 2: Host Dispatch Functions
// ============================================================================

// Output: dst (L_dst, D) [FP16]
at::Tensor
vision_gather_rows_bwd(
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
            launch_gather_rows_bwd_tile<32, 256>(src_ptr, perm_ptr, dst_ptr, L_dst, D, scale_f, has_scale, stream);
        } else if (D <= 512) {
            launch_gather_rows_bwd_tile<64, 512>(src_ptr, perm_ptr, dst_ptr, L_dst, D, scale_f, has_scale, stream);
        } else {
            launch_gather_rows_bwd_tile<128, 1024>(src_ptr, perm_ptr, dst_ptr, L_dst, D, scale_f, has_scale, stream);
        }
    }

    return dst;
}

// Output: dst (total_L, D) [FP16]
at::Tensor
vision_dual_gather_add_bwd(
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
            launch_dual_gather_add_bwd_tile<32, 256>(src_ptr, inv_fwd_ptr, inv_rev_ptr, dst_ptr, total_L, D, scale_f, has_scale, stream);
        } else if (D <= 512) {
            launch_dual_gather_add_bwd_tile<64, 512>(src_ptr, inv_fwd_ptr, inv_rev_ptr, dst_ptr, total_L, D, scale_f, has_scale, stream);
        } else {
            launch_dual_gather_add_bwd_tile<128, 1024>(src_ptr, inv_fwd_ptr, inv_rev_ptr, dst_ptr, total_L, D, scale_f, has_scale, stream);
        }
    }

    return dst;
}
