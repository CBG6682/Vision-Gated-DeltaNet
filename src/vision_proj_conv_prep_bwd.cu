#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <optional>
#include <tuple>

#include <cute/tensor.hpp>
#include <cute/algorithm/copy.hpp>
#include <cute/swizzle.hpp>
#include <cute/swizzle_layout.hpp>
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

namespace vision_proj_conv_prep_bwd_detail {

__device__ __forceinline__ float stable_sigmoid_f(float x) {
    float xc = fmaxf(fminf(x, 80.0f), -80.0f);
    return 1.0f / (1.0f + expf(-xc));
}

// Kernel 1a (Bwd): Q/K L2-norm + SiLU VJP with permuted/direct conv recompute -> d_conv_buf & d_conv_weight
template <
    typename T,
    int NUM_THREADS,
    int CHUNK_SIZE,
    int D_HEAD,
    bool HAS_PERM,
    typename TiledCopyHalf,
    typename RowCopy64
>
__global__ void __launch_bounds__(NUM_THREADS) kernel_vision_conv_act_l2_perm_bwd(
    const T*       __restrict__ dq_h_ptr,          // (H_q, N_scan, 64) [FP16] - Grad q_h in scan order
    const T*       __restrict__ dk_h_ptr,          // (H_kv, N_scan, 64) [FP16] - Grad k_h in scan order
    const T*       __restrict__ dv_h_ptr,          // (H_kv, N_scan, 64) [FP16] - Grad v_h in scan order
    const T*       __restrict__ proj_ptr,          // (total_L, total_proj_dim) [FP16] - Saved raster projection
    const T*       __restrict__ conv_w_ptr,        // (4, D_qkv) [FP16] - Depthwise causal conv weights
    const float*   __restrict__ q_inv_norm_ptr,    // (H_q, N_scan) [FP32] - Saved Q inverse norm
    const float*   __restrict__ k_inv_norm_ptr,    // (H_kv, N_scan) [FP32] - Saved K inverse norm
    const int32_t* __restrict__ perm_scan_ptr,     // (N_scan,) [Int32] - Scan-to-raster indices (nullable if !HAS_PERM)
    const int32_t* __restrict__ chunk_offsets,     // (num_chunks + 1,) [Int32] - Chunk token starts in scan order
    const int32_t* __restrict__ chunk_valid_lens,  // (num_chunks,) [Int32] - Valid tokens per chunk
    const int32_t* __restrict__ chunk_local_starts,// (num_chunks,) [Int32] - Local token offset within scan sequence
    T*             __restrict__ d_conv_buf_ptr,    // (H_q + 2*H_kv, N_scan, 64) [FP16] - Conv output grad
    float*         __restrict__ d_conv_w_fp32_ptr, // (4, D_qkv) [FP32] - Conv weight grad accumulator
    int64_t total_proj_dim,                        // scalar [int64] - Row stride of proj
    int64_t D_qkv,                                 // scalar [int64] - Width of Q+K+V projections
    int64_t H_q,                                   // scalar [int64] - Number of query heads
    int64_t H_kv,                                  // scalar [int64] - Number of KV heads
    int64_t N_scan,                                // scalar [int64] - Total tokens in scan sequences
    int64_t num_chunks,                            // scalar [int64] - Total varlen chunks in scan order
    float   scale                                  // scalar [float] - Query scale
) {
    // 1. Setup & Predication
    int chunk_idx   = blockIdx.x;
    int head_global = blockIdx.y;
    int tid         = threadIdx.x;
    if (chunk_idx >= num_chunks) return;

    int row_id   = tid / 8;
    int col_id   = tid % 8;
    int col_base = col_id * 8;

    int mode = 2;
    int head_local = head_global - static_cast<int>(H_q + H_kv);
    if (head_global < H_q) {
        mode = 0;
        head_local = head_global;
    } else if (head_global < H_q + H_kv) {
        mode = 1;
        head_local = head_global - static_cast<int>(H_q);
    }

    int32_t chunk_start = chunk_offsets[chunk_idx];
    int32_t valid_len   = chunk_valid_lens[chunk_idx];
    int32_t local_start = chunk_local_starts[chunk_idx];
    int64_t col_offset  = static_cast<int64_t>(head_global) * D_HEAD;

    // Reuse sIn_raw as FP32 reduction scratch after all threads finish reading conv inputs
    struct alignas(VISION_SMEM_ALIGN) SmemStorage {
        union {
            T sIn_raw[72 * D_HEAD];
            float sDW_red[16][D_HEAD];
        } u;
        T sW_raw[16 * D_HEAD];
    };
    static_assert(sizeof(SmemStorage) <= VISION_TARGET_SMEM_PER_CTA_GEMM,
                  "kernel_vision_conv_act_l2_perm_bwd exceeds 32 KB SMEM budget");
    __shared__ SmemStorage smem;

    using SwizzleOp = Swizzle<3, 3, 3>;
    auto smem_layout_in   = composition(SwizzleOp{}, make_layout(make_shape(Int<72>{},         Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{})));
    auto smem_layout_main = composition(SwizzleOp{}, make_layout(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{})));
    auto smem_layout_w    = composition(SwizzleOp{}, make_layout(make_shape(Int<16>{},         Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{})));

    auto sIn      = make_tensor(make_smem_ptr(smem.u.sIn_raw),              smem_layout_in);
    auto sIn_main = make_tensor(make_smem_ptr(smem.u.sIn_raw + 8 * D_HEAD), smem_layout_main);
    auto sW       = make_tensor(make_smem_ptr(smem.sW_raw),                 smem_layout_w);

    TiledCopyHalf tiled_copy;
    auto thr_copy = tiled_copy.get_slice(tid);

    RowCopy64 row_copy;
    auto thr_row_copy = row_copy.get_slice(col_id);

    auto gW = make_tensor(
        make_gmem_ptr(conv_w_ptr + col_offset),
        make_layout(make_shape(Int<16>{}, Int<D_HEAD>{}), make_stride(D_qkv, Int<1>{}))
    );
    const T* grad_in_base = (mode == 0) ? dq_h_ptr : ((mode == 1) ? dk_h_ptr : dv_h_ptr);
    auto gGradIn = make_tensor(
        make_gmem_ptr(grad_in_base + (static_cast<int64_t>(head_local) * N_scan + chunk_start) * D_HEAD),
        make_layout(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{}))
    );
    auto gDConvOut = make_tensor(
        make_gmem_ptr(d_conv_buf_ptr + (static_cast<int64_t>(head_global) * N_scan + chunk_start) * D_HEAD),
        make_layout(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{}))
    );

    auto tXgW      = thr_copy.partition_S(gW);
    auto tXsW      = thr_copy.partition_D(sW);
    auto tXsInMain = thr_copy.partition_D(sIn_main);
    auto tXgGradIn = thr_copy.partition_S(gGradIn);
    auto tXgDCOut  = thr_copy.partition_D(gDConvOut);

    auto tCrW    = make_fragment_like(tXgW);
    auto tCrHalo = make_fragment_like(tXgW);
    auto tCrMain = make_fragment_like(tXgGradIn);
    auto tCrGrad = make_fragment_like(tXgGradIn);
    auto rRow    = make_fragment_like(thr_row_copy.partition_S(
        make_tensor(make_gmem_ptr(proj_ptr), make_layout(make_shape(Int<1>{}, Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{})))
    ));

    auto tPred4  = make_fragment_like<bool>(tXgW);
    auto tPred3  = make_fragment_like<bool>(tXgW);
    auto tPred64 = make_fragment_like<bool>(tXgGradIn);

    auto cTile16   = make_identity_tensor(make_shape(Int<16>{}, Int<D_HEAD>{}));
    auto tXcTile16 = thr_copy.partition_S(cTile16);
    #pragma unroll
    for (int m = 0; m < size<1>(tPred4); ++m) {
        #pragma unroll
        for (int n = 0; n < size<2>(tPred4); ++n) {
            int r = get<0>(tXcTile16(Int<0>{}, m, n));
            #pragma unroll
            for (int v = 0; v < size<0>(tPred4); ++v) {
                tPred4(v, m, n) = (r < 4);
                tPred3(v, m, n) = (r < 3);
            }
        }
    }

    auto cTile64   = make_identity_tensor(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}));
    auto tXcTile64 = thr_copy.partition_S(cTile64);
    #pragma unroll
    for (int m = 0; m < size<1>(tPred64); ++m) {
        #pragma unroll
        for (int n = 0; n < size<2>(tPred64); ++n) {
            bool in_bounds = (get<0>(tXcTile64(Int<0>{}, m, n)) < valid_len);
            #pragma unroll
            for (int v = 0; v < size<0>(tPred64); ++v) {
                tPred64(v, m, n) = in_bounds;
            }
        }
    }

    // 2. Load conv weights, halo/chunk inputs (permuted or direct), and upstream grads
    clear(tCrW);
    cute::copy_if(tiled_copy, tPred4, tXgW, tCrW);
    *reinterpret_cast<uint4*>(&tXsW(Int<0>{}, Int<0>{}, Int<0>{})) =
        *reinterpret_cast<const uint4*>(&tCrW(Int<0>{}, Int<0>{}, Int<0>{}));

    clear(tCrHalo);
    if (local_start > 0) {
        if constexpr (HAS_PERM) {
            if (row_id < 3) {
                int64_t r_halo = static_cast<int64_t>(perm_scan_ptr[chunk_start - 3 + row_id]);
                auto gHaloRow = make_tensor(
                    make_gmem_ptr(proj_ptr + r_halo * total_proj_dim + col_offset),
                    make_layout(make_shape(Int<1>{}, Int<D_HEAD>{}), make_stride(total_proj_dim, Int<1>{}))
                );
                cute::copy(row_copy, thr_row_copy.partition_S(gHaloRow), rRow);
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    tCrHalo(v, 0, 0) = rRow(v, 0, 0);
                }
            }
        } else {
            auto gHaloPrev = make_tensor(
                make_gmem_ptr(proj_ptr + static_cast<int64_t>(chunk_start - 3) * total_proj_dim + col_offset),
                make_layout(make_shape(Int<16>{}, Int<D_HEAD>{}), make_stride(total_proj_dim, Int<1>{}))
            );
            cute::copy_if(tiled_copy, tPred3, thr_copy.partition_S(gHaloPrev), tCrHalo);
        }
    }

    if (row_id < 3) {
        *reinterpret_cast<uint4*>(&sIn(5 + row_id, col_base)) =
            *reinterpret_cast<const uint4*>(&tCrHalo(Int<0>{}, Int<0>{}, Int<0>{}));
    }

    if constexpr (HAS_PERM) {
        clear(tCrMain);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            int local_row = m * 16 + row_id;
            if (local_row < valid_len) {
                int64_t r_idx = static_cast<int64_t>(perm_scan_ptr[chunk_start + local_row]);
                auto gProjRow = make_tensor(
                    make_gmem_ptr(proj_ptr + r_idx * total_proj_dim + col_offset),
                    make_layout(make_shape(Int<1>{}, Int<D_HEAD>{}), make_stride(total_proj_dim, Int<1>{}))
                );
                cute::copy(row_copy, thr_row_copy.partition_S(gProjRow), rRow);
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    tCrMain(v, m, 0) = rRow(v, 0, 0);
                }
            }
        }
    } else {
        auto gProjMain = make_tensor(
            make_gmem_ptr(proj_ptr + static_cast<int64_t>(chunk_start) * total_proj_dim + col_offset),
            make_layout(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}), make_stride(total_proj_dim, Int<1>{}))
        );
        auto tXgProj = thr_copy.partition_S(gProjMain);
        if (valid_len == CHUNK_SIZE) {
            cute::copy(tiled_copy, tXgProj, tCrMain);
        } else {
            clear(tCrMain);
            cute::copy_if(tiled_copy, tPred64, tXgProj, tCrMain);
        }
    }

    if (valid_len == CHUNK_SIZE) {
        cute::copy(tiled_copy, tXgGradIn, tCrGrad);
    } else {
        clear(tCrGrad);
        cute::copy_if(tiled_copy, tPred64, tXgGradIn, tCrGrad);
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        *reinterpret_cast<uint4*>(&tXsInMain(Int<0>{}, m, Int<0>{})) =
            *reinterpret_cast<const uint4*>(&tCrMain(Int<0>{}, m, Int<0>{}));
    }
    __syncthreads();

    // 3. Recompute forward conv+SiLU, evaluate L2/SiLU VJP in FP32, and store d_conv_buf
    float r_dw[4][8];
    #pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            r_dw[tap][v] = 0.0f;
        }
    }

    const float* inv_norm_ptr = (mode == 0) ? q_inv_norm_ptr : k_inv_norm_ptr;

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int local_row = m * 16 + row_id;
        float conv_f[8];
        float sig_f[8];
        float g_f[8];
        float d_silu[8];

        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            float cf = 0.0f;
            #pragma unroll
            for (int tap = 0; tap < 4; ++tap) {
                cf += half_to_float(sW(tap, col_base + v)) *
                      half_to_float(sIn(5 + local_row + tap, col_base + v));
            }
            conv_f[v] = cf;
            sig_f[v]  = stable_sigmoid_f(cf);
            g_f[v]    = half_to_float(tCrGrad(v, m, 0));
        }

        if (mode < 2) {
            float inv_norm = (local_row < valid_len)
                ? inv_norm_ptr[static_cast<int64_t>(head_local) * N_scan + chunk_start + local_row]
                : 0.0f;
            float q_scale = (mode == 0) ? scale : 1.0f;
            float u_norm[8];
            float local_dot = 0.0f;

            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                float gv = g_f[v] * q_scale;
                float un = (conv_f[v] * sig_f[v]) * inv_norm;
                g_f[v]    = gv;
                u_norm[v] = un;
                local_dot += gv * un;
            }
            float dot = octet_reduce_sum(local_dot);

            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                d_silu[v] = inv_norm * (g_f[v] - u_norm[v] * dot);
            }
        } else {
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                d_silu[v] = g_f[v];
            }
        }

        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            float dsilu_dconv = sig_f[v] * (1.0f + conv_f[v] * (1.0f - sig_f[v]));
            float dc = (local_row < valid_len) ? (d_silu[v] * dsilu_dconv) : 0.0f;
            tCrGrad(v, m, 0) = float_to_out<T>(dc);

            #pragma unroll
            for (int tap = 0; tap < 4; ++tap) {
                r_dw[tap][v] += dc * half_to_float(sIn(5 + local_row + tap, col_base + v));
            }
        }
    }

    if (valid_len == CHUNK_SIZE) {
        cute::copy(tiled_copy, tCrGrad, tXgDCOut);
    } else {
        cute::copy_if(tiled_copy, tPred64, tCrGrad, tXgDCOut);
    }

    // 4. Reduce d_conv_weight across CTA rows via SMEM union and atomicAdd to FP32 buffer
    #pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        __syncthreads();
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            smem.u.sDW_red[row_id][col_base + v] = r_dw[tap][v];
        }
        __syncthreads();
        if (tid < D_HEAD) {
            float col_sum = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                col_sum += smem.u.sDW_red[r][tid];
            }
            atomicAdd(d_conv_w_fp32_ptr + static_cast<int64_t>(tap) * D_qkv + col_offset + tid, col_sum);
        }
    }
}

// Kernel 1b (Bwd): raster-ordered 4-tap conv transpose gather from d_conv_buf (fwd + optional rev) -> coalesced d_proj
template <
    typename T,
    int NUM_THREADS,
    int CHUNK_SIZE,
    int D_HEAD,
    bool HAS_PERM,
    bool BIDIR,
    typename TiledCopyHalf,
    typename RowCopy64
>
__global__ void __launch_bounds__(NUM_THREADS) kernel_vision_conv_dx_gather_bwd(
    const T*       __restrict__ d_conv_buf_ptr,    // (H_total, N_scan, 64) [FP16] - Conv output grad in scan order
    const T*       __restrict__ conv_w_ptr,        // (4, D_qkv) [FP16] - Depthwise causal conv weights
    const int32_t* __restrict__ inv_perm_fwd_ptr,  // (total_L,) [Int32] - Raster-to-forward-scan slot (nullable if !HAS_PERM)
    const int32_t* __restrict__ inv_perm_rev_ptr,  // (total_L,) [Int32] - Raster-to-reverse-scan slot (nullable if !BIDIR)
    const int32_t* __restrict__ cu_seq_lens_scan,  // (B_scan + 1,) [Int32] - Sequence cumulative boundaries
    const int32_t* __restrict__ chunk_offsets,     // (num_chunks + 1,) [Int32] - Raster chunk token starts (0..num_chunks_orig)
    const int32_t* __restrict__ chunk_valid_lens,  // (num_chunks,) [Int32] - Valid tokens per raster chunk
    const int32_t* __restrict__ chunk_seq_ids,     // (num_chunks,) [Int32] - Original sequence id in [0, B_orig)
    T*             __restrict__ d_proj_ptr,        // (total_L, total_proj_dim) [FP16] - Raster projection grad
    int64_t total_proj_dim,                        // scalar [int64] - Row stride of d_proj_inout
    int64_t D_qkv,                                 // scalar [int64] - Width of Q+K+V projections
    int64_t total_L,                               // scalar [int64] - Total raster tokens
    int64_t N_scan,                                // scalar [int64] - Total scan tokens
    int64_t num_chunks_orig                        // scalar [int64] - Raster chunk count across original batch
) {
    // 1. Setup & Predication
    int chunk_idx   = blockIdx.x;
    int head_global = blockIdx.y;
    int tid         = threadIdx.x;
    if (chunk_idx >= num_chunks_orig) return;

    int row_id   = tid / 8;
    int col_id   = tid % 8;
    int col_base = col_id * 8;

    int32_t chunk_start = chunk_offsets[chunk_idx];
    int32_t valid_len   = chunk_valid_lens[chunk_idx];
    int32_t seq_id      = chunk_seq_ids[chunk_idx];
    int32_t seq_end     = cu_seq_lens_scan[seq_id + 1];

    int64_t col_offset = static_cast<int64_t>(head_global) * D_HEAD;

    struct alignas(VISION_SMEM_ALIGN) SmemStorage {
        T sW_raw[16 * D_HEAD];
    };
    static_assert(sizeof(SmemStorage) <= VISION_TARGET_SMEM_PER_CTA_GEMM,
                  "kernel_vision_conv_dx_gather_bwd exceeds 32 KB SMEM budget");
    __shared__ SmemStorage smem;

    using SwizzleOp = Swizzle<3, 3, 3>;
    auto smem_layout_w = composition(SwizzleOp{}, make_layout(make_shape(Int<16>{}, Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{})));
    auto sW = make_tensor(make_smem_ptr(smem.sW_raw), smem_layout_w);

    TiledCopyHalf tiled_copy;
    auto thr_copy = tiled_copy.get_slice(tid);

    RowCopy64 row_copy;
    auto thr_row_copy = row_copy.get_slice(col_id);

    auto gW = make_tensor(
        make_gmem_ptr(conv_w_ptr + col_offset),
        make_layout(make_shape(Int<16>{}, Int<D_HEAD>{}), make_stride(D_qkv, Int<1>{}))
    );
    auto gDProj = make_tensor(
        make_gmem_ptr(d_proj_ptr + static_cast<int64_t>(chunk_start) * total_proj_dim + col_offset),
        make_layout(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}), make_stride(total_proj_dim, Int<1>{}))
    );

    auto tXgW     = thr_copy.partition_S(gW);
    auto tXsW     = thr_copy.partition_D(sW);
    auto tXgDProj = thr_copy.partition_D(gDProj);

    auto tCrW    = make_fragment_like(tXgW);
    auto tCrMain = make_fragment_like(tXgDProj);
    auto rDC     = make_fragment_like(thr_row_copy.partition_S(
        make_tensor(make_gmem_ptr(d_conv_buf_ptr), make_layout(make_shape(Int<1>{}, Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{})))
    ));

    auto tPred4  = make_fragment_like<bool>(tXgW);
    auto tPred64 = make_fragment_like<bool>(tXgDProj);

    auto cTile16   = make_identity_tensor(make_shape(Int<16>{}, Int<D_HEAD>{}));
    auto tXcTile16 = thr_copy.partition_S(cTile16);
    #pragma unroll
    for (int m = 0; m < size<1>(tPred4); ++m) {
        #pragma unroll
        for (int n = 0; n < size<2>(tPred4); ++n) {
            bool in_bounds = (get<0>(tXcTile16(Int<0>{}, m, n)) < 4);
            #pragma unroll
            for (int v = 0; v < size<0>(tPred4); ++v) {
                tPred4(v, m, n) = in_bounds;
            }
        }
    }

    auto cTile64   = make_identity_tensor(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}));
    auto tXcTile64 = thr_copy.partition_S(cTile64);
    #pragma unroll
    for (int m = 0; m < size<1>(tPred64); ++m) {
        #pragma unroll
        for (int n = 0; n < size<2>(tPred64); ++n) {
            bool in_bounds = (get<0>(tXcTile64(Int<0>{}, m, n)) < valid_len);
            #pragma unroll
            for (int v = 0; v < size<0>(tPred64); ++v) {
                tPred64(v, m, n) = in_bounds;
            }
        }
    }

    // 2. Stage conv weights into swizzled SMEM
    clear(tCrW);
    cute::copy_if(tiled_copy, tPred4, tXgW, tCrW);
    *reinterpret_cast<uint4*>(&tXsW(Int<0>{}, Int<0>{}, Int<0>{})) =
        *reinterpret_cast<const uint4*>(&tCrW(Int<0>{}, Int<0>{}, Int<0>{}));
    __syncthreads();

    // 3. Gather 4-tap transpose-conv gradients per raster token without atomicAdd
    const T* dcb_head_base = d_conv_buf_ptr + static_cast<int64_t>(head_global) * N_scan * D_HEAD;
    clear(tCrMain);

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int local_row = m * 16 + row_id;
        if (local_row < valid_len) {
            int32_t r = chunk_start + local_row;
            float dp_f[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

            int32_t s_fwd = HAS_PERM ? inv_perm_fwd_ptr[r] : r;
            #pragma unroll
            for (int delta = 0; delta < 4; ++delta) {
                if (s_fwd + delta < seq_end) {
                    auto gDCRow = make_tensor(
                        make_gmem_ptr(dcb_head_base + static_cast<int64_t>(s_fwd + delta) * D_HEAD),
                        make_layout(make_shape(Int<1>{}, Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{}))
                    );
                    cute::copy(row_copy, thr_row_copy.partition_S(gDCRow), rDC);
                    #pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        dp_f[v] += half_to_float(sW(3 - delta, col_base + v)) * half_to_float(rDC(v, 0, 0));
                    }
                }
            }

            if constexpr (BIDIR) {
                int32_t s_rev_local = inv_perm_rev_ptr[r];
                #pragma unroll
                for (int delta = 0; delta < 4; ++delta) {
                    if (s_rev_local + delta < seq_end) {
                        int64_t s_rev = total_L + static_cast<int64_t>(s_rev_local) + delta;
                        auto gDCRow = make_tensor(
                            make_gmem_ptr(dcb_head_base + s_rev * D_HEAD),
                            make_layout(make_shape(Int<1>{}, Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{}))
                        );
                        cute::copy(row_copy, thr_row_copy.partition_S(gDCRow), rDC);
                        #pragma unroll
                        for (int v = 0; v < 8; ++v) {
                            dp_f[v] += half_to_float(sW(3 - delta, col_base + v)) * half_to_float(rDC(v, 0, 0));
                        }
                    }
                }
            }

            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                tCrMain(v, m, 0) = float_to_out<T>(dp_f[v]);
            }
        }
    }

    if (valid_len == CHUNK_SIZE) {
        cute::copy(tiled_copy, tCrMain, tXgDProj);
    } else {
        cute::copy_if(tiled_copy, tPred64, tCrMain, tXgDProj);
    }
}

// Kernel 2a (Bwd): reverse suffix scan of dG_h + gates/decay VJP -> direct d_proj or d_bwf_tmp
template <
    typename T,
    int NUM_THREADS,
    int CHUNK_SIZE,
    int D_HEAD,
    bool HAS_PERM,
    bool ALLOW_NEG_EIGVAL,
    bool BIDIR,
    typename TiledCopyHalf,
    typename RowCopy64,
    typename TiledCopyFloat
>
__global__ void __launch_bounds__(NUM_THREADS) kernel_vision_gates_decay_perm_bwd(
    const T*       __restrict__ db_h_ptr,          // (H_kv, N_scan, 64) [FP16] - Grad b_eff_h in scan order
    const T*       __restrict__ dw_h_ptr,          // (H_kv, N_scan, 64) [FP16] - Grad w_h in scan order
    const float*   __restrict__ dG_h_ptr,          // (H_kv, N_scan, 64) [FP32] - Grad G_ln_h in scan order
    const T*       __restrict__ proj_ptr,          // (total_L, total_proj_dim) [FP16] - Saved raster projection
    const float*   __restrict__ A_log_ptr,         // (H_kv,) [FP32] - Log-decay rate
    const float*   __restrict__ dt_bias_ptr,       // (H_kv, 64) [FP32] - Decay bias
    const int32_t* __restrict__ perm_scan_ptr,     // (N_scan,) [Int32] - Scan-to-raster indices (nullable if !HAS_PERM)
    const int32_t* __restrict__ chunk_offsets,     // (num_chunks + 1,) [Int32] - Chunk token starts in scan order
    const int32_t* __restrict__ chunk_valid_lens,  // (num_chunks,) [Int32] - Valid tokens per chunk
    T*             __restrict__ d_proj_ptr,        // (total_L, total_proj_dim) [FP16] - Raster d_proj_inout (used when !BIDIR)
    T*             __restrict__ d_bwf_tmp_ptr,     // (3, H_kv, N_scan, 64) [FP16] - Temp gate grads (used when BIDIR)
    float*         __restrict__ d_A_log_ptr,       // (H_kv,) [FP32] - Output A_log grad
    float*         __restrict__ d_dt_bias_ptr,     // (H_kv, 64) [FP32] - Output dt_bias grad
    int64_t total_proj_dim,                        // scalar [int64] - Row stride of proj and d_proj_inout
    int64_t offset_b,                              // scalar [int64] - Column start of b
    int64_t offset_w,                              // scalar [int64] - Column start of w
    int64_t offset_f,                              // scalar [int64] - Column start of f
    int64_t N_scan,                                // scalar [int64] - Total tokens in scan sequences
    int64_t num_chunks                             // scalar [int64] - Total varlen chunks in scan order
) {
    // 1. Setup & Predication
    int chunk_idx = blockIdx.x;
    int h         = blockIdx.y;
    int tid       = threadIdx.x;
    if (chunk_idx >= num_chunks) return;

    int row_id   = tid / 8;
    int col_id   = tid % 8;
    int col_base = col_id * 8;

    int32_t chunk_start = chunk_offsets[chunk_idx];
    int32_t valid_len   = chunk_valid_lens[chunk_idx];

    float neg_exp_A = -expf(A_log_ptr[h]);
    const float* dt_row_ptr = dt_bias_ptr + static_cast<int64_t>(h) * D_HEAD + col_base;
    float4 dt0 = *reinterpret_cast<const float4*>(dt_row_ptr);
    float4 dt1 = *reinterpret_cast<const float4*>(dt_row_ptr + 4);
    float r_dt[8] = {dt0.x, dt0.y, dt0.z, dt0.w, dt1.x, dt1.y, dt1.z, dt1.w};

    struct alignas(VISION_SMEM_ALIGN) SmemStorage {
        float sDG_raw[CHUNK_SIZE * D_HEAD];
        float s_a_warp[NUM_THREADS / 32];
    };
    static_assert(sizeof(SmemStorage) <= VISION_TARGET_SMEM_PER_CTA_GEMM,
                  "kernel_vision_gates_decay_perm_bwd exceeds 32 KB SMEM budget");
    __shared__ SmemStorage smem;

    using SwizzleF32 = Swizzle<3, 2, 3>;
    auto smem_layout_f32 = composition(
        SwizzleF32{},
        make_layout(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{}))
    );
    auto sDG = make_tensor(make_smem_ptr(smem.sDG_raw), smem_layout_f32);

    auto cTile64 = make_identity_tensor(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}));

    TiledCopyFloat tiled_copy_f32;
    auto thr_copy_f32 = tiled_copy_f32.get_slice(tid);
    int64_t head_tok_off = (static_cast<int64_t>(h) * N_scan + chunk_start) * D_HEAD;
    auto gDG_in = make_tensor(
        make_gmem_ptr(dG_h_ptr + head_tok_off),
        make_layout(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{}))
    );
    auto tXgDG_in = thr_copy_f32.partition_S(gDG_in);
    auto tXsDG    = thr_copy_f32.partition_D(sDG);
    auto tCrDG    = make_fragment_like(tXgDG_in);
    auto tPredF32 = make_fragment_like<bool>(tXgDG_in);
    auto tXcF32   = thr_copy_f32.partition_S(cTile64);
    #pragma unroll
    for (int m = 0; m < size<1>(tPredF32); ++m) {
        #pragma unroll
        for (int n = 0; n < size<2>(tPredF32); ++n) {
            bool in_bounds = (get<0>(tXcF32(Int<0>{}, m, n)) < valid_len);
            #pragma unroll
            for (int v = 0; v < size<0>(tPredF32); ++v) {
                tPredF32(v, m, n) = in_bounds;
            }
        }
    }

    TiledCopyHalf tiled_copy_h;
    auto thr_copy_h = tiled_copy_h.get_slice(tid);

    RowCopy64 row_copy;
    auto thr_row_copy = row_copy.get_slice(col_id);

    int64_t col_off_h = static_cast<int64_t>(h) * D_HEAD;

    auto gDB_in = make_tensor(
        make_gmem_ptr(db_h_ptr + head_tok_off),
        make_layout(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{}))
    );
    auto gDW_in = make_tensor(
        make_gmem_ptr(dw_h_ptr + head_tok_off),
        make_layout(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{}))
    );

    auto tXgDB = thr_copy_h.partition_S(gDB_in);
    auto tXgDW = thr_copy_h.partition_S(gDW_in);

    auto tCrB  = make_fragment_like(tXgDB);
    auto tCrW  = make_fragment_like(tXgDW);
    auto tCrF  = make_fragment_like(tXgDB);
    auto tCrDB = make_fragment_like(tXgDB);
    auto tCrDW = make_fragment_like(tXgDW);
    auto rRow  = make_fragment_like(thr_row_copy.partition_S(
        make_tensor(make_gmem_ptr(proj_ptr), make_layout(make_shape(Int<1>{}, Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{})))
    ));

    auto tPred64   = make_fragment_like<bool>(tXgDB);
    auto tXcTile64 = thr_copy_h.partition_S(cTile64);
    #pragma unroll
    for (int m = 0; m < size<1>(tPred64); ++m) {
        #pragma unroll
        for (int n = 0; n < size<2>(tPred64); ++n) {
            bool in_bounds = (get<0>(tXcTile64(Int<0>{}, m, n)) < valid_len);
            #pragma unroll
            for (int v = 0; v < size<0>(tPred64); ++v) {
                tPred64(v, m, n) = in_bounds;
            }
        }
    }

    // 2. Load dG_h via swizzled SMEM and compute reverse suffix scan
    if (valid_len == CHUNK_SIZE) {
        cute::copy(tiled_copy_f32, tXgDG_in, tCrDG);
    } else {
        clear(tCrDG);
        cute::copy_if(tiled_copy_f32, tPredF32, tXgDG_in, tCrDG);
    }
    #pragma unroll
    for (int m = 0; m < size<1>(tXsDG); ++m) {
        *reinterpret_cast<uint4*>(&tXsDG(Int<0>{}, m, Int<0>{})) =
            *reinterpret_cast<const uint4*>(&tCrDG(Int<0>{}, m, Int<0>{}));
    }
    __syncthreads();

    if (tid < D_HEAD) {
        float acc = 0.0f;
        for (int r = valid_len - 1; r >= 0; --r) {
            acc += sDG(r, tid);
            sDG(r, tid) = acc;
        }
    }
    __syncthreads();

    // 3. Load raw b, w, f (permuted or direct) and upstream gate grads
    if (valid_len == CHUNK_SIZE) {
        cute::copy(tiled_copy_h, tXgDB, tCrDB);
        cute::copy(tiled_copy_h, tXgDW, tCrDW);
    } else {
        clear(tCrDB);
        clear(tCrDW);
        cute::copy_if(tiled_copy_h, tPred64, tXgDB, tCrDB);
        cute::copy_if(tiled_copy_h, tPred64, tXgDW, tCrDW);
    }

    if constexpr (HAS_PERM) {
        clear(tCrB);
        clear(tCrW);
        clear(tCrF);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            int local_row = m * 16 + row_id;
            if (local_row < valid_len) {
                int64_t base_row_off = static_cast<int64_t>(perm_scan_ptr[chunk_start + local_row]) * total_proj_dim + col_off_h;
                auto gRowB = make_tensor(
                    make_gmem_ptr(proj_ptr + base_row_off + offset_b),
                    make_layout(make_shape(Int<1>{}, Int<D_HEAD>{}), make_stride(total_proj_dim, Int<1>{}))
                );
                auto gRowW = make_tensor(
                    make_gmem_ptr(proj_ptr + base_row_off + offset_w),
                    make_layout(make_shape(Int<1>{}, Int<D_HEAD>{}), make_stride(total_proj_dim, Int<1>{}))
                );
                auto gRowF = make_tensor(
                    make_gmem_ptr(proj_ptr + base_row_off + offset_f),
                    make_layout(make_shape(Int<1>{}, Int<D_HEAD>{}), make_stride(total_proj_dim, Int<1>{}))
                );

                cute::copy(row_copy, thr_row_copy.partition_S(gRowB), rRow);
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    tCrB(v, m, 0) = rRow(v, 0, 0);
                }

                cute::copy(row_copy, thr_row_copy.partition_S(gRowW), rRow);
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    tCrW(v, m, 0) = rRow(v, 0, 0);
                }

                cute::copy(row_copy, thr_row_copy.partition_S(gRowF), rRow);
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    tCrF(v, m, 0) = rRow(v, 0, 0);
                }
            }
        }
    } else {
        auto gB_in = make_tensor(
            make_gmem_ptr(proj_ptr + static_cast<int64_t>(chunk_start) * total_proj_dim + offset_b + col_off_h),
            make_layout(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}), make_stride(total_proj_dim, Int<1>{}))
        );
        auto gW_in = make_tensor(
            make_gmem_ptr(proj_ptr + static_cast<int64_t>(chunk_start) * total_proj_dim + offset_w + col_off_h),
            make_layout(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}), make_stride(total_proj_dim, Int<1>{}))
        );
        auto gF_in = make_tensor(
            make_gmem_ptr(proj_ptr + static_cast<int64_t>(chunk_start) * total_proj_dim + offset_f + col_off_h),
            make_layout(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}), make_stride(total_proj_dim, Int<1>{}))
        );
        auto tXgB = thr_copy_h.partition_S(gB_in);
        auto tXgW = thr_copy_h.partition_S(gW_in);
        auto tXgF = thr_copy_h.partition_S(gF_in);
        if (valid_len == CHUNK_SIZE) {
            cute::copy(tiled_copy_h, tXgB, tCrB);
            cute::copy(tiled_copy_h, tXgW, tCrW);
            cute::copy(tiled_copy_h, tXgF, tCrF);
        } else {
            clear(tCrB);
            clear(tCrW);
            clear(tCrF);
            cute::copy_if(tiled_copy_h, tPred64, tXgB, tCrB);
            cute::copy_if(tiled_copy_h, tPred64, tXgW, tCrW);
            cute::copy_if(tiled_copy_h, tPred64, tXgF, tCrF);
        }
    }

    // 4. Evaluate FP32 gate/decay VJP and store to d_bwf_tmp (when BIDIR) or d_proj_inout
    float r_d_dt[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float r_dA = 0.0f;
    constexpr float b_scale = ALLOW_NEG_EIGVAL ? 2.0f : 1.0f;

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int local_row = m * 16 + row_id;
        float sb_f[8];
        float sw_f[8];

        #pragma unroll
        for (int v = 0; v < 8; v += 2) {
            __half2 b_h2  = __halves2half2(to_half_val(tCrB(v, m, 0)), to_half_val(tCrB(v + 1, m, 0)));
            __half2 w_h2  = __halves2half2(to_half_val(tCrW(v, m, 0)), to_half_val(tCrW(v + 1, m, 0)));
            __half2 sb_h2 = fast_sigmoid_h2(b_h2);
            __half2 sw_h2 = fast_sigmoid_h2(w_h2);
            sb_f[v]     = __half2float(__low2half(sb_h2));
            sb_f[v + 1] = __half2float(__high2half(sb_h2));
            sw_f[v]     = __half2float(__low2half(sw_h2));
            sw_f[v + 1] = __half2float(__high2half(sw_h2));
        }

        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            float db_eff = half_to_float(tCrDB(v, m, 0));
            float dw_eff = half_to_float(tCrDW(v, m, 0));
            float db_raw = db_eff * sb_f[v] * (1.0f - sb_f[v]) * b_scale;
            float dw_raw = dw_eff * sw_f[v] * (1.0f - sw_f[v]);

            float u     = half_to_float(tCrF(v, m, 0)) + r_dt[v];
            float sp    = stable_softplus_f(u);
            float sig_u = stable_sigmoid_f(u);
            float dg    = (local_row < valid_len) ? sDG(local_row, col_base + v) : 0.0f;
            float df    = dg * neg_exp_A * sig_u;

            if (local_row < valid_len) {
                r_d_dt[v] += df;
                r_dA      += dg * (neg_exp_A * sp);
            }

            tCrB(v, m, 0) = float_to_out<T>(db_raw);
            tCrW(v, m, 0) = float_to_out<T>(dw_raw);
            tCrF(v, m, 0) = float_to_out<T>(df);
        }
    }

    if constexpr (BIDIR) {
        int64_t kv_stride = (d_bwf_tmp_ptr != nullptr) ? (static_cast<int64_t>(gridDim.y) * N_scan * D_HEAD) : 0;
        auto gDB_tmp = make_tensor(
            make_gmem_ptr(d_bwf_tmp_ptr + head_tok_off),
            make_layout(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{}))
        );
        auto gDW_tmp = make_tensor(
            make_gmem_ptr(d_bwf_tmp_ptr + kv_stride + head_tok_off),
            make_layout(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{}))
        );
        auto gDF_tmp = make_tensor(
            make_gmem_ptr(d_bwf_tmp_ptr + 2 * kv_stride + head_tok_off),
            make_layout(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{}))
        );
        auto tXgDB_tmp = thr_copy_h.partition_D(gDB_tmp);
        auto tXgDW_tmp = thr_copy_h.partition_D(gDW_tmp);
        auto tXgDF_tmp = thr_copy_h.partition_D(gDF_tmp);
        if (valid_len == CHUNK_SIZE) {
            cute::copy(tiled_copy_h, tCrB, tXgDB_tmp);
            cute::copy(tiled_copy_h, tCrW, tXgDW_tmp);
            cute::copy(tiled_copy_h, tCrF, tXgDF_tmp);
        } else {
            cute::copy_if(tiled_copy_h, tPred64, tCrB, tXgDB_tmp);
            cute::copy_if(tiled_copy_h, tPred64, tCrW, tXgDW_tmp);
            cute::copy_if(tiled_copy_h, tPred64, tCrF, tXgDF_tmp);
        }
    } else if constexpr (HAS_PERM) {
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            int local_row = m * 16 + row_id;
            if (local_row < valid_len) {
                int64_t base_row_off = static_cast<int64_t>(perm_scan_ptr[chunk_start + local_row]) * total_proj_dim + col_off_h;
                auto gRowB = make_tensor(
                    make_gmem_ptr(d_proj_ptr + base_row_off + offset_b),
                    make_layout(make_shape(Int<1>{}, Int<D_HEAD>{}), make_stride(total_proj_dim, Int<1>{}))
                );
                auto gRowW = make_tensor(
                    make_gmem_ptr(d_proj_ptr + base_row_off + offset_w),
                    make_layout(make_shape(Int<1>{}, Int<D_HEAD>{}), make_stride(total_proj_dim, Int<1>{}))
                );
                auto gRowF = make_tensor(
                    make_gmem_ptr(d_proj_ptr + base_row_off + offset_f),
                    make_layout(make_shape(Int<1>{}, Int<D_HEAD>{}), make_stride(total_proj_dim, Int<1>{}))
                );

                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    rRow(v, 0, 0) = tCrB(v, m, 0);
                }
                cute::copy(row_copy, rRow, thr_row_copy.partition_D(gRowB));

                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    rRow(v, 0, 0) = tCrW(v, m, 0);
                }
                cute::copy(row_copy, rRow, thr_row_copy.partition_D(gRowW));

                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    rRow(v, 0, 0) = tCrF(v, m, 0);
                }
                cute::copy(row_copy, rRow, thr_row_copy.partition_D(gRowF));
            }
        }
    } else {
        auto gDB_out = make_tensor(
            make_gmem_ptr(d_proj_ptr + static_cast<int64_t>(chunk_start) * total_proj_dim + offset_b + col_off_h),
            make_layout(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}), make_stride(total_proj_dim, Int<1>{}))
        );
        auto gDW_out = make_tensor(
            make_gmem_ptr(d_proj_ptr + static_cast<int64_t>(chunk_start) * total_proj_dim + offset_w + col_off_h),
            make_layout(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}), make_stride(total_proj_dim, Int<1>{}))
        );
        auto gDF_out = make_tensor(
            make_gmem_ptr(d_proj_ptr + static_cast<int64_t>(chunk_start) * total_proj_dim + offset_f + col_off_h),
            make_layout(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}), make_stride(total_proj_dim, Int<1>{}))
        );
        auto tXgDB_out = thr_copy_h.partition_D(gDB_out);
        auto tXgDW_out = thr_copy_h.partition_D(gDW_out);
        auto tXgDF_out = thr_copy_h.partition_D(gDF_out);
        if (valid_len == CHUNK_SIZE) {
            cute::copy(tiled_copy_h, tCrB, tXgDB_out);
            cute::copy(tiled_copy_h, tCrW, tXgDW_out);
            cute::copy(tiled_copy_h, tCrF, tXgDF_out);
        } else {
            cute::copy_if(tiled_copy_h, tPred64, tCrB, tXgDB_out);
            cute::copy_if(tiled_copy_h, tPred64, tCrW, tXgDW_out);
            cute::copy_if(tiled_copy_h, tPred64, tCrF, tXgDF_out);
        }
    }

    // 5. Block reduce d_A_log and d_dt_bias via shared memory before atomicAdd
    constexpr int NUM_WARPS = NUM_THREADS / 32;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;

    float dA_warp = warp_reduce_sum(r_dA);
    if (lane_id == 0) {
        smem.s_a_warp[warp_id] = dA_warp;
    }
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane_id < NUM_WARPS) ? smem.s_a_warp[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0) {
            atomicAdd(d_A_log_ptr + h, val);
        }
    }

    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        sDG(row_id, col_base + v) = r_d_dt[v];
    }
    __syncthreads();

    if (tid < D_HEAD) {
        float dt_sum = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            dt_sum += sDG(r, tid);
        }
        atomicAdd(d_dt_bias_ptr + static_cast<int64_t>(h) * D_HEAD + tid, dt_sum);
    }
}

// Kernel 2b (Bwd, BIDIR only): raster-ordered non-atomic merge of d_bwf_tmp (fwd + rev) -> d_proj_inout
template <
    typename T,
    int NUM_THREADS,
    int CHUNK_SIZE,
    int D_HEAD,
    typename TiledCopyHalf,
    typename RowCopy64
>
__global__ void __launch_bounds__(NUM_THREADS) kernel_vision_bwf_dual_merge_bwd(
    const T*       __restrict__ d_bwf_tmp_ptr,     // (3, H_kv, 2 * total_L, 64) [FP16] - Bidirectional temp gate grads
    const int32_t* __restrict__ inv_perm_fwd_ptr,  // (total_L,) [Int32] - Raster-to-forward-scan slot
    const int32_t* __restrict__ inv_perm_rev_ptr,  // (total_L,) [Int32] - Raster-to-reverse-scan slot (relative to L)
    const int32_t* __restrict__ chunk_offsets,     // (num_chunks + 1,) [Int32] - Raster chunk token starts
    const int32_t* __restrict__ chunk_valid_lens,  // (num_chunks,) [Int32] - Valid tokens per raster chunk
    T*             __restrict__ d_proj_ptr,        // (total_L, total_proj_dim) [FP16] - Raster projection grad
    int64_t total_proj_dim,                        // scalar [int64] - Row stride of d_proj_inout
    int64_t offset_b,                              // scalar [int64] - Column start of b
    int64_t offset_w,                              // scalar [int64] - Column start of w
    int64_t offset_f,                              // scalar [int64] - Column start of f
    int64_t H_kv,                                  // scalar [int64] - Number of KV heads
    int64_t total_L,                               // scalar [int64] - Original raster tokens
    int64_t N_scan,                                // scalar [int64] - Bidirectional scan tokens (2 * total_L)
    int64_t num_chunks_orig                        // scalar [int64] - Raster chunk count across original batch
) {
    // 1. Setup & Predication
    int chunk_idx = blockIdx.x;
    int h         = blockIdx.y;
    int tid       = threadIdx.x;
    if (chunk_idx >= num_chunks_orig) return;

    int row_id = tid / 8;
    int col_id = tid % 8;

    int32_t chunk_start = chunk_offsets[chunk_idx];
    int32_t valid_len   = chunk_valid_lens[chunk_idx];
    int64_t col_off_h   = static_cast<int64_t>(h) * D_HEAD;

    TiledCopyHalf tiled_copy_h;
    auto thr_copy_h = tiled_copy_h.get_slice(tid);

    RowCopy64 row_copy;
    auto thr_row_copy = row_copy.get_slice(col_id);

    auto gDB_out = make_tensor(
        make_gmem_ptr(d_proj_ptr + static_cast<int64_t>(chunk_start) * total_proj_dim + offset_b + col_off_h),
        make_layout(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}), make_stride(total_proj_dim, Int<1>{}))
    );
    auto gDW_out = make_tensor(
        make_gmem_ptr(d_proj_ptr + static_cast<int64_t>(chunk_start) * total_proj_dim + offset_w + col_off_h),
        make_layout(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}), make_stride(total_proj_dim, Int<1>{}))
    );
    auto gDF_out = make_tensor(
        make_gmem_ptr(d_proj_ptr + static_cast<int64_t>(chunk_start) * total_proj_dim + offset_f + col_off_h),
        make_layout(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}), make_stride(total_proj_dim, Int<1>{}))
    );

    auto tXgDB_out = thr_copy_h.partition_D(gDB_out);
    auto tXgDW_out = thr_copy_h.partition_D(gDW_out);
    auto tXgDF_out = thr_copy_h.partition_D(gDF_out);

    auto tCrB = make_fragment_like(tXgDB_out);
    auto tCrW = make_fragment_like(tXgDW_out);
    auto tCrF = make_fragment_like(tXgDF_out);
    auto rFwd = make_fragment_like(thr_row_copy.partition_S(
        make_tensor(make_gmem_ptr(d_bwf_tmp_ptr), make_layout(make_shape(Int<1>{}, Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{})))
    ));
    auto rRev = make_fragment_like(rFwd);

    auto tPred64   = make_fragment_like<bool>(tXgDB_out);
    auto cTile64   = make_identity_tensor(make_shape(Int<CHUNK_SIZE>{}, Int<D_HEAD>{}));
    auto tXcTile64 = thr_copy_h.partition_S(cTile64);
    #pragma unroll
    for (int m = 0; m < size<1>(tPred64); ++m) {
        #pragma unroll
        for (int n = 0; n < size<2>(tPred64); ++n) {
            bool in_bounds = (get<0>(tXcTile64(Int<0>{}, m, n)) < valid_len);
            #pragma unroll
            for (int v = 0; v < size<0>(tPred64); ++v) {
                tPred64(v, m, n) = in_bounds;
            }
        }
    }

    // 2. Gather forward + reverse temp gate grads per raster token and sum in FP32
    clear(tCrB);
    clear(tCrW);
    clear(tCrF);

    const int64_t kv_stride   = H_kv * N_scan * D_HEAD;
    const int64_t head_offset = static_cast<int64_t>(h) * N_scan * D_HEAD;

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int local_row = m * 16 + row_id;
        if (local_row < valid_len) {
            int32_t r     = chunk_start + local_row;
            int64_t s_fwd = static_cast<int64_t>(inv_perm_fwd_ptr[r]);
            int64_t s_rev = total_L + static_cast<int64_t>(inv_perm_rev_ptr[r]);

            // Merge channel 0: b
            {
                const T* base_b = d_bwf_tmp_ptr + head_offset;
                auto gFwd = make_tensor(make_gmem_ptr(base_b + s_fwd * D_HEAD), make_layout(make_shape(Int<1>{}, Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{})));
                auto gRev = make_tensor(make_gmem_ptr(base_b + s_rev * D_HEAD), make_layout(make_shape(Int<1>{}, Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{})));
                cute::copy(row_copy, thr_row_copy.partition_S(gFwd), rFwd);
                cute::copy(row_copy, thr_row_copy.partition_S(gRev), rRev);
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    tCrB(v, m, 0) = float_to_out<T>(half_to_float(rFwd(v, 0, 0)) + half_to_float(rRev(v, 0, 0)));
                }
            }

            // Merge channel 1: w
            {
                const T* base_w = d_bwf_tmp_ptr + kv_stride + head_offset;
                auto gFwd = make_tensor(make_gmem_ptr(base_w + s_fwd * D_HEAD), make_layout(make_shape(Int<1>{}, Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{})));
                auto gRev = make_tensor(make_gmem_ptr(base_w + s_rev * D_HEAD), make_layout(make_shape(Int<1>{}, Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{})));
                cute::copy(row_copy, thr_row_copy.partition_S(gFwd), rFwd);
                cute::copy(row_copy, thr_row_copy.partition_S(gRev), rRev);
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    tCrW(v, m, 0) = float_to_out<T>(half_to_float(rFwd(v, 0, 0)) + half_to_float(rRev(v, 0, 0)));
                }
            }

            // Merge channel 2: f
            {
                const T* base_f = d_bwf_tmp_ptr + 2 * kv_stride + head_offset;
                auto gFwd = make_tensor(make_gmem_ptr(base_f + s_fwd * D_HEAD), make_layout(make_shape(Int<1>{}, Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{})));
                auto gRev = make_tensor(make_gmem_ptr(base_f + s_rev * D_HEAD), make_layout(make_shape(Int<1>{}, Int<D_HEAD>{}), make_stride(Int<D_HEAD>{}, Int<1>{})));
                cute::copy(row_copy, thr_row_copy.partition_S(gFwd), rFwd);
                cute::copy(row_copy, thr_row_copy.partition_S(gRev), rRev);
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    tCrF(v, m, 0) = float_to_out<T>(half_to_float(rFwd(v, 0, 0)) + half_to_float(rRev(v, 0, 0)));
                }
            }
        }
    }

    // 3. Coalesced store into raster d_proj_inout
    if (valid_len == CHUNK_SIZE) {
        cute::copy(tiled_copy_h, tCrB, tXgDB_out);
        cute::copy(tiled_copy_h, tCrW, tXgDW_out);
        cute::copy(tiled_copy_h, tCrF, tXgDF_out);
    } else {
        cute::copy_if(tiled_copy_h, tPred64, tCrB, tXgDB_out);
        cute::copy_if(tiled_copy_h, tPred64, tCrW, tXgDW_out);
        cute::copy_if(tiled_copy_h, tPred64, tCrF, tXgDF_out);
    }
}

} // namespace vision_proj_conv_prep_bwd_detail
using namespace vision_proj_conv_prep_bwd_detail;

// ============================================================================
// Part 2: Host Dispatch Helpers and PyTorch Entry Points
// ============================================================================

namespace vision_proj_conv_prep_bwd_detail {

using TiledCopyChunkHalf = decltype(make_tiled_copy(
    Copy_Atom<UniversalCopy<uint4>, cutlass::half_t>{},
    Layout<Shape<_16, _8>, Stride<_8, _1>>{},
    Layout<Shape<_1, _8>, Stride<_8, _1>>{}
));

using RowCopy64Half = decltype(make_tiled_copy(
    Copy_Atom<UniversalCopy<uint4>, cutlass::half_t>{},
    Layout<Shape<_1, _8>, Stride<_8, _1>>{},
    Layout<Shape<_1, _8>, Stride<_8, _1>>{}
));

using TiledCopyChunkFloat = decltype(make_tiled_copy(
    Copy_Atom<UniversalCopy<uint4>, float>{},
    Layout<Shape<_8, _16>, Stride<_16, _1>>{},
    Layout<Shape<_1, _4>, Stride<_4, _1>>{}
));

struct ProjOffsets {
    int64_t D_q;
    int64_t D_k;
    int64_t D_v;
    int64_t D_out;
    int64_t D_qkv;
    int64_t offset_b;
    int64_t offset_w;
    int64_t offset_f;
    int64_t offset_ogate;
    int64_t total_proj_dim;
};

inline ProjOffsets compute_proj_offsets(
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t d_k,
    int64_t d_v
) {
    ProjOffsets po;
    po.D_q            = num_q_heads * d_k;
    po.D_k            = num_kv_heads * d_k;
    po.D_v            = num_kv_heads * d_v;
    po.D_out          = num_q_heads * d_v;
    po.D_qkv          = po.D_q + po.D_k + po.D_v;
    po.offset_b       = po.D_qkv;
    po.offset_w       = po.offset_b + po.D_k;
    po.offset_f       = po.offset_w + po.D_v;
    po.offset_ogate   = po.offset_f + po.D_k;
    po.total_proj_dim = po.offset_ogate + po.D_out;
    return po;
}

template <bool HAS_PERM, bool BIDIR>
inline void launch_vision_conv_dx_gather_bwd(
    const cutlass::half_t* dcb_ptr,
    const cutlass::half_t* cw_ptr,
    const int32_t* inv_fwd_ptr,
    const int32_t* inv_rev_ptr,
    const int32_t* cu_scan_ptr,
    const int32_t* c_off,
    const int32_t* c_vlen,
    const int32_t* c_seq,
    cutlass::half_t* dproj_ptr,
    int64_t total_proj_dim,
    int64_t D_qkv,
    int64_t H_total,
    int64_t total_L,
    int64_t N_scan,
    int64_t num_chunks_orig,
    cudaStream_t stream
) {
    constexpr int NUM_THREADS = 128;
    constexpr int CHUNK_SIZE  = 64;
    constexpr int D_HEAD      = 64;
    dim3 grid(static_cast<unsigned int>(num_chunks_orig), static_cast<unsigned int>(H_total));
    dim3 block(NUM_THREADS);
    kernel_vision_conv_dx_gather_bwd<
        cutlass::half_t, NUM_THREADS, CHUNK_SIZE, D_HEAD,
        HAS_PERM, BIDIR, TiledCopyChunkHalf, RowCopy64Half
    ><<<grid, block, 0, stream>>>(
        dcb_ptr, cw_ptr, inv_fwd_ptr, inv_rev_ptr, cu_scan_ptr,
        c_off, c_vlen, c_seq, dproj_ptr,
        total_proj_dim, D_qkv, total_L, N_scan, num_chunks_orig
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool HAS_PERM, bool ALLOW_NEG_EIGVAL, bool BIDIR>
inline void launch_vision_gates_decay_perm_bwd(
    const cutlass::half_t* db_ptr,
    const cutlass::half_t* dw_ptr,
    const float* dG_ptr,
    const cutlass::half_t* proj_ptr,
    const float* A_ptr,
    const float* dt_ptr,
    const int32_t* perm_ptr,
    const int32_t* c_off,
    const int32_t* c_vlen,
    cutlass::half_t* dproj_ptr,
    cutlass::half_t* d_bwf_tmp_ptr,
    float* dA_ptr,
    float* ddt_ptr,
    const ProjOffsets& po,
    int64_t num_kv_heads,
    int64_t N_scan,
    int64_t num_chunks,
    cudaStream_t stream
) {
    constexpr int NUM_THREADS = 128;
    constexpr int CHUNK_SIZE  = 64;
    constexpr int D_HEAD      = 64;
    dim3 grid(static_cast<unsigned int>(num_chunks), static_cast<unsigned int>(num_kv_heads));
    dim3 block(NUM_THREADS);
    kernel_vision_gates_decay_perm_bwd<
        cutlass::half_t, NUM_THREADS, CHUNK_SIZE, D_HEAD,
        HAS_PERM, ALLOW_NEG_EIGVAL, BIDIR,
        TiledCopyChunkHalf, RowCopy64Half, TiledCopyChunkFloat
    ><<<grid, block, 0, stream>>>(
        db_ptr, dw_ptr, dG_ptr, proj_ptr, A_ptr, dt_ptr, perm_ptr, c_off, c_vlen,
        dproj_ptr, d_bwf_tmp_ptr, dA_ptr, ddt_ptr,
        po.total_proj_dim, po.offset_b, po.offset_w, po.offset_f, N_scan, num_chunks
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace vision_proj_conv_prep_bwd_detail
using namespace vision_proj_conv_prep_bwd_detail;

// Outputs: (d_proj_inout, d_conv_weight, d_A_log, d_dt_bias)
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
vision_proj_conv_prep_bwd(
    const at::Tensor& dq_h,
    const at::Tensor& dk_h,
    const at::Tensor& dv_h,
    const at::Tensor& db_h,
    const at::Tensor& dw_h,
    const at::Tensor& dG_h,
    const at::Tensor& proj,
    const at::Tensor& conv_weight,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const at::Tensor& q_inv_norm,
    const at::Tensor& k_inv_norm,
    const at::Tensor& perm_scan,
    const at::Tensor& inv_perm_fwd,
    const std::optional<at::Tensor>& inv_perm_rev,
    const at::Tensor& cu_seq_lens_scan,
    at::Tensor& d_proj_inout,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t d_k,
    int64_t d_v,
    int64_t conv_size,
    int64_t chunk_size,
    double scale,
    bool allow_neg_eigval,
    bool has_perm,
    bool bidirectional
) {
    c10::cuda::CUDAGuard device_guard(proj.device());

    TORCH_CHECK(d_k == 64 && d_v == 64, "d_k and d_v must be 64");
    TORCH_CHECK(conv_size == 4, "conv_size must be 4");
    TORCH_CHECK(chunk_size == 64, "chunk_size must be 64");
    TORCH_CHECK(num_kv_heads > 0 && num_q_heads > 0 && (num_q_heads % num_kv_heads == 0),
                "num_q_heads must be positive and divisible by num_kv_heads");
    if (bidirectional) {
        TORCH_CHECK(has_perm, "bidirectional mode requires has_perm=true");
        TORCH_CHECK(inv_perm_rev.has_value(), "inv_perm_rev must be provided when bidirectional=true");
    }

    ProjOffsets po = compute_proj_offsets(num_q_heads, num_kv_heads, d_k, d_v);

    TORCH_CHECK(proj.is_cuda() && proj.scalar_type() == at::ScalarType::Half, "proj must be CUDA float16");
    TORCH_CHECK(proj.dim() == 2 && proj.is_contiguous(), "proj must be contiguous 2D");
    TORCH_CHECK(proj.size(1) == po.total_proj_dim, "proj column dimension mismatch");

    TORCH_CHECK(conv_weight.is_cuda() && conv_weight.scalar_type() == at::ScalarType::Half,
                "conv_weight must be CUDA float16");
    TORCH_CHECK(conv_weight.dim() == 2 && conv_weight.is_contiguous(), "conv_weight must be contiguous 2D");
    TORCH_CHECK(conv_weight.size(0) == conv_size && conv_weight.size(1) == po.D_qkv, "conv_weight shape mismatch");

    TORCH_CHECK(A_log.is_cuda() && A_log.scalar_type() == at::ScalarType::Float, "A_log must be CUDA float32");
    TORCH_CHECK(A_log.dim() == 1 && A_log.is_contiguous() && A_log.size(0) == num_kv_heads, "A_log shape mismatch");

    TORCH_CHECK(dt_bias.is_cuda() && dt_bias.scalar_type() == at::ScalarType::Float, "dt_bias must be CUDA float32");
    TORCH_CHECK(dt_bias.dim() == 2 && dt_bias.is_contiguous(), "dt_bias must be contiguous 2D");
    TORCH_CHECK(dt_bias.size(0) == num_kv_heads && dt_bias.size(1) == d_k, "dt_bias shape mismatch");

    TORCH_CHECK(cu_seq_lens_scan.is_cuda() && cu_seq_lens_scan.dim() == 1 && cu_seq_lens_scan.size(0) >= 1,
                "cu_seq_lens_scan must be a 1D CUDA tensor with size >= 1");
    TORCH_CHECK(cu_seq_lens_scan.scalar_type() == at::ScalarType::Int ||
                cu_seq_lens_scan.scalar_type() == at::ScalarType::Long,
                "cu_seq_lens_scan must be int32 or int64");

    int64_t total_L = proj.size(0);
    int64_t N_scan  = total_L;
    if (has_perm) {
        TORCH_CHECK(perm_scan.is_cuda() && perm_scan.scalar_type() == at::ScalarType::Int &&
                    perm_scan.dim() == 1 && perm_scan.is_contiguous(),
                    "perm_scan must be contiguous CUDA int32 1D");
        N_scan = perm_scan.size(0);
        TORCH_CHECK(N_scan == (bidirectional ? 2 * total_L : total_L), "perm_scan length mismatch");

        TORCH_CHECK(inv_perm_fwd.is_cuda() && inv_perm_fwd.scalar_type() == at::ScalarType::Int &&
                    inv_perm_fwd.dim() == 1 && inv_perm_fwd.is_contiguous() && inv_perm_fwd.size(0) == total_L,
                    "inv_perm_fwd must be contiguous CUDA int32 of length total_L");
        if (bidirectional) {
            const auto& irev = *inv_perm_rev;
            TORCH_CHECK(irev.is_cuda() && irev.scalar_type() == at::ScalarType::Int &&
                        irev.dim() == 1 && irev.is_contiguous() && irev.size(0) == total_L,
                        "inv_perm_rev must be contiguous CUDA int32 of length total_L");
        }
    }

    auto check_head3d = [&](const at::Tensor& t, const char* name, int64_t H, int64_t D, at::ScalarType dtype) {
        TORCH_CHECK(t.is_cuda() && t.scalar_type() == dtype, name, " dtype or device mismatch");
        TORCH_CHECK(t.dim() == 3 && t.is_contiguous(), name, " must be contiguous 3D");
        TORCH_CHECK(t.size(0) == H && t.size(1) == N_scan && t.size(2) == D, name, " shape mismatch");
    };
    check_head3d(dq_h, "dq_h", num_q_heads,  d_k, at::ScalarType::Half);
    check_head3d(dk_h, "dk_h", num_kv_heads, d_k, at::ScalarType::Half);
    check_head3d(dv_h, "dv_h", num_kv_heads, d_v, at::ScalarType::Half);
    check_head3d(db_h, "db_h", num_kv_heads, d_k, at::ScalarType::Half);
    check_head3d(dw_h, "dw_h", num_kv_heads, d_v, at::ScalarType::Half);
    check_head3d(dG_h, "dG_h", num_kv_heads, d_k, at::ScalarType::Float);

    TORCH_CHECK(q_inv_norm.is_cuda() && q_inv_norm.scalar_type() == at::ScalarType::Float &&
                q_inv_norm.dim() == 2 && q_inv_norm.is_contiguous() &&
                q_inv_norm.size(0) == num_q_heads && q_inv_norm.size(1) == N_scan,
                "q_inv_norm must be contiguous CUDA float32 (num_q_heads, N_scan)");
    TORCH_CHECK(k_inv_norm.is_cuda() && k_inv_norm.scalar_type() == at::ScalarType::Float &&
                k_inv_norm.dim() == 2 && k_inv_norm.is_contiguous() &&
                k_inv_norm.size(0) == num_kv_heads && k_inv_norm.size(1) == N_scan,
                "k_inv_norm must be contiguous CUDA float32 (num_kv_heads, N_scan)");

    TORCH_CHECK(d_proj_inout.is_cuda() && d_proj_inout.scalar_type() == at::ScalarType::Half &&
                d_proj_inout.dim() == 2 && d_proj_inout.is_contiguous() &&
                d_proj_inout.size(0) == total_L && d_proj_inout.size(1) == po.total_proj_dim,
                "d_proj_inout must be contiguous CUDA float16 (total_L, total_proj_dim)");

    at::Tensor cu_scan_i32 = (cu_seq_lens_scan.scalar_type() == at::ScalarType::Int && cu_seq_lens_scan.is_contiguous())
        ? cu_seq_lens_scan
        : cu_seq_lens_scan.to(at::kInt).contiguous();
    VisionVarlenChunkMeta meta = compute_vision_varlen_chunk_metadata(cu_scan_i32, chunk_size);
    if (bidirectional) {
        TORCH_CHECK((cu_scan_i32.size(0) - 1) % 2 == 0 && (meta.num_chunks % 2) == 0,
                    "cu_seq_lens_scan must contain symmetric 2B sequences when bidirectional=true");
    }

    auto h_opts = proj.options();
    auto f_opts = proj.options().dtype(at::kFloat);

    at::Tensor d_A_log   = torch::zeros({num_kv_heads}, f_opts);
    at::Tensor d_dt_bias = torch::zeros({num_kv_heads, d_k}, f_opts);

    if (total_L == 0 || N_scan == 0 || meta.num_chunks == 0) {
        at::Tensor d_conv_weight = torch::zeros({conv_size, po.D_qkv}, h_opts);
        return std::make_tuple(d_proj_inout, d_conv_weight, d_A_log, d_dt_bias);
    }

    int64_t H_total         = num_q_heads + 2 * num_kv_heads;
    int64_t num_chunks_orig = bidirectional ? (meta.num_chunks / 2) : meta.num_chunks;

    at::Tensor d_conv_buf    = torch::empty({H_total, N_scan, d_k}, h_opts);
    at::Tensor d_conv_w_fp32 = torch::zeros({conv_size, po.D_qkv}, f_opts);

    at::Tensor dq_a     = ensure_aligned16(dq_h);
    at::Tensor dk_a     = ensure_aligned16(dk_h);
    at::Tensor dv_a     = ensure_aligned16(dv_h);
    at::Tensor db_a     = ensure_aligned16(db_h);
    at::Tensor dw_a     = ensure_aligned16(dw_h);
    at::Tensor dG_a     = ensure_aligned16(dG_h);
    at::Tensor proj_a   = ensure_aligned16(proj);
    at::Tensor conv_w_a = ensure_aligned16(conv_weight);
    at::Tensor A_log_a  = ensure_aligned16(A_log);
    at::Tensor dt_a     = ensure_aligned16(dt_bias);
    at::Tensor d_proj_a = ensure_aligned16(d_proj_inout);

    const int32_t* perm_ptr    = has_perm ? perm_scan.data_ptr<int32_t>() : nullptr;
    const int32_t* inv_fwd_ptr = has_perm ? inv_perm_fwd.data_ptr<int32_t>() : nullptr;
    const int32_t* inv_rev_ptr = (has_perm && bidirectional) ? inv_perm_rev->data_ptr<int32_t>() : nullptr;

    const int32_t* cu_ptr = cu_scan_i32.data_ptr<int32_t>();
    const int32_t* c_off  = meta.chunk_offsets.data_ptr<int32_t>();
    const int32_t* c_vlen = meta.chunk_valid_lens.data_ptr<int32_t>();
    const int32_t* c_seq  = meta.chunk_seq_ids.data_ptr<int32_t>();
    const int32_t* c_loc  = meta.chunk_local_starts.data_ptr<int32_t>();

    constexpr int NUM_THREADS = 128;
    constexpr int CHUNK_SIZE  = 64;
    constexpr int D_HEAD      = 64;

    // 1. Kernel 1a: L2-norm + SiLU VJP -> d_conv_buf and d_conv_w_fp32
    {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        dim3 grid(static_cast<unsigned int>(meta.num_chunks), static_cast<unsigned int>(H_total));
        dim3 block(NUM_THREADS);

        const auto* dq_ptr   = reinterpret_cast<const cutlass::half_t*>(dq_a.data_ptr<at::Half>());
        const auto* dk_ptr   = reinterpret_cast<const cutlass::half_t*>(dk_a.data_ptr<at::Half>());
        const auto* dv_ptr   = reinterpret_cast<const cutlass::half_t*>(dv_a.data_ptr<at::Half>());
        const auto* proj_ptr = reinterpret_cast<const cutlass::half_t*>(proj_a.data_ptr<at::Half>());
        const auto* cw_ptr   = reinterpret_cast<const cutlass::half_t*>(conv_w_a.data_ptr<at::Half>());
        const float* qi_ptr  = q_inv_norm.data_ptr<float>();
        const float* ki_ptr  = k_inv_norm.data_ptr<float>();
        auto* dcb_ptr        = reinterpret_cast<cutlass::half_t*>(d_conv_buf.data_ptr<at::Half>());
        float* dcw_fp32_ptr  = d_conv_w_fp32.data_ptr<float>();

        if (has_perm) {
            kernel_vision_conv_act_l2_perm_bwd<
                cutlass::half_t, NUM_THREADS, CHUNK_SIZE, D_HEAD, true, TiledCopyChunkHalf, RowCopy64Half
            ><<<grid, block, 0, stream>>>(
                dq_ptr, dk_ptr, dv_ptr, proj_ptr, cw_ptr, qi_ptr, ki_ptr, perm_ptr,
                c_off, c_vlen, c_loc, dcb_ptr, dcw_fp32_ptr,
                po.total_proj_dim, po.D_qkv, num_q_heads, num_kv_heads, N_scan, meta.num_chunks, static_cast<float>(scale)
            );
        } else {
            kernel_vision_conv_act_l2_perm_bwd<
                cutlass::half_t, NUM_THREADS, CHUNK_SIZE, D_HEAD, false, TiledCopyChunkHalf, RowCopy64Half
            ><<<grid, block, 0, stream>>>(
                dq_ptr, dk_ptr, dv_ptr, proj_ptr, cw_ptr, qi_ptr, ki_ptr, perm_ptr,
                c_off, c_vlen, c_loc, dcb_ptr, dcw_fp32_ptr,
                po.total_proj_dim, po.D_qkv, num_q_heads, num_kv_heads, N_scan, meta.num_chunks, static_cast<float>(scale)
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // 2. Kernel 1b: Raster 4-tap transpose-conv gather -> d_proj_inout[0:D_qkv] (no atomicAdd)
    {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        const auto* dcb_ptr = reinterpret_cast<const cutlass::half_t*>(d_conv_buf.data_ptr<at::Half>());
        const auto* cw_ptr  = reinterpret_cast<const cutlass::half_t*>(conv_w_a.data_ptr<at::Half>());
        auto* dproj_ptr     = reinterpret_cast<cutlass::half_t*>(d_proj_a.data_ptr<at::Half>());

        int k1b_flags = (has_perm ? 2 : 0) | (bidirectional ? 1 : 0);
        switch (k1b_flags) {
            case 0: launch_vision_conv_dx_gather_bwd<false, false>(dcb_ptr, cw_ptr, inv_fwd_ptr, inv_rev_ptr, cu_ptr, c_off, c_vlen, c_seq, dproj_ptr, po.total_proj_dim, po.D_qkv, H_total, total_L, N_scan, num_chunks_orig, stream); break;
            case 1: launch_vision_conv_dx_gather_bwd<false, true>(dcb_ptr, cw_ptr, inv_fwd_ptr, inv_rev_ptr, cu_ptr, c_off, c_vlen, c_seq, dproj_ptr, po.total_proj_dim, po.D_qkv, H_total, total_L, N_scan, num_chunks_orig, stream); break;
            case 2: launch_vision_conv_dx_gather_bwd<true, false>(dcb_ptr, cw_ptr, inv_fwd_ptr, inv_rev_ptr, cu_ptr, c_off, c_vlen, c_seq, dproj_ptr, po.total_proj_dim, po.D_qkv, H_total, total_L, N_scan, num_chunks_orig, stream); break;
            case 3: launch_vision_conv_dx_gather_bwd<true, true>(dcb_ptr, cw_ptr, inv_fwd_ptr, inv_rev_ptr, cu_ptr, c_off, c_vlen, c_seq, dproj_ptr, po.total_proj_dim, po.D_qkv, H_total, total_L, N_scan, num_chunks_orig, stream); break;
        }
    }

    d_conv_buf.reset();

    // 3. Kernel 2a (+ Kernel 2b if BIDIR): Gates and channel-wise decay VJP -> d_proj_inout, d_A_log, d_dt_bias
    at::Tensor d_bwf_tmp = bidirectional
        ? torch::empty({3, num_kv_heads, N_scan, d_k}, h_opts)
        : at::Tensor();

    {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        const auto* db_ptr   = reinterpret_cast<const cutlass::half_t*>(db_a.data_ptr<at::Half>());
        const auto* dw_ptr   = reinterpret_cast<const cutlass::half_t*>(dw_a.data_ptr<at::Half>());
        const float* dG_ptr  = dG_a.data_ptr<float>();
        const auto* proj_ptr = reinterpret_cast<const cutlass::half_t*>(proj_a.data_ptr<at::Half>());
        const float* A_ptr   = A_log_a.data_ptr<float>();
        const float* dt_ptr  = dt_a.data_ptr<float>();
        auto* dproj_ptr      = reinterpret_cast<cutlass::half_t*>(d_proj_a.data_ptr<at::Half>());
        auto* dbwf_tmp_ptr   = bidirectional ? reinterpret_cast<cutlass::half_t*>(d_bwf_tmp.data_ptr<at::Half>()) : nullptr;
        float* dA_ptr        = d_A_log.data_ptr<float>();
        float* ddt_ptr       = d_dt_bias.data_ptr<float>();

        int k2_flags = (has_perm ? 4 : 0) | (allow_neg_eigval ? 2 : 0) | (bidirectional ? 1 : 0);
        switch (k2_flags) {
            case 0: launch_vision_gates_decay_perm_bwd<false, false, false>(db_ptr, dw_ptr, dG_ptr, proj_ptr, A_ptr, dt_ptr, perm_ptr, c_off, c_vlen, dproj_ptr, dbwf_tmp_ptr, dA_ptr, ddt_ptr, po, num_kv_heads, N_scan, meta.num_chunks, stream); break;
            case 1: launch_vision_gates_decay_perm_bwd<false, false, true>(db_ptr, dw_ptr, dG_ptr, proj_ptr, A_ptr, dt_ptr, perm_ptr, c_off, c_vlen, dproj_ptr, dbwf_tmp_ptr, dA_ptr, ddt_ptr, po, num_kv_heads, N_scan, meta.num_chunks, stream); break;
            case 2: launch_vision_gates_decay_perm_bwd<false, true, false>(db_ptr, dw_ptr, dG_ptr, proj_ptr, A_ptr, dt_ptr, perm_ptr, c_off, c_vlen, dproj_ptr, dbwf_tmp_ptr, dA_ptr, ddt_ptr, po, num_kv_heads, N_scan, meta.num_chunks, stream); break;
            case 3: launch_vision_gates_decay_perm_bwd<false, true, true>(db_ptr, dw_ptr, dG_ptr, proj_ptr, A_ptr, dt_ptr, perm_ptr, c_off, c_vlen, dproj_ptr, dbwf_tmp_ptr, dA_ptr, ddt_ptr, po, num_kv_heads, N_scan, meta.num_chunks, stream); break;
            case 4: launch_vision_gates_decay_perm_bwd<true, false, false>(db_ptr, dw_ptr, dG_ptr, proj_ptr, A_ptr, dt_ptr, perm_ptr, c_off, c_vlen, dproj_ptr, dbwf_tmp_ptr, dA_ptr, ddt_ptr, po, num_kv_heads, N_scan, meta.num_chunks, stream); break;
            case 5: launch_vision_gates_decay_perm_bwd<true, false, true>(db_ptr, dw_ptr, dG_ptr, proj_ptr, A_ptr, dt_ptr, perm_ptr, c_off, c_vlen, dproj_ptr, dbwf_tmp_ptr, dA_ptr, ddt_ptr, po, num_kv_heads, N_scan, meta.num_chunks, stream); break;
            case 6: launch_vision_gates_decay_perm_bwd<true, true, false>(db_ptr, dw_ptr, dG_ptr, proj_ptr, A_ptr, dt_ptr, perm_ptr, c_off, c_vlen, dproj_ptr, dbwf_tmp_ptr, dA_ptr, ddt_ptr, po, num_kv_heads, N_scan, meta.num_chunks, stream); break;
            case 7: launch_vision_gates_decay_perm_bwd<true, true, true>(db_ptr, dw_ptr, dG_ptr, proj_ptr, A_ptr, dt_ptr, perm_ptr, c_off, c_vlen, dproj_ptr, dbwf_tmp_ptr, dA_ptr, ddt_ptr, po, num_kv_heads, N_scan, meta.num_chunks, stream); break;
        }
    }

    if (bidirectional) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        dim3 grid(static_cast<unsigned int>(num_chunks_orig), static_cast<unsigned int>(num_kv_heads));
        dim3 block(NUM_THREADS);

        const auto* dbwf_tmp_ptr = reinterpret_cast<const cutlass::half_t*>(d_bwf_tmp.data_ptr<at::Half>());
        auto* dproj_ptr          = reinterpret_cast<cutlass::half_t*>(d_proj_a.data_ptr<at::Half>());

        kernel_vision_bwf_dual_merge_bwd<
            cutlass::half_t, NUM_THREADS, CHUNK_SIZE, D_HEAD, TiledCopyChunkHalf, RowCopy64Half
        ><<<grid, block, 0, stream>>>(
            dbwf_tmp_ptr, inv_fwd_ptr, inv_rev_ptr, c_off, c_vlen, dproj_ptr,
            po.total_proj_dim, po.offset_b, po.offset_w, po.offset_f,
            num_kv_heads, total_L, N_scan, num_chunks_orig
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        d_bwf_tmp.reset();
    }

    if (!d_proj_a.is_same(d_proj_inout)) {
        // Preserve d_o_gate slice written earlier by output_combine_bwd
        d_proj_inout.slice(1, 0, po.offset_ogate).copy_(d_proj_a.slice(1, 0, po.offset_ogate));
    }

    at::Tensor d_conv_weight = d_conv_w_fp32.to(at::kHalf);
    d_conv_w_fp32.reset();

    return std::make_tuple(d_proj_inout, d_conv_weight, d_A_log, d_dt_bias);
}
