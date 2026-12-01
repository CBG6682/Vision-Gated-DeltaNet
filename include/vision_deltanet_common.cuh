#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <vector>

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>

#include <torch/extension.h>

#include "vision_deltanet_ops.cuh"

using namespace cute;

// 1. SM75 Hardware & Numerical Constants

constexpr int VISION_SMEM_ALIGN = 16;
constexpr int VISION_GMEM_VECTOR_BITS = 128;
constexpr size_t VISION_TARGET_SMEM_PER_CTA_GEMM = 32768;       // 32 KB
constexpr size_t VISION_DYNAMIC_SMEM_OPTIN_THRESHOLD = 49152;   // 48 KB

constexpr float VISION_RCP_LN2 = 1.4426950408889634f;
constexpr float VISION_LN2 = 0.6931471805599453f;
constexpr float VISION_GUARD_MARGIN = 1.0f / 32.0f;
constexpr float VISION_GUARD_QUANT_TOL_MULT = 4.0f;
constexpr float VISION_FP16_EPS = 9.765625e-4f;

// 2. O(1) Unified 2D Zigzag & Sequence Coordinate Mapping

// Maps 2D grid coordinates (i, j) in (H, W) to 1D scan index s in [0, H * W - 1].
__device__ __forceinline__ int compute_scan_pos_2d(
    int i,
    int j,
    int H,
    int W,
    int scan_mode
) {
    const int base_mode = scan_mode >> 1;
    const int is_rev = scan_mode & 1;
    int64_t s = 0;

    if (base_mode == 0) {
        s = static_cast<int64_t>(i) * W + j;
    } else if (base_mode == 1) {
        const int col = (i & 1) ? (W - 1 - j) : j;
        s = static_cast<int64_t>(i) * W + col;
    } else if (base_mode == 2) {
        const int row = (j & 1) ? (H - 1 - i) : i;
        s = static_cast<int64_t>(j) * H + row;
    } else {
        // DiagMain (base_mode == 3) reuses anti-diagonal formula under horizontal reflection
        const int jp = (base_mode == 3) ? (W - 1 - j) : j;
        const int64_t d = static_cast<int64_t>(i) + jp;
        const int64_t m = (H < W) ? H : W;
        const int64_t M = (H > W) ? H : W;
        const int64_t hw = static_cast<int64_t>(H) * W;

        int64_t prefix = 0;
        if (d <= m) {
            prefix = (d * (d + 1)) >> 1;
        } else if (d <= M) {
            prefix = ((m * (m + 1)) >> 1) + (d - m) * m;
        } else {
            const int64_t t = static_cast<int64_t>(H) + W - 1 - d;
            prefix = hw - ((t * (t + 1)) >> 1);
        }

        const int i_min = (d - (W - 1) > 0) ? static_cast<int>(d - (W - 1)) : 0;
        const int i_max = (d < H - 1) ? static_cast<int>(d) : (H - 1);
        const int off = (d & 1) ? (i - i_min) : (i_max - i);
        s = prefix + off;
    }

    if (is_rev) {
        s = (static_cast<int64_t>(H) * W - 1) - s;
    }
    return static_cast<int>(s);
}

// 3. Transcendental, Warp Reduction & Beta-Guard Helpers

__device__ __forceinline__ __half fast_softplus_h(__half x) {
    __half limit = __float2half(10.0f);
    if (__hgt(x, limit)) {
        return x; // Prevent FP16 overflow (>65504)
    }
    __half one = __float2half(1.0f);
    return hlog(__hadd(one, hexp(x)));
}

__device__ __forceinline__ __half2 fast_softplus_h2(__half2 x) {
    __half2 limit = __float2half2_rn(10.0f);
    __half2 one = __float2half2_rn(1.0f);
    __half2 x_clamped = __hmin2(x, limit);
    __half2 exp_val = h2exp(x_clamped);
    __half2 sp = h2log(__hadd2(one, exp_val));
    __half low = __hgt(__low2half(x), __float2half(10.0f)) ? __low2half(x) : __low2half(sp);
    __half high = __hgt(__high2half(x), __float2half(10.0f)) ? __high2half(x) : __high2half(sp);
    return __halves2half2(low, high);
}

__device__ __forceinline__ __half fast_sigmoid_h(__half x) {
    __half limit_neg = __float2half(-10.0f);
    __half limit_pos = __float2half(10.0f);
    __half x_clamped = __hmax(__hmin(x, limit_pos), limit_neg);
    __half one = __float2half(1.0f);
    return __hdiv(one, __hadd(one, hexp(__hneg(x_clamped))));
}

__device__ __forceinline__ __half2 fast_sigmoid_h2(__half2 x) {
    __half2 limit_neg = __float2half2_rn(-10.0f);
    __half2 limit_pos = __float2half2_rn(10.0f);
    __half2 x_clamped = __hmax2(__hmin2(x, limit_pos), limit_neg);
    __half2 one = __float2half2_rn(1.0f);
    __half2 exp_val = h2exp(__hneg2(x_clamped));
    return __h2div(one, __hadd2(one, exp_val));
}

__device__ __forceinline__ __half2 fast_silu_h2(__half2 x) {
    return __hmul2(x, fast_sigmoid_h2(x));
}

__device__ __forceinline__ float stable_softplus_f(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float stable_log_sigmoid(float a) {
    if (a >= 0.0f) {
        return -log1pf(expf(-a));
    } else {
        return a - log1pf(expf(a));
    }
}

__device__ __forceinline__ half2 sigmoid_half2(half2 x) {
    half2 neg_log2e = __float2half2_rn(-1.442695f);
    half2 scaled_x  = __hmul2(x, neg_log2e);
    half2 exp_neg_x = h2exp2(scaled_x);
    half2 one       = __float2half2_rn(1.0f);
    half2 denom     = __hadd2(one, exp_neg_x);
    return h2rcp(denom);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float octet_reduce_sum(float val) {
    val += __shfl_xor_sync(0xffffffff, val, 4);
    val += __shfl_xor_sync(0xffffffff, val, 2);
    val += __shfl_xor_sync(0xffffffff, val, 1);
    return val;
}

__device__ __forceinline__ float octet_reduce_max(float val) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, 4));
    val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, 2));
    val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, 1));
    return val;
}

// Conditional key-weighted beta-contrast projection across an 8-lane row (64 channels)
__device__ __forceinline__ void beta_guard_project_octet(
    const float k_reg[8],
    float b_reg[8],
    const float g_reg[8]
) {
    float local_g_max = g_reg[0];
    float local_n = 0.0f;
    float local_a = 0.0f;
    float local_nu = 0.0f;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        local_g_max = fmaxf(local_g_max, g_reg[i]);
        float k2 = k_reg[i] * k_reg[i];
        local_n += k2;
        local_a += b_reg[i] * k2;
        local_nu += b_reg[i] * b_reg[i] * k2;
    }

    float g_max = octet_reduce_max(local_g_max);
    float c2 = expf(-2.0f * g_max);

    float n = octet_reduce_sum(local_n);
    float a = octet_reduce_sum(local_a);
    float nu = octet_reduce_sum(local_nu);

    float r2 = fmaxf(n * nu - a * a, 0.0f);
    float one_minus_a = 1.0f - a;
    float r2_crit = fmaxf((c2 - 1.0f) * (1.0f - (one_minus_a * one_minus_a) / fmaxf(c2, 1e-30f)), 0.0f);

    bool need_proj = (n > 1e-20f && r2 > r2_crit);
    if (__any_sync(0xffffffff, need_proj)) {
        float cand[8];
        float local_aq = 0.0f;
        float local_nuq = 0.0f;

        if (need_proj) {
            float mu = a / n;
            float eta = sqrtf((1.0f - VISION_GUARD_MARGIN) * r2_crit / fmaxf(r2, 1e-30f));
            eta = fminf(fmaxf(eta, 0.0f), 1.0f);

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                // Simulate FP16 quantization before re-testing contrast condition
                float cq = __half2float(__float2half(mu + eta * (b_reg[i] - mu)));
                cand[i] = cq;
                float k2 = k_reg[i] * k_reg[i];
                local_aq += cq * k2;
                local_nuq += cq * cq * k2;
            }
        }

        // Keep all 32 warp lanes converged for full-mask shuffle reductions
        float a_q = octet_reduce_sum(local_aq);
        float nu_q = octet_reduce_sum(local_nuq);

        if (need_proj) {
            float r2_q = fmaxf(n * nu_q - a_q * a_q, 0.0f);
            float one_minus_aq = 1.0f - a_q;
            float r2_crit_q = fmaxf((c2 - 1.0f) * (1.0f - (one_minus_aq * one_minus_aq) / fmaxf(c2, 1e-30f)), 0.0f);
            float quant_tol = (VISION_GUARD_QUANT_TOL_MULT * VISION_FP16_EPS) * (n * nu_q + a_q * a_q);

            if (r2_q > r2_crit_q + quant_tol) {
                float mu_q = __half2float(__float2half(a_q / n));
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    b_reg[i] = mu_q;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    b_reg[i] = cand[i];
                }
            }
        }
    }
}

// 4. Type Conversion Helpers (compatible with -D__CUDA_NO_HALF_CONVERSIONS__)

template <typename InT>
__device__ __forceinline__ float half_to_float(InT val) {
    return __half2float(reinterpret_cast<const __half&>(val));
}

template <typename InT>
__device__ __forceinline__ __half to_half_val(InT val) {
    return reinterpret_cast<const __half&>(val);
}

template <typename OutT>
__device__ __forceinline__ OutT float_to_out(float val) {
    __half h = __float2half(val);
    return reinterpret_cast<const OutT&>(h);
}

template <typename OutT>
__device__ __forceinline__ OutT half_to_out(__half h) {
    return reinterpret_cast<const OutT&>(h);
}

// 5. Host Alignment & Varlen Chunk Metadata Helpers

inline bool is_aligned16(const at::Tensor& t) {
    return t.numel() == 0 || (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15) == 0;
}

// Clone only when a contiguous tensor is not 16-byte aligned for 128-bit uint4 access
inline at::Tensor ensure_aligned16(const at::Tensor& t) {
    if (is_aligned16(t)) {
        return t;
    }
    return t.clone();
}

inline VisionVarlenChunkMeta compute_vision_varlen_chunk_metadata(
    const at::Tensor& cu_seq_lens,
    int64_t chunk_size = 64
) {
    int64_t batch_size = cu_seq_lens.size(0) - 1;
    at::Tensor cu_seq_lens_i32 = cu_seq_lens.to(at::kInt).contiguous();
    at::Tensor cu_seq_lens_cpu = cu_seq_lens_i32.cpu();
    const int32_t* h_cu = cu_seq_lens_cpu.data_ptr<int32_t>();

    std::vector<int32_t> h_chunk_offsets;
    std::vector<int32_t> h_chunk_valid_lens;
    std::vector<int32_t> h_chunk_seq_ids;
    std::vector<int32_t> h_chunk_local_starts;
    std::vector<int32_t> h_chunk_is_last;
    std::vector<int32_t> h_cu_chunk_lens;

    h_cu_chunk_lens.reserve(batch_size + 1);
    h_cu_chunk_lens.push_back(0);
    h_chunk_offsets.reserve(batch_size * 16 + 1);
    h_chunk_valid_lens.reserve(batch_size * 16);
    h_chunk_seq_ids.reserve(batch_size * 16);
    h_chunk_local_starts.reserve(batch_size * 16);
    h_chunk_is_last.reserve(batch_size * 16);

    int32_t cur_chunks = 0;
    for (int64_t b = 0; b < batch_size; ++b) {
        int32_t start = h_cu[b];
        int32_t end = h_cu[b + 1];
        int32_t len = end - start;
        if (len <= 0) {
            h_cu_chunk_lens.push_back(cur_chunks);
            continue;
        }
        int32_t num_c = (len + static_cast<int32_t>(chunk_size) - 1) / static_cast<int32_t>(chunk_size);
        cur_chunks += num_c;
        h_cu_chunk_lens.push_back(cur_chunks);

        for (int32_t c = 0; c < num_c; ++c) {
            int32_t local_start = c * static_cast<int32_t>(chunk_size);
            int32_t c_start = start + local_start;
            int32_t rem = end - c_start;
            int32_t vlen = rem < static_cast<int32_t>(chunk_size) ? rem : static_cast<int32_t>(chunk_size);
            h_chunk_offsets.push_back(c_start);
            h_chunk_valid_lens.push_back(vlen);
            h_chunk_seq_ids.push_back(static_cast<int32_t>(b));
            h_chunk_local_starts.push_back(local_start);
            h_chunk_is_last.push_back((c == num_c - 1) ? 1 : 0);
        }
    }
    h_chunk_offsets.push_back(h_cu[batch_size]);

    int64_t num_chunks = static_cast<int64_t>(h_chunk_valid_lens.size());
    auto dev = cu_seq_lens.device();
    auto int_opts = at::TensorOptions().dtype(at::kInt).device(dev);

    auto to_gpu = [&](const std::vector<int32_t>& vec) -> at::Tensor {
        if (vec.empty()) {
            return at::empty({0}, int_opts);
        }
        return torch::from_blob(
            const_cast<int32_t*>(vec.data()), {static_cast<int64_t>(vec.size())}, at::kInt
        ).clone().to(dev);
    };

    VisionVarlenChunkMeta meta;
    meta.chunk_offsets = to_gpu(h_chunk_offsets);
    meta.chunk_valid_lens = to_gpu(h_chunk_valid_lens);
    meta.chunk_seq_ids = to_gpu(h_chunk_seq_ids);
    meta.chunk_local_starts = to_gpu(h_chunk_local_starts);
    meta.chunk_is_last = to_gpu(h_chunk_is_last);
    meta.cu_chunk_lens = to_gpu(h_cu_chunk_lens);
    meta.num_chunks = num_chunks;
    return meta;
}
