#pragma once
#include <torch/types.h>
#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

// Vision Gated DeltaNet-2 operator declarations (SM75+).
// Host-safe header: no CuTe or CUTLASS includes allowed here.

enum VisionScanMode : int64_t {
    VISION_SCAN_SEQ_FWD            = 0,
    VISION_SCAN_SEQ_REV            = 1,
    VISION_SCAN_ZIGZAG_HORIZ_FWD   = 2,
    VISION_SCAN_ZIGZAG_HORIZ_REV   = 3,
    VISION_SCAN_ZIGZAG_VERT_FWD    = 4,
    VISION_SCAN_ZIGZAG_VERT_REV    = 5,
    VISION_SCAN_ZIGZAG_DIAG_MAIN_FWD = 6,
    VISION_SCAN_ZIGZAG_DIAG_MAIN_REV = 7,
    VISION_SCAN_ZIGZAG_DIAG_ANTI_FWD = 8,
    VISION_SCAN_ZIGZAG_DIAG_ANTI_REV = 9,
};

struct VisionVarlenChunkMeta {
    at::Tensor chunk_offsets;      // (num_chunks + 1,) [Int32, CUDA]
    at::Tensor chunk_valid_lens;   // (num_chunks,) [Int32, CUDA]
    at::Tensor chunk_seq_ids;      // (num_chunks,) [Int32, CUDA]
    at::Tensor chunk_local_starts; // (num_chunks,) [Int32, CUDA]
    at::Tensor chunk_is_last;      // (num_chunks,) [Int32, CUDA]
    at::Tensor cu_chunk_lens;      // (batch_size + 1,) [Int32, CUDA]
    int64_t num_chunks;
};

// 1. Phase 1 Scan Permutation & Token-Boundary Ops (src/scan_perm_fwd.cu, src/scan_perm_bwd.cu)

// Outputs: (perm: (total_L,), inv_perm: (total_L,), perm_2b: (2*total_L or 0,), inv_perm_rev: (total_L or 0,), cu_seq_lens_scan: (kB + 1,))
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
vision_build_scan_perm(
    const at::Tensor& cu_seq_lens,               // (B + 1,) [Int32] - Cumulative token offsets
    const std::optional<at::Tensor>& grid_hw,    // (B, 2) [Int32] - Per-image (H, W) patch grid (optional for SEQ modes)
    int64_t scan_mode,                           // scalar [int64] - VisionScanMode enum (0..9)
    bool bidirectional = false                   // scalar [bool] - Emit 2B forward+reverse tables when true
);

// Output: dst (L_dst, D) [FP16]
at::Tensor
vision_gather_rows_fwd(
    const at::Tensor& src,                       // (L_src, D) [FP16] - Source token matrix
    const at::Tensor& perm_idx,                  // (L_dst,) [Int32] - Row permutation indices
    double scale = 1.0                           // scalar [double] - Optional multiplicative scale
);

// Output: dst (L_dst, D) [FP16]
at::Tensor
vision_gather_rows_bwd(
    const at::Tensor& src,                       // (L_src, D) [FP16] - Upstream gradient or scan-ordered gradient
    const at::Tensor& perm_idx,                  // (L_dst,) [Int32] - Gather indices into src
    double scale = 1.0                           // scalar [double] - Optional multiplicative scale
);

// Output: dst (total_L, D) [FP16]
at::Tensor
vision_dual_gather_add_fwd(
    const at::Tensor& src_2b,                    // (2 * total_L, D) [FP16] - Concatenated fwd+rev scan outputs
    const at::Tensor& inv_perm_fwd,              // (total_L,) [Int32] - Forward scan slot for each raster token
    const at::Tensor& inv_perm_rev,              // (total_L,) [Int32] - Reverse scan slot (within second half) per token
    int64_t total_L,                             // scalar [int64] - Number of raster tokens
    double scale = 0.5                           // scalar [double] - Bidirectional merge scale
);

// Output: dst (total_L, D) [FP16]
at::Tensor
vision_dual_gather_add_bwd(
    const at::Tensor& src_2b,                    // (2 * total_L, D) [FP16] - Concatenated fwd+rev d_proj gradients
    const at::Tensor& inv_perm_fwd,              // (total_L,) [Int32] - Forward scan slot for each raster token
    const at::Tensor& inv_perm_rev,              // (total_L,) [Int32] - Reverse scan slot (within second half) per token
    int64_t total_L,                             // scalar [int64] - Number of raster tokens
    double scale = 1.0                           // scalar [double] - Gradient accumulation scale
);

// 2. Phase 2 Fused Boundary Projection Epilogue (src/vision_proj_conv_prep_fwd.cu, src/vision_proj_conv_prep_bwd.cu)

// Outputs: (q_h, k_h, v_h, b_eff_h, w_h, G_log2_h [FP32], q_inv_norm, k_inv_norm)
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
vision_proj_conv_prep_fwd(
    const at::Tensor& proj,                      // (total_L, total_proj_dim) [FP16] - Raster unified projection
    const at::Tensor& conv_weight,               // (conv_size, D_qkv) [FP16] - Depthwise causal conv weights
    const at::Tensor& A_log,                     // (num_kv_heads,) [FP32] - Log-decay rate
    const at::Tensor& dt_bias,                   // (num_kv_heads, d_k) [FP32] - Decay bias
    const at::Tensor& perm_scan,                 // (N_scan,) [Int32] - Scan-to-raster mapping
    const at::Tensor& cu_seq_lens_scan,          // (B_scan + 1,) [Int32] - Cumulative lengths of scan sequences
    int64_t num_q_heads,                         // scalar [int64] - Query heads
    int64_t num_kv_heads,                        // scalar [int64] - KV heads
    int64_t d_k = 64,                            // scalar [int64] - Key dimension
    int64_t d_v = 64,                            // scalar [int64] - Value dimension
    int64_t conv_size = 4,                       // scalar [int64] - Short conv kernel size
    int64_t chunk_size = 64,                     // scalar [int64] - Chunk size
    double scale = 0.125,                        // scalar [double] - Query scale (1 / sqrt(d_k))
    bool allow_neg_eigval = false,               // scalar [bool] - Scale erase gate by 2
    bool beta_guard = true,                      // scalar [bool] - Enable beta contrast guard
    bool is_training = true,                     // scalar [bool] - Save L2 inv norms when true
    bool has_perm = true                         // scalar [bool] - Gather via perm_scan when true
);

// Outputs: (d_proj_inout, d_conv_weight, d_A_log, d_dt_bias)
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
vision_proj_conv_prep_bwd(
    const at::Tensor& dq_h,                      // (num_q_heads, N_scan, d_k) [FP16] - Grad q_h
    const at::Tensor& dk_h,                      // (num_kv_heads, N_scan, d_k) [FP16] - Grad k_h
    const at::Tensor& dv_h,                      // (num_kv_heads, N_scan, d_v) [FP16] - Grad v_h
    const at::Tensor& db_h,                      // (num_kv_heads, N_scan, d_k) [FP16] - Grad b_eff_h
    const at::Tensor& dw_h,                      // (num_kv_heads, N_scan, d_v) [FP16] - Grad w_h
    const at::Tensor& dG_h,                      // (num_kv_heads, N_scan, d_k) [FP32] - Grad G_ln_h
    const at::Tensor& proj,                      // (total_L, total_proj_dim) [FP16] - Saved raster projection
    const at::Tensor& conv_weight,               // (conv_size, D_qkv) [FP16] - Conv weights
    const at::Tensor& A_log,                     // (num_kv_heads,) [FP32] - Log-decay rate
    const at::Tensor& dt_bias,                   // (num_kv_heads, d_k) [FP32] - Decay bias
    const at::Tensor& q_inv_norm,                // (num_q_heads, N_scan) [FP32] - Saved Q inv norm
    const at::Tensor& k_inv_norm,                // (num_kv_heads, N_scan) [FP32] - Saved K inv norm
    const at::Tensor& perm_scan,                 // (N_scan,) [Int32] - Scan-to-raster mapping
    const at::Tensor& inv_perm_fwd,              // (total_L,) [Int32] - Raster-to-scan forward slot
    const std::optional<at::Tensor>& inv_perm_rev, // (total_L,) [Int32] - Raster-to-scan reverse slot (when bidir)
    const at::Tensor& cu_seq_lens_scan,          // (B_scan + 1,) [Int32] - Cumulative lengths of scan sequences
    at::Tensor& d_proj_inout,                    // (total_L, total_proj_dim) [FP16] - Grad projection (in-place)
    int64_t num_q_heads,                         // scalar [int64] - Query heads
    int64_t num_kv_heads,                        // scalar [int64] - KV heads
    int64_t d_k = 64,                            // scalar [int64] - Key dimension
    int64_t d_v = 64,                            // scalar [int64] - Value dimension
    int64_t conv_size = 4,                       // scalar [int64] - Short conv kernel size
    int64_t chunk_size = 64,                     // scalar [int64] - Chunk size
    double scale = 0.125,                        // scalar [double] - Query scale
    bool allow_neg_eigval = false,               // scalar [bool] - Scale erase gate by 2
    bool has_perm = true,                        // scalar [bool] - Use perm mapping when true
    bool bidirectional = false                   // scalar [bool] - Merge fwd and rev gradients when true
);

// 3. Phase 2 Fused Output Combine & Dual-Direction Merge (src/vision_output_combine_fwd.cu, src/vision_output_combine_bwd.cu)

// Outputs: (out_tok: (total_L, num_q_heads * d_v) [FP16], O_raw: (num_q_heads, N_scan, d_v) [FP16], o_rstd: (num_q_heads, N_scan) [FP32])
std::tuple<at::Tensor, at::Tensor, at::Tensor>
vision_output_combine_fwd(
    const at::Tensor& q_h,                       // (num_q_heads, N_scan, d_k) [FP16] - Scaled normalized Query
    const at::Tensor& k_h,                       // (num_kv_heads, N_scan, d_k) [FP16] - Normalized Key
    const at::Tensor& G_log2_h,                  // (num_kv_heads, N_scan, d_k) [FP32] - Chunk cumsum log2 decay
    const at::Tensor& S_list,                    // (num_kv_heads, num_chunks_scan, d_v, d_k) [FP32] - Chunk initial states
    const at::Tensor& R_list,                    // (num_kv_heads, num_chunks_scan, 64, d_v) [FP16] - Residual matrix R
    const at::Tensor& proj,                      // (total_L, total_proj_dim) [FP16] - Raster unified projection
    const at::Tensor& o_norm_weight,             // (d_v,) [FP16] - Per-head RMSNorm weight
    const at::Tensor& perm_scan,                 // (N_scan,) [Int32] - Scan-to-raster mapping
    const at::Tensor& inv_perm_fwd,              // (total_L,) [Int32] - Raster-to-scan forward slot
    const std::optional<at::Tensor>& inv_perm_rev, // (total_L,) [Int32] - Raster-to-scan reverse slot (when bidir)
    const at::Tensor& cu_seq_lens_scan,          // (B_scan + 1,) [Int32] - Cumulative lengths of scan sequences
    int64_t total_L,                             // scalar [int64] - Number of raster tokens
    int64_t num_q_heads,                         // scalar [int64] - Query heads
    int64_t num_kv_heads,                        // scalar [int64] - KV heads
    int64_t d_k = 64,                            // scalar [int64] - Key dimension
    int64_t d_v = 64,                            // scalar [int64] - Value dimension
    int64_t chunk_size = 64,                     // scalar [int64] - Chunk size
    double eps = 1e-5,                           // scalar [double] - RMSNorm epsilon
    double bidir_merge_scale = 0.5,              // scalar [double] - Bidirectional merge scale
    bool is_training = true,                     // scalar [bool] - Save O_raw and o_rstd when true
    bool has_perm = true,                        // scalar [bool] - Use perm mapping when true
    bool bidirectional = false                   // scalar [bool] - Merge fwd and rev outputs when true
);

// Outputs: (dq_h, dk_ext, dG_ext [FP32], dR_out, dS_out [FP32], d_o_norm_weight, d_proj_inout)
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
vision_output_combine_bwd(
    const at::Tensor& grad_out_tok,              // (total_L, num_q_heads * d_v) [FP16] - Raster upstream gradient
    const at::Tensor& O_raw,                     // (num_q_heads, N_scan, d_v) [FP16] - Saved pre-norm output
    const at::Tensor& o_rstd,                    // (num_q_heads, N_scan) [FP32] - Saved per-head rstd
    const at::Tensor& proj,                      // (total_L, total_proj_dim) [FP16] - Saved raster projection
    const at::Tensor& o_norm_weight,             // (d_v,) [FP16] - Per-head RMSNorm weight
    const at::Tensor& q_h,                       // (num_q_heads, N_scan, d_k) [FP16] - Scaled normalized Query
    const at::Tensor& k_h,                       // (num_kv_heads, N_scan, d_k) [FP16] - Normalized Key
    const at::Tensor& G_log2_h,                  // (num_kv_heads, N_scan, d_k) [FP32] - Chunk cumsum log2 decay
    const at::Tensor& S_list,                    // (num_kv_heads, num_chunks_scan, d_v, d_k) [FP32] - Chunk initial states
    const at::Tensor& R_list,                    // (num_kv_heads, num_chunks_scan, 64, d_v) [FP16] - Residual matrix R
    const at::Tensor& perm_scan,                 // (N_scan,) [Int32] - Scan-to-raster mapping
    const at::Tensor& inv_perm_fwd,              // (total_L,) [Int32] - Raster-to-scan forward slot
    const std::optional<at::Tensor>& inv_perm_rev, // (total_L,) [Int32] - Raster-to-scan reverse slot (when bidir)
    const at::Tensor& cu_seq_lens_scan,          // (B_scan + 1,) [Int32] - Cumulative lengths of scan sequences
    at::Tensor& d_proj_inout,                    // (total_L, total_proj_dim) [FP16] - Grad projection (writes o_gate slice)
    int64_t total_L,                             // scalar [int64] - Number of raster tokens
    int64_t num_q_heads,                         // scalar [int64] - Query heads
    int64_t num_kv_heads,                        // scalar [int64] - KV heads
    int64_t d_k = 64,                            // scalar [int64] - Key dimension
    int64_t d_v = 64,                            // scalar [int64] - Value dimension
    int64_t chunk_size = 64,                     // scalar [int64] - Chunk size
    double bidir_merge_scale = 0.5,              // scalar [double] - Bidirectional merge scale
    bool has_perm = true,                        // scalar [bool] - Use perm mapping when true
    bool bidirectional = false                   // scalar [bool] - Compute dual-direction VJP when true
);

// 4. Memory-Optimized Sliced Boundary Forward & In-Place Backward Ops

// Outputs: (q_h, k_h, v_h, q_inv_norm, k_inv_norm)
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
vision_conv_act_l2_fwd(
    const at::Tensor& x_qkv,                     // (total_L, D_qkv) [FP16] - Raster QKV projection slice
    const at::Tensor& conv_weight,               // (conv_size, D_qkv) [FP16] - Depthwise causal conv weights
    const at::Tensor& perm_scan,                 // (N_scan,) [Int32] - Scan-to-raster mapping
    const at::Tensor& cu_seq_lens_scan,          // (B_scan + 1,) [Int32] - Cumulative scan lengths
    int64_t num_q_heads,                         // scalar [int64] - Query heads
    int64_t num_kv_heads,                        // scalar [int64] - KV heads
    int64_t d_k = 64,                            // scalar [int64] - Key dimension
    int64_t d_v = 64,                            // scalar [int64] - Value dimension
    int64_t conv_size = 4,                       // scalar [int64] - Short conv kernel size
    int64_t chunk_size = 64,                     // scalar [int64] - Chunk size
    double scale = 0.125,                        // scalar [double] - Query scale (1 / sqrt(d_k))
    bool is_training = true,                     // scalar [bool] - Save L2 inv norms when true
    bool has_perm = true                         // scalar [bool] - Gather via perm_scan when true
);

// Outputs: (b_eff_h, w_h, G_log2_h [FP32])
std::tuple<at::Tensor, at::Tensor, at::Tensor>
vision_gates_decay_fwd(
    const at::Tensor& x_bwf,                     // (total_L, 2*D_k + D_v) [FP16] - Raster b/w/f projection slice
    const at::Tensor& k_h,                       // (num_kv_heads, N_scan, d_k) [FP16] - Normalized scan-order K
    const at::Tensor& A_log,                     // (num_kv_heads,) [FP32] - Log-decay rate
    const at::Tensor& dt_bias,                   // (num_kv_heads, d_k) [FP32] - Decay bias
    const at::Tensor& perm_scan,                 // (N_scan,) [Int32] - Scan-to-raster mapping
    const at::Tensor& cu_seq_lens_scan,          // (B_scan + 1,) [Int32] - Cumulative scan lengths
    int64_t num_kv_heads,                        // scalar [int64] - KV heads
    int64_t d_k = 64,                            // scalar [int64] - Key dimension
    int64_t d_v = 64,                            // scalar [int64] - Value dimension
    int64_t chunk_size = 64,                     // scalar [int64] - Chunk size
    bool allow_neg_eigval = false,               // scalar [bool] - Scale erase gate by 2
    bool beta_guard = true,                      // scalar [bool] - Enable beta contrast guard
    bool has_perm = true                         // scalar [bool] - Gather via perm_scan when true
);

// Overwrites dq_h_inout, dk_h_inout, dv_h_inout in-place as conv grad scratch (0 B d_conv_buf).
// Outputs: (d_x_qkv, d_conv_weight)
std::tuple<at::Tensor, at::Tensor>
vision_conv_act_l2_bwd_inplace(
    at::Tensor& dq_h_inout,                      // (num_q_heads, N_scan, d_k) [FP16] - Grad q_h (overwritten in-place)
    at::Tensor& dk_h_inout,                      // (num_kv_heads, N_scan, d_k) [FP16] - Grad k_h (overwritten in-place)
    at::Tensor& dv_h_inout,                      // (num_kv_heads, N_scan, d_v) [FP16] - Grad v_h (overwritten in-place)
    const at::Tensor& x_qkv,                     // (total_L, D_qkv) [FP16] - Recomputed raster QKV slice
    const at::Tensor& conv_weight,               // (conv_size, D_qkv) [FP16] - Conv weights
    const at::Tensor& q_inv_norm,                // (num_q_heads, N_scan) [FP32] - Q inv norm
    const at::Tensor& k_inv_norm,                // (num_kv_heads, N_scan) [FP32] - K inv norm
    const at::Tensor& perm_scan,                 // (N_scan,) [Int32] - Scan-to-raster mapping
    const at::Tensor& inv_perm_fwd,              // (total_L,) [Int32] - Raster-to-scan forward slot
    const std::optional<at::Tensor>& inv_perm_rev, // (total_L,) [Int32] - Raster-to-scan reverse slot (when bidir)
    const at::Tensor& cu_seq_lens_scan,          // (B_scan + 1,) [Int32] - Cumulative scan lengths
    int64_t num_q_heads,                         // scalar [int64] - Query heads
    int64_t num_kv_heads,                        // scalar [int64] - KV heads
    int64_t d_k = 64,                            // scalar [int64] - Key dimension
    int64_t d_v = 64,                            // scalar [int64] - Value dimension
    int64_t conv_size = 4,                       // scalar [int64] - Short conv kernel size
    int64_t chunk_size = 64,                     // scalar [int64] - Chunk size
    double scale = 0.125,                        // scalar [double] - Query scale
    bool has_perm = true,                        // scalar [bool] - Use perm mapping when true
    bool bidirectional = false                   // scalar [bool] - Merge fwd and rev gradients when true
);

// Overwrites db_h_inout, dw_h_inout, dG_h_inout in-place as bidirectional merge scratch (0 B d_bwf_tmp).
// Outputs: (d_x_bwf, d_A_log, d_dt_bias)
std::tuple<at::Tensor, at::Tensor, at::Tensor>
vision_gates_decay_bwd_inplace(
    at::Tensor& db_h_inout,                      // (num_kv_heads, N_scan, d_k) [FP16] - Grad b_eff_h (overwritten in-place)
    at::Tensor& dw_h_inout,                      // (num_kv_heads, N_scan, d_v) [FP16] - Grad w_h (overwritten in-place)
    at::Tensor& dG_h_inout,                      // (num_kv_heads, N_scan, d_k) [FP32] - Grad G_ln_h (overwritten in-place)
    const at::Tensor& x_bwf,                     // (total_L, 2*D_k + D_v) [FP16] - Recomputed raster b/w/f slice
    const at::Tensor& A_log,                     // (num_kv_heads,) [FP32] - Log-decay rate
    const at::Tensor& dt_bias,                   // (num_kv_heads, d_k) [FP32] - Decay bias
    const at::Tensor& perm_scan,                 // (N_scan,) [Int32] - Scan-to-raster mapping
    const at::Tensor& inv_perm_fwd,              // (total_L,) [Int32] - Raster-to-scan forward slot
    const std::optional<at::Tensor>& inv_perm_rev, // (total_L,) [Int32] - Raster-to-scan reverse slot (when bidir)
    const at::Tensor& cu_seq_lens_scan,          // (B_scan + 1,) [Int32] - Cumulative scan lengths
    int64_t num_kv_heads,                        // scalar [int64] - KV heads
    int64_t d_k = 64,                            // scalar [int64] - Key dimension
    int64_t d_v = 64,                            // scalar [int64] - Value dimension
    int64_t chunk_size = 64,                     // scalar [int64] - Chunk size
    bool allow_neg_eigval = false,               // scalar [bool] - Scale erase gate by 2
    bool has_perm = true,                        // scalar [bool] - Use perm mapping when true
    bool bidirectional = false                   // scalar [bool] - Merge fwd and rev gradients when true
);

// Overwrites O_raw_inout -> dO_raw, o_gate_inout -> d_o_gate, and grad_out_tok_inout -> out_tok (if reconstruct_out_tok).
// Outputs: (dO_raw_alias, d_o_gate_alias, out_tok_alias, d_o_norm_weight)
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
vision_out_norm_swiglu_bwd_inplace(
    at::Tensor& grad_out_tok_inout,              // (total_L, num_q_heads * d_v) [FP16] - Upstream grad -> out_tok
    at::Tensor& O_raw_inout,                     // (num_q_heads, N_scan, d_v) [FP16] - Saved O_raw -> dO_raw
    const at::Tensor& o_rstd,                    // (num_q_heads, N_scan) [FP32] - Saved per-head rstd
    at::Tensor& o_gate_inout,                    // (total_L, num_q_heads * d_v) [FP16] - o_gate -> d_o_gate
    const at::Tensor& o_norm_weight,             // (d_v,) [FP16] - Per-head RMSNorm weight
    const at::Tensor& inv_perm_fwd,              // (total_L,) [Int32] - Raster-to-scan forward slot
    const std::optional<at::Tensor>& inv_perm_rev, // (total_L,) [Int32] - Raster-to-scan reverse slot (when bidir)
    const at::Tensor& cu_seq_lens_scan,          // (B_scan + 1,) [Int32] - Cumulative scan lengths
    int64_t total_L,                             // scalar [int64] - Number of raster tokens
    int64_t num_q_heads,                         // scalar [int64] - Query heads
    int64_t d_v = 64,                            // scalar [int64] - Value dimension
    int64_t chunk_size = 64,                     // scalar [int64] - Chunk size
    double bidir_merge_scale = 0.5,              // scalar [double] - Bidirectional merge scale
    bool has_perm = true,                        // scalar [bool] - Use perm mapping when true
    bool bidirectional = false,                  // scalar [bool] - Merge fwd and rev gradients when true
    bool reconstruct_out_tok = true              // scalar [bool] - Overwrite grad_out_tok with reconstructed out_tok
);

// Executes Kernels 2 & 3 (dR/dS/dQ_inter + intra dQ/dK/dG) on full scan or single-image slice.
// Outputs: (dq_h, dk_ext, dG_ext [FP32], dR_out, dS_out [FP32])
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
vision_output_combine_core_bwd(
    const at::Tensor& dO_raw,                    // (num_q_heads, N_scan, d_v) [FP16] - Grad w.r.t. O_raw
    const at::Tensor& q_h,                       // (num_q_heads, N_scan, d_k) [FP16] - Scaled normalized Query
    const at::Tensor& k_h,                       // (num_kv_heads, N_scan, d_k) [FP16] - Normalized Key
    const at::Tensor& G_log2_h,                  // (num_kv_heads, N_scan, d_k) [FP32] - Chunk cumsum log2 decay
    const at::Tensor& S_list,                    // (num_kv_heads, num_chunks_scan, d_v, d_k) [FP32] - Chunk initial states
    const at::Tensor& R_list,                    // (num_kv_heads, num_chunks_scan, 64, d_v) [FP16] - Residual matrix R
    const at::Tensor& cu_seq_lens_scan,          // (B_scan + 1,) [Int32] - Cumulative scan lengths
    int64_t num_q_heads,                         // scalar [int64] - Query heads
    int64_t num_kv_heads,                        // scalar [int64] - KV heads
    int64_t d_k = 64,                            // scalar [int64] - Key dimension
    int64_t d_v = 64,                            // scalar [int64] - Value dimension
    int64_t chunk_size = 64                      // scalar [int64] - Chunk size
);
