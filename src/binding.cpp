#include <torch/extension.h>
#include <torch/library.h>
#include <cstdint>
#include <optional>
#include <tuple>

#include "vision_deltanet_ops.cuh"

namespace vision_binding_detail {

// Thin wrappers accepting const at::Tensor& for PyTorch dispatcher compatibility
// while still mutating d_proj_inout in place via shared TensorImpl.

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
vision_proj_conv_prep_bwd_bind(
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
    const at::Tensor& d_proj_inout,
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
    at::Tensor d_proj_mut = d_proj_inout;
    return vision_proj_conv_prep_bwd(
        dq_h, dk_h, dv_h, db_h, dw_h, dG_h,
        proj, conv_weight, A_log, dt_bias, q_inv_norm, k_inv_norm,
        perm_scan, inv_perm_fwd, inv_perm_rev, cu_seq_lens_scan, d_proj_mut,
        num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size,
        scale, allow_neg_eigval, has_perm, bidirectional
    );
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
vision_output_combine_bwd_bind(
    const at::Tensor& grad_out_tok,
    const at::Tensor& O_raw,
    const at::Tensor& o_rstd,
    const at::Tensor& proj,
    const at::Tensor& o_norm_weight,
    const at::Tensor& q_h,
    const at::Tensor& k_h,
    const at::Tensor& G_log2_h,
    const at::Tensor& S_list,
    const at::Tensor& R_list,
    const at::Tensor& perm_scan,
    const at::Tensor& inv_perm_fwd,
    const std::optional<at::Tensor>& inv_perm_rev,
    const at::Tensor& cu_seq_lens_scan,
    const at::Tensor& d_proj_inout,
    int64_t total_L,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t d_k,
    int64_t d_v,
    int64_t chunk_size,
    double bidir_merge_scale,
    bool has_perm,
    bool bidirectional
) {
    at::Tensor d_proj_mut = d_proj_inout;
    return vision_output_combine_bwd(
        grad_out_tok, O_raw, o_rstd, proj, o_norm_weight,
        q_h, k_h, G_log2_h, S_list, R_list,
        perm_scan, inv_perm_fwd, inv_perm_rev, cu_seq_lens_scan, d_proj_mut,
        total_L, num_q_heads, num_kv_heads, d_k, d_v, chunk_size,
        bidir_merge_scale, has_perm, bidirectional
    );
}

} // namespace vision_binding_detail

// 1. PyTorch Dispatcher Registration (TORCH_LIBRARY)

TORCH_LIBRARY(vision_deltanet, m) {
    // Phase 1: Scan Permutation & Token-Boundary Indexing
    m.def(
        "build_scan_perm(Tensor cu_seq_lens, Tensor? grid_hw, int scan_mode, bool bidirectional=False) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor)"
    );
    m.def("gather_rows_fwd(Tensor src, Tensor perm_idx, float scale=1.0) -> Tensor");
    m.def("gather_rows_bwd(Tensor src, Tensor perm_idx, float scale=1.0) -> Tensor");
    m.def(
        "dual_gather_add_fwd(Tensor src_2b, Tensor inv_perm_fwd, Tensor inv_perm_rev, int total_L, float scale=0.5) "
        "-> Tensor"
    );
    m.def(
        "dual_gather_add_bwd(Tensor src_2b, Tensor inv_perm_fwd, Tensor inv_perm_rev, int total_L, float scale=1.0) "
        "-> Tensor"
    );

    // Phase 2: Fused Projection Epilogue & Output Combine Merge
    m.def(
        "vision_proj_conv_prep_fwd(Tensor proj, Tensor conv_weight, Tensor A_log, Tensor dt_bias, "
        "Tensor perm_scan, Tensor cu_seq_lens_scan, int num_q_heads, int num_kv_heads, "
        "int d_k=64, int d_v=64, int conv_size=4, int chunk_size=64, float scale=0.125, "
        "bool allow_neg_eigval=False, bool beta_guard=True, bool is_training=True, bool has_perm=True) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
    );
    m.def(
        "vision_proj_conv_prep_bwd(Tensor dq_h, Tensor dk_h, Tensor dv_h, Tensor db_h, Tensor dw_h, Tensor dG_h, "
        "Tensor proj, Tensor conv_weight, Tensor A_log, Tensor dt_bias, Tensor q_inv_norm, Tensor k_inv_norm, "
        "Tensor perm_scan, Tensor inv_perm_fwd, Tensor? inv_perm_rev, Tensor cu_seq_lens_scan, Tensor d_proj_inout, "
        "int num_q_heads, int num_kv_heads, int d_k=64, int d_v=64, int conv_size=4, int chunk_size=64, "
        "float scale=0.125, bool allow_neg_eigval=False, bool has_perm=True, bool bidirectional=False) "
        "-> (Tensor, Tensor, Tensor, Tensor)"
    );
    m.def(
        "vision_output_combine_fwd(Tensor q_h, Tensor k_h, Tensor G_log2_h, Tensor S_list, Tensor R_list, "
        "Tensor proj, Tensor o_norm_weight, Tensor perm_scan, Tensor inv_perm_fwd, Tensor? inv_perm_rev, "
        "Tensor cu_seq_lens_scan, int total_L, int num_q_heads, int num_kv_heads, int d_k=64, int d_v=64, "
        "int chunk_size=64, float eps=1e-5, float bidir_merge_scale=0.5, bool is_training=True, "
        "bool has_perm=True, bool bidirectional=False) "
        "-> (Tensor, Tensor, Tensor)"
    );
    m.def(
        "vision_output_combine_bwd(Tensor grad_out_tok, Tensor O_raw, Tensor o_rstd, Tensor proj, Tensor o_norm_weight, "
        "Tensor q_h, Tensor k_h, Tensor G_log2_h, Tensor S_list, Tensor R_list, Tensor perm_scan, "
        "Tensor inv_perm_fwd, Tensor? inv_perm_rev, Tensor cu_seq_lens_scan, Tensor d_proj_inout, "
        "int total_L, int num_q_heads, int num_kv_heads, int d_k=64, int d_v=64, int chunk_size=64, "
        "float bidir_merge_scale=0.5, bool has_perm=True, bool bidirectional=False) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
    );
}

TORCH_LIBRARY_IMPL(vision_deltanet, CUDA, m) {
    m.impl("build_scan_perm",            &vision_build_scan_perm);
    m.impl("gather_rows_fwd",            &vision_gather_rows_fwd);
    m.impl("gather_rows_bwd",            &vision_gather_rows_bwd);
    m.impl("dual_gather_add_fwd",        &vision_dual_gather_add_fwd);
    m.impl("dual_gather_add_bwd",        &vision_dual_gather_add_bwd);
    m.impl("vision_proj_conv_prep_fwd",  &vision_proj_conv_prep_fwd);
    m.impl("vision_proj_conv_prep_bwd",  &vision_binding_detail::vision_proj_conv_prep_bwd_bind);
    m.impl("vision_output_combine_fwd",  &vision_output_combine_fwd);
    m.impl("vision_output_combine_bwd",  &vision_binding_detail::vision_output_combine_bwd_bind);
}

// 2. Python C++ Extension Module (PYBIND11_MODULE)

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Vision Gated DeltaNet-2 CUDA Extension (Turing SM75+ / CuTe)";

    m.def(
        "build_scan_perm",
        &vision_build_scan_perm,
        "Build sequence/zigzag permutation tables -> (perm, inv_perm, perm_2b, inv_perm_rev, cu_seq_lens_scan)",
        py::arg("cu_seq_lens"),
        py::arg("grid_hw") = py::none(),
        py::arg("scan_mode") = 0,
        py::arg("bidirectional") = false
    );

    m.def(
        "gather_rows_fwd",
        &vision_gather_rows_fwd,
        "Vectorized 128-bit row gather forward -> dst",
        py::arg("src"),
        py::arg("perm_idx"),
        py::arg("scale") = 1.0
    );

    m.def(
        "gather_rows_bwd",
        &vision_gather_rows_bwd,
        "Vectorized 128-bit row gather backward -> dst",
        py::arg("src"),
        py::arg("perm_idx"),
        py::arg("scale") = 1.0
    );

    m.def(
        "dual_gather_add_fwd",
        &vision_dual_gather_add_fwd,
        "Zero-atomic dual-direction gather-add forward -> dst",
        py::arg("src_2b"),
        py::arg("inv_perm_fwd"),
        py::arg("inv_perm_rev"),
        py::arg("total_L"),
        py::arg("scale") = 0.5
    );

    m.def(
        "dual_gather_add_bwd",
        &vision_dual_gather_add_bwd,
        "Zero-atomic dual-direction gather-add backward -> dst",
        py::arg("src_2b"),
        py::arg("inv_perm_fwd"),
        py::arg("inv_perm_rev"),
        py::arg("total_L"),
        py::arg("scale") = 1.0
    );

    m.def(
        "vision_proj_conv_prep_fwd",
        &vision_proj_conv_prep_fwd,
        "Fused permuted ShortConv1D + SiLU + L2-norm + gates + beta_guard + decay cumsum fwd",
        py::arg("proj"),
        py::arg("conv_weight"),
        py::arg("A_log"),
        py::arg("dt_bias"),
        py::arg("perm_scan"),
        py::arg("cu_seq_lens_scan"),
        py::arg("num_q_heads"),
        py::arg("num_kv_heads"),
        py::arg("d_k") = 64,
        py::arg("d_v") = 64,
        py::arg("conv_size") = 4,
        py::arg("chunk_size") = 64,
        py::arg("scale") = 0.125,
        py::arg("allow_neg_eigval") = false,
        py::arg("beta_guard") = true,
        py::arg("is_training") = true,
        py::arg("has_perm") = true
    );

    m.def(
        "vision_proj_conv_prep_bwd",
        &vision_binding_detail::vision_proj_conv_prep_bwd_bind,
        "Fused permuted ShortConv1D + L2-norm + gates + decay bwd without atomicAdd on d_proj",
        py::arg("dq_h"),
        py::arg("dk_h"),
        py::arg("dv_h"),
        py::arg("db_h"),
        py::arg("dw_h"),
        py::arg("dG_h"),
        py::arg("proj"),
        py::arg("conv_weight"),
        py::arg("A_log"),
        py::arg("dt_bias"),
        py::arg("q_inv_norm"),
        py::arg("k_inv_norm"),
        py::arg("perm_scan"),
        py::arg("inv_perm_fwd"),
        py::arg("inv_perm_rev") = py::none(),
        py::arg("cu_seq_lens_scan"),
        py::arg("d_proj_inout"),
        py::arg("num_q_heads"),
        py::arg("num_kv_heads"),
        py::arg("d_k") = 64,
        py::arg("d_v") = 64,
        py::arg("conv_size") = 4,
        py::arg("chunk_size") = 64,
        py::arg("scale") = 0.125,
        py::arg("allow_neg_eigval") = false,
        py::arg("has_perm") = true,
        py::arg("bidirectional") = false
    );

    m.def(
        "vision_output_combine_fwd",
        &vision_output_combine_fwd,
        "Fused SM75 MMA output combine + permuted/bidirectional RMSNorm * SiLU(o_gate) merge fwd",
        py::arg("q_h"),
        py::arg("k_h"),
        py::arg("G_log2_h"),
        py::arg("S_list"),
        py::arg("R_list"),
        py::arg("proj"),
        py::arg("o_norm_weight"),
        py::arg("perm_scan"),
        py::arg("inv_perm_fwd"),
        py::arg("inv_perm_rev") = py::none(),
        py::arg("cu_seq_lens_scan"),
        py::arg("total_L"),
        py::arg("num_q_heads"),
        py::arg("num_kv_heads"),
        py::arg("d_k") = 64,
        py::arg("d_v") = 64,
        py::arg("chunk_size") = 64,
        py::arg("eps") = 1e-5,
        py::arg("bidir_merge_scale") = 0.5,
        py::arg("is_training") = true,
        py::arg("has_perm") = true,
        py::arg("bidirectional") = false
    );

    m.def(
        "vision_output_combine_bwd",
        &vision_binding_detail::vision_output_combine_bwd_bind,
        "Fused raster RMSNorm * SiLU(o_gate) merge + SM75 MMA output combine bwd",
        py::arg("grad_out_tok"),
        py::arg("O_raw"),
        py::arg("o_rstd"),
        py::arg("proj"),
        py::arg("o_norm_weight"),
        py::arg("q_h"),
        py::arg("k_h"),
        py::arg("G_log2_h"),
        py::arg("S_list"),
        py::arg("R_list"),
        py::arg("perm_scan"),
        py::arg("inv_perm_fwd"),
        py::arg("inv_perm_rev") = py::none(),
        py::arg("cu_seq_lens_scan"),
        py::arg("d_proj_inout"),
        py::arg("total_L"),
        py::arg("num_q_heads"),
        py::arg("num_kv_heads"),
        py::arg("d_k") = 64,
        py::arg("d_v") = 64,
        py::arg("chunk_size") = 64,
        py::arg("bidir_merge_scale") = 0.5,
        py::arg("has_perm") = true,
        py::arg("bidirectional") = false
    );
}
