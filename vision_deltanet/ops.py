import glob
import os
from typing import Optional, Tuple, Union

import torch

from vision_deltanet.scan import ScanMode, VisionScanCache, parse_scan_mode

# =========================================================================
# 1. Core (deltanet_v2) & Vision (vision_deltanet._C) Library Loading
# =========================================================================

_CORE_LOADED = False
_CORE_ERROR = None
_VISION_LOADED = False
_VISION_ERROR = None

REQUIRED_DELTANET_V2_VERSION = "2.0.0"
REQUIRED_DELTANET_V2_COMMIT = "168fffe69220ce52b04264236791803ae7265041"
_REQUIRED_CORE_OPS = (
    "deltablock_fwd",
    "chunk_wy_fwd",
    "chunk_wy_bwd",
    "chunk_scan_fwd",
    "chunk_scan_bwd",
)


def _check_core_version_and_ops() -> Tuple[bool, Optional[Exception]]:
    """Verify deltanet_v2 package version matches REQUIRED_DELTANET_V2_VERSION and ops exist."""
    try:
        import deltanet_v2

        installed_ver = getattr(deltanet_v2, "__version__", None)
        if installed_ver != REQUIRED_DELTANET_V2_VERSION:
            return False, RuntimeError(
                f"Incompatible deltanet_v2 version: expected {REQUIRED_DELTANET_V2_VERSION!r} "
                f"(Varlen-Gated-DeltaNet@{REQUIRED_DELTANET_V2_COMMIT[:7]}), got {installed_ver!r}."
            )
    except Exception as exc:
        return False, exc

    if not hasattr(torch.ops, "deltanet"):
        return False, RuntimeError("torch.ops.deltanet namespace is not registered.")
    missing = [op for op in _REQUIRED_CORE_OPS if not hasattr(torch.ops.deltanet, op)]
    if missing:
        return False, RuntimeError(f"Missing required torch.ops.deltanet ops: {missing}")
    return True, None


def _ensure_core_loaded() -> bool:
    """Ensure Varlen-Gated-DeltaNet (deltanet_v2) version and torch.ops.deltanet operators are ready."""
    global _CORE_LOADED, _CORE_ERROR
    if _CORE_LOADED:
        return True
    try:
        import deltanet_v2  # noqa: F401
        from deltanet_v2.ops import _try_load_library as _load_core

        _load_core()
        ok, err = _check_core_version_and_ops()
        if ok:
            _CORE_LOADED = True
            _CORE_ERROR = None
            return True
        _CORE_ERROR = err
    except Exception as exc:
        _CORE_ERROR = exc
    return False


def _try_load_library() -> bool:
    """Load both core deltanet_v2 ops and vision_deltanet._C extension."""
    global _VISION_LOADED, _VISION_ERROR
    _ensure_core_loaded()

    if _VISION_LOADED:
        _register_fake_ops()
        return True

    if hasattr(torch.ops, "vision_deltanet") and hasattr(torch.ops.vision_deltanet, "build_scan_perm"):
        _VISION_LOADED = True
        _VISION_ERROR = None
        _register_fake_ops()
        return True

    try:
        from vision_deltanet import _C  # type: ignore[attr-defined]

        if hasattr(_C, "build_scan_perm"):
            _VISION_LOADED = True
            _VISION_ERROR = None
            _register_fake_ops()
            return True
    except Exception as exc:
        _VISION_ERROR = exc

    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = []
    if os.path.isdir(pkg_dir):
        candidates += [os.path.join(pkg_dir, f) for f in os.listdir(pkg_dir) if f.endswith(".so")]
    candidates += glob.glob(os.path.join(pkg_dir, "..", "build", "*", "*.so"))
    candidates += glob.glob(os.path.join(pkg_dir, "..", "build", "*", "*", "*.so"))
    candidates += glob.glob(os.path.join(pkg_dir, "..", "*.so"))

    try:
        import site

        sp_dirs = site.getsitepackages() if hasattr(site, "getsitepackages") else []
        if hasattr(site, "getusersitepackages"):
            sp_dirs = list(sp_dirs) + [site.getusersitepackages()]
        for sp in sp_dirs:
            candidates += glob.glob(os.path.join(sp, "vision_deltanet", "*.so"))
            candidates += glob.glob(os.path.join(sp, "*vision_deltanet*.so"))
    except Exception:
        pass

    for so_path in candidates:
        if os.path.isfile(so_path):
            try:
                torch.ops.load_library(os.path.abspath(so_path))
                if hasattr(torch.ops, "vision_deltanet") and hasattr(torch.ops.vision_deltanet, "build_scan_perm"):
                    _VISION_LOADED = True
                    _VISION_ERROR = None
                    _register_fake_ops()
                    return True
            except Exception as exc:
                _VISION_ERROR = exc

    return _VISION_LOADED


class _CoreOpsProxy:
    """Proxy for Varlen-Gated-DeltaNet ops under torch.ops.deltanet."""

    def __getattr__(self, name: str):
        if not _CORE_LOADED and not _ensure_core_loaded():
            raise RuntimeError(
                f"Varlen-Gated-DeltaNet core dependency unavailable or incompatible "
                f"(expected deltanet_v2=={REQUIRED_DELTANET_V2_VERSION}). "
                f"(Underlying error: {_CORE_ERROR})"
            )
        if hasattr(torch.ops, "deltanet") and hasattr(torch.ops.deltanet, name):
            return getattr(torch.ops.deltanet, name)
        raise RuntimeError(
            f"Core op 'torch.ops.deltanet.{name}' not found in deltanet_v2=={REQUIRED_DELTANET_V2_VERSION}. "
            f"(Underlying error: {_CORE_ERROR})"
        )


class _VisionOpsProxy:
    """Proxy for Vision-Gated-DeltaNet ops under torch.ops.vision_deltanet or vision_deltanet._C."""

    def __getattr__(self, name: str):
        if not _VISION_LOADED:
            _try_load_library()
        if hasattr(torch.ops, "vision_deltanet") and hasattr(torch.ops.vision_deltanet, name):
            return getattr(torch.ops.vision_deltanet, name)
        try:
            from vision_deltanet import _C  # type: ignore[attr-defined]

            if hasattr(_C, name):
                return getattr(_C, name)
        except Exception:
            pass
        err_msg = (
            f"VisionDeltaNet op '{name}' not found. Ensure the CUDA extension is built "
            f"via `pip install --no-deps --no-build-isolation -e .` or `python setup.py build_ext --inplace`."
        )
        if _VISION_ERROR is not None:
            err_msg += f" (Underlying loader error: {_VISION_ERROR})"
        raise RuntimeError(err_msg)


core_ops = _CoreOpsProxy()
custom_ops = _VisionOpsProxy()


def has_fused_boundary_ops() -> bool:
    """Return True if Phase 2 fused boundary kernels are compiled and registered."""
    if not _VISION_LOADED:
        _try_load_library()
    return (
        hasattr(torch.ops, "vision_deltanet")
        and hasattr(torch.ops.vision_deltanet, "vision_proj_conv_prep_fwd")
        and hasattr(torch.ops.vision_deltanet, "vision_output_combine_fwd")
    )


def has_sliced_memory_ops() -> bool:
    """Return True if Phase 3 sliced forward & in-place backward ops are compiled and registered."""
    if not _VISION_LOADED:
        _try_load_library()
    ns = getattr(torch.ops, "vision_deltanet", None)
    if ns is None:
        return False
    required = (
        "vision_conv_act_l2_fwd",
        "vision_gates_decay_fwd",
        "vision_conv_act_l2_bwd_inplace",
        "vision_gates_decay_bwd_inplace",
        "vision_output_combine_fwd",
        "vision_out_norm_swiglu_bwd_inplace",
        "vision_output_combine_core_bwd",
    )
    return all(hasattr(ns, name) for name in required)


# =========================================================================
# 2. FakeTensor Metadata Registration for torch.compile
# =========================================================================

_FAKE_REGISTERED = False


def _register_fake_ops() -> None:
    """Register FakeTensor kernels once vision_deltanet._C operators exist in torch.ops."""
    global _FAKE_REGISTERED
    if _FAKE_REGISTERED or not hasattr(torch.library, "register_fake"):
        return
    ns = getattr(torch.ops, "vision_deltanet", None)
    if ns is None or not hasattr(ns, "build_scan_perm"):
        return

    @torch.library.register_fake("vision_deltanet::build_scan_perm")
    def _fake_build_scan_perm(
        cu_seq_lens: torch.Tensor,
        grid_hw: Optional[torch.Tensor],
        scan_mode: int,
        bidirectional: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = cu_seq_lens.shape[0] - 1
        perm = cu_seq_lens.new_empty((0,))
        inv_perm = cu_seq_lens.new_empty((0,))
        perm_2b = cu_seq_lens.new_empty((0,))
        inv_perm_rev = cu_seq_lens.new_empty((0,))
        cu_scan = cu_seq_lens.new_empty((2 * B + 1 if bidirectional else B + 1,))
        return perm, inv_perm, perm_2b, inv_perm_rev, cu_scan

    @torch.library.register_fake("vision_deltanet::gather_rows_fwd")
    def _fake_gather_rows_fwd(src: torch.Tensor, perm_idx: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        return src.new_empty((perm_idx.shape[0], src.shape[1]))

    @torch.library.register_fake("vision_deltanet::gather_rows_bwd")
    def _fake_gather_rows_bwd(src: torch.Tensor, perm_idx: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        return src.new_empty((perm_idx.shape[0], src.shape[1]))

    @torch.library.register_fake("vision_deltanet::dual_gather_add_fwd")
    def _fake_dual_gather_add_fwd(
        src_2b: torch.Tensor,
        inv_perm_fwd: torch.Tensor,
        inv_perm_rev: torch.Tensor,
        total_L: int,
        scale: float = 0.5,
    ) -> torch.Tensor:
        return src_2b.new_empty((total_L, src_2b.shape[1]))

    @torch.library.register_fake("vision_deltanet::dual_gather_add_bwd")
    def _fake_dual_gather_add_bwd(
        src_2b: torch.Tensor,
        inv_perm_fwd: torch.Tensor,
        inv_perm_rev: torch.Tensor,
        total_L: int,
        scale: float = 1.0,
    ) -> torch.Tensor:
        return src_2b.new_empty((total_L, src_2b.shape[1]))

    if hasattr(ns, "vision_proj_conv_prep_fwd"):
        @torch.library.register_fake("vision_deltanet::vision_proj_conv_prep_fwd")
        def _fake_vision_proj_conv_prep_fwd(
            proj: torch.Tensor,
            conv_weight: torch.Tensor,
            A_log: torch.Tensor,
            dt_bias: torch.Tensor,
            perm_scan: torch.Tensor,
            cu_seq_lens_scan: torch.Tensor,
            num_q_heads: int,
            num_kv_heads: int,
            d_k: int = 64,
            d_v: int = 64,
            conv_size: int = 4,
            chunk_size: int = 64,
            scale: float = 0.125,
            allow_neg_eigval: bool = False,
            beta_guard: bool = True,
            is_training: bool = True,
            has_perm: bool = True,
        ):
            N_scan = perm_scan.shape[0] if has_perm else proj.shape[0]
            q_h = proj.new_empty((num_q_heads, N_scan, d_k))
            k_h = proj.new_empty((num_kv_heads, N_scan, d_k))
            v_h = proj.new_empty((num_kv_heads, N_scan, d_v))
            b_eff_h = proj.new_empty((num_kv_heads, N_scan, d_k))
            w_h = proj.new_empty((num_kv_heads, N_scan, d_v))
            G_log2_h = proj.new_empty((num_kv_heads, N_scan, d_k), dtype=torch.float32)
            q_inv_norm = proj.new_empty((num_q_heads, N_scan) if is_training else (0,), dtype=torch.float32)
            k_inv_norm = proj.new_empty((num_kv_heads, N_scan) if is_training else (0,), dtype=torch.float32)
            return q_h, k_h, v_h, b_eff_h, w_h, G_log2_h, q_inv_norm, k_inv_norm

    if hasattr(ns, "vision_proj_conv_prep_bwd"):
        @torch.library.register_fake("vision_deltanet::vision_proj_conv_prep_bwd")
        def _fake_vision_proj_conv_prep_bwd(
            dq_h: torch.Tensor,
            dk_h: torch.Tensor,
            dv_h: torch.Tensor,
            db_h: torch.Tensor,
            dw_h: torch.Tensor,
            dG_h: torch.Tensor,
            proj: torch.Tensor,
            conv_weight: torch.Tensor,
            A_log: torch.Tensor,
            dt_bias: torch.Tensor,
            q_inv_norm: torch.Tensor,
            k_inv_norm: torch.Tensor,
            perm_scan: torch.Tensor,
            inv_perm_fwd: torch.Tensor,
            inv_perm_rev: Optional[torch.Tensor],
            cu_seq_lens_scan: torch.Tensor,
            d_proj_inout: torch.Tensor,
            num_q_heads: int,
            num_kv_heads: int,
            d_k: int = 64,
            d_v: int = 64,
            conv_size: int = 4,
            chunk_size: int = 64,
            scale: float = 0.125,
            allow_neg_eigval: bool = False,
            has_perm: bool = True,
            bidirectional: bool = False,
        ):
            d_conv_weight = torch.empty_like(conv_weight)
            d_A_log = torch.empty_like(A_log)
            d_dt_bias = torch.empty_like(dt_bias)
            return d_proj_inout, d_conv_weight, d_A_log, d_dt_bias

    if hasattr(ns, "vision_output_combine_fwd"):
        @torch.library.register_fake("vision_deltanet::vision_output_combine_fwd")
        def _fake_vision_output_combine_fwd(
            q_h: torch.Tensor,
            k_h: torch.Tensor,
            G_log2_h: torch.Tensor,
            S_list: torch.Tensor,
            R_list: torch.Tensor,
            proj: torch.Tensor,
            o_norm_weight: torch.Tensor,
            perm_scan: torch.Tensor,
            inv_perm_fwd: torch.Tensor,
            inv_perm_rev: Optional[torch.Tensor],
            cu_seq_lens_scan: torch.Tensor,
            total_L: int,
            num_q_heads: int,
            num_kv_heads: int,
            d_k: int = 64,
            d_v: int = 64,
            chunk_size: int = 64,
            eps: float = 1e-5,
            bidir_merge_scale: float = 0.5,
            is_training: bool = True,
            has_perm: bool = True,
            bidirectional: bool = False,
        ):
            N_scan = q_h.shape[1]
            out_tok = proj.new_empty((total_L, num_q_heads * d_v))
            O_raw = proj.new_empty((num_q_heads, N_scan, d_v) if is_training else (0,))
            o_rstd = proj.new_empty((num_q_heads, N_scan) if is_training else (0,), dtype=torch.float32)
            return out_tok, O_raw, o_rstd

    if hasattr(ns, "vision_output_combine_bwd"):
        @torch.library.register_fake("vision_deltanet::vision_output_combine_bwd")
        def _fake_vision_output_combine_bwd(
            grad_out_tok: torch.Tensor,
            O_raw: torch.Tensor,
            o_rstd: torch.Tensor,
            proj: torch.Tensor,
            o_norm_weight: torch.Tensor,
            q_h: torch.Tensor,
            k_h: torch.Tensor,
            G_log2_h: torch.Tensor,
            S_list: torch.Tensor,
            R_list: torch.Tensor,
            perm_scan: torch.Tensor,
            inv_perm_fwd: torch.Tensor,
            inv_perm_rev: Optional[torch.Tensor],
            cu_seq_lens_scan: torch.Tensor,
            d_proj_inout: torch.Tensor,
            total_L: int,
            num_q_heads: int,
            num_kv_heads: int,
            d_k: int = 64,
            d_v: int = 64,
            chunk_size: int = 64,
            bidir_merge_scale: float = 0.5,
            has_perm: bool = True,
            bidirectional: bool = False,
        ):
            dq_h = torch.empty_like(q_h)
            dk_ext = torch.empty_like(k_h)
            dG_ext = torch.empty_like(G_log2_h)
            dR_out = torch.empty_like(R_list)
            dS_out = torch.empty_like(S_list)
            d_o_norm_weight = torch.empty_like(o_norm_weight)
            return dq_h, dk_ext, dG_ext, dR_out, dS_out, d_o_norm_weight, d_proj_inout

    if hasattr(ns, "vision_conv_act_l2_fwd"):
        @torch.library.register_fake("vision_deltanet::vision_conv_act_l2_fwd")
        def _fake_vision_conv_act_l2_fwd(
            x_qkv: torch.Tensor,
            conv_weight: torch.Tensor,
            perm_scan: torch.Tensor,
            cu_seq_lens_scan: torch.Tensor,
            num_q_heads: int,
            num_kv_heads: int,
            d_k: int = 64,
            d_v: int = 64,
            conv_size: int = 4,
            chunk_size: int = 64,
            scale: float = 0.125,
            is_training: bool = True,
            has_perm: bool = True,
        ):
            N_scan = perm_scan.shape[0] if has_perm else x_qkv.shape[0]
            q_h = x_qkv.new_empty((num_q_heads, N_scan, d_k))
            k_h = x_qkv.new_empty((num_kv_heads, N_scan, d_k))
            v_h = x_qkv.new_empty((num_kv_heads, N_scan, d_v))
            q_inv_norm = x_qkv.new_empty((num_q_heads, N_scan) if is_training else (0,), dtype=torch.float32)
            k_inv_norm = x_qkv.new_empty((num_kv_heads, N_scan) if is_training else (0,), dtype=torch.float32)
            return q_h, k_h, v_h, q_inv_norm, k_inv_norm

    if hasattr(ns, "vision_gates_decay_fwd"):
        @torch.library.register_fake("vision_deltanet::vision_gates_decay_fwd")
        def _fake_vision_gates_decay_fwd(
            x_bwf: torch.Tensor,
            k_h: torch.Tensor,
            A_log: torch.Tensor,
            dt_bias: torch.Tensor,
            perm_scan: torch.Tensor,
            cu_seq_lens_scan: torch.Tensor,
            num_kv_heads: int,
            d_k: int = 64,
            d_v: int = 64,
            chunk_size: int = 64,
            allow_neg_eigval: bool = False,
            beta_guard: bool = True,
            has_perm: bool = True,
        ):
            N_scan = k_h.shape[1]
            b_eff_h = x_bwf.new_empty((num_kv_heads, N_scan, d_k))
            w_h = x_bwf.new_empty((num_kv_heads, N_scan, d_v))
            G_log2_h = x_bwf.new_empty((num_kv_heads, N_scan, d_k), dtype=torch.float32)
            return b_eff_h, w_h, G_log2_h

    if hasattr(ns, "vision_conv_act_l2_bwd_inplace"):
        @torch.library.register_fake("vision_deltanet::vision_conv_act_l2_bwd_inplace")
        def _fake_vision_conv_act_l2_bwd_inplace(
            dq_h_inout: torch.Tensor,
            dk_h_inout: torch.Tensor,
            dv_h_inout: torch.Tensor,
            x_qkv: torch.Tensor,
            conv_weight: torch.Tensor,
            q_inv_norm: torch.Tensor,
            k_inv_norm: torch.Tensor,
            perm_scan: torch.Tensor,
            inv_perm_fwd: torch.Tensor,
            inv_perm_rev: Optional[torch.Tensor],
            cu_seq_lens_scan: torch.Tensor,
            num_q_heads: int,
            num_kv_heads: int,
            d_k: int = 64,
            d_v: int = 64,
            conv_size: int = 4,
            chunk_size: int = 64,
            scale: float = 0.125,
            has_perm: bool = True,
            bidirectional: bool = False,
        ):
            return torch.empty_like(x_qkv), torch.empty_like(conv_weight)

    if hasattr(ns, "vision_gates_decay_bwd_inplace"):
        @torch.library.register_fake("vision_deltanet::vision_gates_decay_bwd_inplace")
        def _fake_vision_gates_decay_bwd_inplace(
            db_h_inout: torch.Tensor,
            dw_h_inout: torch.Tensor,
            dG_h_inout: torch.Tensor,
            x_bwf: torch.Tensor,
            A_log: torch.Tensor,
            dt_bias: torch.Tensor,
            perm_scan: torch.Tensor,
            inv_perm_fwd: torch.Tensor,
            inv_perm_rev: Optional[torch.Tensor],
            cu_seq_lens_scan: torch.Tensor,
            num_kv_heads: int,
            d_k: int = 64,
            d_v: int = 64,
            chunk_size: int = 64,
            allow_neg_eigval: bool = False,
            has_perm: bool = True,
            bidirectional: bool = False,
        ):
            return torch.empty_like(x_bwf), torch.empty_like(A_log), torch.empty_like(dt_bias)

    if hasattr(ns, "vision_out_norm_swiglu_bwd_inplace"):
        @torch.library.register_fake("vision_deltanet::vision_out_norm_swiglu_bwd_inplace")
        def _fake_vision_out_norm_swiglu_bwd_inplace(
            grad_out_tok_inout: torch.Tensor,
            O_raw_inout: torch.Tensor,
            o_rstd: torch.Tensor,
            o_gate_inout: torch.Tensor,
            o_norm_weight: torch.Tensor,
            inv_perm_fwd: torch.Tensor,
            inv_perm_rev: Optional[torch.Tensor],
            cu_seq_lens_scan: torch.Tensor,
            total_L: int,
            num_q_heads: int,
            d_v: int = 64,
            chunk_size: int = 64,
            bidir_merge_scale: float = 0.5,
            has_perm: bool = True,
            bidirectional: bool = False,
            reconstruct_out_tok: bool = True,
        ):
            return O_raw_inout, o_gate_inout, grad_out_tok_inout, torch.empty_like(o_norm_weight)

    if hasattr(ns, "vision_output_combine_core_bwd"):
        @torch.library.register_fake("vision_deltanet::vision_output_combine_core_bwd")
        def _fake_vision_output_combine_core_bwd(
            dO_raw: torch.Tensor,
            q_h: torch.Tensor,
            k_h: torch.Tensor,
            G_log2_h: torch.Tensor,
            S_list: torch.Tensor,
            R_list: torch.Tensor,
            cu_seq_lens_scan: torch.Tensor,
            num_q_heads: int,
            num_kv_heads: int,
            d_k: int = 64,
            d_v: int = 64,
            chunk_size: int = 64,
        ):
            return (
                torch.empty_like(q_h),
                torch.empty_like(k_h),
                torch.empty_like(G_log2_h),
                torch.empty_like(R_list),
                torch.empty_like(S_list),
            )

    _FAKE_REGISTERED = True


_try_load_library()


# =========================================================================
# 3. Tensor Validation & Unified VisionDeltaBlock Autograd Function
# =========================================================================

def _check_tensors_dtype(tensors, expected_dtype: torch.dtype) -> None:
    for name, t in tensors.items():
        if t is None:
            continue
        assert t.dtype == expected_dtype, f"{name}: expected {expected_dtype}, got {t.dtype}"
        assert t.is_contiguous(), f"{name}: expected contiguous tensor, stride={t.stride()}"


def _proj_slice_bounds(num_q_heads: int, num_kv_heads: int, d_k: int, d_v: int) -> Tuple[int, int, int, int]:
    """Return `(D_qkv, D_bwf, offset_ogate, D_out)` for sliced `W_proj` matmuls."""
    D_qkv = num_q_heads * d_k + num_kv_heads * d_k + num_kv_heads * d_v
    D_bwf = 2 * num_kv_heads * d_k + num_kv_heads * d_v
    offset_ogate = D_qkv + D_bwf
    D_out = num_q_heads * d_v
    return D_qkv, D_bwf, offset_ogate, D_out


def _slice_proj_weights(
    W_proj: torch.Tensor,
    D_qkv: int,
    offset_ogate: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return zero-copy contiguous row views `(W_qkv, W_bwf, W_ogate)` of `W_proj`."""
    return W_proj[:D_qkv], W_proj[D_qkv:offset_ogate], W_proj[offset_ogate:]


def _run_core_scan_wy_bwd(
    dO_t: torch.Tensor,
    q_t: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    b_t: torch.Tensor,
    w_t: torch.Tensor,
    G_t: torch.Tensor,
    S_t: torch.Tensor,
    R_t: torch.Tensor,
    cu_t: torch.Tensor,
    grad_fs_t: Optional[torch.Tensor],
    num_q_t: int,
    num_kv_t: int,
    d_k: int,
    d_v: int,
    chunk_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run output-combine core + chunk_scan + chunk_wy backward on a contiguous slice."""
    dq_t, dk_ext_t, dG_ext_t, dR_t, dS_t = custom_ops.vision_output_combine_core_bwd(
        dO_t, q_t, k_t, G_t, S_t, R_t, cu_t,
        num_q_t, num_kv_t, d_k, d_v, chunk_size,
    )
    Y_t, U_tmp, A_t = core_ops.chunk_wy_fwd(
        k_t, v_t, b_t, w_t, G_t, cu_t, chunk_size, True
    )
    del U_tmp
    dS_next_t, dR_tot_t, _ = core_ops.chunk_scan_bwd(
        dS_t, dR_t, Y_t, k_t, G_t, cu_t, grad_fs_t, False, chunk_size
    )
    del Y_t, dS_t, dR_t
    dk_t, dv_t, db_t, dw_t, dG_t = core_ops.chunk_wy_bwd(
        dR_tot_t, R_t, S_t, dS_next_t, A_t,
        k_t, v_t, b_t, w_t, G_t, dk_ext_t, dG_ext_t, cu_t, chunk_size,
    )
    del A_t, dS_next_t, dR_tot_t, dk_ext_t, dG_ext_t
    return dq_t, dk_t, dv_t, db_t, dw_t, dG_t


def _forward_vision_sliced_impl(
    x: torch.Tensor,
    perm_scan: torch.Tensor,
    inv_perm: torch.Tensor,
    inv_perm_rev: torch.Tensor,
    cu_seq_lens_scan: torch.Tensor,
    W_proj: torch.Tensor,
    conv_weight: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    o_norm_weight: torch.Tensor,
    W_out: torch.Tensor,
    norm1_weight: Optional[torch.Tensor],
    norm2_weight: Optional[torch.Tensor],
    mlp_W_gate_up: Optional[torch.Tensor],
    mlp_W_down: Optional[torch.Tensor],
    num_q_heads: int,
    num_kv_heads: int,
    d_k: int,
    d_v: int,
    conv_size: int,
    chunk_size: int,
    scale: float,
    eps: float,
    allow_neg_eigval: bool,
    beta_guard: bool,
    bidirectional: bool,
    bidir_merge_scale: float,
    has_perm: bool,
    is_training: bool,
):
    """Memory-optimized sliced-projection forward keeping minimal backward buffers only when training."""
    total_L = x.size(0)
    has_mlp = mlp_W_gate_up is not None
    D_qkv, _, offset_ogate, _ = _proj_slice_bounds(num_q_heads, num_kv_heads, d_k, d_v)
    W_qkv, W_bwf, W_ogate = _slice_proj_weights(W_proj, D_qkv, offset_ogate)

    if has_mlp:
        x_in, rstd1 = core_ops.fused_rmsnorm_fwd(x, norm1_weight, eps, is_training)
        if not is_training:
            del rstd1
            rstd1 = None
    else:
        x_in = x
        rstd1 = None

    x_qkv = torch.mm(x_in, W_qkv.t())
    q_h, k_h, v_h, _, _ = custom_ops.vision_conv_act_l2_fwd(
        x_qkv, conv_weight, perm_scan, cu_seq_lens_scan,
        num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size,
        scale, False, has_perm,
    )
    del x_qkv

    x_bwf = torch.mm(x_in, W_bwf.t())
    b_eff_h, w_h, G_log2_h = custom_ops.vision_gates_decay_fwd(
        x_bwf, k_h, A_log, dt_bias, perm_scan, cu_seq_lens_scan,
        num_kv_heads, d_k, d_v, chunk_size, allow_neg_eigval, beta_guard, has_perm,
    )
    del x_bwf

    Y, U, _ = core_ops.chunk_wy_fwd(
        k_h, v_h, b_eff_h, w_h, G_log2_h, cu_seq_lens_scan, chunk_size, False
    )
    del v_h, b_eff_h, w_h

    S_list, R_list, final_states = core_ops.chunk_scan_fwd(
        Y, U, k_h, G_log2_h, None, cu_seq_lens_scan, chunk_size
    )
    del Y, U

    o_gate = torch.mm(x_in, W_ogate.t())
    if has_mlp:
        del x_in

    out_tok, O_raw, o_rstd = custom_ops.vision_output_combine_fwd(
        q_h, k_h, G_log2_h, S_list, R_list, o_gate, o_norm_weight,
        perm_scan, inv_perm, inv_perm_rev if bidirectional else None,
        cu_seq_lens_scan, total_L,
        num_q_heads, num_kv_heads, d_k, d_v, chunk_size, eps,
        bidir_merge_scale, is_training, has_perm, bidirectional,
    )
    del o_gate, q_h, k_h, G_log2_h
    if not is_training:
        del S_list, R_list, O_raw, o_rstd
        S_list = R_list = O_raw = o_rstd = None

    y_mix = torch.mm(out_tok, W_out.t())
    del out_tok

    if has_mlp:
        h, x_n2, rstd2 = core_ops.fused_residual_rmsnorm_fwd(x, y_mix, norm2_weight, eps, is_training)
        del y_mix
        gate_up = torch.mm(x_n2, mlp_W_gate_up.t())
        del x_n2
        act = core_ops.fused_swiglu_fwd(gate_up)
        if not is_training:
            del gate_up, rstd2
            gate_up = rstd2 = None
        ffn = torch.mm(act, mlp_W_down.t())
        del act
        y = core_ops.fused_residual_add_fwd(h, ffn)
        del ffn
        if not is_training:
            del h
            h = None
    else:
        y = y_mix
        h = rstd2 = gate_up = None

    if not is_training:
        return y, final_states, None

    saved_bufs = {
        "S_list": S_list,
        "R_list": R_list,
        "O_raw": O_raw,
        "o_rstd": o_rstd,
    }
    if has_mlp:
        saved_bufs["rstd1"] = rstd1
        saved_bufs["h"] = h
        saved_bufs["rstd2"] = rstd2
        saved_bufs["gate_up"] = gate_up
    return y, final_states, saved_bufs


def _forward_vision_nograd(
    x: torch.Tensor,
    cu_seqlens: torch.Tensor,
    perm: torch.Tensor,
    inv_perm: torch.Tensor,
    perm_2b: torch.Tensor,
    inv_perm_rev: torch.Tensor,
    cu_seq_lens_scan: torch.Tensor,
    W_proj: torch.Tensor,
    conv_weight: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    o_norm_weight: torch.Tensor,
    W_out: torch.Tensor,
    norm1_weight: Optional[torch.Tensor],
    norm2_weight: Optional[torch.Tensor],
    mlp_W_gate_up: Optional[torch.Tensor],
    mlp_W_down: Optional[torch.Tensor],
    num_q_heads: int,
    num_kv_heads: int,
    d_k: int,
    d_v: int,
    conv_size: int,
    chunk_size: int,
    scale: float,
    eps: float,
    allow_neg_eigval: bool,
    beta_guard: bool,
    scan_mode: int,
    bidirectional: bool,
    bidir_merge_scale: float,
    use_fused_boundary: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Forward-only inference path bypassing autograd graph allocation and releasing all buffers immediately."""
    total_L = x.size(0)
    batch_scan = cu_seq_lens_scan.size(0) - 1
    if total_L == 0:
        empty_y = x.new_empty((0, x.size(1)))
        empty_s = torch.zeros(
            (batch_scan, num_kv_heads, d_v, d_k), dtype=torch.float32, device=x.device
        )
        return empty_y, empty_s

    is_seq_fwd_fastpath = (scan_mode == int(ScanMode.SEQ_FWD)) and (not bidirectional)
    if use_fused_boundary and has_sliced_memory_ops():
        has_perm = not is_seq_fwd_fastpath
        perm_scan = (perm_2b if bidirectional else perm) if has_perm else perm
        y, final_states, _ = _forward_vision_sliced_impl(
            x, perm_scan, inv_perm, inv_perm_rev, cu_seq_lens_scan,
            W_proj, conv_weight, A_log, dt_bias, o_norm_weight, W_out,
            norm1_weight, norm2_weight, mlp_W_gate_up, mlp_W_down,
            num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size,
            scale, eps, allow_neg_eigval, beta_guard, bidirectional, bidir_merge_scale,
            has_perm, False,
        )
        return y, final_states

    if is_seq_fwd_fastpath:
        res = core_ops.deltablock_fwd(
            x, cu_seqlens, None, None,
            W_proj, conv_weight, A_log, dt_bias, o_norm_weight, W_out,
            norm1_weight, norm2_weight, mlp_W_gate_up, mlp_W_down,
            num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size,
            scale, eps, allow_neg_eigval, beta_guard, False, False,
        )
        return res[0], res[1]

    has_mlp = mlp_W_gate_up is not None
    if has_mlp:
        x_in, rstd1 = core_ops.fused_rmsnorm_fwd(x, norm1_weight, eps, False)
        del rstd1
    else:
        x_in = x

    proj = torch.mm(x_in, W_proj.t())
    if has_mlp:
        del x_in

    perm_scan = perm_2b if bidirectional else perm
    if use_fused_boundary:
        q_h, k_h, v_h, b_eff_h, w_h, G_log2_h, qi, ki = custom_ops.vision_proj_conv_prep_fwd(
            proj, conv_weight, A_log, dt_bias, perm_scan, cu_seq_lens_scan,
            num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size,
            scale, allow_neg_eigval, beta_guard, False, True,
        )
        del qi, ki
        proj_or_scan = proj
    else:
        proj_scan = custom_ops.gather_rows_fwd(proj, perm_scan, 1.0)
        del proj
        q_h, k_h, v_h, b_eff_h, w_h, G_log2_h, _, qi, ki = core_ops.proj_conv_prep_fwd(
            proj_scan, conv_weight, A_log, dt_bias, None, cu_seq_lens_scan,
            num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size,
            scale, allow_neg_eigval, beta_guard, False, False,
        )
        del qi, ki
        proj_or_scan = proj_scan

    Y, U, _ = core_ops.chunk_wy_fwd(
        k_h, v_h, b_eff_h, w_h, G_log2_h, cu_seq_lens_scan, chunk_size, False
    )
    del v_h, b_eff_h, w_h
    S_list, R_list, final_states = core_ops.chunk_scan_fwd(
        Y, U, k_h, G_log2_h, None, cu_seq_lens_scan, chunk_size
    )
    del Y, U

    if use_fused_boundary:
        out_tok, O_raw, o_rstd = custom_ops.vision_output_combine_fwd(
            q_h, k_h, G_log2_h, S_list, R_list, proj_or_scan, o_norm_weight,
            perm_scan, inv_perm, inv_perm_rev if bidirectional else None,
            cu_seq_lens_scan, total_L,
            num_q_heads, num_kv_heads, d_k, d_v, chunk_size, eps,
            bidir_merge_scale, False, True, bidirectional,
        )
    else:
        out_tok_scan, O_raw, o_rstd = core_ops.output_combine_fwd(
            q_h, k_h, G_log2_h, S_list, R_list, proj_or_scan, o_norm_weight,
            cu_seq_lens_scan, num_q_heads, num_kv_heads, d_k, d_v, chunk_size, eps, False,
        )
        if bidirectional:
            out_tok = custom_ops.dual_gather_add_fwd(
                out_tok_scan, inv_perm, inv_perm_rev, total_L, bidir_merge_scale
            )
        else:
            out_tok = custom_ops.gather_rows_fwd(out_tok_scan, inv_perm, 1.0)
        del out_tok_scan

    del O_raw, o_rstd, q_h, k_h, G_log2_h, S_list, R_list, proj_or_scan

    y_mix = torch.mm(out_tok, W_out.t())
    del out_tok

    if has_mlp:
        h, x_n2, rstd2 = core_ops.fused_residual_rmsnorm_fwd(x, y_mix, norm2_weight, eps, False)
        del y_mix, rstd2
        gate_up = torch.mm(x_n2, mlp_W_gate_up.t())
        del x_n2
        act = core_ops.fused_swiglu_fwd(gate_up)
        del gate_up
        ffn = torch.mm(act, mlp_W_down.t())
        del act
        y = core_ops.fused_residual_add_fwd(h, ffn)
        del h, ffn
    else:
        y = y_mix

    return y, final_states


def _backward_mlp_recompute(
    grad_y_c: torch.Tensor,
    norm2_weight: torch.Tensor,
    mlp_W_gate_up: torch.Tensor,
    mlp_W_down: torch.Tensor,
    bufs: dict,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recompute SwiGLU + PreNorm2 activations on the fly and immediately pop/free saved buffers."""
    gate_up = bufs.pop("gate_up")
    act = core_ops.fused_swiglu_fwd(gate_up)
    d_mlp_W_down = torch.mm(grad_y_c.t(), act)
    del act
    d_act = torch.mm(grad_y_c, mlp_W_down)
    d_gate_up = core_ops.fused_swiglu_bwd(d_act, gate_up)
    del gate_up, d_act

    h = bufs.pop("h")
    rstd2 = bufs.pop("rstd2")
    x_n2, _ = core_ops.fused_rmsnorm_fwd(h, norm2_weight, eps, False)
    d_mlp_W_gate_up = torch.mm(d_gate_up.t(), x_n2)
    del x_n2
    d_x_n2 = torch.mm(d_gate_up, mlp_W_gate_up)
    del d_gate_up
    d_h_total, d_norm2_weight = core_ops.fused_residual_rmsnorm_bwd(
        d_x_n2, grad_y_c, h, norm2_weight, rstd2
    )
    del h, rstd2, d_x_n2
    return d_h_total, d_norm2_weight, d_mlp_W_gate_up, d_mlp_W_down


def _backward_fused_sliced(
    ctx,
    grad_y_c: torch.Tensor,
    grad_fs_c: Optional[torch.Tensor],
):
    """Sliced-projection, zero-pinning `_saved_bufs`, in-place & optionally tiled backward."""
    (
        x, cu_seqlens, perm, inv_perm, perm_2b, inv_perm_rev, cu_seq_lens_scan,
        W_proj, conv_weight, A_log, dt_bias, o_norm_weight, W_out,
        norm1_weight, norm2_weight, mlp_W_gate_up, mlp_W_down,
    ) = ctx.saved_tensors
    bufs = ctx._saved_bufs
    (
        num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size,
        scale, eps, allow_neg_eigval, beta_guard,
        bidirectional, bidir_merge_scale, has_mlp, has_perm,
    ) = ctx.cfg

    total_L = x.size(0)
    D_qkv, _, offset_ogate, _ = _proj_slice_bounds(num_q_heads, num_kv_heads, d_k, d_v)
    W_qkv, W_bwf, W_ogate = _slice_proj_weights(W_proj, D_qkv, offset_ogate)

    # Stage B0: Post-Mixer SwiGLU MLP + PreNorm 2 Backward (0 B retained afterwards)
    if has_mlp:
        d_h_total, d_norm2_weight, d_mlp_W_gate_up, d_mlp_W_down = _backward_mlp_recompute(
            grad_y_c, norm2_weight, mlp_W_gate_up, mlp_W_down, bufs, eps
        )
        del grad_y_c
        grad_y_mix = d_h_total
    else:
        d_h_total = None
        grad_y_mix = grad_y_c
        d_norm2_weight = d_mlp_W_gate_up = d_mlp_W_down = None

    # Stage B1: Output Projection + In-Place OutNorm/SwiGLU Backward
    if has_mlp:
        x_in, _ = core_ops.fused_rmsnorm_fwd(x, norm1_weight, eps, False)
    else:
        x_in = x

    o_gate = torch.mm(x_in, W_ogate.t())
    grad_out_tok = torch.mm(grad_y_mix, W_out)
    O_raw = bufs.pop("O_raw")
    o_rstd = bufs.pop("o_rstd")
    dO_raw, d_o_gate, out_tok_recomp, d_o_norm_weight = custom_ops.vision_out_norm_swiglu_bwd_inplace(
        grad_out_tok, O_raw, o_rstd, o_gate, o_norm_weight,
        inv_perm, inv_perm_rev if bidirectional else None,
        cu_seq_lens_scan, total_L, num_q_heads, d_v, chunk_size,
        bidir_merge_scale, has_perm, bidirectional, True,
    )
    del O_raw, o_rstd, o_gate, grad_out_tok

    dW_out = torch.mm(grad_y_mix.t(), out_tok_recomp)
    del out_tok_recomp, grad_y_mix
    if not has_mlp:
        del grad_y_c

    dW_proj = torch.empty_like(W_proj)
    d_x_in = torch.mm(d_o_gate, W_ogate)
    torch.mm(d_o_gate.t(), x_in, out=dW_proj[offset_ogate:])
    del d_o_gate

    # Stage B2: Core Token-Mixer Recompute & Backward
    B_orig = cu_seqlens.size(0) - 1
    use_tiled = (
        (total_L >= 8192 and (B_orig > 1 or bidirectional or num_kv_heads > 2))
        or (bidirectional and total_L >= 4096)
    )

    S_list = bufs.pop("S_list")
    R_list = bufs.pop("R_list")

    if use_tiled:
        dW_proj[:offset_ogate].zero_()
        d_conv_w_acc = None
        d_A_log = None
        d_dt_bias = None

        cu_list = cu_seqlens.detach().cpu().tolist()
        tile_specs = []
        ch_cursor = 0
        directions = (0, 1) if bidirectional else (0,)
        for d in directions:
            for b in range(B_orig):
                c0 = int(cu_list[b])
                c1 = int(cu_list[b + 1])
                L_b = c1 - c0
                if L_b <= 0:
                    continue
                n_chunks_b = (L_b + chunk_size - 1) // chunk_size
                seq_idx = b if d == 0 else (B_orig + b)
                s0 = c0 if d == 0 else (total_L + c0)
                s1 = c1 if d == 0 else (total_L + c1)
                tile_specs.append((b, d, c0, c1, L_b, seq_idx, s0, s1, ch_cursor, ch_cursor + n_chunks_b))
                ch_cursor += n_chunks_b

        S_tiles = [S_list[:, sp[8]:sp[9]].contiguous() for sp in tile_specs]
        del S_list
        R_tiles = [R_list[:, sp[8]:sp[9]].contiguous() for sp in tile_specs]
        del R_list
        dO_tiles = [dO_raw[:, sp[6]:sp[7]].contiguous() for sp in tile_specs]
        del dO_raw

        cu_b_cache = {}
        num_groups = num_q_heads // num_kv_heads
        perm_src = (perm_2b if bidirectional else perm) if has_perm else None

        for idx, (_, d, c0, c1, L_b, seq_idx, _, _, _, _) in enumerate(tile_specs):
            S_b = S_tiles[idx]
            S_tiles[idx] = None
            R_b = R_tiles[idx]
            R_tiles[idx] = None
            dO_b = dO_tiles[idx]
            dO_tiles[idx] = None

            cu_b = cu_b_cache.get(L_b)
            if cu_b is None:
                cu_b = torch.tensor([0, L_b], dtype=torch.int32, device=x.device)
                cu_b_cache[L_b] = cu_b

            if has_perm:
                if d == 0:
                    perm_b = (perm_src[c0:c1] - c0).contiguous()
                    inv_fwd_b = (inv_perm[c0:c1] - c0).contiguous()
                else:
                    perm_b = (perm_src[total_L + c0:total_L + c1] - c0).contiguous()
                    inv_fwd_b = (inv_perm_rev[c0:c1] - c0).contiguous()
            else:
                perm_b = perm
                inv_fwd_b = inv_perm

            x_tile = x_in[c0:c1]
            x_qkv_b = torch.mm(x_tile, W_qkv.t())
            q_b, k_b, v_b, qi_b, ki_b = custom_ops.vision_conv_act_l2_fwd(
                x_qkv_b, conv_weight, perm_b, cu_b,
                num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size,
                scale, True, has_perm,
            )
            del x_qkv_b

            x_bwf_b = torch.mm(x_tile, W_bwf.t())
            b_b, w_b, G_b = custom_ops.vision_gates_decay_fwd(
                x_bwf_b, k_b, A_log, dt_bias, perm_b, cu_b,
                num_kv_heads, d_k, d_v, chunk_size, allow_neg_eigval, beta_guard, has_perm,
            )
            del x_bwf_b

            h_tile = max(1, min(num_kv_heads, 32768 // max(L_b, 1)))
            if h_tile < num_kv_heads:
                for h0 in range(0, num_kv_heads, h_tile):
                    h1 = min(h0 + h_tile, num_kv_heads)
                    hq0 = h0 * num_groups
                    hq1 = h1 * num_groups
                    grad_fs_t = (
                        grad_fs_c[seq_idx:seq_idx + 1, h0:h1].contiguous()
                        if grad_fs_c is not None
                        else None
                    )
                    dq_t, dk_t, dv_t, db_t, dw_t, dG_t = _run_core_scan_wy_bwd(
                        dO_b[hq0:hq1], q_b[hq0:hq1], k_b[h0:h1], v_b[h0:h1],
                        b_b[h0:h1], w_b[h0:h1], G_b[h0:h1], S_b[h0:h1], R_b[h0:h1],
                        cu_b, grad_fs_t, hq1 - hq0, h1 - h0, d_k, d_v, chunk_size,
                    )
                    q_b[hq0:hq1].copy_(dq_t)
                    k_b[h0:h1].copy_(dk_t)
                    v_b[h0:h1].copy_(dv_t)
                    b_b[h0:h1].copy_(db_t)
                    w_b[h0:h1].copy_(dw_t)
                    G_b[h0:h1].copy_(dG_t)
                    del dq_t, dk_t, dv_t, db_t, dw_t, dG_t, grad_fs_t
                del dO_b, S_b, R_b
                dq_b, dk_b, dv_b, db_b, dw_b, dG_b = q_b, k_b, v_b, b_b, w_b, G_b
                del q_b, k_b, v_b, b_b, w_b, G_b
            else:
                grad_fs_b = (
                    grad_fs_c[seq_idx:seq_idx + 1].contiguous()
                    if grad_fs_c is not None
                    else None
                )
                dq_b, dk_ext_b, dG_ext_b, dR_b, dS_b = custom_ops.vision_output_combine_core_bwd(
                    dO_b, q_b, k_b, G_b, S_b, R_b, cu_b,
                    num_q_heads, num_kv_heads, d_k, d_v, chunk_size,
                )
                del q_b, dO_b
                Y_b, U_tmp, A_b = core_ops.chunk_wy_fwd(
                    k_b, v_b, b_b, w_b, G_b, cu_b, chunk_size, True
                )
                del U_tmp
                dS_next_b, dR_tot_b, _ = core_ops.chunk_scan_bwd(
                    dS_b, dR_b, Y_b, k_b, G_b, cu_b, grad_fs_b, False, chunk_size
                )
                del Y_b, dS_b, dR_b, grad_fs_b
                dk_b, dv_b, db_b, dw_b, dG_b = core_ops.chunk_wy_bwd(
                    dR_tot_b, R_b, S_b, dS_next_b, A_b,
                    k_b, v_b, b_b, w_b, G_b, dk_ext_b, dG_ext_b, cu_b, chunk_size,
                )
                del S_b, R_b, A_b, k_b, v_b, b_b, w_b, G_b, dk_ext_b, dG_ext_b, dS_next_b, dR_tot_b

            x_bwf_b = torch.mm(x_tile, W_bwf.t())
            d_x_bwf_b, dA_t, ddt_t = custom_ops.vision_gates_decay_bwd_inplace(
                db_b, dw_b, dG_b, x_bwf_b, A_log, dt_bias,
                perm_b, inv_fwd_b, None, cu_b,
                num_kv_heads, d_k, d_v, chunk_size, allow_neg_eigval, has_perm, False,
            )
            del db_b, dw_b, dG_b, x_bwf_b
            d_x_in[c0:c1].addmm_(d_x_bwf_b, W_bwf)
            dW_proj[D_qkv:offset_ogate].addmm_(d_x_bwf_b.t(), x_tile)
            del d_x_bwf_b
            d_A_log = dA_t if d_A_log is None else (d_A_log + dA_t)
            d_dt_bias = ddt_t if d_dt_bias is None else (d_dt_bias + ddt_t)
            del dA_t, ddt_t

            x_qkv_b = torch.mm(x_tile, W_qkv.t())
            d_x_qkv_b, dcw_t = custom_ops.vision_conv_act_l2_bwd_inplace(
                dq_b, dk_b, dv_b, x_qkv_b, conv_weight, qi_b, ki_b,
                perm_b, inv_fwd_b, None, cu_b,
                num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size, scale, has_perm, False,
            )
            del dq_b, dk_b, dv_b, qi_b, ki_b, x_qkv_b
            d_x_in[c0:c1].addmm_(d_x_qkv_b, W_qkv)
            dW_proj[:D_qkv].addmm_(d_x_qkv_b.t(), x_tile)
            del d_x_qkv_b
            dcw_t_f32 = dcw_t.float()
            d_conv_w_acc = dcw_t_f32 if d_conv_w_acc is None else (d_conv_w_acc + dcw_t_f32)
            del dcw_t, dcw_t_f32
            if has_perm:
                del perm_b, inv_fwd_b

        d_conv_weight = (
            d_conv_w_acc.to(conv_weight.dtype)
            if d_conv_w_acc is not None
            else torch.zeros_like(conv_weight)
        )
        del d_conv_w_acc
        if d_A_log is None:
            d_A_log = torch.zeros_like(A_log)
        if d_dt_bias is None:
            d_dt_bias = torch.zeros_like(dt_bias)
    else:
        perm_scan = (perm_2b if bidirectional else perm) if has_perm else perm
        inv_rev_arg = inv_perm_rev if (has_perm and bidirectional) else None

        x_qkv = torch.mm(x_in, W_qkv.t())
        q_h, k_h, v_h, q_inv_norm, k_inv_norm = custom_ops.vision_conv_act_l2_fwd(
            x_qkv, conv_weight, perm_scan, cu_seq_lens_scan,
            num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size,
            scale, True, has_perm,
        )
        del x_qkv

        x_bwf = torch.mm(x_in, W_bwf.t())
        b_eff_h, w_h, G_log2_h = custom_ops.vision_gates_decay_fwd(
            x_bwf, k_h, A_log, dt_bias, perm_scan, cu_seq_lens_scan,
            num_kv_heads, d_k, d_v, chunk_size, allow_neg_eigval, beta_guard, has_perm,
        )
        del x_bwf

        dq_h, dk_ext, dG_ext, dR_out, dS_out = custom_ops.vision_output_combine_core_bwd(
            dO_raw, q_h, k_h, G_log2_h, S_list, R_list, cu_seq_lens_scan,
            num_q_heads, num_kv_heads, d_k, d_v, chunk_size,
        )
        del q_h, dO_raw

        Y, U_tmp, A_list = core_ops.chunk_wy_fwd(
            k_h, v_h, b_eff_h, w_h, G_log2_h, cu_seq_lens_scan, chunk_size, True
        )
        del U_tmp

        dS_next_list, dR_total, _ = core_ops.chunk_scan_bwd(
            dS_out, dR_out, Y, k_h, G_log2_h, cu_seq_lens_scan, grad_fs_c, False, chunk_size
        )
        del Y, dS_out, dR_out

        dk_h, dv_h, db_h, dw_h, dG_h = core_ops.chunk_wy_bwd(
            dR_total, R_list, S_list, dS_next_list, A_list,
            k_h, v_h, b_eff_h, w_h, G_log2_h, dk_ext, dG_ext, cu_seq_lens_scan, chunk_size,
        )
        del S_list, R_list, A_list, k_h, v_h, b_eff_h, w_h, G_log2_h, dk_ext, dG_ext, dS_next_list, dR_total

        x_bwf = torch.mm(x_in, W_bwf.t())
        d_x_bwf, d_A_log, d_dt_bias = custom_ops.vision_gates_decay_bwd_inplace(
            db_h, dw_h, dG_h, x_bwf, A_log, dt_bias,
            perm_scan, inv_perm, inv_rev_arg, cu_seq_lens_scan,
            num_kv_heads, d_k, d_v, chunk_size, allow_neg_eigval, has_perm, bidirectional,
        )
        del db_h, dw_h, dG_h, x_bwf
        d_x_in.addmm_(d_x_bwf, W_bwf)
        torch.mm(d_x_bwf.t(), x_in, out=dW_proj[D_qkv:offset_ogate])
        del d_x_bwf

        x_qkv = torch.mm(x_in, W_qkv.t())
        d_x_qkv, d_conv_weight = custom_ops.vision_conv_act_l2_bwd_inplace(
            dq_h, dk_h, dv_h, x_qkv, conv_weight, q_inv_norm, k_inv_norm,
            perm_scan, inv_perm, inv_rev_arg, cu_seq_lens_scan,
            num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size, scale, has_perm, bidirectional,
        )
        del dq_h, dk_h, dv_h, q_inv_norm, k_inv_norm, x_qkv
        d_x_in.addmm_(d_x_qkv, W_qkv)
        torch.mm(d_x_qkv.t(), x_in, out=dW_proj[:D_qkv])
        del d_x_qkv

    # Stage B3: PreNorm 1 Backward & Residual Addition
    del x_in
    if has_mlp:
        rstd1 = bufs.pop("rstd1")
        d_x_norm1, d_norm1_weight = core_ops.fused_rmsnorm_bwd(d_x_in, x, norm1_weight, rstd1)
        del d_x_in, rstd1
        grad_x = core_ops.fused_residual_add_fwd(d_h_total, d_x_norm1)
        del d_h_total, d_x_norm1
    else:
        grad_x = d_x_in
        d_norm1_weight = None

    bufs.clear()
    return (
        grad_x, None, None, None, None, None, None,
        dW_proj, d_conv_weight, d_A_log, d_dt_bias, d_o_norm_weight, dW_out,
        d_norm1_weight, d_norm2_weight, d_mlp_W_gate_up, d_mlp_W_down,
        None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
    )


class VisionDeltaBlockFn(torch.autograd.Function):
    """Autograd Function supporting sliced-projection recompute, fused boundary, and Phase 1 permute modes."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        perm: torch.Tensor,
        inv_perm: torch.Tensor,
        perm_2b: torch.Tensor,
        inv_perm_rev: torch.Tensor,
        cu_seq_lens_scan: torch.Tensor,
        W_proj: torch.Tensor,
        conv_weight: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        o_norm_weight: torch.Tensor,
        W_out: torch.Tensor,
        norm1_weight: Optional[torch.Tensor],
        norm2_weight: Optional[torch.Tensor],
        mlp_W_gate_up: Optional[torch.Tensor],
        mlp_W_down: Optional[torch.Tensor],
        num_q_heads: int,
        num_kv_heads: int,
        d_k: int,
        d_v: int,
        conv_size: int,
        chunk_size: int,
        scale: float,
        eps: float,
        allow_neg_eigval: bool,
        beta_guard: bool,
        scan_mode: int,
        bidirectional: bool,
        bidir_merge_scale: float,
        is_training: bool,
        use_fused_boundary: bool,
    ):
        total_L = x.size(0)
        batch_scan = cu_seq_lens_scan.size(0) - 1
        has_mlp = mlp_W_gate_up is not None

        if total_L == 0:
            empty_y = x.new_empty((0, x.size(1)))
            empty_s = torch.zeros(
                (batch_scan, num_kv_heads, d_v, d_k), dtype=torch.float32, device=x.device
            )
            ctx.mark_non_differentiable(empty_s)
            ctx.is_empty = True
            return empty_y, empty_s

        ctx.is_empty = False
        is_seq_fwd_fastpath = (scan_mode == int(ScanMode.SEQ_FWD)) and (not bidirectional)
        use_sliced = bool(use_fused_boundary and has_sliced_memory_ops())

        if use_sliced:
            has_perm = not is_seq_fwd_fastpath
            perm_scan = (perm_2b if bidirectional else perm) if has_perm else perm
            y, final_states, saved_bufs = _forward_vision_sliced_impl(
                x, perm_scan, inv_perm, inv_perm_rev, cu_seq_lens_scan,
                W_proj, conv_weight, A_log, dt_bias, o_norm_weight, W_out,
                norm1_weight, norm2_weight, mlp_W_gate_up, mlp_W_down,
                num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size,
                scale, eps, allow_neg_eigval, beta_guard, bidirectional, bidir_merge_scale,
                has_perm, is_training,
            )
            if is_training:
                ctx.save_for_backward(
                    x, cu_seqlens, perm, inv_perm, perm_2b, inv_perm_rev, cu_seq_lens_scan,
                    W_proj, conv_weight, A_log, dt_bias, o_norm_weight, W_out,
                    norm1_weight, norm2_weight, mlp_W_gate_up, mlp_W_down,
                )
                ctx._saved_bufs = saved_bufs
            ctx.path = "fused_sliced"
            ctx.cfg = (
                num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size,
                scale, eps, allow_neg_eigval, beta_guard,
                bidirectional, bidir_merge_scale, has_mlp, has_perm,
            )
            ctx.set_materialize_grads(False)
            return y, final_states

        if is_seq_fwd_fastpath:
            res = core_ops.deltablock_fwd(
                x, cu_seqlens, None, None,
                W_proj, conv_weight, A_log, dt_bias, o_norm_weight, W_out,
                norm1_weight, norm2_weight, mlp_W_gate_up, mlp_W_down,
                num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size,
                scale, eps, allow_neg_eigval, beta_guard, is_training, False,
            )
            y, final_states = res[0], res[1]
            if is_training:
                saved_inter = res[3:]
                ctx.save_for_backward(
                    x, cu_seqlens,
                    W_proj, conv_weight, A_log, dt_bias, o_norm_weight, W_out,
                    norm1_weight, norm2_weight, mlp_W_gate_up, mlp_W_down,
                    *saved_inter,
                )
            ctx.path = "fastpath"
            ctx.cfg = (
                num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size,
                scale, allow_neg_eigval, bidirectional, bidir_merge_scale, has_mlp,
            )
            ctx.set_materialize_grads(False)
            return y, final_states

        # Legacy Permutation-Driven Path (Phase 1: boundary_perm; Phase 2 fallback: fused)
        # 1. PreNorm 1 + Unified Projection (1x on total_L)
        if has_mlp:
            x_in, rstd1 = core_ops.fused_rmsnorm_fwd(x, norm1_weight, eps, is_training)
        else:
            x_in = x
            rstd1 = x.new_empty((0,), dtype=torch.float32)

        proj = torch.mm(x_in, W_proj.t())
        if not is_training and has_mlp:
            x_in = None

        # 2. Gather & Token-Mixer Execution
        if use_fused_boundary:
            perm_scan = perm_2b if bidirectional else perm
            q_h, k_h, v_h, b_eff_h, w_h, G_log2_h, q_inv_norm, k_inv_norm = custom_ops.vision_proj_conv_prep_fwd(
                proj, conv_weight, A_log, dt_bias, perm_scan, cu_seq_lens_scan,
                num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size,
                scale, allow_neg_eigval, beta_guard, is_training, True,
            )
        else:
            perm_scan = perm_2b if bidirectional else perm
            proj_scan = custom_ops.gather_rows_fwd(proj, perm_scan, 1.0)
            q_h, k_h, v_h, b_eff_h, w_h, G_log2_h, _, q_inv_norm, k_inv_norm = core_ops.proj_conv_prep_fwd(
                proj_scan, conv_weight, A_log, dt_bias, None, cu_seq_lens_scan,
                num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size,
                scale, allow_neg_eigval, beta_guard, is_training, False,
            )

        Y, U, A_list = core_ops.chunk_wy_fwd(
            k_h, v_h, b_eff_h, w_h, G_log2_h, cu_seq_lens_scan, chunk_size, is_training
        )
        if not is_training:
            v_h = None
            b_eff_h = None
            w_h = None

        S_list, R_list, final_states = core_ops.chunk_scan_fwd(
            Y, U, k_h, G_log2_h, None, cu_seq_lens_scan, chunk_size
        )
        if not is_training:
            Y = None

        if use_fused_boundary:
            out_tok, O_raw, o_rstd = custom_ops.vision_output_combine_fwd(
                q_h, k_h, G_log2_h, S_list, R_list, proj, o_norm_weight,
                perm_scan, inv_perm, inv_perm_rev if bidirectional else None,
                cu_seq_lens_scan, total_L,
                num_q_heads, num_kv_heads, d_k, d_v, chunk_size, eps,
                bidir_merge_scale, is_training, True, bidirectional,
            )
            proj_or_scan = proj
        else:
            out_tok_scan, O_raw, o_rstd = core_ops.output_combine_fwd(
                q_h, k_h, G_log2_h, S_list, R_list, proj_scan, o_norm_weight,
                cu_seq_lens_scan, num_q_heads, num_kv_heads, d_k, d_v, chunk_size, eps, is_training,
            )
            if bidirectional:
                out_tok = custom_ops.dual_gather_add_fwd(
                    out_tok_scan, inv_perm, inv_perm_rev, total_L, bidir_merge_scale
                )
            else:
                out_tok = custom_ops.gather_rows_fwd(out_tok_scan, inv_perm, 1.0)
            out_tok_scan = None
            proj_or_scan = proj_scan

        if not is_training:
            q_h = k_h = G_log2_h = S_list = R_list = U = None
            proj_or_scan = proj = None

        # 3. Output Projection & Optional Post-Mixer SwiGLU MLP (1x on total_L)
        y_mix = torch.mm(out_tok, W_out.t())
        if not is_training:
            out_tok = None

        if has_mlp:
            h, x_n2, rstd2 = core_ops.fused_residual_rmsnorm_fwd(x, y_mix, norm2_weight, eps, is_training)
            y_mix = None
            gate_up = torch.mm(x_n2, mlp_W_gate_up.t())
            act = core_ops.fused_swiglu_fwd(gate_up)
            ffn = torch.mm(act, mlp_W_down.t())
            y = core_ops.fused_residual_add_fwd(h, ffn)
            ffn = None
        else:
            y = y_mix
            h = x_n2 = gate_up = act = x.new_empty((0,))
            rstd2 = x.new_empty((0,), dtype=torch.float32)

        if is_training:
            ctx.save_for_backward(
                x, cu_seqlens, perm, inv_perm, perm_2b, inv_perm_rev, cu_seq_lens_scan,
                W_proj, conv_weight, A_log, dt_bias, o_norm_weight, W_out,
                norm1_weight, norm2_weight, mlp_W_gate_up, mlp_W_down,
                x_in, rstd1, proj_or_scan, q_h, k_h, v_h, b_eff_h, w_h, G_log2_h,
                q_inv_norm, k_inv_norm, A_list, Y, S_list, R_list, O_raw, o_rstd, out_tok,
                h, x_n2, rstd2, gate_up, act,
            )

        ctx.path = "fused" if use_fused_boundary else "boundary_perm"
        ctx.cfg = (
            num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size,
            scale, allow_neg_eigval, bidirectional, bidir_merge_scale, has_mlp,
        )
        ctx.set_materialize_grads(False)
        return y, final_states

    @staticmethod
    def backward(ctx, grad_y: Optional[torch.Tensor], grad_final_states: Optional[torch.Tensor] = None):
        if getattr(ctx, "is_empty", False):
            saved = ctx.saved_tensors
            return (None,) * 32

        grad_fs_c = grad_final_states.contiguous() if grad_final_states is not None else None

        if ctx.path == "fused_sliced":
            x = ctx.saved_tensors[0]
            grad_y_c = torch.zeros_like(x) if grad_y is None else grad_y.contiguous()
            return _backward_fused_sliced(ctx, grad_y_c, grad_fs_c)

        (
            num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size,
            scale, allow_neg_eigval, bidirectional, bidir_merge_scale, has_mlp,
        ) = ctx.cfg

        if ctx.path == "fastpath":
            saved = ctx.saved_tensors
            (
                x, cu_seqlens,
                W_proj, conv_weight, A_log, dt_bias, o_norm_weight, W_out,
                norm1_weight, norm2_weight, mlp_W_gate_up, mlp_W_down,
            ) = saved[:12]
            intermediates = saved[12:]

            if grad_y is None:
                grad_y_c = torch.zeros_like(x)
            else:
                grad_y_c = grad_y.contiguous()

            grads = core_ops.deltablock_bwd(
                grad_y_c, grad_fs_c,
                x, cu_seqlens, None, None,
                W_proj, conv_weight, A_log, dt_bias, o_norm_weight, W_out,
                norm1_weight, norm2_weight, mlp_W_gate_up, mlp_W_down,
                *intermediates,
                num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size,
                scale, allow_neg_eigval, False, False,
            )
            (
                grad_x, _, _,
                dW_proj, d_conv_weight, d_A_log, d_dt_bias, d_o_norm_weight, dW_out,
                d_norm1_weight, d_norm2_weight, d_mlp_W_gate_up, d_mlp_W_down,
            ) = grads

            if not has_mlp:
                d_norm1_weight = d_norm2_weight = d_mlp_W_gate_up = d_mlp_W_down = None

            return (
                grad_x, None, None, None, None, None, None,
                dW_proj, d_conv_weight, d_A_log, d_dt_bias, d_o_norm_weight, dW_out,
                d_norm1_weight, d_norm2_weight, d_mlp_W_gate_up, d_mlp_W_down,
                None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            )

        # General Permutation-Driven Backward
        saved = ctx.saved_tensors
        (
            x, cu_seqlens, perm, inv_perm, perm_2b, inv_perm_rev, cu_seq_lens_scan,
            W_proj, conv_weight, A_log, dt_bias, o_norm_weight, W_out,
            norm1_weight, norm2_weight, mlp_W_gate_up, mlp_W_down,
            x_in, rstd1, proj_or_scan, q_h, k_h, v_h, b_eff_h, w_h, G_log2_h,
            q_inv_norm, k_inv_norm, A_list, Y, S_list, R_list, O_raw, o_rstd, out_tok,
            h, x_n2, rstd2, gate_up, act,
        ) = saved

        total_L = x.size(0)
        if grad_y is None:
            grad_y_c = torch.zeros_like(x)
        else:
            grad_y_c = grad_y.contiguous()

        grad_fs_c = grad_final_states.contiguous() if grad_final_states is not None else None

        # 1. MLP & Post-Mixer PreNorm 2 Backward
        if has_mlp:
            d_act = torch.mm(grad_y_c, mlp_W_down)
            d_mlp_W_down = torch.mm(grad_y_c.t(), act)
            d_gate_up = core_ops.fused_swiglu_bwd(d_act, gate_up)
            d_act = None
            d_x_n2 = torch.mm(d_gate_up, mlp_W_gate_up)
            d_mlp_W_gate_up = torch.mm(d_gate_up.t(), x_n2)
            d_gate_up = None
            d_h_total, d_norm2_weight = core_ops.fused_residual_rmsnorm_bwd(
                d_x_n2, grad_y_c, h, norm2_weight, rstd2
            )
            d_x_n2 = None
            grad_y_mix = d_h_total
        else:
            d_h_total = None
            grad_y_mix = grad_y_c
            d_norm2_weight = d_mlp_W_gate_up = d_mlp_W_down = None

        # 2. Output Projection Backward
        grad_out_tok = torch.mm(grad_y_mix, W_out)
        dW_out = torch.mm(grad_y_mix.t(), out_tok)
        if not has_mlp:
            grad_y_mix = None

        # 3. Token Mixer Backward
        if ctx.path == "fused":
            perm_scan = perm_2b if bidirectional else perm
            d_proj = torch.empty_like(proj_or_scan)
            dq_h, dk_ext, dG_ext, dR_out, dS_out, d_o_norm_weight, _ = custom_ops.vision_output_combine_bwd(
                grad_out_tok, O_raw, o_rstd, proj_or_scan, o_norm_weight,
                q_h, k_h, G_log2_h, S_list, R_list,
                perm_scan, inv_perm, inv_perm_rev if bidirectional else None,
                cu_seq_lens_scan, d_proj, total_L,
                num_q_heads, num_kv_heads, d_k, d_v, chunk_size,
                bidir_merge_scale, True, bidirectional,
            )
            grad_out_tok = None
            dS_next_list, dR_total, _ = core_ops.chunk_scan_bwd(
                dS_out, dR_out, Y, k_h, G_log2_h, cu_seq_lens_scan, grad_fs_c, False, chunk_size
            )
            dk_h, dv_h, db_h, dw_h, dG_h = core_ops.chunk_wy_bwd(
                dR_total, R_list, S_list, dS_next_list, A_list,
                k_h, v_h, b_eff_h, w_h, G_log2_h, dk_ext, dG_ext, cu_seq_lens_scan, chunk_size,
            )
            dS_next_list = dR_total = dk_ext = dG_ext = None
            _, d_conv_weight, d_A_log, d_dt_bias = custom_ops.vision_proj_conv_prep_bwd(
                dq_h, dk_h, dv_h, db_h, dw_h, dG_h,
                proj_or_scan, conv_weight, A_log, dt_bias,
                q_inv_norm, k_inv_norm, perm_scan, inv_perm, inv_perm_rev if bidirectional else None,
                cu_seq_lens_scan, d_proj,
                num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size,
                scale, allow_neg_eigval, True, bidirectional,
            )
            dq_h = dk_h = dv_h = db_h = dw_h = dG_h = None
        else:
            perm_scan = perm_2b if bidirectional else perm
            out_scale = bidir_merge_scale if bidirectional else 1.0
            grad_out_tok_scan = custom_ops.gather_rows_bwd(grad_out_tok, perm_scan, out_scale)
            grad_out_tok = None

            d_proj_scan = torch.empty_like(proj_or_scan)
            dq_h, dk_ext, dG_ext, dR_out, dS_out, d_o_norm_weight, _ = core_ops.output_combine_bwd(
                grad_out_tok_scan, O_raw, o_rstd, proj_or_scan, o_norm_weight,
                q_h, k_h, G_log2_h, S_list, R_list, cu_seq_lens_scan, d_proj_scan,
                num_q_heads, num_kv_heads, d_k, d_v, chunk_size,
            )
            grad_out_tok_scan = None

            dS_next_list, dR_total, _ = core_ops.chunk_scan_bwd(
                dS_out, dR_out, Y, k_h, G_log2_h, cu_seq_lens_scan, grad_fs_c, False, chunk_size
            )
            dk_h, dv_h, db_h, dw_h, dG_h = core_ops.chunk_wy_bwd(
                dR_total, R_list, S_list, dS_next_list, A_list,
                k_h, v_h, b_eff_h, w_h, G_log2_h, dk_ext, dG_ext, cu_seq_lens_scan, chunk_size,
            )
            dS_next_list = dR_total = dk_ext = dG_ext = None

            _, d_conv_weight, d_A_log, d_dt_bias, _ = core_ops.proj_conv_prep_bwd(
                dq_h, dk_h, dv_h, db_h, dw_h, dG_h,
                proj_or_scan, conv_weight, A_log, dt_bias, None,
                q_inv_norm, k_inv_norm, cu_seq_lens_scan, d_proj_scan,
                num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size,
                scale, allow_neg_eigval, False,
            )
            dq_h = dk_h = dv_h = db_h = dw_h = dG_h = None

            if bidirectional:
                d_proj = custom_ops.dual_gather_add_bwd(
                    d_proj_scan, inv_perm, inv_perm_rev, total_L, 1.0
                )
            else:
                d_proj = custom_ops.gather_rows_bwd(d_proj_scan, inv_perm, 1.0)
            d_proj_scan = None

        # 4. Input Projection & PreNorm 1 Backward (1x on total_L)
        d_x_in = torch.mm(d_proj, W_proj)
        dW_proj = torch.mm(d_proj.t(), x_in)
        d_proj = None

        if has_mlp:
            d_x_norm1, d_norm1_weight = core_ops.fused_rmsnorm_bwd(d_x_in, x, norm1_weight, rstd1)
            d_x_in = None
            grad_x = core_ops.fused_residual_add_fwd(d_h_total, d_x_norm1)
            d_h_total = d_x_norm1 = None
        else:
            grad_x = d_x_in
            d_norm1_weight = None

        return (
            grad_x, None, None, None, None, None, None,
            dW_proj, d_conv_weight, d_A_log, d_dt_bias, d_o_norm_weight, dW_out,
            d_norm1_weight, d_norm2_weight, d_mlp_W_gate_up, d_mlp_W_down,
            None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
        )


def apply_vision_deltablock(
    x: torch.Tensor,
    cu_seqlens: torch.Tensor,
    grid_hw: Optional[torch.Tensor],
    W_proj: torch.Tensor,
    conv_weight: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    o_norm_weight: torch.Tensor,
    W_out: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    norm1_weight: Optional[torch.Tensor] = None,
    norm2_weight: Optional[torch.Tensor] = None,
    mlp_W_gate_up: Optional[torch.Tensor] = None,
    mlp_W_down: Optional[torch.Tensor] = None,
    d_k: int = 64,
    d_v: int = 64,
    conv_size: int = 4,
    chunk_size: int = 64,
    scale: Optional[float] = None,
    eps: float = 1e-5,
    allow_neg_eigval: bool = False,
    beta_guard: bool = True,
    scan_mode: Union[int, str, ScanMode] = ScanMode.ZIGZAG_HORIZ_FWD,
    bidirectional: bool = False,
    bidir_merge_scale: float = 0.5,
    scan_cache: Optional[VisionScanCache] = None,
    static_shape_key: Optional[tuple] = None,
    impl: str = "auto",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Execute VisionDeltaBlock forward returning `(y, final_states)` across sequence or zigzag scans."""
    if scale is None:
        scale = d_k ** -0.5

    mode = parse_scan_mode(scan_mode)
    if impl == "auto":
        use_fused = has_fused_boundary_ops()
    elif impl == "fused":
        if not has_fused_boundary_ops():
            raise RuntimeError("Phase 2 fused boundary kernels are not compiled yet; use impl='boundary_perm' or 'auto'.")
        use_fused = True
    elif impl == "boundary_perm":
        use_fused = False
    else:
        raise ValueError(f"Unknown impl='{impl}'; expected 'auto', 'boundary_perm', or 'fused'.")

    _check_tensors_dtype(
        dict(
            x=x,
            W_proj=W_proj,
            conv_weight=conv_weight,
            o_norm_weight=o_norm_weight,
            W_out=W_out,
            norm1_weight=norm1_weight,
            norm2_weight=norm2_weight,
            mlp_W_gate_up=mlp_W_gate_up,
            mlp_W_down=mlp_W_down,
        ),
        torch.float16,
    )
    _check_tensors_dtype(dict(A_log=A_log, dt_bias=dt_bias), torch.float32)
    assert cu_seqlens.dtype in (torch.int32, torch.int64) and cu_seqlens.is_contiguous(), (
        "cu_seqlens must be contiguous int32/int64"
    )
    cu_i32 = cu_seqlens if cu_seqlens.dtype == torch.int32 else cu_seqlens.to(torch.int32).contiguous()

    is_fastpath = (int(mode) == int(ScanMode.SEQ_FWD)) and (not bidirectional)
    if is_fastpath:
        empty_i32 = torch.empty(0, dtype=torch.int32, device=x.device)
        perm = inv_perm = perm_2b = inv_perm_rev = empty_i32
        cu_seq_lens_scan = cu_i32
    else:
        if scan_cache is not None:
            perm, inv_perm, perm_2b, inv_perm_rev, cu_seq_lens_scan = scan_cache.get_or_build(
                cu_i32, grid_hw, mode, bidirectional, static_shape_key=static_shape_key, use_kernel=True
            )
        else:
            perm, inv_perm, perm_2b, inv_perm_rev, cu_seq_lens_scan = custom_ops.build_scan_perm(
                cu_i32, grid_hw, int(mode), bool(bidirectional)
            )

    grad_tensors = (
        x, W_proj, conv_weight, A_log, dt_bias,
        o_norm_weight, W_out, norm1_weight, norm2_weight, mlp_W_gate_up, mlp_W_down,
    )
    is_training = torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in grad_tensors)

    if not is_training:
        return _forward_vision_nograd(
            x, cu_i32, perm, inv_perm, perm_2b, inv_perm_rev, cu_seq_lens_scan,
            W_proj, conv_weight, A_log, dt_bias, o_norm_weight, W_out,
            norm1_weight, norm2_weight, mlp_W_gate_up, mlp_W_down,
            num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size,
            float(scale), float(eps), allow_neg_eigval, beta_guard,
            int(mode), bool(bidirectional), float(bidir_merge_scale),
            use_fused,
        )

    return VisionDeltaBlockFn.apply(
        x, cu_i32, perm, inv_perm, perm_2b, inv_perm_rev, cu_seq_lens_scan,
        W_proj, conv_weight, A_log, dt_bias, o_norm_weight, W_out,
        norm1_weight, norm2_weight, mlp_W_gate_up, mlp_W_down,
        num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size,
        float(scale), float(eps), allow_neg_eigval, beta_guard,
        int(mode), bool(bidirectional), float(bidir_merge_scale),
        is_training, use_fused,
    )
