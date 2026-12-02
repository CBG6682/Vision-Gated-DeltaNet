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


_FORCE_CORE_TILED: Optional[bool] = None


def has_fused_boundary_ops() -> bool:
    """Return True if the compiled Vision-Gated-DeltaNet CUDA ops are registered."""
    return has_sliced_memory_ops()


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

    if hasattr(ns, "vision_output_combine_fwd"):
        @torch.library.register_fake("vision_deltanet::vision_output_combine_fwd")
        def _fake_vision_output_combine_fwd(
            q_h_inout: torch.Tensor,
            k_h: torch.Tensor,
            G_log2_h: torch.Tensor,
            S_list: torch.Tensor,
            R_list: torch.Tensor,
            o_gate_inout: torch.Tensor,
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
            inplace_ogate: bool = False,
            inplace_q_to_oraw: bool = False,
        ):
            N_scan = q_h_inout.shape[1]
            out_tok = o_gate_inout.new_empty((total_L, num_q_heads * d_v))
            O_raw = o_gate_inout.new_empty((num_q_heads, N_scan, d_v) if is_training else (0,))
            o_rstd = o_gate_inout.new_empty((num_q_heads, N_scan) if is_training else (0,), dtype=torch.float32)
            return out_tok, O_raw, o_rstd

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


def _slice_head_group_weights(
    W_proj: torch.Tensor,
    conv_weight: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    d_k: int,
    d_v: int,
    h0: int,
    h1: int,
    W_out: Optional[torch.Tensor] = None,
):
    """Return contiguous weight slices `(W_qkv, W_bwf, W_ogate, conv_w, A_log, dt_bias, W_out)` for `[h0:h1]`."""
    D_q = num_q_heads * d_k
    D_k = num_kv_heads * d_k
    D_v = num_kv_heads * d_v
    D_qkv = D_q + D_k + D_v
    offset_ogate = D_qkv + 2 * D_k + D_v
    if h0 == 0 and h1 == num_kv_heads:
        W_qkv, W_bwf, W_ogate = _slice_proj_weights(W_proj, D_qkv, offset_ogate)
        return W_qkv, W_bwf, W_ogate, conv_weight, A_log, dt_bias, W_out

    num_groups = num_q_heads // num_kv_heads
    hq0 = h0 * num_groups
    hq1 = h1 * num_groups
    W_qkv_t = torch.cat(
        [
            W_proj[hq0 * d_k : hq1 * d_k],
            W_proj[D_q + h0 * d_k : D_q + h1 * d_k],
            W_proj[D_q + D_k + h0 * d_v : D_q + D_k + h1 * d_v],
        ],
        dim=0,
    )
    W_bwf_t = torch.cat(
        [
            W_proj[D_qkv + h0 * d_k : D_qkv + h1 * d_k],
            W_proj[D_qkv + D_k + h0 * d_v : D_qkv + D_k + h1 * d_v],
            W_proj[D_qkv + D_k + D_v + h0 * d_k : D_qkv + D_k + D_v + h1 * d_k],
        ],
        dim=0,
    )
    W_ogate_t = W_proj[offset_ogate + hq0 * d_v : offset_ogate + hq1 * d_v]
    conv_w_t = torch.cat(
        [
            conv_weight[:, hq0 * d_k : hq1 * d_k],
            conv_weight[:, D_q + h0 * d_k : D_q + h1 * d_k],
            conv_weight[:, D_q + D_k + h0 * d_v : D_q + D_k + h1 * d_v],
        ],
        dim=1,
    ).contiguous()
    A_log_t = A_log[h0:h1].contiguous()
    dt_bias_t = (dt_bias[h0:h1] if dt_bias.dim() == 2 else dt_bias[h0 * d_k : h1 * d_k]).contiguous()
    W_out_t = W_out[:, hq0 * d_v : hq1 * d_v] if W_out is not None else None
    return W_qkv_t, W_bwf_t, W_ogate_t, conv_w_t, A_log_t, dt_bias_t, W_out_t


def _scatter_head_group_bwf_grads(
    d_x_tile: torch.Tensor,
    x_tile: torch.Tensor,
    d_x_bwf_t: torch.Tensor,
    W_bwf_t: torch.Tensor,
    dW_proj: torch.Tensor,
    dA_t: torch.Tensor,
    ddt_t: torch.Tensor,
    d_A_log: torch.Tensor,
    d_dt_bias: torch.Tensor,
    D_qkv: int,
    D_k: int,
    D_v: int,
    offset_ogate: int,
    d_k: int,
    d_v: int,
    h0: int,
    h1: int,
    num_kv_heads: int,
) -> None:
    """Accumulate `d_x_in`, `dW_proj[D_qkv:offset_ogate]`, `d_A_log`, and `d_dt_bias` for `[h0:h1]`."""
    d_x_tile.addmm_(d_x_bwf_t, W_bwf_t)
    if h0 == 0 and h1 == num_kv_heads:
        dW_proj[D_qkv:offset_ogate].addmm_(d_x_bwf_t.t(), x_tile)
        d_A_log.add_(dA_t)
        d_dt_bias.add_(ddt_t)
        return
    kv_k = (h1 - h0) * d_k
    kv_v = (h1 - h0) * d_v
    dW_proj[D_qkv + h0 * d_k : D_qkv + h1 * d_k].addmm_(d_x_bwf_t[:, :kv_k].t(), x_tile)
    dW_proj[D_qkv + D_k + h0 * d_v : D_qkv + D_k + h1 * d_v].addmm_(
        d_x_bwf_t[:, kv_k : kv_k + kv_v].t(), x_tile
    )
    dW_proj[D_qkv + D_k + D_v + h0 * d_k : D_qkv + D_k + D_v + h1 * d_k].addmm_(
        d_x_bwf_t[:, kv_k + kv_v :].t(), x_tile
    )
    d_A_log[h0:h1].add_(dA_t)
    dt_dst = d_dt_bias[h0:h1] if d_dt_bias.dim() == 2 else d_dt_bias[h0 * d_k : h1 * d_k]
    dt_dst.add_(ddt_t)


def _scatter_head_group_qkv_grads(
    d_x_tile: torch.Tensor,
    x_tile: torch.Tensor,
    d_x_qkv_t: torch.Tensor,
    W_qkv_t: torch.Tensor,
    dcw_t: torch.Tensor,
    dW_proj: torch.Tensor,
    d_conv_w_acc: torch.Tensor,
    D_q: int,
    D_k: int,
    D_v: int,
    D_qkv: int,
    d_k: int,
    d_v: int,
    h0: int,
    h1: int,
    num_q_heads: int,
    num_kv_heads: int,
) -> None:
    """Accumulate `d_x_in`, `dW_proj[:D_qkv]`, and FP32 `d_conv_w_acc` for `[h0:h1]`."""
    d_x_tile.addmm_(d_x_qkv_t, W_qkv_t)
    dcw_t_f32 = dcw_t.float()
    if h0 == 0 and h1 == num_kv_heads:
        dW_proj[:D_qkv].addmm_(d_x_qkv_t.t(), x_tile)
        d_conv_w_acc.add_(dcw_t_f32)
        del dcw_t_f32
        return
    num_groups = num_q_heads // num_kv_heads
    hq0 = h0 * num_groups
    hq1 = h1 * num_groups
    q_w = (hq1 - hq0) * d_k
    kv_k = (h1 - h0) * d_k
    dW_proj[hq0 * d_k : hq1 * d_k].addmm_(d_x_qkv_t[:, :q_w].t(), x_tile)
    dW_proj[D_q + h0 * d_k : D_q + h1 * d_k].addmm_(d_x_qkv_t[:, q_w : q_w + kv_k].t(), x_tile)
    dW_proj[D_q + D_k + h0 * d_v : D_q + D_k + h1 * d_v].addmm_(d_x_qkv_t[:, q_w + kv_k :].t(), x_tile)
    d_conv_w_acc[:, hq0 * d_k : hq1 * d_k].add_(dcw_t_f32[:, :q_w])
    d_conv_w_acc[:, D_q + h0 * d_k : D_q + h1 * d_k].add_(dcw_t_f32[:, q_w : q_w + kv_k])
    d_conv_w_acc[:, D_q + D_k + h0 * d_v : D_q + D_k + h1 * d_v].add_(dcw_t_f32[:, q_w + kv_k :])
    del dcw_t_f32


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
        bidir_merge_scale, is_training, has_perm, bidirectional, True, True,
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
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Forward-only inference path bypassing autograd graph allocation and tiling large batches/heads."""
    total_L = x.size(0)
    batch_scan = cu_seq_lens_scan.size(0) - 1
    if total_L == 0:
        empty_y = x.new_empty((0, x.size(1)))
        empty_s = torch.zeros(
            (batch_scan, num_kv_heads, d_v, d_k), dtype=torch.float32, device=x.device
        )
        return empty_y, empty_s

    has_perm = not ((scan_mode == int(ScanMode.SEQ_FWD)) and (not bidirectional))
    B_orig = cu_seqlens.size(0) - 1
    auto_fwd_tiled = total_L >= 4096 and (B_orig > 1 or bidirectional or num_kv_heads > 2)
    use_fwd_tiled = auto_fwd_tiled if _FORCE_CORE_TILED is None else bool(_FORCE_CORE_TILED)

    if not use_fwd_tiled:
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

    has_mlp = mlp_W_gate_up is not None
    if has_mlp:
        x_in, rstd1 = core_ops.fused_rmsnorm_fwd(x, norm1_weight, eps, False)
        del rstd1
    else:
        x_in = x

    y_mix = torch.zeros_like(x)
    final_states = torch.zeros(
        (batch_scan, num_kv_heads, d_v, d_k), dtype=torch.float32, device=x.device
    )
    cu_list = cu_seqlens.detach().cpu().tolist()
    cu_b_cache = {}
    num_groups = num_q_heads // num_kv_heads

    for b in range(B_orig):
        c0 = int(cu_list[b])
        c1 = int(cu_list[b + 1])
        L_b = c1 - c0
        if L_b <= 0:
            continue

        N_scan_b = (2 * L_b) if bidirectional else L_b
        cu_b = cu_b_cache.get(N_scan_b)
        if cu_b is None:
            cu_b = torch.tensor(
                [0, L_b, 2 * L_b] if bidirectional else [0, L_b],
                dtype=torch.int32, device=x.device,
            )
            cu_b_cache[N_scan_b] = cu_b

        if bidirectional:
            perm_b = torch.cat(
                [(perm_2b[c0:c1] - c0), (perm_2b[total_L + c0 : total_L + c1] - c0)],
                dim=0,
            ).contiguous()
            inv_fwd_b = (inv_perm[c0:c1] - c0).contiguous()
            inv_rev_b = (inv_perm_rev[c0:c1] - c0).contiguous()
        elif has_perm:
            perm_b = (perm[c0:c1] - c0).contiguous()
            inv_fwd_b = (inv_perm[c0:c1] - c0).contiguous()
            inv_rev_b = None
        else:
            perm_b = perm
            inv_fwd_b = inv_perm
            inv_rev_b = None

        x_tile = x_in[c0:c1]
        y_b = y_mix[c0:c1]
        h_tile = max(1, min(num_kv_heads, 32768 // max(N_scan_b, 1)))

        for h0 in range(0, num_kv_heads, h_tile):
            h1 = min(h0 + h_tile, num_kv_heads)
            hq0 = h0 * num_groups
            hq1 = h1 * num_groups
            num_q_t = hq1 - hq0
            num_kv_t = h1 - h0
            (
                W_qkv_t, W_bwf_t, W_ogate_t, conv_w_t, A_log_t, dt_bias_t, W_out_t,
            ) = _slice_head_group_weights(
                W_proj, conv_weight, A_log, dt_bias, num_q_heads, num_kv_heads,
                d_k, d_v, h0, h1, W_out=W_out,
            )

            x_qkv_t = torch.mm(x_tile, W_qkv_t.t())
            q_t, k_t, v_t, qi_t, ki_t = custom_ops.vision_conv_act_l2_fwd(
                x_qkv_t, conv_w_t, perm_b, cu_b,
                num_q_t, num_kv_t, d_k, d_v, conv_size, chunk_size,
                scale, False, has_perm,
            )
            del x_qkv_t, qi_t, ki_t

            x_bwf_t = torch.mm(x_tile, W_bwf_t.t())
            b_t, w_t, G_t = custom_ops.vision_gates_decay_fwd(
                x_bwf_t, k_t, A_log_t, dt_bias_t, perm_b, cu_b,
                num_kv_t, d_k, d_v, chunk_size, allow_neg_eigval, beta_guard, has_perm,
            )
            del x_bwf_t

            Y_t, U_t, _ = core_ops.chunk_wy_fwd(
                k_t, v_t, b_t, w_t, G_t, cu_b, chunk_size, False
            )
            del v_t, b_t, w_t

            S_t, R_t, fs_t = core_ops.chunk_scan_fwd(
                Y_t, U_t, k_t, G_t, None, cu_b, chunk_size
            )
            del Y_t, U_t

            final_states[b, h0:h1].copy_(fs_t[0])
            if bidirectional:
                final_states[B_orig + b, h0:h1].copy_(fs_t[1])
            del fs_t

            o_gate_t = torch.mm(x_tile, W_ogate_t.t())
            out_t, O_tmp, rstd_tmp = custom_ops.vision_output_combine_fwd(
                q_t, k_t, G_t, S_t, R_t, o_gate_t, o_norm_weight,
                perm_b, inv_fwd_b, inv_rev_b, cu_b, L_b,
                num_q_t, num_kv_t, d_k, d_v, chunk_size, eps,
                bidir_merge_scale, False, has_perm, bidirectional, True, True,
            )
            del o_gate_t, q_t, k_t, G_t, S_t, R_t, O_tmp, rstd_tmp

            y_b.addmm_(out_t, W_out_t.t())
            del out_t

        if has_perm:
            del perm_b, inv_fwd_b, inv_rev_b

    if has_mlp:
        del x_in
        token_chunk = 8192
        for t0 in range(0, total_L, token_chunk):
            t1 = min(t0 + token_chunk, total_L)
            h_t, x_n2_t, rstd2_t = core_ops.fused_residual_rmsnorm_fwd(
                x[t0:t1], y_mix[t0:t1], norm2_weight, eps, False
            )
            del rstd2_t
            gate_up_t = torch.mm(x_n2_t, mlp_W_gate_up.t())
            del x_n2_t
            act_t = core_ops.fused_swiglu_fwd(gate_up_t)
            del gate_up_t
            ffn_t = torch.mm(act_t, mlp_W_down.t())
            del act_t
            y_t = core_ops.fused_residual_add_fwd(h_t, ffn_t)
            del h_t, ffn_t
            y_mix[t0:t1].copy_(y_t)
            del y_t

    return y_mix, final_states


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
    auto_tiled = (
        (total_L >= 8192 and (B_orig > 1 or bidirectional or num_kv_heads > 2))
        or (bidirectional and total_L >= 4096)
    )
    use_tiled = auto_tiled if _FORCE_CORE_TILED is None else bool(_FORCE_CORE_TILED)

    S_list = bufs.pop("S_list")
    R_list = bufs.pop("R_list")
    D_q = num_q_heads * d_k
    D_k = num_kv_heads * d_k
    D_v = num_kv_heads * d_v

    if use_tiled:
        dW_proj[:offset_ogate].zero_()
        d_conv_w_acc = torch.zeros_like(conv_weight, dtype=torch.float32)
        d_A_log = torch.zeros_like(A_log, dtype=torch.float32)
        d_dt_bias = torch.zeros_like(dt_bias, dtype=torch.float32)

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
            d_x_tile = d_x_in[c0:c1]
            h_tile = max(1, min(num_kv_heads, 32768 // max(L_b, 1)))

            for h0 in range(0, num_kv_heads, h_tile):
                h1 = min(h0 + h_tile, num_kv_heads)
                hq0 = h0 * num_groups
                hq1 = h1 * num_groups
                num_q_t = hq1 - hq0
                num_kv_t = h1 - h0
                W_qkv_t, W_bwf_t, _, conv_w_t, A_log_t, dt_bias_t, _ = _slice_head_group_weights(
                    W_proj, conv_weight, A_log, dt_bias, num_q_heads, num_kv_heads,
                    d_k, d_v, h0, h1,
                )

                x_qkv_t = torch.mm(x_tile, W_qkv_t.t())
                q_t, k_t, v_t, qi_t, ki_t = custom_ops.vision_conv_act_l2_fwd(
                    x_qkv_t, conv_w_t, perm_b, cu_b,
                    num_q_t, num_kv_t, d_k, d_v, conv_size, chunk_size,
                    scale, True, has_perm,
                )
                del x_qkv_t

                x_bwf_t = torch.mm(x_tile, W_bwf_t.t())
                b_t, w_t, G_t = custom_ops.vision_gates_decay_fwd(
                    x_bwf_t, k_t, A_log_t, dt_bias_t, perm_b, cu_b,
                    num_kv_t, d_k, d_v, chunk_size, allow_neg_eigval, beta_guard, has_perm,
                )
                del x_bwf_t

                grad_fs_t = (
                    grad_fs_c[seq_idx:seq_idx + 1, h0:h1].contiguous()
                    if grad_fs_c is not None
                    else None
                )
                dq_t, dk_t, dv_t, db_t, dw_t, dG_t = _run_core_scan_wy_bwd(
                    dO_b[hq0:hq1].contiguous(), q_t, k_t, v_t, b_t, w_t, G_t,
                    S_b[h0:h1].contiguous(), R_b[h0:h1].contiguous(),
                    cu_b, grad_fs_t, num_q_t, num_kv_t, d_k, d_v, chunk_size,
                )
                del q_t, k_t, v_t, b_t, w_t, G_t, grad_fs_t

                x_bwf_t = torch.mm(x_tile, W_bwf_t.t())
                d_x_bwf_t, dA_t, ddt_t = custom_ops.vision_gates_decay_bwd_inplace(
                    db_t, dw_t, dG_t, x_bwf_t, A_log_t, dt_bias_t,
                    perm_b, inv_fwd_b, None, cu_b,
                    num_kv_t, d_k, d_v, chunk_size, allow_neg_eigval, has_perm, False,
                )
                del db_t, dw_t, dG_t, x_bwf_t
                _scatter_head_group_bwf_grads(
                    d_x_tile, x_tile, d_x_bwf_t, W_bwf_t, dW_proj,
                    dA_t, ddt_t, d_A_log, d_dt_bias,
                    D_qkv, D_k, D_v, offset_ogate, d_k, d_v, h0, h1, num_kv_heads,
                )
                del d_x_bwf_t, dA_t, ddt_t, W_bwf_t, A_log_t, dt_bias_t

                x_qkv_t = torch.mm(x_tile, W_qkv_t.t())
                d_x_qkv_t, dcw_t = custom_ops.vision_conv_act_l2_bwd_inplace(
                    dq_t, dk_t, dv_t, x_qkv_t, conv_w_t, qi_t, ki_t,
                    perm_b, inv_fwd_b, None, cu_b,
                    num_q_t, num_kv_t, d_k, d_v, conv_size, chunk_size, scale, has_perm, False,
                )
                del dq_t, dk_t, dv_t, qi_t, ki_t, x_qkv_t, conv_w_t
                _scatter_head_group_qkv_grads(
                    d_x_tile, x_tile, d_x_qkv_t, W_qkv_t, dcw_t,
                    dW_proj, d_conv_w_acc,
                    D_q, D_k, D_v, D_qkv, d_k, d_v, h0, h1, num_q_heads, num_kv_heads,
                )
                del d_x_qkv_t, dcw_t, W_qkv_t

            del dO_b, S_b, R_b
            if has_perm:
                del perm_b, inv_fwd_b

        d_conv_weight = d_conv_w_acc.to(conv_weight.dtype)
        d_A_log = d_A_log.to(A_log.dtype)
        d_dt_bias = d_dt_bias.to(dt_bias.dtype)
        del d_conv_w_acc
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
        None, None, None, None, None, None, None, None, None, None, None, None, None, None,
    )


class VisionDeltaBlockFn(torch.autograd.Function):
    """Autograd Function executing sliced-projection, recompute, and in-place backward."""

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
        has_perm = not ((scan_mode == int(ScanMode.SEQ_FWD)) and (not bidirectional))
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
        ctx.cfg = (
            num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size,
            scale, eps, allow_neg_eigval, beta_guard,
            bidirectional, bidir_merge_scale, has_mlp, has_perm,
        )
        ctx.set_materialize_grads(False)
        return y, final_states

    @staticmethod
    def backward(ctx, grad_y: Optional[torch.Tensor], grad_final_states: Optional[torch.Tensor] = None):
        if getattr(ctx, "is_empty", False):
            return (None,) * 31

        grad_fs_c = grad_final_states.contiguous() if grad_final_states is not None else None
        x = ctx.saved_tensors[0]
        grad_y_c = torch.zeros_like(x) if grad_y is None else grad_y.contiguous()
        return _backward_fused_sliced(ctx, grad_y_c, grad_fs_c)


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
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Execute VisionDeltaBlock forward returning `(y, final_states)` across sequence or zigzag scans."""
    if not has_sliced_memory_ops():
        raise RuntimeError(
            "Vision-Gated-DeltaNet sliced-memory CUDA extension (vision_deltanet._C) is not compiled or missing required ops."
        )
    if scale is None:
        scale = d_k ** -0.5

    mode = parse_scan_mode(scan_mode)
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
        )

    return VisionDeltaBlockFn.apply(
        x, cu_i32, perm, inv_perm, perm_2b, inv_perm_rev, cu_seq_lens_scan,
        W_proj, conv_weight, A_log, dt_bias, o_norm_weight, W_out,
        norm1_weight, norm2_weight, mlp_W_gate_up, mlp_W_down,
        num_q_heads, num_kv_heads, d_k, d_v, conv_size, chunk_size,
        float(scale), float(eps), allow_neg_eigval, beta_guard,
        int(mode), bool(bidirectional), float(bidir_merge_scale),
        is_training,
    )
