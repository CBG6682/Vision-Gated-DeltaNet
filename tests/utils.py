"""
Benchmarking, correctness, and profiling utilities for Vision-Gated-DeltaNet.
"""

import gc
import os
import random
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable=None, *args, **kwargs):
        if iterable is not None:
            return iterable

        class DummyPBar:
            def update(self, *a, **k): pass
            def set_postfix_str(self, *a, **k): pass
            def refresh(self): pass
            def __enter__(self): return self
            def __exit__(self, *a): pass

        return DummyPBar()

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


def get_device() -> torch.device:
    return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def print_section(title: str) -> None:
    print("\n" + "#" * 72)
    print(f"# {title}")
    print("#" * 72 + "\n")


def print_hardware_info(device: Optional[torch.device] = None) -> None:
    if device is None:
        device = get_device()
    print("=" * 72)
    print("HARDWARE & RUNTIME ENVIRONMENT")
    print("=" * 72)
    print(f"PyTorch Version  : {torch.__version__}")
    print(f"CUDA Available   : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        dev_idx = device.index if device.index is not None else 0
        props = torch.cuda.get_device_properties(dev_idx)
        print(f"Device Name      : {props.name}")
        print(f"Compute Arch     : SM{props.major}.{props.minor}")
        print(f"Total VRAM       : {props.total_memory / (1024 ** 3):.2f} GB")
        print(f"Multi-Processors : {props.multi_processor_count}")
    print("=" * 72)


def measure_performance(
    fn: Callable[[], Any],
    num_warmup: int = 3,
    num_iters: int = 10,
    device: Optional[torch.device] = None,
    pbar: Optional[Any] = None,
) -> Dict[str, Any]:
    """Measure average CUDA latency (ms) and peak allocated/reserved VRAM (MB)."""
    if device is None:
        device = get_device()

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    try:
        for i in range(num_warmup):
            fn()
            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix_str(f"Warmup {i + 1}/{num_warmup}")

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            for it in range(num_iters):
                fn()
                if pbar is not None:
                    pbar.update(1)
                    pbar.set_postfix_str(f"Timing {it + 1}/{num_iters}")
            end_ev.record()
            torch.cuda.synchronize(device)

            total_ms = start_ev.elapsed_time(end_ev)
            latency_ms = total_ms / max(num_iters, 1)
            peak_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            peak_resv = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
        else:
            import time

            t0 = time.perf_counter()
            for _ in range(num_iters):
                fn()
            latency_ms = ((time.perf_counter() - t0) * 1000.0) / max(num_iters, 1)
            peak_alloc = 0.0
            peak_resv = 0.0

        return {
            "latency_ms": latency_ms,
            "peak_alloc_mb": peak_alloc,
            "peak_resv_mb": peak_resv,
            "status": "OK",
            "error_msg": None,
        }
    except torch.cuda.OutOfMemoryError:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "latency_ms": float("nan"),
            "peak_alloc_mb": float("nan"),
            "peak_resv_mb": float("nan"),
            "status": "OOM",
            "error_msg": "CUDA Out Of Memory",
        }
    except Exception as exc:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "latency_ms": float("nan"),
            "peak_alloc_mb": float("nan"),
            "peak_resv_mb": float("nan"),
            "status": "FAILED",
            "error_msg": str(exc),
        }


def make_cu_seqlens(lengths: List[int], device: torch.device) -> Tuple[torch.Tensor, int]:
    lens = torch.tensor(lengths, dtype=torch.int32, device=device)
    cu = torch.zeros(len(lengths) + 1, dtype=torch.int32, device=device)
    if len(lengths) > 0:
        cu[1:] = torch.cumsum(lens, dim=0, dtype=torch.int32)
    max_len = int(lens.max().item()) if len(lengths) > 0 else 0
    return cu.contiguous(), max_len


def make_varlen_grid_inputs(
    hw_list: List[Tuple[int, int]],
    d_model: int,
    scale: float = 0.5,
    device: torch.device = torch.device("cuda"),
    dtype: torch.dtype = torch.float16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate packed 2D varlen input `(total_L, d_model)`, `cu_seqlens`, and `grid_hw`."""
    lengths = [int(h) * int(w) for (h, w) in hw_list]
    cu_seqlens, _ = make_cu_seqlens(lengths, device)
    grid_hw = torch.tensor(hw_list, dtype=torch.int32, device=device).contiguous()
    total_L = int(sum(lengths))
    x = (torch.randn(total_L, d_model, device=device, dtype=torch.float32) * scale).to(dtype).contiguous()
    return x, cu_seqlens, grid_hw


def compute_tensor_metrics(actual: torch.Tensor, expected: torch.Tensor) -> Tuple[float, float, float]:
    a = actual.detach().double().reshape(-1)
    b = expected.detach().double().reshape(-1)
    if a.numel() == 0:
        return 0.0, 1.0, 0.0
    diff = a - b
    diff_norm = diff.norm().item()
    b_norm = b.norm().item()
    rel_l2 = diff_norm / (b_norm + 1e-12)
    max_abs = diff.abs().max().item()
    a_norm = a.norm().item()
    if a_norm == 0.0 and b_norm == 0.0:
        cos_sim = 1.0
    elif a_norm == 0.0 or b_norm == 0.0:
        cos_sim = 0.0
    else:
        cos_sim = float(torch.dot(a, b).item() / (a_norm * b_norm + 1e-12))
    return rel_l2, cos_sim, max_abs


def worst_group_rel(actual: torch.Tensor, expected: torch.Tensor, lead_dims: int) -> float:
    if actual.numel() == 0:
        return 0.0
    a = actual.detach().double().flatten(0, lead_dims - 1).flatten(1)
    b = expected.detach().double().flatten(0, lead_dims - 1).flatten(1)
    d = (a - b).norm(dim=1)
    nb = b.norm(dim=1)
    return float((d.max() / (nb.mean() + 1e-30)).item())


def check_dual_precision(
    name: str,
    kernel_val: torch.Tensor,
    baseline_fp16_val: Optional[torch.Tensor],
    truth_val: torch.Tensor,
    abs_cap: float = 1e-1,
    abs_cap_group: float = 1e-1,
    lead_dims: Optional[int] = None,
    use_ratio: bool = True,
    ratio_fail: float = 8.0,
    ratio_warn: float = 4.0,
    err_floor: float = 3e-4,
    verbose: bool = True,
) -> Tuple[bool, float, float]:
    if not torch.isfinite(kernel_val).all():
        if verbose:
            print(f"    [FAIL] {name:<24} non-finite kernel values!")
        return False, float("inf"), float("inf")

    kr, kc, km = compute_tensor_metrics(kernel_val, truth_val)
    kw = worst_group_rel(kernel_val, truth_val, lead_dims) if lead_dims is not None else None

    if baseline_fp16_val is not None:
        br, bc, bm = compute_tensor_metrics(baseline_fp16_val, truth_val)
        bw = worst_group_rel(baseline_fp16_val, truth_val, lead_dims) if lead_dims is not None else None
    else:
        br, bc, bm, bw = float("nan"), float("nan"), float("nan"), None

    def _eval_one(k_err: float, b_err: Optional[float], cap: float) -> Tuple[str, Optional[float]]:
        if k_err != k_err:
            return "FAIL", None
        eff_cap = max(cap, 1.5 * b_err) if (b_err is not None and b_err == b_err) else cap
        if k_err > eff_cap:
            return "FAIL", None
        if use_ratio and b_err is not None:
            base = err_floor if b_err != b_err else max(b_err, err_floor)
            ratio = k_err / base
            if ratio > ratio_fail:
                return "FAIL", ratio
            return "PASS", ratio
        return "PASS", None

    truth_zero = (truth_val.numel() > 0) and (truth_val.detach().double().abs().max().item() <= 1e-12)
    if truth_zero:
        tag = "PASS" if km <= 1e-5 else "FAIL"
        r_main = r_grp = None
    else:
        tag, r_main = _eval_one(kr, br, abs_cap)
        r_grp = None
        if kw is not None:
            tag_w, r_grp = _eval_one(kw, bw, abs_cap_group)
            if tag_w == "FAIL":
                tag = "FAIL"

    passed = tag != "FAIL"
    if verbose:
        base_str = f"{br:.2e} {bc:.6f} {bm:.1e}" if baseline_fp16_val is not None else f"{'N/A':>24}"
        grp_str = (
            f" | grp {kw:.2e} {bw:.2e}"
            if kw is not None and bw is not None
            else (f" | grp {kw:.2e}" if kw is not None else "")
        )
        max_r = max((r for r in (r_main, r_grp) if r is not None), default=0.0)
        note = f" (~{max_r:.1f}x base)" if max_r > ratio_warn else ""
        print(f"    [{tag:<4}] {name:<22} | {kr:.2e} {kc:.6f} {km:.1e} | {base_str}{grp_str}{note}")
    return passed, kr, br


def compute_vision_deltanet_flops(
    batch_size: int,
    seq_len: int,
    d_model: int = 768,
    num_q_heads: int = 8,
    num_kv_heads: int = 8,
    d_k: int = 64,
    d_v: int = 64,
    chunk_size: int = 64,
    conv_size: int = 4,
    bidirectional: bool = False,
) -> float:
    """Theoretical Fwd+Bwd FLOPs for VisionDeltaBlock pure token mixer (1x projections, 1x/2x recurrence)."""
    T = batch_size * seq_len
    num_chunks = max((seq_len + chunk_size - 1) // chunk_size, 1)
    dir_mult = 2.0 if bidirectional else 1.0

    d_q = num_q_heads * d_k
    d_k_tot = num_kv_heads * d_k
    d_v_tot = num_kv_heads * d_v
    d_out_tot = num_q_heads * d_v
    d_qkv = d_q + d_k_tot + d_v_tot
    d_proj_out = d_q + 3 * d_k_tot + 2 * d_v_tot + d_out_tot

    # W_proj and W_out execute once regardless of bidirectional mode
    fwd_proj = 2.0 * T * d_model * d_proj_out
    fwd_out_proj = 2.0 * T * d_out_tot * d_model

    # Token-mixer core runs 1x (unidir) or 2x (bidir)
    fwd_conv = 2.0 * T * conv_size * d_qkv if conv_size > 0 else 0.0
    fwd_t_solve = num_kv_heads * batch_size * num_chunks * (
        2.0 * chunk_size * chunk_size * d_k + (2.0 / 3.0) * (chunk_size ** 3)
    )
    fwd_wy = 2.0 * T * num_kv_heads * chunk_size * (d_k + d_v)
    fwd_scan = 4.0 * batch_size * num_chunks * num_kv_heads * chunk_size * d_v * d_k
    fwd_inter_attn = 2.0 * T * num_q_heads * d_k * d_v
    fwd_intra_attn = 2.0 * T * num_q_heads * chunk_size * (d_k + d_v)
    fwd_elementwise = 12.0 * T * d_model

    fwd_core = (
        fwd_conv + fwd_t_solve + fwd_wy + fwd_scan + fwd_intra_attn + fwd_inter_attn + fwd_elementwise
    )
    fwd_flops = fwd_proj + fwd_out_proj + dir_mult * fwd_core
    return 3.0 * fwd_flops


class ViTSDPABlock(nn.Module):
    """Standard ViT Attention block using PyTorch SDPA or eager softmax (+ optional SwiGLU MLP)."""

    def __init__(
        self,
        d_model: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int = 64,
        hidden_dim: Optional[int] = None,
        eps: float = 1e-5,
        use_sdpa: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.num_groups = num_q_heads // num_kv_heads
        self.head_dim = head_dim
        self.hidden_dim = hidden_dim
        self.eps = eps
        self.use_sdpa = bool(use_sdpa)

        self.d_q = num_q_heads * head_dim
        self.d_kv = num_kv_heads * head_dim
        self.qkv = nn.Linear(d_model, self.d_q + 2 * self.d_kv, bias=False)
        self.proj = nn.Linear(self.d_q, d_model, bias=False)

        if hidden_dim is not None:
            self.norm1 = nn.RMSNorm(d_model, eps=eps)
            self.norm2 = nn.RMSNorm(d_model, eps=eps)
            self.gate_up = nn.Linear(d_model, 2 * hidden_dim, bias=False)
            self.down = nn.Linear(hidden_dim, d_model, bias=False)
        else:
            self.norm1 = self.norm2 = self.gate_up = self.down = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            B, H, W, C = x.shape
            x_seq = x.reshape(B, H * W, C)
            out_shape = (B, H, W, C)
        else:
            B, L, C = x.shape
            x_seq = x
            out_shape = (B, L, C)

        x_in = self.norm1(x_seq) if self.norm1 is not None else x_seq
        q, k, v = torch.split(self.qkv(x_in), [self.d_q, self.d_kv, self.d_kv], dim=-1)
        q = q.view(B, -1, self.num_q_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, -1, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, -1, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if self.num_groups > 1:
            k = k.repeat_interleave(self.num_groups, dim=1)
            v = v.repeat_interleave(self.num_groups, dim=1)

        if self.use_sdpa:
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
            attn_weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            attn = torch.matmul(attn_weights, v)
        attn = attn.transpose(1, 2).reshape(B, -1, self.d_q)
        y_mix = self.proj(attn)

        if self.hidden_dim is not None:
            h = x_seq + y_mix
            g, u = self.gate_up(self.norm2(h)).chunk(2, dim=-1)
            y_seq = h + self.down(F.silu(g) * u)
        else:
            y_seq = y_mix
        return y_seq.view(*out_shape)


def format_markdown_table(headers: List[str], rows: List[List[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))

    def fmt_row(vals: List[str]) -> str:
        return "| " + " | ".join(str(v).ljust(widths[i]) for i, v in enumerate(vals)) + " |"

    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    lines = [fmt_row(headers), sep] + [fmt_row(r) for r in rows]
    return "\n".join(lines)
