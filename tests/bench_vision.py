"""
Benchmark: Vision & Bidirectional Gated DeltaNet-2 vs PyTorch Reference vs ViT Eager/SDPA.

Evaluates:
  - Part A: Pure token mixer scaling across vision resolutions (14x14 to 128x128, L=196..16384):
            PyTorch Reference (Unfused & Compiled), ViT Attention (Eager & SDPA),
            Vision-GDN2 Unidir (SEQ_FWD, ZIGZAG_HORIZ_FWD, ZIGZAG_VERT_FWD, ZIGZAG_DIAG_ANTI_FWD),
            and Vision-GDN2 Bidir (2B fused single-launch). Reports Fwd ms/VRAM & Fwd+Bwd ms/VRAM.
  - Part B: Uniform stack comparison with SwiGLU MLP:
            4L ViT Eager/SDPA vs 4L/8L Unidir Vision-GDN2 (1-dir/layer) vs 4L Bidir Vision-GDN2 (2-dir/layer).
  - Part C: 4-stage hierarchical vision backbone with 2x2 patch merging (`dims=[128,256,512,768]`):
            10L ViT SDPA [2,2,4,2] vs 20L Unidir Vision-GDN2 [4,4,8,4] vs 10L Bidir Vision-GDN2 [2,2,4,2].

Supports --save-plot, --save-md, and --save-json.
"""

import argparse
import gc
import json
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from vision_deltanet import (
    ScanMode,
    VisionDeltaBlock,
    VisionDeltaNetStack,
    VisionScanCache,
    has_sliced_memory_ops,
)
from tests.utils import (
    ViTSDPABlock,
    compute_vision_deltanet_flops,
    format_markdown_table,
    get_device,
    measure_performance,
    print_hardware_info,
    print_section,
)


def _compile_or_none(target: Any, label: str, fullgraph: bool = True):
    try:
        return torch.compile(target, backend="inductor", fullgraph=fullgraph)
    except Exception as exc:
        print(f"[!] torch.compile({label}) skipped: {exc}")
        return None


class _RefTokenMixer(nn.Module):
    def __init__(self, block: VisionDeltaBlock) -> None:
        super().__init__()
        self.block = block

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x, use_kernel=False)


class _PatchMerge2x2(nn.Module):
    """2x2 spatial patch-merging downsample layer: `(B, H, W, C)` -> `(B, H/2, W/2, out_dim)`."""

    def __init__(self, in_dim: int, out_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(4 * in_dim, eps=eps)
        self.proj = nn.Linear(4 * in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, C = x.shape
        assert H % 2 == 0 and W % 2 == 0, f"PatchMerge2x2 requires even H, W, got {(H, W)}"
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        return self.proj(self.norm(torch.cat([x0, x1, x2, x3], dim=-1)))


class _HierarchicalVisionBackbone(nn.Module):
    """4-stage hierarchical vision backbone with 2x2 patch merging between stages."""

    def __init__(
        self,
        stage_depths: Tuple[int, ...],
        stage_dims: Tuple[int, ...],
        stage_q_heads: Tuple[int, ...],
        stage_kv_heads: Tuple[int, ...],
        mlp_ratio: float = 4.0,
        kind: str = "gdn_unidir",
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for idx, (depth, dim, q_h, kv_h) in enumerate(
            zip(stage_depths, stage_dims, stage_q_heads, stage_kv_heads)
        ):
            hidden_dim = int(dim * mlp_ratio)
            if kind == "vit_sdpa":
                stage: nn.Module = nn.Sequential(
                    *[
                        ViTSDPABlock(dim, q_h, kv_h, head_dim=64, hidden_dim=hidden_dim, eps=eps, use_sdpa=True)
                        for _ in range(depth)
                    ]
                )
            elif kind in ("gdn_unidir", "gdn_bidir"):
                stage = VisionDeltaNetStack(
                    depth=depth,
                    d_model=dim,
                    num_q_heads=q_h,
                    num_kv_heads=kv_h,
                    hidden_dim=hidden_dim,
                    bidirectional=(kind == "gdn_bidir"),
                    eps=eps,
                )
            else:
                raise ValueError(f"Unknown backbone kind='{kind}'")
            self.stages.append(stage)
            if idx + 1 < len(stage_dims):
                self.downsamples.append(_PatchMerge2x2(dim, stage_dims[idx + 1], eps=eps))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for idx, stage in enumerate(self.stages):
            x = stage(x)
            if idx < len(self.downsamples):
                x = self.downsamples[idx](x)
        return x


def _cleanup_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _measure_module_fwd_and_step(
    label: str,
    prefix: str,
    builder_fn: Callable[[], nn.Module],
    x: torch.Tensor,
    total_toks: int,
    num_warmup: int,
    num_iters: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Benchmark an isolated module's Fwd-only and Fwd+Bwd latency/VRAM, then free immediately."""
    mod = builder_fn()
    params_m = sum(p.numel() for p in mod.parameters()) / 1e6

    with torch.no_grad():
        fwd_st = measure_performance(
            lambda m=mod: m(x), num_warmup=num_warmup, num_iters=num_iters, device=device
        )

    if fwd_st["status"] == "OK":
        def _step(m=mod):
            m.zero_grad(set_to_none=True)
            xi = x.detach().clone().requires_grad_(True)
            y = m(xi)
            y.sum().backward()
            del y, xi

        bwd_st = measure_performance(_step, num_warmup=num_warmup, num_iters=num_iters, device=device)
    else:
        bwd_st = {
            "latency_ms": float("nan"),
            "peak_alloc_mb": float("nan"),
            "status": fwd_st["status"],
            "error_msg": fwd_st["error_msg"],
        }

    if bwd_st["status"] == "OK":
        tok_s = total_toks / (bwd_st["latency_ms"] * 1e-3)
        print(
            f"  [{prefix} | OK] {label:<40}: "
            f"Params={params_m:5.1f}M | Fwd={fwd_st['latency_ms']:6.2f}ms (VRAM={fwd_st['peak_alloc_mb']:6.1f}MB) | "
            f"Step={bwd_st['latency_ms']:7.2f}ms | {tok_s:9,.0f} tok/s | VRAM={bwd_st['peak_alloc_mb']:7.1f}MB"
        )
    else:
        tok_s = float("nan")
        fwd_msg = (
            f"Fwd={fwd_st['latency_ms']:6.2f}ms (VRAM={fwd_st['peak_alloc_mb']:6.1f}MB)"
            if fwd_st["status"] == "OK"
            else f"Fwd={fwd_st['status']}"
        )
        print(
            f"  [{prefix} | {bwd_st['status']}] {label:<40}: "
            f"Params={params_m:5.1f}M | {fwd_msg} | {bwd_st['error_msg']}"
        )

    del mod
    _cleanup_cuda(device)
    return {
        "method": label,
        "params_m": params_m,
        "fwd_ms": fwd_st["latency_ms"],
        "fwd_vram_mb": fwd_st["peak_alloc_mb"],
        "fwd_status": fwd_st["status"],
        "step_ms": bwd_st["latency_ms"],
        "tok_s": tok_s,
        "vram_mb": bwd_st["peak_alloc_mb"],
        "status": bwd_st["status"],
    }


def run_part_a_resolution_benchmark(
    resolutions: List[Tuple[int, int]],
    batch_size: int = 2,
    d_model: int = 768,
    num_q_heads: int = 8,
    num_kv_heads: int = 8,
    num_warmup: int = 3,
    num_iters: int = 10,
    dtype: torch.dtype = torch.float16,
    device: Optional[torch.device] = None,
) -> List[Dict[str, Any]]:
    device = device or get_device()
    print_section("PART A: VISION TOKEN MIXER SCALING (L = 196 .. 16384)")
    print(
        f"Config: B={batch_size}, d_model={d_model}, H_q={num_q_heads}, H_kv={num_kv_heads}, "
        f"d_k=64, d_v=64, dtype={dtype}, sliced_mem={has_sliced_memory_ops()}"
    )

    results: List[Dict[str, Any]] = []
    cache = VisionScanCache(max_entries=64)

    for H, W in resolutions:
        L = H * W
        total_toks = batch_size * L
        print(f"\n---> Resolution {H}x{W} (L={L}, Tokens={total_toks}) ...")
        x_base = torch.randn(batch_size, H, W, d_model, device=device, dtype=dtype)

        variants: List[Tuple[str, Callable[[], Any], Callable[[Any, torch.Tensor], torch.Tensor], bool]] = []

        def _build_ref():
            return VisionDeltaBlock(
                d_model=d_model, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads,
                hidden_dim=None, scan_mode=ScanMode.ZIGZAG_HORIZ_FWD, bidirectional=False,
            ).to(device=device, dtype=dtype).train()

        variants.append(("PyTorch Ref (Unfused)", _build_ref, lambda m, xi: m(xi, use_kernel=False), False))

        if L <= 4096:
            def _build_ref_compiled(h=H, w=W):
                if hasattr(torch, "_dynamo"):
                    torch._dynamo.reset()
                return _compile_or_none(_RefTokenMixer(_build_ref()), f"Ref_{h}x{w}", fullgraph=True)

            variants.append(("PyTorch Ref (Compiled)", _build_ref_compiled, lambda m, xi: m(xi), False))

        def _build_vit_eager():
            return ViTSDPABlock(
                d_model=d_model, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads, hidden_dim=None, use_sdpa=False,
            ).to(device=device, dtype=dtype).train()

        variants.append(("ViT Attention (Eager)", _build_vit_eager, lambda m, xi: m(xi), False))

        def _build_vit():
            return ViTSDPABlock(
                d_model=d_model, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads, hidden_dim=None, use_sdpa=True,
            ).to(device=device, dtype=dtype).train()

        variants.append(("ViT Attention (SDPA)", _build_vit, lambda m, xi: m(xi), False))

        scan_modes = [
            ("Vision-GDN2 SEQ_FWD", ScanMode.SEQ_FWD, False),
            ("Vision-GDN2 HORIZ_FWD", ScanMode.ZIGZAG_HORIZ_FWD, False),
            ("Vision-GDN2 VERT_FWD", ScanMode.ZIGZAG_VERT_FWD, False),
            ("Vision-GDN2 DIAG_ANTI_FWD", ScanMode.ZIGZAG_DIAG_ANTI_FWD, False),
            ("Vision-GDN2 Bidir HORIZ (2B)", ScanMode.ZIGZAG_HORIZ_FWD, True),
        ]

        for label, mode, bidir in scan_modes:
            def _build_gdn(m_mode=mode, m_bidir=bidir):
                return VisionDeltaBlock(
                    d_model=d_model, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads,
                    hidden_dim=None, scan_mode=m_mode, bidirectional=m_bidir,
                ).to(device=device, dtype=dtype).train()

            variants.append((
                label,
                _build_gdn,
                lambda m, xi: m(xi, scan_cache=cache, use_kernel=True),
                bidir,
            ))

        for label, builder_fn, call_fn, bidir in variants:
            mod = builder_fn()
            if mod is None:
                continue

            with torch.no_grad():
                fwd_stats = measure_performance(
                    lambda m=mod: call_fn(m, x_base), num_warmup=num_warmup, num_iters=num_iters, device=device
                )

            if fwd_stats["status"] == "OK":
                def _fwd_bwd(m=mod):
                    m.zero_grad(set_to_none=True)
                    xi = x_base.detach().clone().requires_grad_(True)
                    out = call_fn(m, xi)
                    out.sum().backward()
                    del out, xi

                bwd_stats = measure_performance(_fwd_bwd, num_warmup=num_warmup, num_iters=num_iters, device=device)
            else:
                bwd_stats = {
                    "latency_ms": float("nan"),
                    "peak_alloc_mb": float("nan"),
                    "status": fwd_stats["status"],
                    "error_msg": fwd_stats["error_msg"],
                }

            if bwd_stats["status"] == "OK":
                flops = compute_vision_deltanet_flops(
                    batch_size=batch_size, seq_len=L, d_model=d_model,
                    num_q_heads=num_q_heads, num_kv_heads=num_kv_heads, bidirectional=bidir,
                )
                tflops = (flops / (bwd_stats["latency_ms"] * 1e-3)) / 1e12
                tok_s = total_toks / (bwd_stats["latency_ms"] * 1e-3)
                print(
                    f"  [OK] {label:<30}: Fwd={fwd_stats['latency_ms']:6.2f}ms (VRAM={fwd_stats['peak_alloc_mb']:6.1f}MB) | "
                    f"Fwd+Bwd={bwd_stats['latency_ms']:7.2f}ms | {tok_s:9,.0f} tok/s | "
                    f"VRAM={bwd_stats['peak_alloc_mb']:7.1f}MB"
                )
            else:
                tflops = float("nan")
                tok_s = float("nan")
                fwd_info = (
                    f"Fwd={fwd_stats['latency_ms']:6.2f}ms (VRAM={fwd_stats['peak_alloc_mb']:6.1f}MB)"
                    if fwd_stats["status"] == "OK"
                    else f"Fwd={fwd_stats['status']}"
                )
                print(f"  [{bwd_stats['status']}] {label:<30}: {fwd_info} | {bwd_stats['error_msg']}")

            results.append({
                "res": f"{H}x{W}",
                "L": L,
                "B": batch_size,
                "tokens": total_toks,
                "method": label,
                "bidirectional": bidir,
                "fwd_ms": fwd_stats["latency_ms"],
                "fwd_vram_mb": fwd_stats["peak_alloc_mb"],
                "fwd_status": fwd_stats["status"],
                "fwdbwd_ms": bwd_stats["latency_ms"],
                "tok_s": tok_s,
                "tflops": tflops,
                "vram_mb": bwd_stats["peak_alloc_mb"],
                "status": bwd_stats["status"],
            })

            del mod
            if label == "PyTorch Ref (Compiled)" and hasattr(torch, "_dynamo"):
                torch._dynamo.reset()
            _cleanup_cuda(device)

        cache.clear()
        del x_base
        _cleanup_cuda(device)

    return results


def run_part_b_stack_benchmark(
    batch_size: int = 2,
    depth: int = 4,
    d_model: int = 768,
    hidden_dim: int = 3072,
    num_q_heads: int = 8,
    num_kv_heads: int = 4,
    resolutions: Optional[List[Tuple[int, int]]] = None,
    num_warmup: int = 3,
    num_iters: int = 10,
    dtype: torch.dtype = torch.float16,
    device: Optional[torch.device] = None,
) -> List[Dict[str, Any]]:
    device = device or get_device()
    resolutions = resolutions or [(32, 32), (64, 64)]
    unidir_deep = 2 * depth
    print_section(
        f"PART B: UNIFORM STACK COMPARISON ({unidir_deep}L UNIDIR vs {depth}L BIDIR vs VIT, WITH SWIGLU MLP)"
    )

    rows: List[Dict[str, Any]] = []
    for H, W in resolutions:
        L = H * W
        total_toks = batch_size * L
        x = torch.randn(batch_size, H, W, d_model, device=device, dtype=dtype)

        stack_specs = [
            (
                f"ViT Eager Stack ({depth}L)",
                lambda: nn.Sequential(
                    *[ViTSDPABlock(d_model, num_q_heads, num_kv_heads, hidden_dim=hidden_dim, use_sdpa=False) for _ in range(depth)]
                ).to(device=device, dtype=dtype).train(),
            ),
            (
                f"ViT SDPA Stack ({depth}L)",
                lambda: nn.Sequential(
                    *[ViTSDPABlock(d_model, num_q_heads, num_kv_heads, hidden_dim=hidden_dim, use_sdpa=True) for _ in range(depth)]
                ).to(device=device, dtype=dtype).train(),
            ),
            (
                f"Vision-GDN2 Unidir Stack ({depth}L, 1-dir)",
                lambda: VisionDeltaNetStack(
                    depth=depth, d_model=d_model, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads,
                    hidden_dim=hidden_dim, bidirectional=False,
                ).to(device=device, dtype=dtype).train(),
            ),
            (
                f"Vision-GDN2 Unidir Stack ({unidir_deep}L, 1-dir)",
                lambda: VisionDeltaNetStack(
                    depth=unidir_deep, d_model=d_model, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads,
                    hidden_dim=hidden_dim, bidirectional=False,
                ).to(device=device, dtype=dtype).train(),
            ),
            (
                f"Vision-GDN2 Bidir Stack ({depth}L, 2-dir)",
                lambda: VisionDeltaNetStack(
                    depth=depth, d_model=d_model, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads,
                    hidden_dim=hidden_dim, bidirectional=True,
                ).to(device=device, dtype=dtype).train(),
            ),
        ]

        for label, builder_fn in stack_specs:
            rec = _measure_module_fwd_and_step(
                label=label, prefix=f"{H}x{W}", builder_fn=builder_fn, x=x,
                total_toks=total_toks, num_warmup=num_warmup, num_iters=num_iters, device=device,
            )
            rec.update({"res": f"{H}x{W}", "L": L})
            rows.append(rec)

        del x
        _cleanup_cuda(device)
    return rows


def run_part_c_multistage_benchmark(
    batch_size: int = 2,
    resolutions: Optional[List[Tuple[int, int]]] = None,
    num_warmup: int = 3,
    num_iters: int = 10,
    dtype: torch.dtype = torch.float16,
    device: Optional[torch.device] = None,
) -> List[Dict[str, Any]]:
    device = device or get_device()
    resolutions = resolutions or [(64, 64), (128, 128)]
    stage_dims = (128, 256, 512, 768)
    stage_q_heads = (2, 4, 8, 12)
    stage_kv_heads = (2, 2, 4, 6)
    depths_bidir = (2, 2, 4, 2)
    depths_unidir = (4, 4, 8, 4)

    print_section(
        "PART C: 4-STAGE HIERARCHICAL VISION BACKBONE (20L [4,4,8,4] UNIDIR vs 10L [2,2,4,2] BIDIR vs VIT SDPA)"
    )
    print(f"Stages: dims={stage_dims}, q_heads={stage_q_heads}, kv_heads={stage_kv_heads}, d_k=d_v=64, B={batch_size}")

    rows: List[Dict[str, Any]] = []
    for H, W in resolutions:
        stage_tag = f"Stage4-{H}"
        L = H * W
        total_toks = batch_size * L
        x = torch.randn(batch_size, H, W, stage_dims[0], device=device, dtype=dtype)
        print(f"\n---> {stage_tag} (Input {H}x{W}x{stage_dims[0]} -> {H//2}x{W//2} -> {H//4}x{W//4} -> {H//8}x{W//8}) ...")

        specs = [
            (
                "ViT SDPA Backbone (10L [2,2,4,2])",
                lambda: _HierarchicalVisionBackbone(
                    depths_bidir, stage_dims, stage_q_heads, stage_kv_heads, kind="vit_sdpa"
                ).to(device=device, dtype=dtype).train(),
            ),
            (
                "Vision-GDN2 Unidir Backbone (20L [4,4,8,4], 1-dir)",
                lambda: _HierarchicalVisionBackbone(
                    depths_unidir, stage_dims, stage_q_heads, stage_kv_heads, kind="gdn_unidir"
                ).to(device=device, dtype=dtype).train(),
            ),
            (
                "Vision-GDN2 Bidir Backbone (10L [2,2,4,2], 2-dir)",
                lambda: _HierarchicalVisionBackbone(
                    depths_bidir, stage_dims, stage_q_heads, stage_kv_heads, kind="gdn_bidir"
                ).to(device=device, dtype=dtype).train(),
            ),
        ]

        for label, builder_fn in specs:
            rec = _measure_module_fwd_and_step(
                label=label, prefix=stage_tag, builder_fn=builder_fn, x=x,
                total_toks=total_toks, num_warmup=num_warmup, num_iters=num_iters, device=device,
            )
            rec.update({"stage_cfg": stage_tag, "res": f"{H}x{W}", "L": L})
            rows.append(rec)

        del x
        _cleanup_cuda(device)
    return rows


def _plot_bar_pair(
    ax_tok,
    ax_vram,
    rows: List[Dict[str, Any]],
    group_key: str,
    group_order: List[str],
    method_specs: List[Tuple[str, str]],
    title_prefix: str,
) -> None:
    x_pos = list(range(len(group_order)))
    n_methods = max(1, len(method_specs))
    width = min(0.22, 0.80 / n_methods)
    center_shift = 0.5 * (n_methods - 1)
    for m_idx, (m_name, color) in enumerate(method_specs):
        offsets = [pos + (m_idx - center_shift) * width for pos in x_pos]
        tok_vals = []
        vram_vals = []
        for grp in group_order:
            hit = next((r for r in rows if r[group_key] == grp and r["method"] == m_name and r["status"] == "OK"), None)
            tok_vals.append(hit["tok_s"] if hit else 0.0)
            vram_vals.append(hit["vram_mb"] if hit else 0.0)
        ax_tok.bar(offsets, tok_vals, width=width, color=color, label=m_name)
        ax_vram.bar(offsets, vram_vals, width=width, color=color, label=m_name)

    for ax, ylabel, suffix in (
        (ax_tok, "Throughput (tokens/s)", "Throughput (Higher is Better)"),
        (ax_vram, "Peak Allocated VRAM (MB)", "Peak Fwd+Bwd VRAM (Lower is Better)"),
    ):
        ax.set_xticks(x_pos)
        ax.set_xticklabels(group_order)
        ax.set_title(f"{title_prefix} {suffix}")
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=7)


def save_benchmark_plot(
    part_a: List[Dict[str, Any]],
    part_b: List[Dict[str, Any]],
    part_c: List[Dict[str, Any]],
    out_path: str,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[!] matplotlib not installed; skipping plot generation.")
        return

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(16, 14), dpi=150)
    fig.suptitle("Vision-Gated-DeltaNet Benchmark (NVIDIA Turing SM75, FP16)", fontsize=14, fontweight="bold")

    plot_methods = [
        ("ViT Attention (Eager)", "#FF7043", "x:"),
        ("ViT Attention (SDPA)", "#607D8B", "o--"),
        ("Vision-GDN2 HORIZ_FWD", "#0288D1", "s-"),
        ("Vision-GDN2 VERT_FWD", "#38BDF8", "^-"),
        ("Vision-GDN2 DIAG_ANTI_FWD", "#00ACC1", "d-"),
        ("Vision-GDN2 Bidir HORIZ (2B)", "#7C4DFF", "P-"),
    ]

    ax1, ax2 = axes[0, 0], axes[0, 1]
    for name, color, fmt in plot_methods:
        pts = [r for r in part_a if r["method"] == name and r["status"] == "OK"]
        if not pts:
            continue
        xs = [r["L"] for r in pts]
        ax1.plot(xs, [r["fwdbwd_ms"] for r in pts], fmt, color=color, label=name, linewidth=2)
        ax2.plot(xs, [r["vram_mb"] for r in pts], fmt, color=color, label=name, linewidth=2)

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_title("Part A: Token-Mixer Latency Fwd+Bwd (Lower is Better)")
    ax1.set_xlabel("Sequence Length L (H x W)")
    ax1.set_ylabel("Step Time (ms)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.set_xscale("log", base=2)
    ax2.set_title("Part A: Token-Mixer Peak Fwd+Bwd VRAM (Lower is Better)")
    ax2.set_xlabel("Sequence Length L (H x W)")
    ax2.set_ylabel("Peak Allocated VRAM (MB)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    res_order_b = sorted({r["res"] for r in part_b}, key=lambda s: int(s.split("x")[0]))
    seen_b = []
    for r in part_b:
        if r["method"] not in seen_b:
            seen_b.append(r["method"])
    palette_b = ["#FF7043", "#607D8B", "#0288D1", "#26A69A", "#7C4DFF"]
    stack_specs_b = [(m, palette_b[i % len(palette_b)]) for i, m in enumerate(seen_b)]
    _plot_bar_pair(axes[1, 0], axes[1, 1], part_b, "res", res_order_b, stack_specs_b, "Part B: Uniform Stack")

    stage_order_c = sorted({r["stage_cfg"] for r in part_c}, key=lambda s: int(s.split("-")[-1]))
    backbone_specs_c = [
        ("ViT SDPA Backbone (10L [2,2,4,2])", "#607D8B"),
        ("Vision-GDN2 Unidir Backbone (20L [4,4,8,4], 1-dir)", "#0288D1"),
        ("Vision-GDN2 Bidir Backbone (10L [2,2,4,2], 2-dir)", "#7C4DFF"),
    ]
    _plot_bar_pair(axes[2, 0], axes[2, 1], part_c, "stage_cfg", stage_order_c, backbone_specs_c, "Part C: 4-Stage Backbone")

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)
    print(f"[INFO] Saved vision benchmark plot -> {out_path}")


def _format_part_a_md(rows: List[Dict[str, Any]]) -> str:
    md_rows = [
        [
            r["res"],
            str(r["L"]),
            r["method"],
            f"{r['fwd_ms']:.2f}" if r["fwd_status"] == "OK" else r["fwd_status"],
            f"{r['fwd_vram_mb']:.1f}" if r["fwd_status"] == "OK" else "-",
            f"{r['fwdbwd_ms']:.2f}" if r["status"] == "OK" else r["status"],
            f"{r['tok_s']:,.0f}" if r["status"] == "OK" else "-",
            f"{r['vram_mb']:.1f}" if r["status"] == "OK" else "-",
        ]
        for r in rows
    ]
    return format_markdown_table(
        ["Grid", "L", "Method", "Fwd (ms)", "Fwd VRAM (MB)", "Fwd+Bwd (ms)", "Throughput (tok/s)", "Fwd+Bwd VRAM (MB)"],
        md_rows,
    )


def _format_stack_md(rows: List[Dict[str, Any]], key_col: str, key_header: str) -> str:
    md_rows = [
        [
            r[key_col],
            r["method"],
            f"{r['params_m']:.1f}",
            f"{r['fwd_ms']:.2f}" if r["fwd_status"] == "OK" else r["fwd_status"],
            f"{r['fwd_vram_mb']:.1f}" if r["fwd_status"] == "OK" else "-",
            f"{r['step_ms']:.2f}" if r["status"] == "OK" else r["status"],
            f"{r['tok_s']:,.0f}" if r["status"] == "OK" else "-",
            f"{r['vram_mb']:.1f}" if r["status"] == "OK" else "-",
        ]
        for r in rows
    ]
    return format_markdown_table(
        [key_header, "Model", "Params (M)", "Fwd (ms)", "Fwd VRAM (MB)", "Fwd+Bwd (ms)", "Throughput (tok/s)", "Fwd+Bwd VRAM (MB)"],
        md_rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Vision-Gated-DeltaNet Benchmark")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--q-heads", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--resolutions", type=str, default="14x14,16x16,32x32,64x64,128x128")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--save-plot", type=str, default="")
    parser.add_argument("--save-md", type=str, default="")
    parser.add_argument("--save-json", type=str, default="")
    args = parser.parse_args()

    res_list = [tuple(int(v) for v in item.strip().lower().split("x")) for item in args.resolutions.split(",")]
    device = get_device()
    print_hardware_info(device)

    part_a = run_part_a_resolution_benchmark(
        resolutions=res_list,
        batch_size=args.batch_size,
        d_model=args.dim,
        num_q_heads=args.q_heads,
        num_kv_heads=args.kv_heads,
        num_warmup=args.warmup,
        num_iters=args.iters,
        device=device,
    )
    part_b = run_part_b_stack_benchmark(
        batch_size=args.batch_size,
        d_model=args.dim,
        hidden_dim=args.dim * 4,
        num_q_heads=args.q_heads,
        num_kv_heads=max(1, args.kv_heads // 2),
        num_warmup=args.warmup,
        num_iters=args.iters,
        device=device,
    )
    part_c = run_part_c_multistage_benchmark(
        batch_size=args.batch_size,
        num_warmup=args.warmup,
        num_iters=args.iters,
        device=device,
    )

    md_sections = "\n\n".join([
        "### Part A: Token Mixer Scaling\n\n" + _format_part_a_md(part_a),
        "### Part B: Uniform Stack Comparison (2N Unidir vs N Bidir vs ViT)\n\n" + _format_stack_md(part_b, "res", "Grid"),
        "### Part C: 4-Stage Hierarchical Vision Backbone\n\n" + _format_stack_md(part_c, "stage_cfg", "Stage"),
    ])
    print("\n" + md_sections)

    if args.save_plot:
        save_benchmark_plot(part_a, part_b, part_c, args.save_plot)
    if args.save_md:
        with open(args.save_md, "w") as f:
            f.write(md_sections + "\n")
    if args.save_json:
        with open(args.save_json, "w") as f:
            json.dump({"part_a": part_a, "part_b": part_b, "part_c": part_c}, f, indent=2)


if __name__ == "__main__":
    main()
