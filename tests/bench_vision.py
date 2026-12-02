"""
Benchmark: Vision & Bidirectional Gated DeltaNet-2 vs PyTorch Reference vs ViT Eager/SDPA.

Evaluates:
  - Part A: Pure token mixer scaling across vision resolutions (14x14 to 128x128, L=196..16384):
            PyTorch Reference (Unfused & Compiled), ViT Attention (Eager & SDPA),
            Vision-GDN2 Unidir (SEQ_FWD, ZIGZAG_HORIZ_FWD, ZIGZAG_VERT_FWD, ZIGZAG_DIAG_ANTI_FWD),
            and Vision-GDN2 Bidir (2B fused single-launch).
  - Part B: 4-Layer Stack with SwiGLU MLP (Alternating Zigzag & Bidirectional) vs 4-Layer ViT Eager/SDPA Stack.

Supports --ab-phases, --save-plot, --save-md, and --save-json.
"""

import argparse
import gc
import json
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from vision_deltanet import (
    ScanMode,
    VisionDeltaBlock,
    VisionDeltaNetStack,
    VisionScanCache,
    has_fused_boundary_ops,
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


class _RefTokenMixer(torch.nn.Module):
    def __init__(self, block: VisionDeltaBlock) -> None:
        super().__init__()
        self.block = block

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x, use_kernel=False)


def run_part_a_resolution_benchmark(
    resolutions: List[Tuple[int, int]],
    batch_size: int = 2,
    d_model: int = 768,
    num_q_heads: int = 8,
    num_kv_heads: int = 8,
    num_warmup: int = 3,
    num_iters: int = 10,
    ab_phases: bool = False,
    dtype: torch.dtype = torch.float16,
    device: Optional[torch.device] = None,
) -> List[Dict[str, Any]]:
    device = device or get_device()
    print_section("PART A: VISION TOKEN MIXER SCALING (L = 196 .. 16384)")
    print(
        f"Config: B={batch_size}, d_model={d_model}, H_q={num_q_heads}, H_kv={num_kv_heads}, "
        f"d_k=64, d_v=64, dtype={dtype}, fused_phase2={has_fused_boundary_ops()}, sliced_mem={has_sliced_memory_ops()}"
    )

    results: List[Dict[str, Any]] = []
    cache = VisionScanCache(max_entries=64)

    for H, W in resolutions:
        L = H * W
        total_toks = batch_size * L
        print(f"\n---> Resolution {H}x{W} (L={L}, Tokens={total_toks}) ...")
        x_base = torch.randn(batch_size, H, W, d_model, device=device, dtype=dtype)

        # Build isolated factory specs so only one model & its grads occupy VRAM at a time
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

        kernel_impl_default = "auto"
        scan_modes = [
            ("Vision-GDN2 SEQ_FWD", ScanMode.SEQ_FWD, False, kernel_impl_default),
            ("Vision-GDN2 HORIZ_FWD", ScanMode.ZIGZAG_HORIZ_FWD, False, kernel_impl_default),
            ("Vision-GDN2 VERT_FWD", ScanMode.ZIGZAG_VERT_FWD, False, kernel_impl_default),
            ("Vision-GDN2 DIAG_ANTI_FWD", ScanMode.ZIGZAG_DIAG_ANTI_FWD, False, kernel_impl_default),
            ("Vision-GDN2 Bidir HORIZ (2B)", ScanMode.ZIGZAG_HORIZ_FWD, True, kernel_impl_default),
        ]
        if ab_phases and has_fused_boundary_ops():
            scan_modes.insert(1, ("Vision-GDN2 HORIZ_FWD (P1)", ScanMode.ZIGZAG_HORIZ_FWD, False, "boundary_perm"))
            scan_modes.append(("Vision-GDN2 Bidir HORIZ (P1)", ScanMode.ZIGZAG_HORIZ_FWD, True, "boundary_perm"))

        for label, mode, bidir, kimpl in scan_modes:
            def _build_gdn(m_mode=mode, m_bidir=bidir):
                return VisionDeltaBlock(
                    d_model=d_model, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads,
                    hidden_dim=None, scan_mode=m_mode, bidirectional=m_bidir,
                ).to(device=device, dtype=dtype).train()

            variants.append((
                label,
                _build_gdn,
                lambda m, xi, m_ki=kimpl: m(xi, scan_cache=cache, use_kernel=True, kernel_impl=m_ki),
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

            def _fwd_bwd(m=mod):
                m.zero_grad(set_to_none=True)
                xi = x_base.detach().clone().requires_grad_(True)
                out = call_fn(m, xi)
                out.sum().backward()
                del out, xi

            bwd_stats = measure_performance(_fwd_bwd, num_warmup=num_warmup, num_iters=num_iters, device=device)

            if bwd_stats["status"] == "OK":
                flops = compute_vision_deltanet_flops(
                    batch_size=batch_size, seq_len=L, d_model=d_model,
                    num_q_heads=num_q_heads, num_kv_heads=num_kv_heads, bidirectional=bidir,
                )
                tflops = (flops / (bwd_stats["latency_ms"] * 1e-3)) / 1e12
                tok_s = total_toks / (bwd_stats["latency_ms"] * 1e-3)
                print(
                    f"  [OK] {label:<30}: Fwd={fwd_stats['latency_ms']:6.2f}ms | "
                    f"Fwd+Bwd={bwd_stats['latency_ms']:7.2f}ms | {tok_s:9,.0f} tok/s | "
                    f"VRAM={bwd_stats['peak_alloc_mb']:7.1f}MB"
                )
            else:
                tflops = float("nan")
                tok_s = float("nan")
                print(f"  [{bwd_stats['status']}] {label:<30}: {bwd_stats['error_msg']}")

            results.append({
                "res": f"{H}x{W}",
                "L": L,
                "B": batch_size,
                "tokens": total_toks,
                "method": label,
                "bidirectional": bidir,
                "fwd_ms": fwd_stats["latency_ms"],
                "fwdbwd_ms": bwd_stats["latency_ms"],
                "tok_s": tok_s,
                "tflops": tflops,
                "vram_mb": bwd_stats["peak_alloc_mb"],
                "status": bwd_stats["status"],
            })

            del mod
            if label == "PyTorch Ref (Compiled)" and hasattr(torch, "_dynamo"):
                torch._dynamo.reset()
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        cache.clear()
        del x_base
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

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
    print_section(f"PART B: {depth}-LAYER END-TO-END STACK (WITH SWIGLU MLP)")

    rows: List[Dict[str, Any]] = []
    for H, W in resolutions:
        L = H * W
        x = torch.randn(batch_size, H, W, d_model, device=device, dtype=dtype)

        stack_specs = [
            (
                "ViT Eager Stack",
                lambda: torch.nn.Sequential(
                    *[ViTSDPABlock(d_model, num_q_heads, num_kv_heads, hidden_dim=hidden_dim, use_sdpa=False) for _ in range(depth)]
                ).to(device=device, dtype=dtype).train(),
            ),
            (
                "ViT SDPA Stack",
                lambda: torch.nn.Sequential(
                    *[ViTSDPABlock(d_model, num_q_heads, num_kv_heads, hidden_dim=hidden_dim, use_sdpa=True) for _ in range(depth)]
                ).to(device=device, dtype=dtype).train(),
            ),
            (
                "Vision-GDN2 Alternating Stack",
                lambda: VisionDeltaNetStack(
                    depth=depth, d_model=d_model, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads,
                    hidden_dim=hidden_dim, bidirectional=False,
                ).to(device=device, dtype=dtype).train(),
            ),
            (
                "Vision-GDN2 Bidirectional Stack",
                lambda: VisionDeltaNetStack(
                    depth=depth, d_model=d_model, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads,
                    hidden_dim=hidden_dim, bidirectional=True,
                ).to(device=device, dtype=dtype).train(),
            ),
        ]

        for label, builder_fn in stack_specs:
            mod = builder_fn()

            def _step(m=mod):
                m.zero_grad(set_to_none=True)
                xi = x.detach().clone().requires_grad_(True)
                y = m(xi)
                y.sum().backward()
                del y, xi

            st = measure_performance(_step, num_warmup=num_warmup, num_iters=num_iters, device=device)
            tok_s = (batch_size * L) / (st["latency_ms"] * 1e-3) if st["status"] == "OK" else float("nan")
            print(
                f"  [{H}x{W} | {st['status']}] {label:<32}: step={st['latency_ms']:7.2f}ms | "
                f"{tok_s:9,.0f} tok/s | VRAM={st['peak_alloc_mb']:7.1f}MB"
            )
            rows.append({
                "res": f"{H}x{W}",
                "L": L,
                "method": label,
                "step_ms": st["latency_ms"],
                "tok_s": tok_s,
                "vram_mb": st["peak_alloc_mb"],
                "status": st["status"],
            })

            del mod
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del x
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return rows


def save_benchmark_plot(part_a: List[Dict[str, Any]], part_b: List[Dict[str, Any]], out_path: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[!] matplotlib not installed; skipping plot generation.")
        return

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=150)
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
        ys_lat = [r["fwdbwd_ms"] for r in pts]
        ys_mem = [r["vram_mb"] for r in pts]
        ax1.plot(xs, ys_lat, fmt, color=color, label=name, linewidth=2)
        ax2.plot(xs, ys_mem, fmt, color=color, label=name, linewidth=2)

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_title("Part A: Token-Mixer Latency Fwd+Bwd (Lower is Better)")
    ax1.set_xlabel("Sequence Length L (H x W)")
    ax1.set_ylabel("Step Time (ms)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.set_xscale("log", base=2)
    ax2.set_title("Part A: Token-Mixer Peak VRAM (Lower is Better)")
    ax2.set_xlabel("Sequence Length L (H x W)")
    ax2.set_ylabel("Peak Allocated VRAM (MB)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    # Bottom panels: Part B stack comparison
    ax3, ax4 = axes[1, 0], axes[1, 1]
    res_labels = sorted({r["res"] for r in part_b}, key=lambda s: int(s.split("x")[0]))
    stack_methods = [
        ("ViT Eager Stack", "#FF7043"),
        ("ViT SDPA Stack", "#607D8B"),
        ("Vision-GDN2 Alternating Stack", "#0288D1"),
        ("Vision-GDN2 Bidirectional Stack", "#7C4DFF"),
    ]
    x_pos = list(range(len(res_labels)))
    width = 0.20
    center_shift = 0.5 * (len(stack_methods) - 1)
    for m_idx, (m_name, color) in enumerate(stack_methods):
        offsets = [x + (m_idx - center_shift) * width for x in x_pos]
        tok_vals = []
        vram_vals = []
        for rl in res_labels:
            hit = next((r for r in part_b if r["res"] == rl and r["method"] == m_name and r["status"] == "OK"), None)
            tok_vals.append(hit["tok_s"] if hit else 0.0)
            vram_vals.append(hit["vram_mb"] if hit else 0.0)
        ax3.bar(offsets, tok_vals, width=width, color=color, label=m_name)
        ax4.bar(offsets, vram_vals, width=width, color=color, label=m_name)

    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(res_labels)
    ax3.set_title("Part B: 4-Layer Stack Throughput (Higher is Better)")
    ax3.set_ylabel("Throughput (tokens/s)")
    ax3.grid(True, axis="y", alpha=0.3)
    ax3.legend(fontsize=8)

    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(res_labels)
    ax4.set_title("Part B: 4-Layer Stack Peak VRAM (Lower is Better)")
    ax4.set_ylabel("Peak Allocated VRAM (MB)")
    ax4.grid(True, axis="y", alpha=0.3)
    ax4.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)
    print(f"[INFO] Saved vision benchmark plot -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Vision-Gated-DeltaNet Benchmark")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--q-heads", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--resolutions", type=str, default="14x14,16x16,32x32,64x64,128x128")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--ab-phases", action="store_true", help="Also benchmark Phase 1 when Phase 2 is built")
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
        ab_phases=args.ab_phases,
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

    md_rows_a = [
        [
            r["res"], str(r["L"]), r["method"],
            f"{r['fwd_ms']:.2f}" if r["status"] == "OK" else r["status"],
            f"{r['fwdbwd_ms']:.2f}" if r["status"] == "OK" else r["status"],
            f"{r['tok_s']:,.0f}" if r["status"] == "OK" else "-",
            f"{r['vram_mb']:.1f}" if r["status"] == "OK" else "-",
        ]
        for r in part_a
    ]
    md_text = format_markdown_table(
        ["Grid", "L", "Method", "Fwd (ms)", "Fwd+Bwd (ms)", "Throughput (tok/s)", "Peak VRAM (MB)"],
        md_rows_a,
    )
    print("\n" + md_text)

    if args.save_plot:
        save_benchmark_plot(part_a, part_b, args.save_plot)
    if args.save_md:
        with open(args.save_md, "w") as f:
            f.write(md_text + "\n")
    if args.save_json:
        with open(args.save_json, "w") as f:
            json.dump({"part_a": part_a, "part_b": part_b}, f, indent=2)


if __name__ == "__main__":
    main()
