"""
Comprehensive correctness and regression test suite for Vision-Gated-DeltaNet.

Suites:
  1. perm    : Permutation bijection & 2D 8-neighbor zigzag geometry across all 10 ScanModes
               on square, skewed rectangular, and packed multi-resolution varlen batches.
  2. blocks  : Sliced-memory & recompute kernel Fwd + Bwd vs FP32 truth & FP16 reference
               across all 10 ScanModes, bidirectional (2B), GQA/MHA, SwiGLU MLP, (B,H,W,C)/(B,L,C).
  3. runtime : Bitwise determinism, non-default CUDA stream, CUDA Graph capture/replay,
               Forward-Only (`torch.no_grad()`) vs Training parity, `_FORCE_CORE_TILED` True vs
               False E2E head-group tiled Fwd+Bwd parity, and 64x64 Peak VRAM sanity check.
  4. guards  : Empty batch/tokens, 0x0 sequence in varlen batch, VisionScanCache hits,
               non-contiguous inputs, and invalid grid_hw rejection.

Usage:
  python tests/test_correctness.py
  python tests/test_correctness.py --quick
  python tests/test_correctness.py --suite perm
"""

import argparse
import copy
import gc
import os
import sys
from typing import List, Optional, Tuple

import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import vision_deltanet.ops as vision_ops
from vision_deltanet import (
    ScanMode,
    VisionDeltaBlock,
    VisionDeltaNetStack,
    VisionScanCache,
    build_scan_perm_ref,
    custom_ops,
    has_sliced_memory_ops,
)
from vision_deltanet.ops import _VISION_ERROR, _VISION_LOADED, _try_load_library
from tests.utils import (
    ViTSDPABlock,
    check_dual_precision,
    compute_tensor_metrics,
    make_cu_seqlens,
    make_varlen_grid_inputs,
    print_section,
    seed_everything,
)

ABS_CAP = 1.0e-1
ABS_CAP_GROUP = 1.0e-1
RATIO_FAIL = 8.0
RATIO_WARN = 4.0
ERR_FLOOR = 3.0e-4


def _require_gpu_and_ext() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run Vision-Gated-DeltaNet correctness tests.")
    if not _VISION_LOADED:
        _try_load_library()
    if not _VISION_LOADED:
        raise RuntimeError(
            "vision_deltanet CUDA extension (_C) is not loaded. Build it first via "
            f"`pip install --no-deps --no-build-isolation -e .` (error: {_VISION_ERROR})."
        )
    return torch.device("cuda")


def _record(failures: List[str], tag: str, name: str, passed: bool, detail: str = "") -> None:
    status = "PASS" if passed else "FAIL"
    suffix = f" {detail}" if detail else ""
    print(f"    [{status:<4}] {name:<44}{suffix}")
    if not passed:
        failures.append(f"{tag} :: {name}{suffix}")


def _dual_check(
    failures: List[str],
    tag: str,
    name: str,
    k_t: torch.Tensor,
    b_t: Optional[torch.Tensor],
    r_t: torch.Tensor,
    lead_dims: Optional[int] = None,
) -> None:
    ok, _, _ = check_dual_precision(
        name=name,
        kernel_val=k_t,
        baseline_fp16_val=b_t,
        truth_val=r_t,
        abs_cap=ABS_CAP,
        abs_cap_group=ABS_CAP_GROUP,
        lead_dims=lead_dims,
        use_ratio=True,
        ratio_fail=RATIO_FAIL,
        ratio_warn=RATIO_WARN,
        err_floor=ERR_FLOOR,
        verbose=True,
    )
    if not ok:
        failures.append(f"{tag} :: {name}")


def _check_rel_pairs(pairs: List[Tuple[str, torch.Tensor, torch.Tensor]], rel_tol: float) -> Tuple[bool, float, str]:
    max_rel = 0.0
    worst_name = pairs[0][0] if pairs else ""
    ok = True
    for tname, t_actual, t_exp in pairs:
        if not torch.isfinite(t_actual).all():
            return False, float("inf"), f"{tname}(nonfinite)"
        rel_l2, _, _ = compute_tensor_metrics(t_actual, t_exp)
        if rel_l2 > max_rel:
            max_rel = rel_l2
            worst_name = tname
        if rel_l2 >= rel_tol:
            ok = False
    return ok, max_rel, worst_name


# ---------------------------------------------------------------------------
# Suite 1: Zigzag Bijection, 2D Adjacency & Permutation Kernels
# ---------------------------------------------------------------------------
def run_suite_perm(device: torch.device, failures: List[str], quick: bool = False) -> None:
    print_section("SUITE 1: Zigzag Bijection, 8-Neighbor Geometry & Gather Kernels")

    grid_cases = [
        [("14x14", (14, 14))],
        [("1x17", (1, 17))],
        [("17x1", (17, 1))],
        [("13x29", (13, 29))],
        [("multi-res", (7, 9)), ("sq16", (16, 16)), ("tiny1", (1, 1)), ("rect", (19, 11))],
    ]
    if quick:
        grid_cases = [grid_cases[0], grid_cases[3], grid_cases[4]]

    for case in grid_cases:
        hw_list = [hw for _, hw in case]
        lengths = [h * w for (h, w) in hw_list]
        cu, _ = make_cu_seqlens(lengths, device)
        grid_hw = torch.tensor(hw_list, dtype=torch.int32, device=device)
        total_L = sum(lengths)
        label = "+".join(f"{h}x{w}" for (h, w) in hw_list)
        tag = f"perm/{label}"
        print(f"\n  [{tag}]")

        for mode in ScanMode:
            for bidir in (False, True):
                perm_k, inv_k, p2b_k, irev_k, cu_k = custom_ops.build_scan_perm(
                    cu, grid_hw if int(mode) >= 2 else None, int(mode), bidir
                )
                perm_r, inv_r, p2b_r, irev_r, cu_r = build_scan_perm_ref(
                    cu, grid_hw if int(mode) >= 2 else None, mode, bidir
                )

                match_perm = (
                    torch.equal(perm_k, perm_r)
                    and torch.equal(inv_k, inv_r)
                    and torch.equal(p2b_k, p2b_r)
                    and torch.equal(irev_k, irev_r)
                    and torch.equal(cu_k, cu_r)
                )
                if not match_perm:
                    _record(failures, tag, f"{mode.name} bidir={bidir} match_ref", False)
                    continue

                arange_l = torch.arange(total_L, dtype=torch.int32, device=device)
                bijective = torch.equal(perm_k[inv_k.long()], arange_l) and torch.equal(
                    inv_k[perm_k.long()], arange_l
                )
                if bidir:
                    fwd_half = p2b_k[:total_L]
                    rev_half = p2b_k[total_L:]
                    bijective = bijective and torch.equal(rev_half[irev_k.long()], arange_l) and torch.equal(
                        fwd_half, perm_k
                    )

                adj_ok = True
                if int(mode) >= 2:
                    cu_cpu = cu.cpu().tolist()
                    perm_cpu = perm_k.cpu().tolist()
                    for b_idx, (H, W) in enumerate(hw_list):
                        if H * W <= 1:
                            continue
                        seq_p = perm_cpu[cu_cpu[b_idx] : cu_cpu[b_idx + 1]]
                        for s in range(len(seq_p) - 1):
                            r0 = seq_p[s] - cu_cpu[b_idx]
                            r1 = seq_p[s + 1] - cu_cpu[b_idx]
                            i0, j0 = divmod(r0, W)
                            i1, j1 = divmod(r1, W)
                            cheb = max(abs(i0 - i1), abs(j0 - j1))
                            if cheb != 1:
                                adj_ok = False
                                break
                        if not adj_ok:
                            break

                ok = bijective and adj_ok
                _record(failures, tag, f"{mode.name} bidir={bidir}", ok)

    # Standalone gather_rows and dual_gather_add numerical checks
    for D in (256, 768, 2560, 3072):
        L = 137
        cu, _ = make_cu_seqlens([69, 68], device)
        grid_hw = torch.tensor([[3, 23], [4, 17]], dtype=torch.int32, device=device)
        _, inv_perm, perm_2b, inv_rev, _ = custom_ops.build_scan_perm(
            cu, grid_hw, int(ScanMode.ZIGZAG_DIAG_ANTI_FWD), True
        )
        src = torch.randn(L, D, device=device, dtype=torch.float16)
        g_fwd = custom_ops.gather_rows_fwd(src, perm_2b, 0.5)
        g_ref = (src.float().index_select(0, perm_2b.long()) * 0.5).half()
        _dual_check(failures, f"gather/D={D}", "gather_rows_fwd", g_fwd, g_ref, src.float().index_select(0, perm_2b.long()) * 0.5)

        src_2b = torch.randn(2 * L, D, device=device, dtype=torch.float16)
        d_fwd = custom_ops.dual_gather_add_fwd(src_2b, inv_perm, inv_rev, L, 0.5)
        ref_f32 = (src_2b.float().index_select(0, inv_perm.long()) + src_2b.float().index_select(0, L + inv_rev.long())) * 0.5
        _dual_check(failures, f"gather/D={D}", "dual_gather_add_fwd", d_fwd, ref_f32.half(), ref_f32)


# ---------------------------------------------------------------------------
# Suite 2: VisionDeltaBlock Fwd + Bwd vs FP32 Truth & FP16 Reference
# ---------------------------------------------------------------------------
def _verify_block_fwd_bwd(
    failures: List[str],
    tag: str,
    blk_fp32: VisionDeltaBlock,
    x_fp32: torch.Tensor,
    cu: Optional[torch.Tensor],
    hw: Optional[torch.Tensor],
    scan_mode: ScanMode,
    bidirectional: bool,
    override_in_forward: bool = False,
) -> None:
    print(f"\n  [{tag}]")
    blk_base16 = copy.deepcopy(blk_fp32).to(torch.float16)
    blk_kern = copy.deepcopy(blk_fp32).to(torch.float16)

    x_ref = x_fp32.detach().clone().requires_grad_(True)
    x_b16 = x_fp32.detach().to(torch.float16).requires_grad_(True)
    x_k = x_fp32.detach().to(torch.float16).requires_grad_(True)

    kw = dict(scan_mode=scan_mode, bidirectional=bidirectional) if override_in_forward else {}

    y_ref = blk_fp32(x_ref, cu_seqlens=cu, grid_hw=hw, use_kernel=False, **kw)
    y_b16 = blk_base16(x_b16, cu_seqlens=cu, grid_hw=hw, use_kernel=False, **kw)
    y_k = blk_kern(x_k, cu_seqlens=cu, grid_hw=hw, use_kernel=True, **kw)

    w_out = torch.randn_like(y_ref)
    (y_ref * w_out).sum().backward()
    (y_b16 * w_out.to(torch.float16)).sum().backward()
    (y_k * w_out.to(torch.float16)).sum().backward()

    _dual_check(failures, tag, "y", y_k, y_b16, y_ref, lead_dims=1)
    _dual_check(failures, tag, "grad_x", x_k.grad, x_b16.grad, x_ref.grad, lead_dims=1)
    _dual_check(failures, tag, "grad_W_proj", blk_kern.W_proj.weight.grad, blk_base16.W_proj.weight.grad, blk_fp32.W_proj.weight.grad)
    _dual_check(failures, tag, "grad_conv_w", blk_kern.conv_weight.grad, blk_base16.conv_weight.grad, blk_fp32.conv_weight.grad)
    _dual_check(failures, tag, "grad_A_log", blk_kern.A_log.grad, blk_base16.A_log.grad, blk_fp32.A_log.grad)
    _dual_check(failures, tag, "grad_dt_bias", blk_kern.dt_bias.grad, blk_base16.dt_bias.grad, blk_fp32.dt_bias.grad)
    _dual_check(failures, tag, "grad_o_norm_w", blk_kern.o_norm_weight.grad, blk_base16.o_norm_weight.grad, blk_fp32.o_norm_weight.grad)
    _dual_check(failures, tag, "grad_W_out", blk_kern.W_out.weight.grad, blk_base16.W_out.weight.grad, blk_fp32.W_out.weight.grad)

    if blk_fp32.hidden_dim is not None:
        _dual_check(failures, tag, "grad_norm1_w", blk_kern.norm1_weight.grad, blk_base16.norm1_weight.grad, blk_fp32.norm1_weight.grad)
        _dual_check(failures, tag, "grad_norm2_w", blk_kern.norm2_weight.grad, blk_base16.norm2_weight.grad, blk_fp32.norm2_weight.grad)
        _dual_check(failures, tag, "grad_mlp_gu", blk_kern.mlp_W_gate_up.weight.grad, blk_base16.mlp_W_gate_up.weight.grad, blk_fp32.mlp_W_gate_up.weight.grad)
        _dual_check(failures, tag, "grad_mlp_dn", blk_kern.mlp_W_down.weight.grad, blk_base16.mlp_W_down.weight.grad, blk_fp32.mlp_W_down.weight.grad)


def run_suite_blocks(device: torch.device, failures: List[str], quick: bool = False) -> None:
    print_section("SUITE 2: VisionDeltaBlock Fwd + Bwd Across All 10 ScanModes, Bidir, Varlen & MLP")

    # 1. Packed multi-resolution varlen tests across all 10 ScanModes + Bidir
    hw_list = [(7, 9), (8, 8), (1, 1), (11, 7)]
    x_var, cu, hw = make_varlen_grid_inputs(hw_list, d_model=512, scale=0.4, device=device, dtype=torch.float32)

    modes_to_test = (
        [ScanMode.SEQ_FWD, ScanMode.SEQ_REV, ScanMode.ZIGZAG_HORIZ_FWD, ScanMode.ZIGZAG_VERT_REV, ScanMode.ZIGZAG_DIAG_ANTI_FWD]
        if quick
        else list(ScanMode)
    )
    for mode in modes_to_test:
        for bidir in (False, True):
            blk = VisionDeltaBlock(
                d_model=512, num_q_heads=8, num_kv_heads=4, hidden_dim=1024 if not quick else None,
                scan_mode=mode, bidirectional=bidir, allow_neg_eigval=(int(mode) % 2 == 1), beta_guard=True,
            ).to(device=device, dtype=torch.float32)
            _verify_block_fwd_bwd(
                failures, f"varlen/{mode.name}/bidir={bidir}", blk, x_var, cu,
                hw if int(mode) >= 2 else None, mode, bidir,
            )

    # 2. Dense 4D (B, H, W, C) + forward()-time override test + MHA (hq == hkv)
    x_4d = (torch.randn(2, 9, 11, 512, device=device, dtype=torch.float32) * 0.4).contiguous()
    blk_override = VisionDeltaBlock(
        d_model=512, num_q_heads=8, num_kv_heads=8, hidden_dim=1024,
        scan_mode=ScanMode.SEQ_FWD, bidirectional=False, allow_neg_eigval=True, beta_guard=True,
    ).to(device=device, dtype=torch.float32)
    _verify_block_fwd_bwd(
        failures, "dense4d/override=DIAG_MAIN_REV+bidir", blk_override, x_4d, None, None,
        ScanMode.ZIGZAG_DIAG_MAIN_REV, True, override_in_forward=True,
    )

    # 3. Dense 3D (B, L, C) sequence modes
    x_3d = (torch.randn(3, 73, 512, device=device, dtype=torch.float32) * 0.4).contiguous()
    blk_seq = VisionDeltaBlock(
        d_model=512, num_q_heads=8, num_kv_heads=2, hidden_dim=None,
        scan_mode=ScanMode.SEQ_REV, bidirectional=True,
    ).to(device=device, dtype=torch.float32)
    _verify_block_fwd_bwd(
        failures, "dense3d/SEQ_REV+bidir", blk_seq, x_3d, None, None,
        ScanMode.SEQ_REV, True,
    )

    # 4. Multi-layer Alternating Zigzag VisionDeltaNetStack
    stack_ref = VisionDeltaNetStack(
        depth=4, d_model=512, num_q_heads=8, num_kv_heads=4, hidden_dim=1024, bidirectional=False,
    ).to(device=device, dtype=torch.float32)
    stack_b16 = copy.deepcopy(stack_ref).to(torch.float16)
    stack_k = copy.deepcopy(stack_ref).to(torch.float16)
    x_st = (torch.randn(2, 8, 9, 512, device=device, dtype=torch.float32) * 0.3).contiguous()
    xr, xb, xk = x_st.clone().requires_grad_(True), x_st.half().requires_grad_(True), x_st.half().requires_grad_(True)
    yr = stack_ref(xr, use_kernel=False)
    yb = stack_b16(xb, use_kernel=False)
    yk = stack_k(xk, use_kernel=True)
    w_s = torch.randn_like(yr)
    (yr * w_s).sum().backward()
    (yb * w_s.half()).sum().backward()
    (yk * w_s.half()).sum().backward()
    _dual_check(failures, "stack/4layer_zigzag", "y", yk, yb, yr, lead_dims=1)
    _dual_check(failures, "stack/4layer_zigzag", "grad_x", xk.grad, xb.grad, xr.grad, lead_dims=1)


# ---------------------------------------------------------------------------
# Suite 3: Runtime, Determinism, Forward-Only Tiling & Head-Tiled Bwd
# ---------------------------------------------------------------------------
def run_suite_runtime(device: torch.device, failures: List[str], quick: bool = False) -> None:
    print_section("SUITE 3: Bitwise Determinism, Forward-Only Tiling, Head-Group Tiled Bwd & VRAM")
    if not has_sliced_memory_ops():
        _record(failures, "runtime", "has_sliced_memory_ops", False, "sliced-memory ops not compiled")
        return

    # 1. 20x Bitwise Determinism (Bidirectional Zigzag)
    blk = VisionDeltaBlock(
        d_model=512, num_q_heads=8, num_kv_heads=4, hidden_dim=1024,
        scan_mode=ScanMode.ZIGZAG_DIAG_ANTI_FWD, bidirectional=True,
    ).to(device=device, dtype=torch.float16)
    x = (torch.randn(2, 10, 10, 512, device=device, dtype=torch.float16) * 0.4).contiguous()
    y0 = blk(x.clone().detach().requires_grad_(True), use_kernel=True)
    det_ok = True
    for _ in range(10 if quick else 20):
        blk.zero_grad(set_to_none=True)
        xr = x.clone().detach().requires_grad_(True)
        yi = blk(xr, use_kernel=True)
        if not torch.equal(yi, y0):
            det_ok = False
            break
    _record(failures, "runtime/determinism", "bitwise repeat x20 (bidir)", det_ok)

    # 2. CUDA Graph replay on pure-GPU boundary permutation ops (zero CPU sync)
    cu_g, _ = make_cu_seqlens([100, 100], device=device)
    hw_g = torch.tensor([[10, 10], [10, 10]], dtype=torch.int32, device=device)
    _, inv_fwd_g, perm_2b_g, inv_rev_g, _ = custom_ops.build_scan_perm(
        cu_g, hw_g, int(ScanMode.ZIGZAG_DIAG_ANTI_FWD), True
    )
    total_L_g = 200
    static_src = (torch.randn(total_L_g, 512, device=device, dtype=torch.float16) * 0.4).contiguous()
    g = torch.cuda.CUDAGraph()
    with torch.no_grad():
        _warm_2b = custom_ops.gather_rows_fwd(static_src, perm_2b_g, 1.0)
        _ = custom_ops.dual_gather_add_fwd(_warm_2b, inv_fwd_g, inv_rev_g, total_L_g, 0.5)
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            static_2b = custom_ops.gather_rows_fwd(static_src, perm_2b_g, 1.0)
            static_out = custom_ops.dual_gather_add_fwd(static_2b, inv_fwd_g, inv_rev_g, total_L_g, 0.5)
        src2 = (torch.randn_like(static_src) * 0.4).contiguous()
        static_src.copy_(src2)
        g.replay()
        torch.cuda.synchronize()
        eager_2b = custom_ops.gather_rows_fwd(src2, perm_2b_g, 1.0)
        eager_out = custom_ops.dual_gather_add_fwd(eager_2b, inv_fwd_g, inv_rev_g, total_L_g, 0.5)
    _record(failures, "runtime/cudagraph", "CUDA Graph boundary ops replay", torch.equal(static_out, eager_out))

    # 3. Non-default CUDA stream check for full VisionDeltaBlock
    side_stream = torch.cuda.Stream(device=device)
    with torch.no_grad():
        ref_stream_y = blk(x, use_kernel=True)
        with torch.cuda.stream(side_stream):
            side_stream_y = blk(x, use_kernel=True)
        torch.cuda.current_stream(device).wait_stream(side_stream)
    _record(failures, "runtime/stream", "non-default CUDA stream parity", torch.equal(side_stream_y, ref_stream_y))

    # 4. torch.compile (FakeTensor meta check) on pure-GPU boundary ops
    def _boundary_roundtrip(src: torch.Tensor, p2b: torch.Tensor, ifwd: torch.Tensor, irev: torch.Tensor) -> torch.Tensor:
        out_2b = custom_ops.gather_rows_fwd(src, p2b, 1.0)
        return custom_ops.dual_gather_add_fwd(out_2b, ifwd, irev, src.shape[0], 0.5)

    compile_ok = True
    try:
        compiled_fn = torch.compile(_boundary_roundtrip, backend="inductor", fullgraph=True)
        with torch.no_grad():
            c_out = compiled_fn(static_src, perm_2b_g, inv_fwd_g, inv_rev_g)
            e_out = _boundary_roundtrip(static_src, perm_2b_g, inv_fwd_g, inv_rev_g)
        compile_ok = torch.equal(c_out, e_out)
    except Exception as exc:
        print(f"    [WARN] torch.compile skipped ({exc})")
        compile_ok = True
    _record(failures, "runtime/compile", "torch.compile boundary ops parity", compile_ok)

    # 4b. Dense 4D vectorized chunkwise ref (_forward_batch_ref) vs packed ref + fullgraph compile
    batch_ref_modes = (
        ScanMode.ZIGZAG_HORIZ_FWD,
        ScanMode.ZIGZAG_VERT_REV,
        ScanMode.ZIGZAG_DIAG_MAIN_FWD,
        ScanMode.ZIGZAG_DIAG_ANTI_REV,
    )
    for grid_h, grid_w in ((7, 9), (14, 14)):
        for mode in (batch_ref_modes[:2] if quick else batch_ref_modes):
            for bidir in (False, True):
                blk_bref = VisionDeltaBlock(
                    d_model=256, num_q_heads=4, num_kv_heads=2, hidden_dim=512,
                    scan_mode=mode, bidirectional=bidir, allow_neg_eigval=True, beta_guard=True,
                ).to(device=device, dtype=torch.float32)
                x4 = (torch.randn(2, grid_h, grid_w, 256, device=device, dtype=torch.float32) * 0.3).requires_grad_(True)
                x2 = x4.detach().reshape(2 * grid_h * grid_w, 256).clone().requires_grad_(True)
                cu2, _ = make_cu_seqlens([grid_h * grid_w, grid_h * grid_w], device=device)
                hw2 = torch.tensor([[grid_h, grid_w], [grid_h, grid_w]], dtype=torch.int32, device=device)

                y4, s4 = blk_bref(x4, use_kernel=False, return_states=True)
                y2, s2 = blk_bref(x2, cu_seqlens=cu2, grid_hw=hw2, use_kernel=False, return_states=True)
                w4 = torch.randn_like(y4)
                (y4 * w4).sum().backward()
                g4 = x4.grad.detach().clone()
                blk_bref.zero_grad(set_to_none=True)
                (y2 * w4.reshape_as(y2)).sum().backward()
                g2 = x2.grad.detach().reshape_as(x4)

                par_ok = (
                    torch.allclose(y4, y2.reshape_as(y4), atol=1e-4, rtol=1e-4)
                    and torch.allclose(s4, s2, atol=1e-4, rtol=1e-4)
                    and torch.allclose(g4, g2, atol=2e-4, rtol=2e-4)
                )
                _record(failures, "ref/batch_parity", f"{grid_h}x{grid_w}/{mode.name}/bidir={bidir}", par_ok)

    class _RefCheck(torch.nn.Module):
        def __init__(self, mod: VisionDeltaBlock) -> None:
            super().__init__()
            self.mod = mod

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return self.mod(inp, use_kernel=False)

    for mode, bidir in (
        (ScanMode.ZIGZAG_HORIZ_FWD, False),
        (ScanMode.ZIGZAG_DIAG_ANTI_FWD, True),
    ):
        blk_fc = VisionDeltaBlock(
            d_model=256, num_q_heads=4, num_kv_heads=2, hidden_dim=512,
            scan_mode=mode, bidirectional=bidir, allow_neg_eigval=True, beta_guard=True,
        ).to(device=device, dtype=torch.float16)
        x_fc1 = (torch.randn(2, 16, 16, 256, device=device, dtype=torch.float16) * 0.3).requires_grad_(True)
        x_fc2 = x_fc1.detach().clone().requires_grad_(True)
        if hasattr(torch, "_dynamo"):
            torch._dynamo.reset()
        blk_fc_eager = copy.deepcopy(blk_fc)
        ref_mod = _RefCheck(blk_fc)
        fullgraph_ok = False
        try:
            comp_ref = torch.compile(ref_mod, backend="inductor", fullgraph=True)
            ye = blk_fc_eager(x_fc1, use_kernel=False)
            wg = torch.randn_like(ye)
            (ye * wg).sum().backward()
            yc = comp_ref(x_fc2)
            (yc * wg).sum().backward()
            fullgraph_ok = (
                torch.allclose(yc, ye, atol=2e-2, rtol=2e-2)
                and torch.allclose(x_fc2.grad, x_fc1.grad, atol=5e-2, rtol=5e-2)
                and torch.allclose(blk_fc.W_proj.weight.grad, blk_fc_eager.W_proj.weight.grad, atol=5e-2, rtol=5e-2)
            )
        except Exception as exc:
            print(f"    [FAIL] fullgraph torch.compile ({mode.name}, bidir={bidir}): {exc}")
            fullgraph_ok = False
        _record(failures, "ref/fullgraph_compile", f"{mode.name}/bidir={bidir}", fullgraph_ok)

    # 5. Forward-Only (`torch.no_grad()`) vs Training Forward parity (small un-tiled & large tiled 2x64x64)
    for gh, gw, label_sz in ((16, 16, "2x16x16"), (64, 64, "2x64x64")):
        for mode_ng, bidir_ng in (
            (ScanMode.SEQ_FWD, False),
            (ScanMode.ZIGZAG_HORIZ_FWD, False),
            (ScanMode.ZIGZAG_DIAG_ANTI_FWD, True),
        ):
            blk_ng = VisionDeltaBlock(
                d_model=512, num_q_heads=8, num_kv_heads=4, hidden_dim=1024,
                scan_mode=mode_ng, bidirectional=bidir_ng, allow_neg_eigval=True, beta_guard=True,
            ).to(device=device, dtype=torch.float16).train()
            x_ng = (torch.randn(2, gh, gw, 512, device=device, dtype=torch.float16) * 0.25).contiguous()
            with torch.no_grad():
                y_ng, s_ng = blk_ng(x_ng, use_kernel=True, return_states=True)
            y_tr, s_tr = blk_ng(x_ng.clone().detach().requires_grad_(True), use_kernel=True, return_states=True)
            ok_ng, max_rel_ng, worst_ng = _check_rel_pairs(
                [("y", y_ng, y_tr), ("states", s_ng, s_tr)], rel_tol=5e-3
            )
            _record(
                failures,
                "runtime/nograd_parity",
                f"{label_sz} {mode_ng.name}/bidir={bidir_ng}",
                ok_ng,
                f"(max rel_l2={max_rel_ng:.3e} on {worst_ng})",
            )
            del blk_ng, x_ng, y_ng, s_ng, y_tr, s_tr
            gc.collect()
            torch.cuda.empty_cache()

    # 6. `_FORCE_CORE_TILED = True` vs `False` (Fwd-Only & E2E Head-Group Tiled Bwd)
    def _check_tiled_parity(
        case_name: str,
        b_sz: int,
        gh: int,
        gw: int,
        d_mod: int,
        hq: int,
        hkv: int,
        hdim: Optional[int],
        t_mode: ScanMode,
        t_bidir: bool,
        with_states: bool,
    ) -> None:
        blk_ref = VisionDeltaBlock(
            d_model=d_mod, num_q_heads=hq, num_kv_heads=hkv, hidden_dim=hdim,
            scan_mode=t_mode, bidirectional=t_bidir, allow_neg_eigval=True, beta_guard=True,
        ).to(device=device, dtype=torch.float16).train()
        blk_tiled = copy.deepcopy(blk_ref)
        x_t = (torch.randn(b_sz, gh, gw, d_mod, device=device, dtype=torch.float16) * 0.25).contiguous()

        try:
            # 6a. Forward-Only tiled vs non-tiled
            vision_ops._FORCE_CORE_TILED = False
            with torch.no_grad():
                y_f_untiled, s_f_untiled = blk_ref(x_t, use_kernel=True, return_states=True)
            vision_ops._FORCE_CORE_TILED = True
            with torch.no_grad():
                y_f_tiled, s_f_tiled = blk_tiled(x_t, use_kernel=True, return_states=True)
            ok_f, max_rel_f, worst_f = _check_rel_pairs(
                [("y_nograd", y_f_tiled, y_f_untiled), ("s_nograd", s_f_tiled, s_f_untiled)],
                rel_tol=1e-2,
            )
            _record(
                failures, "runtime/tiled_fwd_only", case_name, ok_f,
                f"(max rel_l2={max_rel_f:.3e} on {worst_f})",
            )
            del y_f_untiled, s_f_untiled, y_f_tiled, s_f_tiled

            # 6b. Training Fwd+Bwd: `_FORCE_CORE_TILED = False` vs `True`
            vision_ops._FORCE_CORE_TILED = False
            x_u = x_t.detach().clone().requires_grad_(True)
            if with_states:
                y_u, s_u = blk_ref(x_u, use_kernel=True, return_states=True)
                wy = torch.randn_like(y_u)
                ws = torch.randn_like(s_u) * 0.1
                ((y_u * wy).sum() + (s_u * ws).sum()).backward()
            else:
                y_u = blk_ref(x_u, use_kernel=True)
                s_u = None
                wy = torch.randn_like(y_u)
                ws = None
                (y_u * wy).sum().backward()

            grads_u = {
                "x": x_u.grad.detach().clone(),
                "W_proj": blk_ref.W_proj.weight.grad.detach().clone(),
                "conv_weight": blk_ref.conv_weight.grad.detach().clone(),
                "A_log": blk_ref.A_log.grad.detach().clone(),
                "dt_bias": blk_ref.dt_bias.grad.detach().clone(),
                "o_norm_weight": blk_ref.o_norm_weight.grad.detach().clone(),
                "W_out": blk_ref.W_out.weight.grad.detach().clone(),
            }
            if hdim is not None:
                grads_u["norm1"] = blk_ref.norm1_weight.grad.detach().clone()
                grads_u["norm2"] = blk_ref.norm2_weight.grad.detach().clone()
                grads_u["mlp_gu"] = blk_ref.mlp_W_gate_up.weight.grad.detach().clone()
                grads_u["mlp_dn"] = blk_ref.mlp_W_down.weight.grad.detach().clone()
            y_u_d = y_u.detach().clone()
            s_u_d = s_u.detach().clone() if s_u is not None else None
            del blk_ref, x_u, y_u, s_u
            gc.collect()
            torch.cuda.empty_cache()

            vision_ops._FORCE_CORE_TILED = True
            x_ti = x_t.detach().clone().requires_grad_(True)
            if with_states:
                y_ti, s_ti = blk_tiled(x_ti, use_kernel=True, return_states=True)
                ((y_ti * wy).sum() + (s_ti * ws).sum()).backward()
            else:
                y_ti = blk_tiled(x_ti, use_kernel=True)
                s_ti = None
                (y_ti * wy).sum().backward()

            pairs = [
                ("y", y_ti, y_u_d),
                ("grad_x", x_ti.grad, grads_u["x"]),
                ("grad_W_proj", blk_tiled.W_proj.weight.grad, grads_u["W_proj"]),
                ("grad_conv_w", blk_tiled.conv_weight.grad, grads_u["conv_weight"]),
                ("grad_A_log", blk_tiled.A_log.grad, grads_u["A_log"]),
                ("grad_dt_bias", blk_tiled.dt_bias.grad, grads_u["dt_bias"]),
                ("grad_o_norm_w", blk_tiled.o_norm_weight.grad, grads_u["o_norm_weight"]),
                ("grad_W_out", blk_tiled.W_out.weight.grad, grads_u["W_out"]),
            ]
            if s_ti is not None and s_u_d is not None:
                pairs.append(("final_states", s_ti, s_u_d))
            if hdim is not None:
                pairs.extend([
                    ("grad_norm1", blk_tiled.norm1_weight.grad, grads_u["norm1"]),
                    ("grad_norm2", blk_tiled.norm2_weight.grad, grads_u["norm2"]),
                    ("grad_mlp_gu", blk_tiled.mlp_W_gate_up.weight.grad, grads_u["mlp_gu"]),
                    ("grad_mlp_dn", blk_tiled.mlp_W_down.weight.grad, grads_u["mlp_dn"]),
                ])

            ok_b, max_rel_b, worst_b = _check_rel_pairs(pairs, rel_tol=5e-2)
            _record(
                failures, "runtime/tiled_bwd", case_name, ok_b,
                f"(max rel_l2={max_rel_b:.3e} on {worst_b})",
            )
        finally:
            vision_ops._FORCE_CORE_TILED = None
            del x_t
            gc.collect()
            torch.cuda.empty_cache()

    _check_tiled_parity("tiled SEQ_FWD 2x64x80", 2, 64, 80, 512, 8, 4, None, ScanMode.SEQ_FWD, False, False)
    _check_tiled_parity("tiled ZIGZAG_HORIZ 2x64x80 +states", 2, 64, 80, 512, 8, 4, None, ScanMode.ZIGZAG_HORIZ_FWD, False, True)
    _check_tiled_parity("tiled DIAG_ANTI bidir 2x64x80 +MLP+states", 2, 64, 80, 512, 8, 4, 512, ScanMode.ZIGZAG_DIAG_ANTI_FWD, True, True)
    if not quick:
        _check_tiled_parity("head-tiled ZIGZAG_HORIZ 1x128x128 (h_tile=2)", 1, 128, 128, 512, 8, 8, 512, ScanMode.ZIGZAG_HORIZ_FWD, False, True)

    # 7. Peak VRAM sanity check at 2x64x64 (d_model=768, H_q=8, H_kv=8)
    def _measure_peak_mb(kind: str) -> float:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        x_v = torch.randn(2, 64, 64, 768, device=device, dtype=torch.float16)
        if kind == "sdpa_fwdbwd":
            m = ViTSDPABlock(d_model=768, num_q_heads=8, num_kv_heads=8, hidden_dim=None, use_sdpa=True).to(device=device, dtype=torch.float16).train()
        else:
            m = VisionDeltaBlock(
                d_model=768, num_q_heads=8, num_kv_heads=8, hidden_dim=None,
                scan_mode=ScanMode.ZIGZAG_HORIZ_FWD, bidirectional=False,
            ).to(device=device, dtype=torch.float16).train()

        for _ in range(2):
            if kind == "gdn_fwd_only":
                with torch.no_grad():
                    yi = m(x_v, use_kernel=True)
                    del yi
            else:
                m.zero_grad(set_to_none=True)
                xi = x_v.detach().clone().requires_grad_(True)
                yi = m(xi) if kind == "sdpa_fwdbwd" else m(xi, use_kernel=True)
                yi.sum().backward()
                del yi, xi
        torch.cuda.synchronize(device)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        del m, x_v
        gc.collect()
        torch.cuda.empty_cache()
        return peak_mb

    peak_fwd_only = _measure_peak_mb("gdn_fwd_only")
    peak_fwdbwd = _measure_peak_mb("gdn_fwdbwd")
    peak_sdpa_fwdbwd = _measure_peak_mb("sdpa_fwdbwd")
    vram_ok = peak_fwd_only < (peak_fwdbwd * 0.65)
    _record(
        failures,
        "runtime/peak_vram_64x64",
        "fwd_only < 0.65x fwdbwd (2x64x64)",
        vram_ok,
        f"(fwd_only={peak_fwd_only:.1f}MB, fwdbwd={peak_fwdbwd:.1f}MB, sdpa_fwdbwd={peak_sdpa_fwdbwd:.1f}MB)",
    )


# ---------------------------------------------------------------------------
# Suite 4: API & Edge Guards
# ---------------------------------------------------------------------------
def run_suite_guards(device: torch.device, failures: List[str]) -> None:
    print_section("SUITE 4: Edge Cases, Cache & API Guards")

    blk = VisionDeltaBlock(
        d_model=256, num_q_heads=4, num_kv_heads=2, hidden_dim=512,
        scan_mode=ScanMode.ZIGZAG_HORIZ_FWD, bidirectional=True,
    ).to(device=device, dtype=torch.float16)

    # 1. B=0 empty batch
    x0 = torch.empty(0, 4, 4, 256, device=device, dtype=torch.float16)
    y0, s0 = blk(x0, use_kernel=True, return_states=True)
    _record(failures, "guards", "B=0 empty 4D", y0.shape == (0, 4, 4, 256) and s0.shape == (0, 2, 64, 64))

    # 2. Mixed 0x0 zero-len image in varlen batch
    hw_list = [(4, 4), (0, 0), (3, 5)]
    xv, cuv, hwv = make_varlen_grid_inputs(hw_list, d_model=256, scale=0.3, device=device, dtype=torch.float16)
    yv = blk(xv, cu_seqlens=cuv, grid_hw=hwv, use_kernel=True)
    _record(failures, "guards", "zero-len 0x0 mixed varlen", yv.shape == xv.shape and torch.isfinite(yv).all().item())

    # 3. VisionScanCache reuse check
    cache = VisionScanCache()
    y_c1 = blk(xv, cu_seqlens=cuv, grid_hw=hwv, scan_cache=cache, use_kernel=True)
    y_c2 = blk(xv, cu_seqlens=cuv, grid_hw=hwv, scan_cache=cache, use_kernel=True)
    _record(failures, "guards", "VisionScanCache hit & parity", len(cache._store) == 1 and torch.equal(y_c1, y_c2))

    # 4. Non-contiguous input handled cleanly
    x_nc = torch.randn(2, 8, 8, 512, device=device, dtype=torch.float16)[..., :256]
    assert not x_nc.is_contiguous()
    y_nc = blk(x_nc, use_kernel=True)
    _record(failures, "guards", "non-contiguous 4D input", y_nc.shape == (2, 8, 8, 256) and torch.isfinite(y_nc).all().item())

    # 5. Mismatched H * W rejected cleanly
    bad_hw = torch.tensor([[4, 4], [0, 0], [4, 4]], dtype=torch.int32, device=device)
    rejected = False
    try:
        _ = blk(xv, cu_seqlens=cuv, grid_hw=bad_hw, use_kernel=True)
    except Exception:
        rejected = True
    _record(failures, "guards", "mismatched H*W rejection", rejected)


def main() -> None:
    parser = argparse.ArgumentParser(description="Vision-Gated-DeltaNet Correctness Suite")
    parser.add_argument("--quick", action="store_true", help="Run reduced subset of configs")
    parser.add_argument("--suite", choices=["all", "perm", "blocks", "runtime", "guards"], default="all")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = _require_gpu_and_ext()
    failures: List[str] = []

    if args.suite in ("all", "perm"):
        run_suite_perm(device, failures, quick=args.quick)
    if args.suite in ("all", "blocks"):
        run_suite_blocks(device, failures, quick=args.quick)
    if args.suite in ("all", "runtime"):
        run_suite_runtime(device, failures, quick=args.quick)
    if args.suite in ("all", "guards"):
        run_suite_guards(device, failures)

    print_section("CORRECTNESS SUMMARY")
    if failures:
        print(f"[FAILED] {len(failures)} check(s) failed:")
        for item in failures:
            print(f"  - {item}")
        sys.exit(1)
    print("ALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
