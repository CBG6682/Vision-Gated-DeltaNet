import math
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from vision_deltanet.ops import apply_vision_deltablock
from vision_deltanet.scan import (
    DEFAULT_VISION_SCAN_SCHEDULE,
    ScanMode,
    VisionScanCache,
    build_dense_scan_perm_torch,
    build_scan_perm_ref,
    parse_scan_mode,
)

_RCP_LN2 = 1.4426950408889634
_GUARD_MARGIN = 1.0 / 32.0
_GUARD_QUANT_TOL_MULT = 4.0
_FP16_EPS = 9.765625e-4

DEFAULT_BIDIR_AXIS_SCHEDULE = (
    ScanMode.ZIGZAG_HORIZ_FWD,
    ScanMode.ZIGZAG_VERT_FWD,
    ScanMode.ZIGZAG_DIAG_MAIN_FWD,
    ScanMode.ZIGZAG_DIAG_ANTI_FWD,
)


def _rmsnorm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Reference RMSNorm matching CUDA FP32 variance accumulation and target dtype output."""
    x32 = x.float()
    rstd = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x32 * rstd).to(weight.dtype) * weight


def _beta_guard_project_ref(k: torch.Tensor, b: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Conditional key-weighted beta-contrast projection with straight-through gradients."""
    k_d = k.detach()
    b_d = b.detach()
    g_d = g.detach()

    g_max = g_d.amax(dim=-1, keepdim=True)
    c2 = torch.exp(-2.0 * g_max)
    k2 = k_d * k_d
    n = k2.sum(dim=-1, keepdim=True)
    a = (b_d * k2).sum(dim=-1, keepdim=True)
    nu = (b_d * b_d * k2).sum(dim=-1, keepdim=True)

    r2 = (n * nu - a * a).clamp(min=0.0)
    r2_crit = ((c2 - 1.0) * (1.0 - (1.0 - a).square() / c2.clamp(min=1e-30))).clamp(min=0.0)
    viol = (n > 1e-20) & (r2 > r2_crit)

    mu = a / n.clamp(min=1e-30)
    eta = torch.sqrt(((1.0 - _GUARD_MARGIN) * r2_crit) / r2.clamp(min=1e-30)).clamp(0.0, 1.0)
    cand = (mu + eta * (b_d - mu)).to(torch.float16).float()

    a_q = (cand * k2).sum(dim=-1, keepdim=True)
    nu_q = (cand * cand * k2).sum(dim=-1, keepdim=True)
    r2_q = (n * nu_q - a_q * a_q).clamp(min=0.0)
    r2_crit_q = ((c2 - 1.0) * (1.0 - (1.0 - a_q).square() / c2.clamp(min=1e-30))).clamp(min=0.0)
    quant_tol = (_GUARD_QUANT_TOL_MULT * _FP16_EPS) * (n * nu_q + a_q * a_q)

    fallback = r2_q > (r2_crit_q + quant_tol)
    mu_q = (a_q / n.clamp(min=1e-30)).to(torch.float16).float().expand_as(b_d)
    projected = torch.where(fallback, mu_q, cand)
    b_eff_val = torch.where(viol, projected, b_d)
    return b + (b_eff_val - b).detach()


class VisionDeltaBlock(nn.Module):
    """
    Vision & Bidirectional Sequence Gated DeltaNet-2 Block.

    Supports:
      - 10 unified ScanModes (1D sequence fwd/rev + 4-axis 2D zigzag fwd/rev)
      - Optional bidirectional 2B shared-weight execution merged before `W_out`
      - Packed varlen `(total_L, d_model)` + `cu_seqlens` + `grid_hw` (multi-res)
      - Dense `(B, H, W, d_model)` vision tensors and `(B, L, d_model)` sequences
      - Optional PreNorm SwiGLU MLP when `hidden_dim is not None`
    """

    def __init__(
        self,
        d_model: int,
        num_q_heads: int,
        num_kv_heads: int,
        d_k: int = 64,
        d_v: int = 64,
        chunk_size: int = 64,
        conv_size: int = 4,
        hidden_dim: Optional[int] = None,
        scan_mode: Union[int, str, ScanMode] = ScanMode.ZIGZAG_HORIZ_FWD,
        bidirectional: bool = False,
        bidir_merge_scale: float = 0.5,
        allow_neg_eigval: bool = False,
        beta_guard: bool = True,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        assert num_q_heads > 0 and num_kv_heads > 0 and num_q_heads % num_kv_heads == 0, (
            f"num_q_heads ({num_q_heads}) must be positive and divisible by num_kv_heads ({num_kv_heads})"
        )

        self.d_model = d_model
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.num_groups = num_q_heads // num_kv_heads
        self.d_k = d_k
        self.d_v = d_v
        self.chunk_size = chunk_size
        self.conv_size = conv_size
        self.hidden_dim = hidden_dim
        self.scan_mode = parse_scan_mode(scan_mode)
        self.bidirectional = bool(bidirectional)
        self.bidir_merge_scale = float(bidir_merge_scale)
        self.allow_neg_eigval = bool(allow_neg_eigval)
        self.beta_guard = bool(beta_guard)
        self.eps = float(eps)
        self.scale = d_k ** -0.5

        self.d_q_total = num_q_heads * d_k
        self.d_k_total = num_kv_heads * d_k
        self.d_v_total = num_kv_heads * d_v
        self.d_qkv_total = self.d_q_total + self.d_k_total + self.d_v_total
        self.d_out_total = num_q_heads * d_v

        self.split_sizes = [
            self.d_q_total,
            self.d_k_total,
            self.d_v_total,
            self.d_k_total,
            self.d_v_total,
            self.d_k_total,
            self.d_out_total,
        ]
        self.total_proj_dim = sum(self.split_sizes)

        self.W_proj = nn.Linear(d_model, self.total_proj_dim, bias=False)
        self.conv_weight = nn.Parameter(torch.empty(conv_size, self.d_qkv_total))
        self.A_log = nn.Parameter(torch.empty(num_kv_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(num_kv_heads, d_k, dtype=torch.float32))
        self.o_norm_weight = nn.Parameter(torch.ones(d_v))
        self.W_out = nn.Linear(self.d_out_total, d_model, bias=False)

        if hidden_dim is not None:
            self.norm1_weight = nn.Parameter(torch.ones(d_model))
            self.norm2_weight = nn.Parameter(torch.ones(d_model))
            self.mlp_W_gate_up = nn.Linear(d_model, 2 * hidden_dim, bias=False)
            self.mlp_W_down = nn.Linear(hidden_dim, d_model, bias=False)
        else:
            self.norm1_weight = None
            self.norm2_weight = None
            self.mlp_W_gate_up = None
            self.mlp_W_down = None

        self.reset_parameters()

    def reset_parameters(self) -> None:
        linear_gain = 2.0 ** -2.5
        nn.init.xavier_uniform_(self.W_proj.weight, gain=linear_gain)
        nn.init.xavier_uniform_(self.W_out.weight, gain=linear_gain)
        nn.init.uniform_(self.conv_weight, -0.5, 0.5)

        with torch.no_grad():
            a_init = torch.empty_like(self.A_log, dtype=torch.float32).uniform_(1e-2, 16.0)
            self.A_log.copy_(torch.log(a_init))

            dt_min, dt_max = 0.001, 0.1
            u = torch.rand_like(self.dt_bias, dtype=torch.float32)
            dt = torch.exp(u * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
            inv_sp = dt + torch.log(-torch.expm1(-dt))
            self.dt_bias.copy_(inv_sp)

            nn.init.ones_(self.o_norm_weight)
            if self.hidden_dim is not None:
                nn.init.xavier_uniform_(self.mlp_W_gate_up.weight, gain=linear_gain)
                nn.init.xavier_uniform_(self.mlp_W_down.weight, gain=linear_gain)
                nn.init.ones_(self.norm1_weight)
                nn.init.ones_(self.norm2_weight)

    def _apply(self, fn):
        super()._apply(fn)
        for name in ("A_log", "dt_bias"):
            p = getattr(self, name, None)
            if isinstance(p, nn.Parameter) and p.dtype in (torch.float16, torch.bfloat16):
                p.data = p.data.float()
                if p.grad is not None and p.grad.dtype in (torch.float16, torch.bfloat16):
                    p.grad = p.grad.float()
        return self

    def _mlp_params(self):
        if self.hidden_dim is None:
            return None, None, None, None
        return (
            self.norm1_weight,
            self.norm2_weight,
            self.mlp_W_gate_up.weight,
            self.mlp_W_down.weight,
        )

    def _normalize_input(
        self,
        x: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor],
        grid_hw: Optional[torch.Tensor],
        mode: ScanMode,
    ):
        """Convert 2D varlen / 3D sequence / 4D (B, H, W, C) inputs to packed 2D + metadata."""
        rank = x.dim()
        device = x.device
        static_key = None

        if rank == 4:
            B, H, W, C = x.shape
            assert C == self.d_model, f"Expected last dim {self.d_model}, got {C}"
            assert cu_seqlens is None and grid_hw is None, (
                "cu_seqlens and grid_hw must be None for 4D (B, H, W, C) input"
            )
            L = H * W
            x_packed = x.reshape(B * L, C).contiguous()
            cu = torch.arange(0, (B + 1) * L, L, device=device, dtype=torch.int32)
            hw = torch.tensor([[H, W]], dtype=torch.int32, device=device).expand(B, 2).contiguous()
            orig_shape = (B, H, W, C)
            static_key = (B, H, W)
        elif rank == 3:
            B, L, C = x.shape
            assert C == self.d_model, f"Expected last dim {self.d_model}, got {C}"
            assert cu_seqlens is None, "cu_seqlens must be None for dense 3D (B, L, C) input"
            if int(mode) >= 2 and grid_hw is None:
                raise ValueError("grid_hw is required for 2D zigzag scan_mode when input is 3D (B, L, C)")
            x_packed = x.reshape(B * L, C).contiguous()
            cu = torch.arange(0, (B + 1) * L, L, device=device, dtype=torch.int32)
            hw = grid_hw
            orig_shape = (B, L, C)
            if grid_hw is None:
                static_key = (B, L)
        elif rank == 2:
            assert cu_seqlens is not None, "cu_seqlens is required for packed 2D (total_L, C) input"
            assert x.shape[1] == self.d_model, f"Expected last dim {self.d_model}, got {x.shape[1]}"
            if int(mode) >= 2:
                assert grid_hw is not None, "grid_hw is required for 2D zigzag scan_mode on packed 2D input"
            x_packed = x if x.is_contiguous() else x.contiguous()
            cu = cu_seqlens
            hw = grid_hw
            orig_shape = None
        else:
            raise ValueError(f"Expected 2D, 3D, or 4D tensor, got {rank}D")

        return x_packed, cu, hw, orig_shape, static_key

    def _run_varlen_seq_ref(
        self,
        x_qkv_bf_og: torch.Tensor,
        cu_seq_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact token-by-token GDN-2 recurrence on pre-projected scan-ordered sequences."""
        cu = cu_seq_lens.tolist()
        num_seqs = len(cu) - 1
        H, G, Hq = self.num_kv_heads, self.num_groups, self.num_q_heads
        d_k, d_v = self.d_k, self.d_v
        tap_cache = self.conv_size - 1
        device, dtype = x_qkv_bf_og.device, x_qkv_bf_og.dtype

        out_chunks = []
        final_states = []
        zeros_cs = torch.zeros(tap_cache, self.d_qkv_total, device=device, dtype=dtype)

        for i in range(num_seqs):
            start, end = int(cu[i]), int(cu[i + 1])
            S_seq = torch.zeros(H, d_v, d_k, device=device, dtype=torch.float32)
            if start >= end:
                final_states.append(S_seq)
                continue

            L = end - start
            proj_seq = x_qkv_bf_og[start:end]
            q_r, k_r, v_r, b_r, w_r, f_r, o_gate = torch.split(proj_seq, self.split_sizes, dim=-1)

            x_qkv = torch.cat([q_r, k_r, v_r], dim=-1)
            conv_seq = torch.cat([zeros_cs, x_qkv], dim=0)
            conv_raw = sum(
                conv_seq[tap : tap + L, :].float() * self.conv_weight[tap].float().view(1, -1)
                for tap in range(self.conv_size)
            )
            conv_act = F.silu(conv_raw)
            q_c, k_c, v_c = torch.split(conv_act, [self.d_q_total, self.d_k_total, self.d_v_total], dim=-1)

            q_c = q_c.view(L, Hq, d_k)
            k_c = k_c.view(L, H, d_k)
            v = v_c.view(L, H, d_v)

            q = (q_c * torch.rsqrt(q_c.pow(2).sum(dim=-1, keepdim=True) + 1e-12)) * self.scale
            k = k_c * torch.rsqrt(k_c.pow(2).sum(dim=-1, keepdim=True) + 1e-12)

            b = torch.sigmoid(b_r.float()).view(L, H, d_k) * (2.0 if self.allow_neg_eigval else 1.0)
            w = torch.sigmoid(w_r.float()).view(L, H, d_v)
            g = -torch.exp(self.A_log.float()).view(1, H, 1) * F.softplus(
                f_r.float().view(L, H, d_k) + self.dt_bias.float().view(1, H, d_k)
            )
            if self.beta_guard:
                b = _beta_guard_project_ref(k, b, g)

            o_tokens = []
            with torch.autocast(device_type=device.type, enabled=False):
                S_curr = S_seq
                for t in range(L):
                    alpha_t = torch.exp(g[t]).unsqueeze(1)
                    S_bar = S_curr * alpha_t
                    u_t = b[t] * k[t]
                    r_t = torch.einsum("hvk,hk->hv", S_bar, u_t)
                    delta_v = w[t] * v[t] - r_t
                    S_curr = S_bar + torch.einsum("hv,hk->hvk", delta_v, k[t])

                    q_t = q[t].view(H, G, d_k)
                    o_t = torch.einsum("hvk,hgk->hgv", S_curr, q_t).reshape(Hq, d_v)
                    o_tokens.append(o_t)

            final_states.append(S_curr)
            o_raw = torch.stack(o_tokens, dim=0)
            o_norm = _rmsnorm_ref(o_raw, self.o_norm_weight.view(1, 1, d_v), self.eps).reshape(L, self.d_out_total)
            out_tok_seq = o_norm.to(dtype) * F.silu(o_gate)
            out_chunks.append(out_tok_seq)

        final_states_t = (
            torch.stack(final_states, dim=0)
            if num_seqs > 0
            else torch.empty(0, H, d_v, d_k, device=device, dtype=torch.float32)
        )
        out_tok_scan = torch.cat(out_chunks, dim=0) if out_chunks else x_qkv_bf_og.new_empty(0, self.d_out_total)
        return out_tok_scan, final_states_t

    def _forward_ref(
        self,
        x_packed: torch.Tensor,
        cu: torch.Tensor,
        hw: Optional[torch.Tensor],
        mode: ScanMode,
        bidir: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        total_L = x_packed.size(0)
        if total_L == 0:
            batch_scan = (cu.size(0) - 1) * (2 if bidir else 1)
            empty_s = torch.zeros(
                batch_scan, self.num_kv_heads, self.d_v, self.d_k,
                device=x_packed.device, dtype=torch.float32,
            )
            return x_packed.new_empty(0, self.d_model), empty_s

        x_in = _rmsnorm_ref(x_packed, self.norm1_weight, self.eps) if self.hidden_dim is not None else x_packed
        proj = self.W_proj(x_in)

        perm, inv_perm, perm_2b, inv_perm_rev, cu_scan = build_scan_perm_ref(
            cu, hw, mode, bidirectional=bidir
        )
        if bidir:
            proj_scan = proj.index_select(0, perm_2b.long())
            out_tok_scan, final_states = self._run_varlen_seq_ref(proj_scan, cu_scan)
            out_fwd = out_tok_scan.index_select(0, inv_perm.long())
            out_rev = out_tok_scan.index_select(0, (total_L + inv_perm_rev.long()))
            out_tok = ((out_fwd.float() + out_rev.float()) * self.bidir_merge_scale).to(x_packed.dtype)
        else:
            proj_scan = proj.index_select(0, perm.long())
            out_tok_scan, final_states = self._run_varlen_seq_ref(proj_scan, cu_scan)
            out_tok = out_tok_scan.index_select(0, inv_perm.long())

        y_mix = self.W_out(out_tok)
        if self.hidden_dim is not None:
            h = x_packed + y_mix
            x_n2 = _rmsnorm_ref(h, self.norm2_weight, self.eps)
            gate_part, up_part = self.mlp_W_gate_up(x_n2).chunk(2, dim=-1)
            ffn = self.mlp_W_down(F.silu(gate_part) * up_part)
            y = h + ffn
        else:
            y = y_mix
        return y, final_states

    def _run_chunkwise_batch_ref(self, proj_scan: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Vectorized zero-graph-break chunkwise GDN-2 reference on batched `(B_eff, L, proj_dim)`."""
        B_eff, L, _ = proj_scan.shape
        device, dtype = proj_scan.device, proj_scan.dtype
        C = self.chunk_size
        H, G, Hq = self.num_kv_heads, self.num_groups, self.num_q_heads
        d_k, d_v = self.d_k, self.d_v
        tap_cache = self.conv_size - 1

        q_r, k_r, v_r, b_r, w_r, f_r, o_gate = torch.split(proj_scan, self.split_sizes, dim=-1)

        cs_in = proj_scan.new_zeros(B_eff, tap_cache, self.d_qkv_total)
        x_qkv = torch.cat([q_r, k_r, v_r], dim=-1)
        conv_seq = torch.cat([cs_in, x_qkv], dim=1)
        conv_raw = conv_seq[:, 0:L, :].float() * self.conv_weight[0].float().view(1, 1, -1)
        for tap in range(1, self.conv_size):
            conv_raw = conv_raw + conv_seq[:, tap : tap + L, :].float() * self.conv_weight[tap].float().view(1, 1, -1)
        conv_act = F.silu(conv_raw)

        q_c, k_c, v_c = torch.split(conv_act, [self.d_q_total, self.d_k_total, self.d_v_total], dim=-1)
        q_c = q_c.view(B_eff, L, Hq, d_k)
        k_c = k_c.view(B_eff, L, H, d_k)
        v = v_c.view(B_eff, L, H, d_v)

        q = (q_c * torch.rsqrt(q_c.pow(2).sum(dim=-1, keepdim=True) + 1e-12)) * self.scale
        k = k_c * torch.rsqrt(k_c.pow(2).sum(dim=-1, keepdim=True) + 1e-12)

        b = torch.sigmoid(b_r.float()).view(B_eff, L, H, d_k) * (2.0 if self.allow_neg_eigval else 1.0)
        w = torch.sigmoid(w_r.float()).view(B_eff, L, H, d_v)
        g = -torch.exp(self.A_log.float()).view(1, 1, H, 1) * F.softplus(
            f_r.float().view(B_eff, L, H, d_k) + self.dt_bias.float().view(1, 1, H, d_k)
        )
        if self.beta_guard:
            b = _beta_guard_project_ref(k, b, g)

        pad_len = (-L) % C
        if pad_len > 0:
            q = F.pad(q, (0, 0, 0, 0, 0, pad_len))
            k = F.pad(k, (0, 0, 0, 0, 0, pad_len))
            v = F.pad(v, (0, 0, 0, 0, 0, pad_len))
            b = F.pad(b, (0, 0, 0, 0, 0, pad_len))
            w = F.pad(w, (0, 0, 0, 0, 0, pad_len))
            g = F.pad(g, (0, 0, 0, 0, 0, pad_len))

        Lp = L + pad_len
        num_chunks = Lp // C
        S_curr = torch.zeros(B_eff, H, d_v, d_k, device=device, dtype=torch.float32)

        if num_chunks > 0:
            q_c = q.view(B_eff, num_chunks, C, Hq, d_k).permute(0, 1, 3, 2, 4)
            k_c = k.view(B_eff, num_chunks, C, H, d_k).permute(0, 1, 3, 2, 4)
            v_c = v.view(B_eff, num_chunks, C, H, d_v).permute(0, 1, 3, 2, 4)
            b_c = b.view(B_eff, num_chunks, C, H, d_k).permute(0, 1, 3, 2, 4)
            w_c = w.view(B_eff, num_chunks, C, H, d_v).permute(0, 1, 3, 2, 4)
            g_c = g.view(B_eff, num_chunks, C, H, d_k).permute(0, 1, 3, 2, 4)

            with torch.autocast(device_type=device.type, enabled=False):
                G_log2 = torch.cumsum(g_c * _RCP_LN2, dim=-2)
                BC = 16 if (C % 16 == 0) else C
                n_sub = C // BC

                e_base = b_c * k_c
                sub_tril_strict = torch.tril(torch.ones(BC, BC, device=device, dtype=torch.bool), diagonal=-1)
                sub_tril_incl = torch.tril(torch.ones(BC, BC, device=device, dtype=torch.bool), diagonal=0)
                zero_blk = torch.zeros(B_eff, num_chunks, H, BC, BC, device=device, dtype=torch.float32)

                T_rows = []
                for i in range(n_sub):
                    r0, r1 = i * BC, (i + 1) * BC
                    G_i = G_log2[..., r0:r1, :]
                    e_i = e_base[..., r0:r1, :]
                    k_i = k_c[..., r0:r1, :]
                    row_blocks = []
                    for j in range(n_sub):
                        if j < i:
                            c0, c1 = j * BC, (j + 1) * BC
                            g_ref = G_i[..., :1, :]
                            e_tilde = e_i * torch.exp2(G_i - g_ref)
                            G_j = G_log2[..., c0:c1, :]
                            k_j = k_c[..., c0:c1, :]
                            k_tilde = k_j * torch.exp2(g_ref - G_j)
                            row_blocks.append(torch.matmul(e_tilde, k_tilde.transpose(-1, -2)))
                        elif j == i:
                            diff_ii = G_i.unsqueeze(-2) - G_i.unsqueeze(-3)
                            mask_ii = sub_tril_strict.unsqueeze(-1)
                            decay_ii = torch.where(mask_ii, torch.exp2(torch.where(mask_ii, diff_ii, 0.0)), 0.0)
                            blk_ii = (e_i.unsqueeze(-2) * k_i.unsqueeze(-3) * decay_ii).sum(dim=-1)
                            row_blocks.append(blk_ii)
                        else:
                            row_blocks.append(zero_blk)
                    T_rows.append(torch.cat(row_blocks, dim=-1))
                T = torch.cat(T_rows, dim=-2)

                I = torch.eye(C, device=device, dtype=torch.float32).expand_as(T)
                A = torch.linalg.solve_triangular(I + T, I, upper=False, unitriangular=True)

                E_bar = torch.exp2(G_log2) * e_base
                Z = w_c * v_c
                Y = torch.matmul(A, E_bar)
                U = torch.matmul(A, Z)

                S_list = []
                R_list = []
                G_last = G_log2[..., -1:, :]
                decay_C = torch.exp2(G_last)
                K_tail = k_c * torch.exp2(G_last - G_log2)
                for c in range(num_chunks):
                    S_list.append(S_curr)
                    R_c = U[:, c] - torch.matmul(Y[:, c], S_curr.transpose(-1, -2))
                    R_list.append(R_c)
                    S_curr = S_curr * decay_C[:, c] + torch.matmul(R_c.transpose(-1, -2), K_tail[:, c])

                S_all = torch.stack(S_list, dim=1)
                R_all = torch.stack(R_list, dim=1)

                S_exp = S_all.unsqueeze(3).expand(B_eff, num_chunks, H, G, d_v, d_k).reshape(B_eff, num_chunks, Hq, d_v, d_k)
                R_exp = R_all.unsqueeze(3).expand(B_eff, num_chunks, H, G, C, d_v).reshape(B_eff, num_chunks, Hq, C, d_v)
                G_exp = G_log2.unsqueeze(3).expand(B_eff, num_chunks, H, G, C, d_k).reshape(B_eff, num_chunks, Hq, C, d_k)
                k_exp = k_c.unsqueeze(3).expand(B_eff, num_chunks, H, G, C, d_k).reshape(B_eff, num_chunks, Hq, C, d_k)

                O_inter = torch.matmul(q_c * torch.exp2(G_exp), S_exp.transpose(-1, -2))

                zero_blk_q = torch.zeros(B_eff, num_chunks, Hq, BC, BC, device=device, dtype=torch.float32)
                Aqk_rows = []
                for i in range(n_sub):
                    r0, r1 = i * BC, (i + 1) * BC
                    G_i = G_exp[..., r0:r1, :]
                    q_i = q_c[..., r0:r1, :]
                    k_i = k_exp[..., r0:r1, :]
                    row_blocks = []
                    for j in range(n_sub):
                        if j < i:
                            c0, c1 = j * BC, (j + 1) * BC
                            g_ref = G_i[..., :1, :]
                            q_tilde = q_i * torch.exp2(G_i - g_ref)
                            G_j = G_exp[..., c0:c1, :]
                            k_j = k_exp[..., c0:c1, :]
                            k_tilde = k_j * torch.exp2(g_ref - G_j)
                            row_blocks.append(torch.matmul(q_tilde, k_tilde.transpose(-1, -2)))
                        elif j == i:
                            diff_ii = G_i.unsqueeze(-2) - G_i.unsqueeze(-3)
                            mask_ii = sub_tril_incl.unsqueeze(-1)
                            decay_ii = torch.where(mask_ii, torch.exp2(torch.where(mask_ii, diff_ii, 0.0)), 0.0)
                            blk_ii = (q_i.unsqueeze(-2) * k_i.unsqueeze(-3) * decay_ii).sum(dim=-1)
                            row_blocks.append(blk_ii)
                        else:
                            row_blocks.append(zero_blk_q)
                    Aqk_rows.append(torch.cat(row_blocks, dim=-1))
                A_qk = torch.cat(Aqk_rows, dim=-2)

                O_intra = torch.matmul(A_qk, R_exp)
                O_raw = (O_inter + O_intra).permute(0, 1, 3, 2, 4).reshape(B_eff, Lp, Hq, d_v)[:, :L]
        else:
            O_raw = torch.zeros(B_eff, 0, Hq, d_v, device=device, dtype=torch.float32)

        o_norm = _rmsnorm_ref(O_raw, self.o_norm_weight.view(1, 1, 1, d_v), self.eps).reshape(B_eff, L, self.d_out_total)
        out_tok_scan = o_norm.to(dtype) * F.silu(o_gate)
        return out_tok_scan, S_curr

    def _forward_batch_ref(
        self,
        x: torch.Tensor,
        mode: ScanMode,
        bidir: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Full-graph-compatible dense 4D `(B, H, W, C)` PyTorch reference path."""
        B, H, W, C_dim = x.shape
        assert C_dim == self.d_model, f"Expected last dim {self.d_model}, got {C_dim}"
        L = H * W

        if B == 0 or L == 0:
            batch_scan = B * (2 if bidir else 1)
            empty_s = torch.zeros(
                batch_scan, self.num_kv_heads, self.d_v, self.d_k,
                device=x.device, dtype=torch.float32,
            )
            return x.new_empty(B, H, W, C_dim), empty_s

        x_seq = x.reshape(B, L, C_dim)
        x_in = _rmsnorm_ref(x_seq, self.norm1_weight, self.eps) if self.hidden_dim is not None else x_seq
        proj = self.W_proj(x_in)

        is_seq_fwd = (mode == ScanMode.SEQ_FWD)
        if not is_seq_fwd:
            perm, inv_perm = build_dense_scan_perm_torch(H, W, mode, x.device)
        else:
            perm = inv_perm = None

        if bidir:
            if is_seq_fwd:
                proj_scan = torch.cat([proj, proj.flip(1)], dim=0)
            else:
                perm_rev = perm.flip(0)
                inv_perm_rev = (L - 1) - inv_perm
                proj_scan = torch.cat([proj.index_select(1, perm), proj.index_select(1, perm_rev)], dim=0)
            out_tok_scan, final_states = self._run_chunkwise_batch_ref(proj_scan)
            out_fwd_scan, out_rev_scan = out_tok_scan[:B], out_tok_scan[B:]
            if is_seq_fwd:
                out_fwd = out_fwd_scan
                out_rev = out_rev_scan.flip(1)
            else:
                out_fwd = out_fwd_scan.index_select(1, inv_perm)
                out_rev = out_rev_scan.index_select(1, inv_perm_rev)
            out_tok = ((out_fwd.float() + out_rev.float()) * self.bidir_merge_scale).to(x.dtype)
        else:
            proj_scan = proj if is_seq_fwd else proj.index_select(1, perm)
            out_tok_scan, final_states = self._run_chunkwise_batch_ref(proj_scan)
            out_tok = out_tok_scan if is_seq_fwd else out_tok_scan.index_select(1, inv_perm)

        y_mix = self.W_out(out_tok)
        if self.hidden_dim is not None:
            h = x_seq + y_mix
            x_n2 = _rmsnorm_ref(h, self.norm2_weight, self.eps)
            gate_part, up_part = self.mlp_W_gate_up(x_n2).chunk(2, dim=-1)
            ffn = self.mlp_W_down(F.silu(gate_part) * up_part)
            y = h + ffn
        else:
            y = y_mix

        return y.reshape(B, H, W, C_dim), final_states

    def _forward_kernel(
        self,
        x_packed: torch.Tensor,
        cu: torch.Tensor,
        hw: Optional[torch.Tensor],
        mode: ScanMode,
        bidir: bool,
        scan_cache: Optional[VisionScanCache],
        static_key: Optional[tuple],
        kernel_impl: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if x_packed.dtype != torch.float16:
            x_packed = x_packed.to(torch.float16)

        norm1_w, norm2_w, mlp_gu_w, mlp_down_w = self._mlp_params()
        return apply_vision_deltablock(
            x=x_packed,
            cu_seqlens=cu,
            grid_hw=hw,
            W_proj=self.W_proj.weight,
            conv_weight=self.conv_weight,
            A_log=self.A_log.float(),
            dt_bias=self.dt_bias.float(),
            o_norm_weight=self.o_norm_weight,
            W_out=self.W_out.weight,
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            norm1_weight=norm1_w,
            norm2_weight=norm2_w,
            mlp_W_gate_up=mlp_gu_w,
            mlp_W_down=mlp_down_w,
            d_k=self.d_k,
            d_v=self.d_v,
            conv_size=self.conv_size,
            chunk_size=self.chunk_size,
            scale=self.scale,
            eps=self.eps,
            allow_neg_eigval=self.allow_neg_eigval,
            beta_guard=self.beta_guard,
            scan_mode=mode,
            bidirectional=bidir,
            bidir_merge_scale=self.bidir_merge_scale,
            scan_cache=scan_cache,
            static_shape_key=static_key,
            impl=kernel_impl,
        )

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        grid_hw: Optional[torch.Tensor] = None,
        scan_mode: Optional[Union[int, str, ScanMode]] = None,
        bidirectional: Optional[bool] = None,
        scan_cache: Optional[VisionScanCache] = None,
        use_kernel: bool = True,
        kernel_impl: str = "auto",
        return_states: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        mode = self.scan_mode if scan_mode is None else parse_scan_mode(scan_mode)
        bidir = self.bidirectional if bidirectional is None else bool(bidirectional)

        if not use_kernel and cu_seqlens is None and grid_hw is None:
            if x.dim() == 4:
                y, final_states = self._forward_batch_ref(x, mode, bidir)
                if return_states:
                    return y, final_states
                return y
            if x.dim() == 3 and int(mode) < 2:
                y4, final_states = self._forward_batch_ref(x.unsqueeze(1), mode, bidir)
                y = y4.squeeze(1)
                if return_states:
                    return y, final_states
                return y

        x_packed, cu, hw, orig_shape, static_key = self._normalize_input(x, cu_seqlens, grid_hw, mode)

        if use_kernel:
            y_packed, final_states = self._forward_kernel(
                x_packed, cu, hw, mode, bidir, scan_cache, static_key, kernel_impl
            )
        else:
            y_packed, final_states = self._forward_ref(x_packed, cu, hw, mode, bidir)

        y = y_packed.view(*orig_shape) if orig_shape is not None else y_packed
        if return_states:
            return y, final_states
        return y


class VisionDeltaNetStack(nn.Module):
    """Multi-layer VisionDeltaBlock stack cycling across alternating scan directions with a shared cache."""

    def __init__(
        self,
        depth: int,
        d_model: int,
        num_q_heads: int,
        num_kv_heads: int,
        d_k: int = 64,
        d_v: int = 64,
        chunk_size: int = 64,
        conv_size: int = 4,
        hidden_dim: Optional[int] = None,
        scan_schedule: Optional[Sequence[Union[int, str, ScanMode]]] = None,
        bidirectional: bool = False,
        bidir_merge_scale: float = 0.5,
        allow_neg_eigval: bool = False,
        beta_guard: bool = True,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if scan_schedule is None:
            schedule = DEFAULT_BIDIR_AXIS_SCHEDULE if bidirectional else DEFAULT_VISION_SCAN_SCHEDULE
        else:
            assert len(scan_schedule) > 0, "scan_schedule must be non-empty"
            schedule = [parse_scan_mode(m) for m in scan_schedule]

        self.depth = depth
        self.scan_schedule = [parse_scan_mode(m) for m in schedule]
        self.scan_cache = VisionScanCache(max_entries=64)

        self.blocks = nn.ModuleList(
            [
                VisionDeltaBlock(
                    d_model=d_model,
                    num_q_heads=num_q_heads,
                    num_kv_heads=num_kv_heads,
                    d_k=d_k,
                    d_v=d_v,
                    chunk_size=chunk_size,
                    conv_size=conv_size,
                    hidden_dim=hidden_dim,
                    scan_mode=self.scan_schedule[idx % len(self.scan_schedule)],
                    bidirectional=bidirectional,
                    bidir_merge_scale=bidir_merge_scale,
                    allow_neg_eigval=allow_neg_eigval,
                    beta_guard=beta_guard,
                    eps=eps,
                )
                for idx in range(depth)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        grid_hw: Optional[torch.Tensor] = None,
        use_kernel: bool = True,
        kernel_impl: str = "auto",
    ) -> torch.Tensor:
        out = x
        for block in self.blocks:
            out = block(
                out,
                cu_seqlens=cu_seqlens,
                grid_hw=grid_hw,
                scan_cache=self.scan_cache,
                use_kernel=use_kernel,
                kernel_impl=kernel_impl,
            )
        return out
