from collections import OrderedDict
from enum import IntEnum
from typing import Dict, Optional, Tuple, Union

import torch


class ScanMode(IntEnum):
    """Unified 1D sequence and 2D vision zigzag traversal modes."""

    SEQ_FWD = 0
    SEQ_REV = 1
    ZIGZAG_HORIZ_FWD = 2
    ZIGZAG_HORIZ_REV = 3
    ZIGZAG_VERT_FWD = 4
    ZIGZAG_VERT_REV = 5
    ZIGZAG_DIAG_MAIN_FWD = 6
    ZIGZAG_DIAG_MAIN_REV = 7
    ZIGZAG_DIAG_ANTI_FWD = 8
    ZIGZAG_DIAG_ANTI_REV = 9


_NAME_TO_MODE: Dict[str, ScanMode] = {
    "seq": ScanMode.SEQ_FWD,
    "seq_fwd": ScanMode.SEQ_FWD,
    "seq_rev": ScanMode.SEQ_REV,
    "horiz": ScanMode.ZIGZAG_HORIZ_FWD,
    "horiz_fwd": ScanMode.ZIGZAG_HORIZ_FWD,
    "horiz_rev": ScanMode.ZIGZAG_HORIZ_REV,
    "zigzag_horiz_fwd": ScanMode.ZIGZAG_HORIZ_FWD,
    "zigzag_horiz_rev": ScanMode.ZIGZAG_HORIZ_REV,
    "vert": ScanMode.ZIGZAG_VERT_FWD,
    "vert_fwd": ScanMode.ZIGZAG_VERT_FWD,
    "vert_rev": ScanMode.ZIGZAG_VERT_REV,
    "zigzag_vert_fwd": ScanMode.ZIGZAG_VERT_FWD,
    "zigzag_vert_rev": ScanMode.ZIGZAG_VERT_REV,
    "diag_main": ScanMode.ZIGZAG_DIAG_MAIN_FWD,
    "diag_main_fwd": ScanMode.ZIGZAG_DIAG_MAIN_FWD,
    "diag_main_rev": ScanMode.ZIGZAG_DIAG_MAIN_REV,
    "zigzag_diag_main_fwd": ScanMode.ZIGZAG_DIAG_MAIN_FWD,
    "zigzag_diag_main_rev": ScanMode.ZIGZAG_DIAG_MAIN_REV,
    "diag_anti": ScanMode.ZIGZAG_DIAG_ANTI_FWD,
    "diag_anti_fwd": ScanMode.ZIGZAG_DIAG_ANTI_FWD,
    "diag_anti_rev": ScanMode.ZIGZAG_DIAG_ANTI_REV,
    "zigzag_diag_anti_fwd": ScanMode.ZIGZAG_DIAG_ANTI_FWD,
    "zigzag_diag_anti_rev": ScanMode.ZIGZAG_DIAG_ANTI_REV,
}


DEFAULT_VISION_SCAN_SCHEDULE = (
    ScanMode.ZIGZAG_HORIZ_FWD,
    ScanMode.ZIGZAG_HORIZ_REV,
    ScanMode.ZIGZAG_VERT_FWD,
    ScanMode.ZIGZAG_VERT_REV,
    ScanMode.ZIGZAG_DIAG_MAIN_FWD,
    ScanMode.ZIGZAG_DIAG_MAIN_REV,
    ScanMode.ZIGZAG_DIAG_ANTI_FWD,
    ScanMode.ZIGZAG_DIAG_ANTI_REV,
)


def parse_scan_mode(mode: Union[int, str, ScanMode]) -> ScanMode:
    """Convert int, string alias, or ScanMode into a validated ScanMode enum."""
    if isinstance(mode, ScanMode):
        return mode
    if isinstance(mode, str):
        key = mode.strip().lower()
        if key not in _NAME_TO_MODE:
            raise ValueError(f"Unknown scan_mode string '{mode}'. Valid: {sorted(_NAME_TO_MODE)}")
        return _NAME_TO_MODE[key]
    if isinstance(mode, int) and not isinstance(mode, bool):
        return ScanMode(mode)
    raise TypeError(f"Unsupported scan_mode type: {type(mode)}")


def _single_grid_order_2d(H: int, W: int, mode: ScanMode) -> list[int]:
    """Return list `perm` of length H * W where perm[scan_pos] = raster_idx."""
    base_mode = int(mode) >> 1
    is_rev = (int(mode) & 1) == 1

    if base_mode == 0:
        perm = list(range(H * W))
    elif base_mode == 1:
        perm = []
        for i in range(H):
            cols = range(W - 1, -1, -1) if (i & 1) else range(W)
            for j in cols:
                perm.append(i * W + j)
    elif base_mode == 2:
        perm = []
        for j in range(W):
            rows = range(H - 1, -1, -1) if (j & 1) else range(H)
            for i in rows:
                perm.append(i * W + j)
    elif base_mode in (3, 4):
        mirror_h = (base_mode == 3)
        perm = []
        for d in range(H + W - 1):
            i_min = max(0, d - (W - 1))
            i_max = min(H - 1, d)
            rows = range(i_min, i_max + 1) if (d & 1) else range(i_max, i_min - 1, -1)
            for i in rows:
                jp = d - i
                j = (W - 1 - jp) if mirror_h else jp
                perm.append(i * W + j)
    else:
        raise ValueError(f"Unsupported scan mode: {mode}")

    if is_rev:
        perm.reverse()
    return perm


def build_dense_scan_perm_torch(
    H: int,
    W: int,
    scan_mode: Union[int, str, ScanMode],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-tensor zero-graph-break 2D permutation builder returning `(perm, inv_perm)` in `int64`."""
    mode = parse_scan_mode(scan_mode)
    base_mode = int(mode) >> 1
    is_rev = (int(mode) & 1) == 1
    L = H * W

    if L == 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty

    if base_mode == 0:
        perm = (
            torch.arange(L - 1, -1, -1, dtype=torch.long, device=device)
            if is_rev
            else torch.arange(L, dtype=torch.long, device=device)
        )
        return perm, perm

    if base_mode == 1:
        s = torch.arange(L, dtype=torch.long, device=device)
        i = s // W
        c = s % W
        j = torch.where((i & 1) == 1, (W - 1) - c, c)
        perm = i * W + j
        if is_rev:
            perm = perm.flip(0)
        inv_perm = torch.zeros_like(s).scatter(0, perm, s)
        return perm, inv_perm

    if base_mode == 2:
        s = torch.arange(L, dtype=torch.long, device=device)
        j = s // H
        r = s % H
        i = torch.where((j & 1) == 1, (H - 1) - r, r)
        perm = i * W + j
        if is_rev:
            perm = perm.flip(0)
        inv_perm = torch.zeros_like(s).scatter(0, perm, s)
        return perm, inv_perm

    if base_mode in (3, 4):
        r_idx = torch.arange(L, dtype=torch.long, device=device)
        i = r_idx // W
        j = r_idx % W
        jp = (W - 1) - j if base_mode == 3 else j
        d = i + jp
        M = min(H, W)
        N = max(H, W)
        rem = (H + W - 1) - d
        diag_start = torch.where(
            d < M,
            d * (d + 1) // 2,
            torch.where(
                d < N,
                (M * (M - 1) // 2) + (d - M + 1) * M,
                L - rem * (rem + 1) // 2,
            ),
        )
        i_min = (d - (W - 1)).clamp(min=0)
        i_max = d.clamp(max=H - 1)
        inv_perm = diag_start + torch.where((d & 1) == 1, i - i_min, i_max - i)
        if is_rev:
            inv_perm = (L - 1) - inv_perm
        perm = torch.zeros_like(r_idx).scatter(0, inv_perm, r_idx)
        return perm, inv_perm

    raise ValueError(f"Unsupported scan mode: {mode}")


def build_scan_perm_ref(
    cu_seq_lens: torch.Tensor,
    grid_hw: Optional[torch.Tensor],
    scan_mode: Union[int, str, ScanMode],
    bidirectional: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure PyTorch reference returning `(perm, inv_perm, perm_2b, inv_perm_rev, cu_seq_lens_scan)`."""
    mode = parse_scan_mode(scan_mode)
    device = cu_seq_lens.device
    cu_list = cu_seq_lens.detach().to(torch.int64).tolist()
    B = len(cu_list) - 1
    total_L = cu_list[-1] if B >= 0 else 0

    if mode >= 2:
        assert grid_hw is not None, "grid_hw is required for 2D zigzag scan modes"
        hw_list = grid_hw.detach().to(torch.int64).tolist()
        assert len(hw_list) == B, f"grid_hw batch size mismatch: {len(hw_list)} vs {B}"
    else:
        hw_list = None

    if B == 0 or total_L == 0:
        empty = torch.empty(0, dtype=torch.int32, device=device)
        cu_scan = torch.zeros((2 * B if bidirectional else B) + 1, dtype=torch.int32, device=device)
        return empty, empty, empty, empty, cu_scan

    perm_vals = [0] * total_L
    inv_vals = [0] * total_L
    perm_rev_vals = [0] * total_L if bidirectional else []
    inv_rev_vals = [0] * total_L if bidirectional else []

    for b in range(B):
        start, end = cu_list[b], cu_list[b + 1]
        L = end - start
        if L == 0:
            continue
        if int(mode) == 0:
            local_perm = list(range(L))
        elif int(mode) == 1:
            local_perm = list(range(L - 1, -1, -1))
        else:
            H, W = int(hw_list[b][0]), int(hw_list[b][1])
            assert H * W == L, f"Sequence {b}: H*W={H * W} != L={L}"
            local_perm = _single_grid_order_2d(H, W, mode)

        for local_s, local_r in enumerate(local_perm):
            gr = start + local_r
            gs = start + local_s
            perm_vals[gs] = gr
            inv_vals[gr] = gs
            if bidirectional:
                gs_rev = start + (L - 1 - local_s)
                perm_rev_vals[gs_rev] = gr
                inv_rev_vals[gr] = gs_rev

    perm = torch.tensor(perm_vals, dtype=torch.int32, device=device)
    inv_perm = torch.tensor(inv_vals, dtype=torch.int32, device=device)

    if bidirectional:
        perm_2b = torch.tensor(perm_vals + perm_rev_vals, dtype=torch.int32, device=device)
        inv_perm_rev = torch.tensor(inv_rev_vals, dtype=torch.int32, device=device)
        cu_2b = cu_list + [total_L + x for x in cu_list[1:]]
        cu_seq_lens_scan = torch.tensor(cu_2b, dtype=torch.int32, device=device)
    else:
        perm_2b = torch.empty(0, dtype=torch.int32, device=device)
        inv_perm_rev = torch.empty(0, dtype=torch.int32, device=device)
        cu_seq_lens_scan = torch.tensor(cu_list, dtype=torch.int32, device=device)

    return perm, inv_perm, perm_2b, inv_perm_rev, cu_seq_lens_scan


class VisionScanCache:
    """Bounded LRU cache for permutation tables across multi-layer VisionDeltaNet stacks."""

    def __init__(self, max_entries: int = 64) -> None:
        self.max_entries = max(1, int(max_entries))
        self._store: "OrderedDict[tuple, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]" = OrderedDict()

    def clear(self) -> None:
        self._store.clear()

    def get_or_build(
        self,
        cu_seq_lens: torch.Tensor,
        grid_hw: Optional[torch.Tensor],
        scan_mode: Union[int, str, ScanMode],
        bidirectional: bool = False,
        static_shape_key: Optional[tuple] = None,
        use_kernel: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mode = parse_scan_mode(scan_mode)
        if static_shape_key is not None:
            geom_key = static_shape_key
        else:
            cu_key = tuple(cu_seq_lens.detach().to(torch.int64).cpu().tolist())
            hw_key = (
                tuple(grid_hw.detach().to(torch.int64).reshape(-1).cpu().tolist())
                if (grid_hw is not None and int(mode) >= 2)
                else None
            )
            geom_key = (cu_key, hw_key)

        key = (geom_key, int(mode), bool(bidirectional), str(cu_seq_lens.device), bool(use_kernel))
        if key in self._store:
            self._store.move_to_end(key)
            return self._store[key]

        if use_kernel and cu_seq_lens.is_cuda:
            from vision_deltanet.ops import custom_ops
            val = custom_ops.build_scan_perm(cu_seq_lens, grid_hw, int(mode), bool(bidirectional))
        else:
            val = build_scan_perm_ref(cu_seq_lens, grid_hw, mode, bool(bidirectional))

        self._store[key] = val
        if len(self._store) > self.max_entries:
            self._store.popitem(last=False)
        return val
