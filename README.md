<h1 align="center">
  <img src="assets/title.svg" alt="Vision-Gated-DeltaNet" width="720">
</h1>

<p align="center"><em>Unified Bidirectional Sequence &amp; Multi-Directional Zigzag Vision Gated DeltaNet-2 Kernels for NVIDIA Turing (SM75)</em></p>

<p align="center">
  <img src="https://img.shields.io/github/license/CBG6682/Vision-Gated-DeltaNet?style=flat&logo=opensourceinitiative&logoColor=white&labelColor=454545&color=0288D1" alt="license">
  <img src="https://img.shields.io/github/last-commit/CBG6682/Vision-Gated-DeltaNet?style=flat&logo=git&logoColor=white&labelColor=454545&color=0288D1" alt="last commit">
  <img src="https://img.shields.io/github/languages/top/CBG6682/Vision-Gated-DeltaNet?style=flat&labelColor=454545&color=0288D1" alt="top language">
  <img src="https://img.shields.io/badge/arXiv-2605.22791-B31B1B?style=flat&logo=arxiv&logoColor=white&labelColor=454545" alt="arXiv 2605.22791">
</p>

<p align="center"><em>Built with the tools and technologies:</em></p>

<p align="center">
  <img src="https://img.shields.io/badge/CUDA-76B900.svg?style=flat&logo=nvidia&logoColor=white" alt="CUDA">
  <img src="https://img.shields.io/badge/CUTLASS%20CuTe-2E7D32.svg?style=flat&logo=nvidia&logoColor=white" alt="CUTLASS CuTe">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C.svg?style=flat&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/torch.compile-FF6F00.svg?style=flat&logo=pytorch&logoColor=white" alt="torch.compile">
  <img src="https://img.shields.io/badge/Python-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python">
</p>

<details>
<summary><b>Table of Contents</b></summary>

- [Overview](#overview)
- [Scan modes](#scan-modes)
- [Architecture & kernel design](#architecture--kernel-design)
- [Benchmarks & profiling](#benchmarks--profiling)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Project structure](#project-structure)
- [License](#license)

</details>

---

## Overview

`vision_deltanet` extends [Varlen-Gated-DeltaNet](https://github.com/CBG6682/Varlen-Gated-DeltaNet) (`deltanet_v2`) to vision backbones and bidirectional sequence modeling on NVIDIA Turing (`SM75`) GPUs. Rather than duplicating chunkwise Tensor Core WY/scan kernels for every traversal axis, all sequence and 2D zigzag scans share a permutation-driven boundary runtime backed by `torch.ops.deltanet.*`.

- 🌐 **Unified scan abstraction:** Maps 1D forward/reverse sequence scans and 4-axis forward/reverse 2D zigzag traversals through an O(1) GPU bijection table (`perm` / `inv_perm`).
- 🔄 **Single-launch bidirectional execution:** Packs forward and reverse directions into a `2B` varlen batch with shared weights and merges directions deterministically before `W_out`.
- 🧩 **Variable-resolution packing:** Operates natively on packed `cu_seqlens` tokens with per-image `grid_hw` shapes, alongside convenience wrappers for dense `(B, H, W, C)` and `(B, L, C)` inputs.
- ⚡ **Zero atomic contention:** Replaces scatter-add with bijective dual-gather-add along raster coordinates for bitwise-deterministic forward and backward passes.

---

## Scan modes

Every `VisionDeltaBlock` accepts a layer-level `scan_mode` and `bidirectional` toggle, both overridable per forward call, while `VisionDeltaNetStack` cycles across directions with a shared `VisionScanCache`.

| `ScanMode` | ID | Axis & traversal | Reverse complement |
| :--- | ---: | :--- | :--- |
| `SEQ_FWD` / `SEQ_REV` | `0` / `1` | Left-to-right 1D sequence | Right-to-left (`1` / `0`) |
| `ZIGZAG_HORIZ_FWD` / `ZIGZAG_HORIZ_REV` | `2` / `3` | Alternating snake along patch rows (`0 .. H-1`) | Reversed row snake (`3` / `2`) |
| `ZIGZAG_VERT_FWD` / `ZIGZAG_VERT_REV` | `4` / `5` | Alternating snake along patch columns (`0 .. W-1`) | Reversed column snake (`5` / `4`) |
| `ZIGZAG_DIAG_MAIN_FWD` / `ZIGZAG_DIAG_MAIN_REV` | `6` / `7` | Snake along `i - j = const` diagonals for any `(H, W)` | Reversed main diagonal (`7` / `6`) |
| `ZIGZAG_DIAG_ANTI_FWD` / `ZIGZAG_DIAG_ANTI_REV` | `8` / `9` | JPEG-style snake along `i + j = const` diagonals for any `(H, W)` | Reversed anti-diagonal (`9` / `8`) |

When `bidirectional=True`, the forward pass runs the chosen `scan_mode` and its reverse complement together in a single `2B` varlen pass with shared projection, convolution, and decay parameters, summing normalized direction outputs (`bidir_merge_scale * (y_fwd + y_rev)`) before `W_out`.

> [!TIP]
> Reuse a shared `VisionScanCache` across `VisionDeltaNetStack` layers (or pass precomputed `perm` / `inv_perm` indices) so repeated patch resolutions avoid rebuilding device permutation tables each forward step.

---

## Architecture & kernel design

`vision_deltanet` uses a single **sliced-projection, activation-recompute, and in-place buffer reuse** runtime backed by `torch.ops.deltanet.*` (`Varlen-Gated-DeltaNet`) for chunkwise WY/scan execution and registers fake meta kernels via `torch.library.register_fake` for `torch.compile`.

1. **Sliced projection & recompute boundary (`vision_conv_act_l2_{fwd,bwd_inplace}`, `vision_gates_decay_{fwd,bwd_inplace}`):** Evaluates `W_qkv`, `W_bwf`, and `W_ogate` slices sequentially (`torch.mm`) and frees projections immediately rather than holding a monolithic `[total_L, 3584]` tensor. In backward, recomputes slices on the fly and reuses `(dq, dk, dv)` and `(db, dw, dG)` buffers in-place (`0 B` conv/dual-merge scratch).
2. **In-place output combine & merge (`vision_output_combine_fwd`, `vision_out_norm_swiglu_bwd_inplace`, `vision_output_combine_core_bwd`):** Aliases `q_h -> O_raw` and `o_gate -> out_tok` directly in forward (`inplace_q_to_oraw`, `inplace_ogate`), and in backward recomputes `out_tok` while overwriting `(grad_out_tok, O_raw, o_gate)` in-place.
3. **Forward-only & E2E head-group tiling:** In `torch.no_grad()` mode, `_forward_vision_nograd` skips all backward intermediates (`S_list`, `R_list`, `O_raw`, `o_rstd`) and tiles large inputs (`total_L >= 4096`) per image and head group (`h_tile`) plus token-chunked SwiGLU MLP (`token_chunk = 8192`). During training, large/bidirectional batches tile backward Stage B2 end-to-end by image, direction, and head group.

### Known kernel constraints & design notes

- **Core shape constraints:** Custom kernels require `d_k == 64`, `d_v == 64`, `chunk_size == 64`, `conv_size == 4`, `D % 8 == 0`, FP16 inputs/weights with FP32 gates and recurrent states, and compute capability `SM75` (`sm_75` / `compute_75` PTX).
- **Minimal backward state:** Only `(S_list, R_list, O_raw, o_rstd)` (plus `(rstd1, h, rstd2, gate_up)` when SwiGLU MLP is enabled) are kept between forward and backward; un-aliased intermediates are released via `ctx._saved_bufs` (`pop()`) as each backward stage finishes.
- **Varlen metadata note:** Packed varlen execution reads `cu_seqlens` bounds on host to size batch metadata (`num_seqs`, `total_L`), whereas dense `(B, H, W, C)` shapes without `grid_hw` cache host geometry by `(B, H, W)`.

---

## Benchmarks & profiling

All results below were measured on **NVIDIA Tesla T4 (`SM75`, Turing, 15 GiB VRAM)** using **PyTorch `2.14.1+cu130`**, **CUDA `13.0`**, **FP16** (`B=2`, `H_q=8`, `d_k=d_v=64`) via [benchmark/demo.ipynb](benchmark/demo.ipynb).

<p align="center">
  <img src="assets/vision_benchmark.png" alt="Vision-Gated-DeltaNet SM75 Benchmark" width="960">
</p>

### Correctness & tiling parity suites

[tests/test_correctness.py](tests/test_correctness.py) passes all 4 verification suites (`perm`, `blocks`, `runtime`, `guards`) across all 10 `ScanMode` values, bidirectional `2B` pairing, multi-resolution packed varlen batches, `torch.compile`, CUDA Graphs, `torch.no_grad()` forward-only tiling parity (`max rel_l2 = 0.000e+00` on `2x16x16` & `2x64x64`), E2E head-group tiled backward gradient parity (`_FORCE_CORE_TILED`, `max rel_l2 <= 7.173e-04` across `2x64x80` & `1x128x128`), and `64x64` Peak VRAM sanity checks (`fwd_only = 126.9 MB`, `fwdbwd = 248.9 MB`, `sdpa_fwdbwd = 176.0 MB`):

```bash
python tests/test_correctness.py
```

### Part A: Single-Layer Token-Mixer Scaling (`B=2`, `d_model=768`, `H_q=H_kv=8`, `FP16`)

| Grid | `L` | Method | Fwd (ms) | Fwd VRAM (MB) | Fwd+Bwd (ms) | Throughput (tok/s) | Fwd+Bwd VRAM (MB) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `14x14` | 196 | PyTorch Ref (Unfused / Compiled) | 9.50 / 1.58 | 66.3 / 51.2 | 28.62 / 4.80 | 13,698 / 81,638 | 195.8 / 91.8 |
| `14x14` | 196 | ViT Attention (`Eager` / `SDPA`) | 0.42 / **0.25** | 38.4 / **28.5** | 1.93 / **1.20** | 203,212 / **327,638** | 32.5 / **25.9** |
| `14x14` | 196 | `Vision-GDN2` (`HORIZ` / `DIAG_ANTI` / `Bidir 2B`) | 1.59 / 1.54 / 1.97 | 39.1 / 39.1 / 43.3 | 5.59 / 5.52 / 6.55 | 70,158 / 70,980 / 59,875 | 41.3 / 41.3 / 51.9 |
| `16x16` | 256 | ViT Attention (`Eager` / `SDPA`) | 0.42 / **0.25** | 42.4 / **29.4** | 1.98 / **1.24** | 257,992 / **412,174** | 38.2 / **27.3** |
| `16x16` | 256 | `Vision-GDN2` (`HORIZ` / `Bidir 2B`) | 1.62 / 1.99 | 41.2 / 45.1 | 5.65 / 6.97 | 90,599 / 73,443 | 44.1 / 57.9 |
| `32x32` | 1,024 | PyTorch Ref (`Unfused` / `Compiled`) | 17.15 / 2.99 | 254.1 / 107.6 | 47.75 / 14.69 | 42,890 / 139,372 | 742.3 / 295.1 |
| `32x32` | 1,024 | ViT Attention (`Eager` / `SDPA`) | 1.88 / **0.63** | 170.3 / **42.2** | 5.61 / **2.98** | 364,751 / **686,151** | 260.6 / **51.7** |
| `32x32` | 1,024 | `Vision-GDN2` (`DIAG_ANTI` / `HORIZ` / `Bidir 2B`) | 2.62 / 3.34 / 5.20 | 60.4 / 60.4 / 79.6 | 8.92 / 11.32 / 16.28 | 229,474 / 180,983 / 125,826 | 95.8 / 95.8 / 143.2 |
| `64x64` | 4,096 | PyTorch Ref (`Unfused` / `Compiled`) | 58.27 / 14.52 | 910.4 / 311.8 | 230.70 / 106.96 | 35,510 / 76,588 | 2,897.9 / 1,107.1 |
| `64x64` | 4,096 | ViT Attention (`Eager` / `SDPA`) | 29.38 / **6.09** | 2,115.3 / **81.2** | 78.66 / 29.42 | 104,144 / 278,455 | 3,664.0 / **136.5** |
| `64x64` | 4,096 | `Vision-GDN2` (`VERT` / `HORIZ` / `Bidir 2B`) | 7.14 / 7.40 / 12.59 | 98.7 / 98.6 / 102.0 | **27.80** / 28.09 / 50.71 | **294,709** / 291,672 / 161,543 | 208.7 / 208.6 / 240.9 |
| `128x128` | 16,384 | PyTorch Ref (`Unfused`) / ViT (`Eager`) | 250.34 / OOM | 3,531.8 / - | 1,582.47 / OOM | 20,707 / - | 11,522.6 / - |
| `128x128` | 16,384 | ViT Attention (`SDPA`) | 99.15 | 255.7 | 440.72 | 74,351 | 486.5 |
| `128x128` | 16,384 | `Vision-GDN2 SEQ_FWD` | 35.11 | **166.1** | 114.86 | 285,289 | **485.7** |
| `128x128` | 16,384 | `Vision-GDN2 VERT_FWD` / `HORIZ_FWD` | **34.63** / 38.27 | 172.3 / 172.1 | **111.73** / 113.40 | **293,273** / 288,948 | 486.3 / 486.1 |
| `128x128` | 16,384 | `Vision-GDN2 Bidir HORIZ (2B)` | 63.25 | 173.0 | 216.16 | 151,593 | 759.7 |

### Part B: Uniform Stack Comparison (`2N` Unidir vs `N` Bidir vs `ViT`, `B=2`, `d_model=768`, `SwiGLU=3072`, `H_q=8`, `H_kv=4`)

| Grid | Model | Params (M) | Fwd (ms) | Fwd VRAM (MB) | Fwd+Bwd (ms) | Throughput (tok/s) | Fwd+Bwd VRAM (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `32x32` | `ViT Eager Stack (4L)` | 33.0 | 14.75 | 227.1 | 42.81 | 47,844 | 837.9 |
| `32x32` | `ViT SDPA Stack (4L)` | 33.0 | **9.73** | 156.1 | **31.86** | **64,272** | 401.5 |
| `32x32` | `Vision-GDN2 Unidir Stack (4L, 1-dir)` | 37.0 | 12.54 | **133.7** | 40.94 | 50,024 | **280.4** |
| `32x32` | `Vision-GDN2 Unidir Stack (8L, 1-dir)` | 74.0 | 24.68 | 205.9 | 82.20 | 24,916 | 500.9 |
| `32x32` | `Vision-GDN2 Bidir Stack (4L, 2-dir)` | 37.0 | 19.45 | 134.0 | 49.26 | 41,572 | 302.3 |
| `64x64` | `ViT Eager Stack (4L)` | 33.0 | 141.62 | 2,196.7 | 385.27 | 21,263 | 9,187.2 |
| `64x64` | `ViT SDPA Stack (4L)` | 33.0 | 56.23 | 372.7 | 199.90 | 40,981 | 1,326.5 |
| `64x64` | `Vision-GDN2 Unidir Stack (4L, 1-dir)` | 37.0 | **46.90** | **292.6** | **152.31** | **53,785** | **834.2** |
| `64x64` | `Vision-GDN2 Unidir Stack (8L, 1-dir)` | 74.0 | 95.12 | 363.4 | 314.17 | 26,075 | 1,466.2 |
| `64x64` | `Vision-GDN2 Bidir Stack (4L, 2-dir)` | 37.0 | 55.83 | 293.1 | 214.97 | 38,107 | 915.6 |

### Part C: 4-Stage Hierarchical Vision Backbone (`2x2` Patch Merging, `dims=[128,256,512,768]`, `q_heads=[2,4,8,12]`, `kv_heads=[2,2,4,6]`, `B=2`)

| Stage | Model | Params (M) | Fwd (ms) | Fwd VRAM (MB) | Fwd+Bwd (ms) | Throughput (tok/s) | Fwd+Bwd VRAM (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Stage4-64` | `ViT SDPA Backbone (10L [2,2,4,2])` | 38.2 | **8.12** | 141.3 | **29.84** | **274,554** | 339.7 |
| `Stage4-64` | `Vision-GDN2 Unidir Backbone (20L [4,4,8,4], 1-dir)` | 86.2 | 52.62 | 216.9 | 141.39 | 57,939 | 520.9 |
| `Stage4-64` | `Vision-GDN2 Bidir Backbone (10L [2,2,4,2], 2-dir)` | 44.2 | 19.93 | **136.5** | 72.45 | 113,064 | **307.6** |
| `Stage4-128` | `ViT SDPA Backbone (10L [2,2,4,2])` | 38.2 | 70.85 | 290.1 | 282.53 | 115,979 | 968.3 |
| `Stage4-128` | `Vision-GDN2 Unidir Backbone (20L [4,4,8,4], 1-dir)` | 86.2 | 78.31 | 259.5 | 239.61 | 136,753 | 1,186.6 |
| `Stage4-128` | `Vision-GDN2 Bidir Backbone (10L [2,2,4,2], 2-dir)` | 44.2 | **55.77** | **179.9** | **181.02** | **181,021** | **751.4** |

### Why Vision-GDN2 Loses in Short/Stage-Small Regimes (and Where It Wins) — Literature & Architectural Analysis

The benchmark exhibits a clear **hardware cross-over boundary**: `ViT SDPA` wins on latency at short grids (`14x14 .. 32x32`), single-layer non-MLP VRAM up to `64x64`, and `Stage4-64` hierarchical speed, whereas `Vision-GDN2` wins decisively on **4-layer stacks (`64x64`: `834.2 vs 1,326.5 MB`, `1.31×` faster)**, **`128x128` token mixing (`3.94×` faster unidir, `2.04×` faster bidir, `172 vs 255.7 MB` Fwd VRAM)**, and **`Stage4-128` (`10L Bidir` is `1.56×` faster and uses `22.4%` less Fwd+Bwd VRAM than `10L SDPA`)**. Four documented mechanisms explain every gap:

1. **Short-sequence kernel pipeline vs. SRAM-fused GEMM (`14x14 .. 32x32` & `Stage4-64` speed loss):**
   As shown in **Vision Mamba (Vim)** (Zhu et al., ICML 2024, [arXiv:2401.09417](https://arxiv.org/abs/2401.09417)), **VMamba** (Liu et al., NeurIPS 2024, [arXiv:2401.10166](https://arxiv.org/abs/2401.10166)), and **MLLA** (*Demystify Mamba in Vision*, Han et al., NeurIPS 2024), GPUs saturate tensor cores fastest on large dense GEMMs, and FlashAttention/SDPA fuses $QK^\top$, softmax, and $PV$ in SRAM with minimal kernel launch overhead. When $L \in \{196, 256, 1024\}$, $O(L^2)$ attention matrices are tiny ($3.8\times 10^4 \dots 10^6$ entries), whereas a chunked `Gated DeltaNet` block executes multiple dependent stages (`W_qkv`/`W_bwf`/`W_ogate` GEMMs, causal `conv1d` + L2 norm, `gates_decay` prefix-sum, WY triangular solve `chunk_wy`, inter/intra `chunk_scan`, and `output_combine`). With only `4–16` chunks (`chunk_size=64`), launch latency and inter-kernel memory traffic dominate runtime. In **Stage4-64**, `PatchMerge2x2` shrinks spatial resolution to `32x32 -> 16x16 -> 8x8` after Stage 1, so 8 of 10 blocks execute below the cross-over length; at **Stage4-128** (`128x128 -> 64x64 -> ...`), Stages 1–2 run above the cross-over (`L >= 4096`) and flip the winner (`181.02 ms` Bidir vs. `282.53 ms` SDPA).
   - Note also why **GLA** ([arXiv:2312.06635](https://arxiv.org/abs/2312.06635)) / **ViG** ([arXiv:2405.18425](https://arxiv.org/abs/2405.18425)) cross over slightly earlier in pure throughput: standard GLA lacks Gated DeltaNet's targeted Delta Rule update (`beta * k * k^T` Householder-like WY solve), which **Gated Delta Networks** (Yang et al., [arXiv:2412.06464](https://arxiv.org/abs/2412.06464)) introduces for stronger associative recall at the cost of the `chunk_wy` triangular solve and extra recurrence kernels.

2. **Single-layer Fwd+Bwd VRAM without MLP (`Part A`: `208.6 MB` vs `136.5 MB` at `64x64`, `~486 MB` parity at `128x128`):**
   FlashAttention/SDPA avoids materializing the $L \times L$ attention map and keeps only `(Q, K, V, O, logsumexp)` ($O(L \cdot D)$ linear in token count). By contrast, chunkwise **Gated DeltaNet** ([arXiv:2412.06464](https://arxiv.org/abs/2412.06464)) maintains matrix states $S \in \mathbb{R}^{H_{kv} \times N_c \times 64 \times 64}$ (FP32) and residuals $R \in \mathbb{R}^{H_{kv} \times N_c \times 64 \times 64}$ (FP16) plus `O_raw`/`o_rstd`, and backward recomputation materializes transient `chunk_wy` ($A_{64\times 64}$) and gradient buffers (`dS`, `dR`). On a single mixer layer without SwiGLU MLP, those constant-factor chunkwise tensors outweigh `(Q, K, V, O)` up to `L=4096`, tie SDPA at `128x128` (`486 MB`), and win sharply once MLP/multi-layer activations dominate (**Part B `64x64`**: `834.2 vs 1,326.5 MB`; **Part C `Stage4-128`**: `751.4 vs 968.3 MB`) or in **Forward-Only** (`128x128`: `172.1 vs 255.7 MB`).

3. **Why `2N` Unidir (`8L` / `20L`) loses in both latency and VRAM to `N` Bidir (`4L` / `10L`):**
   Consistent with bidirectional SSM/GLA findings in **Vim** ([arXiv:2401.09417](https://arxiv.org/abs/2401.09417)) and **ViG** ([arXiv:2405.18425](https://arxiv.org/abs/2405.18425)), obtaining two-way context by doubling layer depth (`2N` unidirectional layers) doubles the total parameters (`74.0M` vs `37.0M` in Part B; `86.2M` vs `44.2M` in Part C), doubles all RMSNorm + SwiGLU MLP + linear projections, and doubles saved layer activations for autograd (`1,466.2 vs 915.6 MB` at `64x64`; `1,186.6 vs 751.4 MB` at `Stage4-128`). Single-launch `2B` bidirectional execution shares `W_proj`, `conv_weight`, `W_out`, and MLP across forward and reverse scans, delivering full bidirectional coverage at lower VRAM and faster step time (`49.26 vs 82.20 ms` in `32x32`, `181.02 vs 239.61 ms` in `Stage4-128`).

4. **Bidirectional `2B` factor vs. Unidir single-layer (`Part A`: `1.8×–1.9×` step time, `~1.56×` VRAM at `128x128`):**
   Packing both forward and reverse directions into a `2B` batch doubles the scan sequence tokens ($N_{\text{scan}} = 2L$) for `conv_act_l2`, `gates_decay`, `chunk_wy`, and `chunk_scan` as well as `(S_list, R_list, O_raw)` saved for backward. Unlike 4-way **SS2D** in **VMamba** (which pays ~`4×` core scan cost), single-launch `2B` bounds this to `< 2×` on token mixers and only `+9.7%` Fwd+Bwd VRAM over unidir in the 4-layer SwiGLU stack (`915.6 vs 834.2 MB` at `64x64`).

### CLI & Nsight Compute reproduction

```bash
python tests/bench_vision.py --save-plot assets/vision_benchmark.png --save-md benchmark/vision_results.md --save-json benchmark/vision_results.json
```

[benchmark/demo.ipynb](benchmark/demo.ipynb) also includes automated `ncu --set full --import-source yes` commands targeting all 17 custom Vision CUDA kernels across `src/scan_perm_{fwd,bwd}.cu`, `src/vision_proj_conv_prep_{fwd,bwd}.cu`, and `src/vision_output_combine_{fwd,bwd}.cu` (`benchmark/*.ncu-rep`).

---

## Installation

### Requirements

- **GPU:** NVIDIA Turing (`SM75`, such as Tesla T4) or compatible CUDA GPU
- **Software:** Python `>= 3.13`, CUDA Toolkit `>= 11.8`, PyTorch `>= 2.0`, `setuptools >= 61.0`, `wheel`, `ninja`
- **Pinned core dependency:** `deltanet_v2 == 2.0.0` from [Varlen-Gated-DeltaNet](https://github.com/CBG6682/Varlen-Gated-DeltaNet/tree/168fffe69220ce52b04264236791803ae7265041) (commit `168fffe`, enforced at import time)

### Option 1: reuse pre-built wheels (`wheels/`)

`wheels/` bundles pre-compiled wheels for both the pinned core dependency (`deltanet_v2-2.0.0-py3-none-any.whl`) and `vision_deltanet`. When a compatible `vision_deltanet-*.whl` exists in `wheels/`, [setup.py](setup.py) extracts `vision_deltanet/_C*.so` automatically instead of invoking `nvcc`, and [benchmark/demo.ipynb](benchmark/demo.ipynb) reuses both wheels when compatible or rebuilds any missing/incompatible wheel into `wheels/`:

```bash
git clone --recursive https://github.com/CBG6682/Vision-Gated-DeltaNet.git
cd Vision-Gated-DeltaNet
pip install --force-reinstall --no-deps --no-build-isolation wheels/*.whl
```

### Option 2: compile from CUDA source

Install the pinned `deltanet_v2==2.0.0` dependency first (either via `wheels/deltanet_v2-2.0.0-py3-none-any.whl` or pinned commit in [requirements.txt](requirements.txt)), then force source compilation (`FORCE_REBUILD=1`):

```bash
git clone --recursive https://github.com/CBG6682/Vision-Gated-DeltaNet.git
cd Vision-Gated-DeltaNet
pip install -r requirements.txt

# Compile CUDA/CuTe extension in editable mode (cap parallel jobs for T4/Colab RAM)
FORCE_REBUILD=1 MAX_JOBS=2 pip install --no-deps --no-build-isolation -e .

# Optional: package a reusable vision_deltanet wheel into wheels/ alongside deltanet_v2
FORCE_REBUILD=1 MAX_JOBS=2 pip wheel --no-deps --no-build-isolation -w wheels .
```

---

## Quick start

### Dense 4D vision tensor with `VisionDeltaBlock`

```python
import torch
from vision_deltanet import ScanMode, VisionDeltaBlock

block = VisionDeltaBlock(
    d_model=256,
    num_q_heads=4,
    num_kv_heads=2,
    scan_mode=ScanMode.ZIGZAG_HORIZ_FWD,
    bidirectional=True,
    hidden_dim=1024,
).cuda().half()

x = torch.randn(4, 28, 28, 256, device="cuda", dtype=torch.float16)
y = block(x)  # sliced-projection + in-place output combine kernel path
print(y.shape)  # torch.Size([4, 28, 28, 256])
```

### Multi-layer alternating zigzag stack

```python
import torch
from vision_deltanet import ScanMode, VisionDeltaNetStack

stack = VisionDeltaNetStack(
    depth=4,
    d_model=256,
    num_q_heads=4,
    num_kv_heads=2,
    scan_schedule=[
        ScanMode.ZIGZAG_HORIZ_FWD,
        ScanMode.ZIGZAG_VERT_FWD,
        ScanMode.ZIGZAG_DIAG_MAIN_FWD,
        ScanMode.ZIGZAG_DIAG_ANTI_FWD,
    ],
    bidirectional=True,
).cuda().half()

x = torch.randn(2, 56, 56, 256, device="cuda", dtype=torch.float16)
y = stack(x)
print(y.shape)  # torch.Size([2, 56, 56, 256])
```

### Multi-resolution packed varlen tokens

```python
import torch
from vision_deltanet import ScanMode, VisionDeltaBlock

block = VisionDeltaBlock(
    d_model=256,
    num_q_heads=4,
    num_kv_heads=2,
    scan_mode=ScanMode.ZIGZAG_DIAG_ANTI_REV,
    bidirectional=True,
).cuda().half()

grid_hw = torch.tensor([[14, 14], [28, 20]], device="cuda", dtype=torch.int32)
lengths = grid_hw[:, 0] * grid_hw[:, 1]
cu_seqlens = torch.cat([torch.zeros(1, device="cuda", dtype=torch.int32), lengths.cumsum(0, dtype=torch.int32)])
x_packed = torch.randn(int(cu_seqlens[-1]), 256, device="cuda", dtype=torch.float16)

y_packed = block(x_packed, cu_seqlens=cu_seqlens, grid_hw=grid_hw)
print(y_packed.shape)  # torch.Size([756, 256])
```

---

## Project structure

```text
Vision-Gated-DeltaNet/
├── assets/                          # Animated title SVG (sky-blue theme) & generated benchmark plots
├── benchmark/
│   └── demo.ipynb                   # End-to-end Colab/T4 setup, tests, NCU profiling & benchmark notebook
├── include/
│   ├── vision_deltanet_common.cuh   # Host-safe enums, strides, constants & CUDA helpers
│   └── vision_deltanet_ops.cuh      # C++ declarations for all Vision & sliced/in-place operators
├── src/
│   ├── binding.cpp                  # PyTorch dispatcher (TORCH_LIBRARY) & pybind11 bindings
│   ├── scan_perm_fwd.cu             # Varlen scan permutation & forward gather/dual-gather kernels
│   ├── scan_perm_bwd.cu             # Backward gather & dual-gather gradient kernels
│   ├── vision_proj_conv_prep_fwd.cu # Sliced conv1d + L2 + gates/beta_guard + permutation forward
│   ├── vision_proj_conv_prep_bwd.cu # In-place conv dx + gates + bwf dual-merge backward kernels
│   ├── vision_output_combine_fwd.cu # In-place output combine + RMSNorm/SwiGLU forward
│   └── vision_output_combine_bwd.cu # In-place out-norm/SwiGLU merge + core output combine bwd
├── tests/
│   ├── utils.py                     # Parity assertions, gradient checks & CUDA graph benchmarking helpers
│   ├── test_correctness.py          # Suites 1-4: ScanMode bijection, ref parity, tiling & determinism tests
│   └── bench_vision.py              # Parts A/B/C benchmarks: token mixer, 4L/8L stacks & 4-stage backbones
├── vision_deltanet/
│   ├── __init__.py                  # Public exports (ScanMode, VisionDeltaBlock, VisionDeltaNetStack, ...)
│   ├── scan.py                      # ScanMode enum, reference CPU bijections & VisionScanCache
│   ├── ops.py                       # Autograd VisionDeltaBlockFn, register_fake, tiling & in-place dispatch
│   └── model.py                     # VisionDeltaBlock & VisionDeltaNetStack nn.Modules
├── wheels/                          # Pre-built wheels (deltanet_v2-2.0.0 & vision_deltanet)
├── setup.py                         # Wheel reuse / SM75 CUDA+CuTe extension builder
├── pyproject.toml
├── requirements.txt
└── LICENSE                          # Apache License 2.0
```

---

## License

This project is licensed under the **Apache License 2.0**. See [LICENSE](LICENSE) for details.
