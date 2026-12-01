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

Both runtime modes reuse the core chunkwise WY factorization and chunk scan operators (`torch.ops.deltanet.*`) from `Varlen-Gated-DeltaNet` and register fake meta kernels via `torch.library.register_fake` for `torch.compile`.

### Phase 1: token-boundary permutation (`impl="boundary_perm"`)

Computes `(perm, inv_perm, cu_seqlens_eff)` on GPU with `kernel_vision_build_scan_perm`, applies 128-bit vectorized row gathers (`kernel_vision_gather_rows_fwd/bwd`) into scan order around `torch.ops.deltanet.*`, and merges bidirectional streams back to raster order without atomics via `kernel_vision_dual_gather_add_fwd/bwd`.

### Phase 2: fused boundary epilogue & merge (`impl="fused"`, default)

Eliminates intermediate `2B` projection (`proj_2b`) and output token (`out_tok_2b`) buffers and eliminates `atomicAdd` on `d_proj` through 11 fused boundary CUDA/CuTe kernels across two stages:

1. **Projection-to-scan input boundary (`vision_proj_conv_prep_{fwd,bwd}`):** Computes `conv_act_l2_perm` (`11,264 B` SMEM), `gates_decay_betaguard_perm` (`16,384 B` SMEM), backward `conv_dx_gather` (`2,048 B` SMEM), `gates_decay_perm_bwd` (`16,400 B` SMEM), and `bwf_dual_merge_bwd` directly from `[total_L, proj_dim]` into scan order.
2. **Core-to-raster output combine (`vision_output_combine_{fwd,bwd}`):** Fuses `output_combine_fwd` (`32,768 B` SMEM), `out_norm_swiglu_merge_fwd`, backward `out_norm_swiglu_merge_bwd` (`4,096 B` SMEM), `output_combine_dR_dS_dQinter_bwd` (`32,768 B` SMEM), and `output_combine_intra_dqk_bwd` (`32,768 B` SMEM) directly across scan-to-raster indices.

### Known kernel constraints & design tradeoffs

- **Core shape constraints:** Custom kernels require `d_k == 64`, `d_v == 64`, `chunk_size == 64`, `conv_size == 4`, `D % 8 == 0`, FP16 inputs/weights with FP32 gates and recurrent states, and compute capability `SM75` (`sm_75` / `compute_75` PTX). Unidirectional `SEQ_FWD` falls back directly to the zero-overhead unpermuted `deltanet_v2` fast path.
- **Phase 1 vs. Phase 2 memory tradeoff:** `boundary_perm` allocates `2B` temporary projection and token-output buffers when `bidirectional=True`, whereas `fused` reads `[total_L, ...]` directly with shared weights via bijective indices at the cost of non-coalesced permutation reads on irregular diagonal patterns.
- **Varlen metadata note:** Packed varlen execution reads `cu_seqlens` bounds on host to size batch metadata (`num_seqs`, `total_L`), whereas dense `(B, H, W, C)` shapes without `grid_hw` cache host geometry by `(B, H, W)`.

---

## Benchmarks & profiling

> [!NOTE]
> CUDA compilation, correctness tests, Nsight Compute (`ncu`) traces, and SM75 timing runs are configured via [benchmark/demo.ipynb](benchmark/demo.ipynb) and have not yet been executed in this code-only environment. Run the notebook or CLI commands below on a Turing GPU (such as Colab Tesla T4) to populate `assets/vision_benchmark.png`, `.ncu-rep` profiles, and measured latency tables.

### Correctness & A/B parity suites

[tests/test_correctness.py](tests/test_correctness.py) covers four verification suites across all 10 `ScanMode` values, bidirectional `2B` pairing, multi-resolution packed varlen batches, `torch.compile` fake-tensor checks, Phase 2 vs. Phase 1 Fwd+Bwd parity, and 20x bitwise determinism:

```bash
python tests/test_correctness.py
```

### Benchmark & Nsight Compute workflow

[tests/bench_vision.py](tests/bench_vision.py) benchmarks single-layer Fwd+Bwd latency and peak VRAM against a dense PyTorch SDPA + SwiGLU baseline across resolutions (`14x14` to `128x128`) and a 4-layer alternating `VisionDeltaNetStack`:

```bash
# Single-resolution or full sweep with Phase 1 vs Phase 2 comparison
python tests/bench_vision.py --ab-phases --save-plot assets/vision_benchmark.png --save-md benchmark/vision_results.md --save-json benchmark/vision_results.json
```

[benchmark/demo.ipynb](benchmark/demo.ipynb) also includes automated `ncu --set full --import-source yes` commands targeting all 16 custom Vision CUDA kernels across `src/scan_perm_{fwd,bwd}.cu`, `src/vision_proj_conv_prep_{fwd,bwd}.cu`, and `src/vision_output_combine_{fwd,bwd}.cu` (`benchmark/*.ncu-rep`).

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
y = block(x, kernel_impl="auto")  # uses fused Phase 2 ops when compiled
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
│   └── vision_deltanet_ops.cuh      # C++ declarations for all Phase 1 & Phase 2 operators
├── src/
│   ├── binding.cpp                  # PyTorch dispatcher (TORCH_LIBRARY) & pybind11 bindings
│   ├── scan_perm_fwd.cu             # Phase 1 varlen scan permutation & forward gather/dual-gather kernels
│   ├── scan_perm_bwd.cu             # Phase 1 backward gather & dual-gather gradient kernels
│   ├── vision_proj_conv_prep_fwd.cu # Phase 2 fused conv1d + L2 + gates/beta_guard + permutation forward
│   ├── vision_proj_conv_prep_bwd.cu # Phase 2 backward conv dx + gates + bwf dual-merge kernels
│   ├── vision_output_combine_fwd.cu # Phase 2 fused WY/scan output combine + RMSNorm/SwiGLU forward
│   └── vision_output_combine_bwd.cu # Phase 2 fused output combine & norm/SwiGLU backward kernels
├── tests/
│   ├── utils.py                     # Parity assertions, gradient checks & CUDA graph benchmarking helpers
│   ├── test_correctness.py          # Suites 1-4: ScanMode bijection, ref/Phase1/Phase2 & determinism tests
│   └── bench_vision.py              # SDPA/SwiGLU vs VisionDeltaBlock/Stack benchmark & Phase 1/2 comparison
├── vision_deltanet/
│   ├── __init__.py                  # Public exports (ScanMode, VisionDeltaBlock, VisionDeltaNetStack, ...)
│   ├── scan.py                      # ScanMode enum, reference CPU bijections & VisionScanCache
│   ├── ops.py                       # Autograd VisionDeltaBlockFn, register_fake & boundary_perm/fused dispatch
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
