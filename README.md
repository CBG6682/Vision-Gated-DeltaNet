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

> [!NOTE]
> CUDA compilation, correctness tests, Nsight Compute (`ncu`) traces, and SM75 timing runs are configured via [benchmark/demo.ipynb](benchmark/demo.ipynb) and have not yet been executed in this code-only environment. Run the notebook or CLI commands below on a Turing GPU (such as Colab Tesla T4) to populate `assets/vision_benchmark.png`, `.ncu-rep` profiles, and measured latency tables.

### Correctness & tiling parity suites

[tests/test_correctness.py](tests/test_correctness.py) covers four verification suites across all 10 `ScanMode` values, bidirectional `2B` pairing, multi-resolution packed varlen batches, `torch.compile` fake-tensor checks, `torch.no_grad()` forward-only tiling parity, E2E head-group tiled backward gradient parity (`_FORCE_CORE_TILED`), `64x64` Peak VRAM sanity checks, and 20x bitwise determinism:

```bash
python tests/test_correctness.py
```

### Benchmark & Nsight Compute workflow

[tests/bench_vision.py](tests/bench_vision.py) benchmarks:
- **Part A (`14x14 .. 128x128`):** Single-layer Fwd (latency + VRAM) and Fwd+Bwd (latency, throughput, Peak VRAM) vs PyTorch Reference and ViT Attention (`Eager` & `SDPA`).
- **Part B (Uniform Stack with SwiGLU MLP):** `4L` ViT Eager/SDPA vs `4L`/`8L` Unidir Vision-GDN2 (`1-dir/layer`) vs `4L` Bidir Vision-GDN2 (`2-dir/layer`).
- **Part C (4-Stage Hierarchical Backbone with `2x2` Patch Merging):** `10L [2,2,4,2]` ViT SDPA vs `20L [4,4,8,4]` Unidir Vision-GDN2 vs `10L [2,2,4,2]` Bidir Vision-GDN2 at `Stage4-64` and `Stage4-128`.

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
