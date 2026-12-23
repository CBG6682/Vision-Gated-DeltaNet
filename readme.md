<h1 align="center">
  <img src="Assets/title.svg" alt="Vision-Gated-DeltaNet" width="720">
</h1>

<p align="center"><em>Bidirectional Sequence and Multi-Directional Zigzag Vision Gated DeltaNet-2 Benchmarks on NVIDIA Turing (SM75)</em></p>

<p align="center">
  <img src="https://img.shields.io/github/license/CBG6682/Vision-Gated-DeltaNet?style=flat&logo=opensourceinitiative&logoColor=white&labelColor=454545&color=E91E63" alt="license">
  <img src="https://img.shields.io/github/last-commit/CBG6682/Vision-Gated-DeltaNet?style=flat&logo=git&logoColor=white&labelColor=454545&color=E91E63" alt="last commit">
  <img src="https://img.shields.io/github/languages/top/CBG6682/Vision-Gated-DeltaNet?style=flat&labelColor=454545&color=E91E63" alt="top language">
  <img src="https://img.shields.io/github/languages/count/CBG6682/Vision-Gated-DeltaNet?style=flat&labelColor=454545&color=E91E63" alt="languages">
</p>

<p align="center"><em>Built with the tools and technologies:</em></p>

<p align="center">
  <img src="https://img.shields.io/badge/CUDA-76B900.svg?style=flat&logo=nvidia&logoColor=white" alt="CUDA">
  <img src="https://img.shields.io/badge/C%2B%2B-00599C.svg?style=flat&logo=cplusplus&logoColor=white" alt="C++">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C.svg?style=flat&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Python-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python">
</p>

<details>
<summary><b>Table of Contents</b></summary>

- [Overview](#overview)
- [Benchmarks](#benchmarks)
- [Performance analysis and limits](#performance-analysis-and-limits)
- [Installation](#installation)
- [Quick start](#quick-start)
- [License](#license)

</details>

---

## Overview

`vision_deltanet` extends [Varlen-Gated-DeltaNet](https://github.com/CBG6682/Varlen-Gated-DeltaNet) (`deltanet_v2`) to vision backbones and bidirectional sequence modeling on NVIDIA Turing (`SM75`) GPUs. This repository focuses on reproducible throughput, latency, and peak VRAM benchmarks against PyTorch baselines and ViT attention (`Eager` and `SDPA`).

- **Multi-directional coverage:** Supports 10 `ScanMode` traversals (1D sequence plus horizontal, vertical, main-diagonal, and anti-diagonal 2D zigzag scans) in forward or reverse directions.
- **Bidirectional mode:** Setting `bidirectional=True` pairs a scan mode with its reverse complement under shared layer parameters (`Bidir 2B` in benchmark tables).
- **Dense and packed inputs:** Runs on dense `(B, H, W, C)` or `(B, L, C)` tensors and multi-resolution packed varlen inputs via `(cu_seqlens, grid_hw)`.

### Scan modes

| `ScanMode` | ID | Axis and traversal | Reverse complement |
| :--- | ---: | :--- | :--- |
| `SEQ_FWD` / `SEQ_REV` | `0` / `1` | Left-to-right 1D sequence | Right-to-left (`1` / `0`) |
| `ZIGZAG_HORIZ_FWD` / `ZIGZAG_HORIZ_REV` | `2` / `3` | Alternating snake along patch rows (`0 .. H-1`) | Reversed row snake (`3` / `2`) |
| `ZIGZAG_VERT_FWD` / `ZIGZAG_VERT_REV` | `4` / `5` | Alternating snake along patch columns (`0 .. W-1`) | Reversed column snake (`5` / `4`) |
| `ZIGZAG_DIAG_MAIN_FWD` / `ZIGZAG_DIAG_MAIN_REV` | `6` / `7` | Snake along `i - j = const` diagonals for any `(H, W)` | Reversed main diagonal (`7` / `6`) |
| `ZIGZAG_DIAG_ANTI_FWD` / `ZIGZAG_DIAG_ANTI_REV` | `8` / `9` | Snake along `i + j = const` diagonals for any `(H, W)` | Reversed anti-diagonal (`9` / `8`) |

---

## Benchmarks

All measurements were recorded on **NVIDIA Tesla T4 (`SM75`, Turing, 15 GiB VRAM)** using **PyTorch `2.14.1+cu130`**, **CUDA `13.0`**, and **FP16** (`B=2`, `H_q=8`, `d_k=d_v=64`) via [benchmark/demo.ipynb](benchmark/demo.ipynb) and [tests/bench_vision.py](tests/bench_vision.py). Best value per grid or stage group is **bolded**.

<p align="center">
  <img src="Assets/vision_benchmark.png" alt="Vision-Gated-DeltaNet SM75 benchmark results across Parts A, B, and C" width="85%">
</p>

### Part A: single-layer token-mixer scaling (`B=2`, `d_model=768`, `H_q=H_kv=8`, `FP16`)

| Grid | `L` | Method | Fwd (ms) `↓` | Fwd VRAM (MB) `↓` | Fwd+Bwd (ms) `↓` | Throughput (tok/s) `↑` | Fwd+Bwd VRAM (MB) `↓` |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `14x14` | 196 | PyTorch Ref (`Unfused` / `Compiled`) | 9.50 / 1.58 | 66.3 / 51.2 | 28.62 / 4.80 | 13,698 / 81,638 | 195.8 / 91.8 |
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

### Part B: uniform stack comparison (`B=2`, `d_model=768`, `SwiGLU=3072`, `H_q=8`, `H_kv=4`)

| Grid | Model | Params (M) | Fwd (ms) `↓` | Fwd VRAM (MB) `↓` | Fwd+Bwd (ms) `↓` | Throughput (tok/s) `↑` | Fwd+Bwd VRAM (MB) `↓` |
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

### Part C: 4-stage hierarchical backbone (`2x2` patch merging, `dims=[128,256,512,768]`, `q_heads=[2,4,8,12]`, `kv_heads=[2,2,4,6]`, `B=2`)

| Stage | Model | Params (M) | Fwd (ms) `↓` | Fwd VRAM (MB) `↓` | Fwd+Bwd (ms) `↓` | Throughput (tok/s) `↑` | Fwd+Bwd VRAM (MB) `↓` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Stage4-64` | `ViT SDPA Backbone (10L [2,2,4,2])` | 38.2 | **8.12** | 141.3 | **29.84** | **274,554** | 339.7 |
| `Stage4-64` | `Vision-GDN2 Unidir Backbone (20L [4,4,8,4], 1-dir)` | 86.2 | 52.62 | 216.9 | 141.39 | 57,939 | 520.9 |
| `Stage4-64` | `Vision-GDN2 Bidir Backbone (10L [2,2,4,2], 2-dir)` | 44.2 | 19.93 | **136.5** | 72.45 | 113,064 | **307.6** |
| `Stage4-128` | `ViT SDPA Backbone (10L [2,2,4,2])` | 38.2 | 70.85 | 290.1 | 282.53 | 115,979 | 968.3 |
| `Stage4-128` | `Vision-GDN2 Unidir Backbone (20L [4,4,8,4], 1-dir)` | 86.2 | 78.31 | 259.5 | 239.61 | 136,753 | 1,186.6 |
| `Stage4-128` | `Vision-GDN2 Bidir Backbone (10L [2,2,4,2], 2-dir)` | 44.2 | **55.77** | **179.9** | **181.02** | **181,021** | **751.4** |

### Numerical parity checks

[tests/test_correctness.py](tests/test_correctness.py) passes all 4 verification suites across all 10 `ScanMode` values, bidirectional `2B` pairing, multi-resolution packed varlen batches, `torch.compile`, and CUDA Graphs:

- **Forward parity:** `max rel_l2 = 0.000e+00` on `2x16x16` and `2x64x64` under `torch.no_grad()`.
- **Backward gradient parity:** `max rel_l2 <= 7.173e-04` across `2x64x80` and `1x128x128`.
- **64x64 peak VRAM sanity check:** `126.9 MB` (fwd-only) and `248.9 MB` (fwd+bwd) vs `176.0 MB` (`SDPA` fwd+bwd).

---

## Performance analysis and limits

The measured data shows a clear resolution cross-over on `SM75` between `ViT SDPA` and `Vision-GDN2`.

### Where `Vision-GDN2` wins and loses

- **Short grids (`14x14` to `32x32`, single layer):** `ViT SDPA` wins both latency (`1.20–2.98 ms` vs `5.52–16.28 ms` Fwd+Bwd) and peak VRAM (`25.9–51.7 MB` vs `41.3–143.2 MB`).
- **Mid-resolution single layer (`64x64`, `L=4,096`):** `Vision-GDN2 VERT` edges ahead in Fwd+Bwd speed (`27.80 ms` vs `29.42 ms`, `294,709` vs `278,455 tok/s`), while `ViT SDPA` keeps lower Fwd+Bwd VRAM (`136.5 MB` vs `208.6 MB`).
- **High-resolution single layer (`128x128`, `L=16,384`):** `Vision-GDN2` is `3.94×` faster unidir (`111.73 ms` vs `440.72 ms`) and `2.04×` faster bidir (`216.16 ms` vs `440.72 ms`), while cutting forward VRAM (`166.1–173.0 MB` vs `255.7 MB`). Unidir matches `SDPA` Fwd+Bwd VRAM (`485.7–486.3 MB` vs `486.5 MB`); `ViT Eager` hits `OOM`.
- **Uniform 4-layer stacks (`Part B`):** At `32x32`, `Vision-GDN2` already lowers VRAM (`280.4–302.3 MB` vs `401.5 MB`) while trailing `SDPA` in speed. At `64x64`, `4L Unidir` is `1.31×` faster (`152.31 ms` vs `199.90 ms`) and uses `37.1%` less Fwd+Bwd VRAM (`834.2 MB` vs `1,326.5 MB`); `4L Bidir` uses `915.6 MB` (`+9.8%` vs unidir) and matches `SDPA` forward latency (`55.83 ms` vs `56.23 ms`).
- **4-stage hierarchical backbones (`Part C`):** At `Stage4-64`, `ViT SDPA` is faster (`29.84 ms` vs `72.45 ms` bidir) while `10L Bidir` saves VRAM (`307.6 MB` vs `339.7 MB`). At `Stage4-128`, `10L Bidir` is `1.56×` faster (`181.02 ms` vs `282.53 ms`) and uses `22.4%` less Fwd+Bwd VRAM (`751.4 MB` vs `968.3 MB`).

### Regime drivers

- **Short-sequence overhead:** At `L <= 1,024`, quadratic attention matrices are small relative to chunked sequence-model overhead (`4–16` chunks at `chunk_size=64`), consistent with observations in **Vision Mamba** ([arXiv:2401.09417](https://arxiv.org/abs/2401.09417)), **VMamba** ([arXiv:2401.10166](https://arxiv.org/abs/2401.10166)), and **Gated Delta Networks** ([arXiv:2412.06464](https://arxiv.org/abs/2412.06464)). In `Stage4-64`, `2x2` patch merging shrinks later stages to `32x32`, `16x16`, and `8x8`, keeping 8 of 10 blocks below the cross-over length.
- **Single-layer vs multi-layer VRAM:** Without an MLP, recurrent matrix states outweigh `SDPA` activation memory up to `L=4,096` and tie at `L=16,384` (`~486 MB`). Once SwiGLU MLP and multi-layer activations dominate (`Part B` at `64x64`, `Part C` at `Stage4-128`), `Vision-GDN2` uses less total peak VRAM.
- **`N` bidirectional vs `2N` unidirectional:** Obtaining two-way context by doubling depth (`8L` / `20L`) doubles parameters (`74.0M` vs `37.0M`; `86.2M` vs `44.2M`) and layer activations. Shared-weight `Bidir 2B` lowers both latency (`49.26` vs `82.20 ms` at `32x32`; `181.02` vs `239.61 ms` at `Stage4-128`) and VRAM (`915.6` vs `1,466.2 MB` at `64x64`; `751.4` vs `1,186.6 MB` at `Stage4-128`).
- **Bidirectional scaling factor:** Doubling scan direction tokens increases single-layer `Part A` latency by `1.8×–1.9×` and `128x128` Fwd+Bwd VRAM by `~1.56×` (`759.7` vs `486.1 MB`), compared to `+9.8%` Fwd+Bwd VRAM in the 4-layer SwiGLU stack (`915.6` vs `834.2 MB` at `64x64`).

### Hardware and shape limits

- **Target architecture:** Built and benchmarked specifically for NVIDIA Turing (`SM75`, Tesla T4, 15 GiB VRAM); performance on Ampere/Hopper GPUs is unmeasured here.
- **Fixed dimensions and dtypes:** Requires `d_k == 64`, `d_v == 64`, `chunk_size == 64`, `conv_size == 4`, `D % 8 == 0`, and `FP16` inputs and weights with `FP32` gates and recurrent states.
- **Regime boundary:** On `SM75`, use `ViT SDPA` for small grids (`<= 32x32`) or `Stage4-64` latency-bound workloads; use `Vision-GDN2` (preferring `N` bidirectional over `2N` unidirectional) for `L >= 4,096` stacks, `128x128` token mixers, and `Stage4-128` hierarchical backbones.

---

## Installation

### Requirements

- **GPU:** NVIDIA Turing (`SM75`, such as Tesla T4) or compatible CUDA GPU
- **Software:** Python `>= 3.13`, CUDA Toolkit `>= 11.8`, PyTorch `>= 2.0`, `setuptools >= 61.0`, `wheel`, `ninja`
- **Core dependency:** `deltanet_v2 == 2.0.0` pinned to [Varlen-Gated-DeltaNet](https://github.com/CBG6682/Varlen-Gated-DeltaNet/tree/b5ca35c871d6ea21724c4063e2aa73f9c10e23e8) (`b5ca35c`)

### Option 1: install pre-built wheels

`wheels/` bundles `deltanet_v2-2.0.0-cp313-cp313-linux_x86_64.whl` and `vision_deltanet-0.1.0-py3-none-any.whl`:

```bash
git clone --recursive https://github.com/CBG6682/Vision-Gated-DeltaNet.git
cd Vision-Gated-DeltaNet
pip install --force-reinstall --no-deps --no-build-isolation wheels/*.whl
```

### Option 2: build from source

Install the pinned `deltanet_v2` dependency from [requirements.txt](requirements.txt), then build via [setup.py](setup.py):

```bash
git clone --recursive https://github.com/CBG6682/Vision-Gated-DeltaNet.git
cd Vision-Gated-DeltaNet
pip install -r requirements.txt

FORCE_REBUILD=1 MAX_JOBS=2 pip install --no-deps --no-build-isolation -e .
```

---

## Quick start

### Dense 4D block usage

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
y = block(x)
print(y.shape)  # torch.Size([4, 28, 28, 256])
```

### Multi-layer stack and packed varlen usage

```python
import torch
from vision_deltanet import ScanMode, VisionDeltaBlock, VisionDeltaNetStack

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

### Reproduce tests and benchmarks

```bash
python tests/test_correctness.py
python tests/bench_vision.py --save-plot Assets/vision_benchmark.png --save-md benchmark/vision_results.md --save-json benchmark/vision_results.json
```

> [!NOTE]
> Running [benchmark/demo.ipynb](benchmark/demo.ipynb) also executes end-to-end setup and profiling on Colab/T4 (`SM75`).

---

## License

This project is licensed under the **Apache License 2.0**. See [LICENSE](LICENSE) for details.
