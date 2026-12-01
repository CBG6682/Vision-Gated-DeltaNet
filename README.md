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
  <img src="https://img.shields.io/badge/Python-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python">
</p>

<details>
<summary><b>Table of Contents</b></summary>

- [Overview](#overview)
- [Scan modes](#scan-modes)
- [Architecture and roadmap](#architecture-and-roadmap)
- [Installation](#installation)
- [Project structure](#project-structure)
- [License](#license)

</details>

---

## Overview

`vision_deltanet` extends [Varlen-Gated-DeltaNet](https://github.com/CBG6682/Varlen-Gated-DeltaNet) (`deltanet_v2`) to vision backbones and bidirectional sequence modeling on NVIDIA Turing (`SM75`) GPUs. Instead of duplicating chunkwise Tensor Core kernels per traversal pattern, all sequence and 2D zigzag traversals share a single permutation-driven runtime backed by `torch.ops.deltanet.*`.

- 🌐 **Unified scan abstraction:** Unifies 1D forward/reverse sequence scans and 4-axis forward/reverse 2D zigzag traversals through an O(1) GPU bijection table (`perm` / `inv_perm`).
- 🔄 **Single-launch bidirectional execution:** Packs forward and reverse traversals into a `2B` varlen batch with shared weights and merges directions deterministically before the output projection.
- 🧩 **Variable-resolution packing:** Operates natively on packed `cu_seqlens` tokens with per-image `grid_hw` shapes, alongside convenience wrappers for dense `(B, H, W, C)` and `(B, L, C)` tensors.
- ⚡ **Zero atomic contention:** Replaces scatter-add with bijective dual-gather-add along raster coordinates for deterministic forward and backward passes.

---

## Scan modes

Every `VisionDeltaBlock` accepts a layer-configurable traversal mode (`scan_mode`) and bidirectional toggle (`bidirectional`), both overridable at forward call time.

- **Sequence forward (`SEQ_FWD`, `0`):** Standard left-to-right 1D scan; automatically takes the zero-overhead unpermuted `deltanet_v2` path when unidirectional.
- **Sequence reverse (`SEQ_REV`, `1`):** Right-to-left 1D scan along reversed token order.
- **Horizontal zigzag (`ZIGZAG_HORIZ_FWD` `2`, `ZIGZAG_HORIZ_REV` `3`):** Row-by-row alternating snake traversal across patch rows (`0 .. H-1`), forward or reversed.
- **Vertical zigzag (`ZIGZAG_VERT_FWD` `4`, `ZIGZAG_VERT_REV` `5`):** Column-by-column alternating snake traversal across patch columns (`0 .. W-1`), forward or reversed.
- **Main-diagonal zigzag (`ZIGZAG_DIAG_MAIN_FWD` `6`, `ZIGZAG_DIAG_MAIN_REV` `7`):** Snake traversal along `i - j = const` diagonals for arbitrary rectangular `(H, W)` grids.
- **Anti-diagonal zigzag (`ZIGZAG_DIAG_ANTI_FWD` `8`, `ZIGZAG_DIAG_ANTI_REV` `9`):** JPEG-style snake traversal along `i + j = const` diagonals for arbitrary rectangular `(H, W)` grids.
- **Bidirectional pairing (`bidirectional=True`):** Runs the selected scan and its reverse complement in one `2B` kernel invocation with shared projection, convolution, and decay parameters, summing normalized outputs prior to `W_out`.

---

## Architecture and roadmap

The repository currently holds the project scaffold, dependency contracts, and verified engineering plan. Implementation proceeds in two incremental phases that reuse the core WY factorization and chunk scan operators (`torch.ops.deltanet.*`) from `Varlen-Gated-DeltaNet`.

### Phase 1: token-boundary permutation kernels

Generates varlen zigzag/sequence permutations on device and inserts vectorized 128-bit `gather_rows` and `dual_gather_add_rows` kernels at token boundaries around `torch.ops.deltanet.*`, avoiding kernel duplication while preserving exact FP32 accumulation.

### Phase 2: fused boundary epilogue and output merge

Merges permutation indexing directly into custom `vision_proj_conv_prep_{fwd,bwd}` and `vision_output_combine_{fwd,bwd}` boundary kernels to eliminate intermediate `2B` projection/output buffers while keeping core `chunk_wy` and `chunk_scan` operators shared via `deltanet_v2`.

---

## Installation

> [!NOTE]
> CUDA/CuTe kernels and Python wrappers are scheduled in the upcoming implementation tasks. Once implemented, `vision_deltanet` requires `deltanet_v2` (`Varlen-Gated-DeltaNet`) installed as a runtime dependency.

### Requirements

- **GPU:** NVIDIA Turing (`SM75`, such as Tesla T4) or compatible CUDA GPU
- **Software:** Python `>= 3.13`, CUDA Toolkit `>= 11.8`, PyTorch `>= 2.0`, `setuptools >= 61.0`, `wheel`, `ninja`
- **Core dependency:** `deltanet_v2` from [Varlen-Gated-DeltaNet](https://github.com/CBG6682/Varlen-Gated-DeltaNet)

### Building from source

```bash
git clone --recursive https://github.com/CBG6682/Vision-Gated-DeltaNet.git
cd Vision-Gated-DeltaNet
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .
```

---

## Project structure

```text
Vision-Gated-DeltaNet/
├── include/                         # Host-safe and CuTe/SM75 header declarations
├── src/                             # Vision permutation and fused boundary CUDA kernels
├── vision_deltanet/                 # Python package (ScanMode, VisionDeltaBlock, ops)
├── tests/                           # Correctness and ViT/SDPA benchmark suites
├── benchmark/                       # End-to-end Colab/T4 demo notebook and NCU workflow
├── assets/                          # Animated title SVG and future benchmark plots
├── wheels/                          # Pre-built wheel distributions (.whl)
├── setup.py
├── pyproject.toml
├── requirements.txt
└── LICENSE                          # Apache License 2.0
```

---

## License

This project is licensed under the **Apache License 2.0**. See [LICENSE](LICENSE) for details.
