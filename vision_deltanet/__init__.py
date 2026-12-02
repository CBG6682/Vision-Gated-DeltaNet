"""
Vision-Gated-DeltaNet: Unified Vision Zigzag & Bidirectional Sequence Gated DeltaNet-2 Kernels.

Built on top of Varlen-Gated-DeltaNet (deltanet_v2) for NVIDIA Turing (SM75).
"""

import os

try:
    import site

    sp_dirs = site.getsitepackages() if hasattr(site, "getsitepackages") else []
    if hasattr(site, "getusersitepackages"):
        sp_dirs = list(sp_dirs) + [site.getusersitepackages()]
    for sp in sp_dirs:
        cand = os.path.join(sp, "vision_deltanet")
        if os.path.isdir(cand) and cand not in __path__:
            __path__.append(cand)
except Exception:
    pass

from vision_deltanet.scan import (
    DEFAULT_VISION_SCAN_SCHEDULE,
    ScanMode,
    VisionScanCache,
    build_scan_perm_ref,
    parse_scan_mode,
)
from vision_deltanet.ops import (
    REQUIRED_DELTANET_V2_COMMIT,
    REQUIRED_DELTANET_V2_VERSION,
    VisionDeltaBlockFn,
    apply_vision_deltablock,
    core_ops,
    custom_ops,
    has_fused_boundary_ops,
    has_sliced_memory_ops,
)
from vision_deltanet.model import VisionDeltaBlock, VisionDeltaNetStack

__version__ = "0.1.0"
__all__ = [
    "__version__",
    "REQUIRED_DELTANET_V2_VERSION",
    "REQUIRED_DELTANET_V2_COMMIT",
    "ScanMode",
    "VisionScanCache",
    "DEFAULT_VISION_SCAN_SCHEDULE",
    "parse_scan_mode",
    "build_scan_perm_ref",
    "VisionDeltaBlock",
    "VisionDeltaNetStack",
    "VisionDeltaBlockFn",
    "apply_vision_deltablock",
    "core_ops",
    "custom_ops",
    "has_fused_boundary_ops",
    "has_sliced_memory_ops",
]
