"""Weighted late fusion for camouflaged animal detection (CTF-Net + DGNet)."""

from .fusion import fuse, FUSION_WEIGHTS, DEFAULT_THRESHOLD
from .metrics import counts, prf

__all__ = ["fuse", "FUSION_WEIGHTS", "DEFAULT_THRESHOLD", "counts", "prf"]
__version__ = "1.0.0"
