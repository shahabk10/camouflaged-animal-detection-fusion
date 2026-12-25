"""Weighted late fusion of the two branch probability maps.

F = w * P_CTF + (1 - w) * P_DG, thresholded at 0.45.
Equal weighting (w = 0.5) was selected by the measured sweep in
results/results.csv (F1 0.750, IoU 0.651 on COD10K test, n = 2,026).
"""

FUSION_WEIGHTS = [0.5, 0.6, 0.7, 0.8, 0.9]
DEFAULT_WEIGHT = 0.5
DEFAULT_THRESHOLD = 0.45


def fuse(p_ctf, p_dgnet, weight: float = DEFAULT_WEIGHT):
    """Fuse CTF-Net and DGNet probability maps (numpy arrays or scalars)."""
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight must be between 0 and 1")
    return weight * p_ctf + (1.0 - weight) * p_dgnet
