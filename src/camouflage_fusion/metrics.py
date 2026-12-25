"""Segmentation metrics used by the corrected evaluation.

Per-image Precision / Recall / F1 / IoU at a fixed threshold, averaged
over images; MAE is computed in evaluate.py. These helpers are pure
numpy so they can be unit-tested without model checkpoints.
"""
import numpy as np


def counts(prob, gt, thr):
    """Return (TP, FP, FN) pixel counts for prob >= thr against binary gt."""
    pred = prob >= thr
    g = gt.astype(bool)
    return int((pred & g).sum()), int((pred & ~g).sum()), int((~pred & g).sum())


def prf(tp, fp, fn):
    """Precision, recall, F1 and IoU from pixel counts (safe on empty masks)."""
    p = tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0)
    r = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    return p, r, f1, iou
