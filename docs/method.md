# Method

Two complementary branches are trained independently on COD10K and fused
at inference time:

- **CTF-Net (CNN-Transformer Fusion Network)** — semantic/contextual branch:
  *whether and roughly where* a camouflaged animal is present.
- **DGNet (Deep Gradient-aware Network, after Ji et al. 2023)** —
  gradient/boundary branch: *exactly which pixels* belong to the animal.
- **Weighted late fusion:** `F = 0.5 * P_CTF + 0.5 * P_DG`, threshold 0.45
  (`src/camouflage_fusion/fusion.py`).

A fusion-weight sweep (CTF-Net weight 0.5 / 0.6 / 0.7 / 0.8 / 0.9) gave
F1 0.750 / 0.731 / 0.726 / 0.723 / 0.720 and IoU 0.651 / 0.636 / 0.631 /
0.626 / 0.623, so equal weighting was adopted. Known protocol limitation:
DGNet checkpoint selection during training used the first 400 test images;
this is disclosed in the manuscript.
