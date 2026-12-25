# Results

Measured on the COD10K test split (**n = 2,026**, threshold **0.45**) by
corrected re-evaluation of the saved checkpoints (CTF-Net Epoch 24,
258.65 MB; DGNet best checkpoint Epoch 15, 102.18 MB) with strict weight
loading, identical 352×352 ImageNet preprocessing, sigmoid outputs and
per-image averaged metrics.

| Model | Precision | Recall | F1 | IoU | MAE |
|---|---:|---:|---:|---:|---:|
| DGNet | 0.773 | 0.727 | 0.727 | 0.623 | 0.034 |
| CTF-Net | 0.737 | 0.752 | 0.717 | 0.619 | 0.041 |
| **Fusion (0.5 CTF-Net + 0.5 DGNet)** | **0.776** | **0.768** | **0.750** | **0.651** | **0.037** |

![F1 and IoU by model](../assets/results-chart.svg)

Raw data: [`results/results.csv`](../results/results.csv) ·
[`results/results.json`](../results/results.json) ·
Evaluation code: [`src/camouflage_fusion/evaluate.py`](../src/camouflage_fusion/evaluate.py)
