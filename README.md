# Camouflaged Animal Detection in Disaster Zones

**Weighted late fusion of a CNN-Transformer network (CTF-Net) and a gradient-aware network (DGNet) for camouflaged animal detection.**

Floods, earthquakes and wildfires leave animals concealed in debris, damaged vegetation and disturbed terrain. This project segments camouflaged animals in RGB images so rescue teams can locate them faster, with masks, contours and bounding boxes as output.

## Authors

1. **Shahab Ullah Khattak** — corresponding author — shahabkhattak0000@gmail.com
2. Syed Zulnoorain Hussain Shah — zulnoorainshah777@gmail.com
3. Zain Ali Awan — Malikzainaliawan4@gmail.com
4. Sayam Shahid — Sayamramay@gmail.com

Department of Computer Science, MY University, Islamabad, Pakistan.
Supervisor acknowledgement: Mr. Zafar Iqbal.

## Contact

Questions about this work are welcome. Please contact the corresponding author first; if he is unavailable, any co-author above can respond.

## Method

Two complementary branches are trained independently on COD10K and fused at inference time:

- **CTF-Net (CNN-Transformer Fusion Network)** — semantic/contextual branch: *whether and roughly where* a camouflaged animal is present.
- **DGNet (Deep Gradient-aware Network, after Ji et al. 2023)** — gradient/boundary branch: *exactly which pixels* belong to the animal.
- **Weighted late fusion:** `F = 0.5 * P_CTF + 0.5 * P_DG`, followed by thresholding at 0.45.

## Measured results (COD10K test split, n = 2,026, threshold 0.45)

Corrected re-evaluation of the saved checkpoints (CTF-Net Epoch 24, 258.65 MB; DGNet best checkpoint Epoch 15, 102.18 MB) with strict weight loading into the original architectures, identical 352x352 ImageNet preprocessing for both branches, sigmoid outputs and per-image averaged metrics. Full data: `results/results.csv` and `results/results.json`; evaluation code: `evaluate.py`.

| Model | Precision | Recall | F1 | IoU | MAE |
|---|---:|---:|---:|---:|---:|
| DGNet | 0.773 | 0.727 | 0.727 | 0.623 | 0.034 |
| CTF-Net | 0.737 | 0.752 | 0.717 | 0.619 | 0.041 |
| **Fusion (0.5 CTF-Net + 0.5 DGNet)** | **0.776** | **0.768** | **0.750** | **0.651** | **0.037** |

A fusion-weight sweep (CTF-Net weight 0.5 / 0.6 / 0.7 / 0.8 / 0.9) gave F1 0.750 / 0.731 / 0.726 / 0.723 / 0.720 and IoU 0.651 / 0.636 / 0.631 / 0.626 / 0.623, so equal weighting was adopted. Known protocol limitation: DGNet checkpoint selection during training used the first 400 test images; this is disclosed in the manuscript.

## Repository contents

```text
.
|-- README.md
|-- CITATION.cff
|-- requirements.txt
|-- evaluate.py          # corrected evaluation: strict loads, fusion sweep, metrics
`-- results/
    |-- results.csv      # measured summary metrics
    `-- results.json     # measured summary + run configuration
```

Model weights and the COD10K dataset are **not** distributed here. Download COD10K from its official source and respect its licence.

## Reproducing the evaluation

Place the upstream model code, checkpoints and test data next to `evaluate.py`:

```text
CTF-Net/                              # https://github.com/zcc0616/CTF-Net
DGNet/                                # https://github.com/GewelsJI/DGNet
checkpoints/Epoch_24_model.pth        # CTF-Net checkpoint (not distributed)
checkpoints/best_model.pth            # DGNet checkpoint (not distributed)
data/TestDataset/COD10K/Imgs/*.jpg
data/TestDataset/COD10K/GT/*.png
```

Then run:

```bash
pip install -r requirements.txt
python evaluate.py --out-prefix results/results
```

The script loads both checkpoints with `strict=True`, evaluates each branch and the fusion-weight sweep at threshold 0.45, and writes CSV/JSON summaries plus per-image metrics.

## Paper

Manuscript: *"Weighted Late Fusion of a CNN-Transformer Network and a Gradient-Aware Network for Camouflaged Animal Detection in Disaster Zones."*

Status: prepared for submission to a free (no-APC) open-access journal with double-blind peer review. The full manuscript is intentionally not posted in this repository before review, to protect double-blind anonymity and originality screening. A link/DOI will be added here after acceptance.

## Citation

```bibtex
@misc{khattak2026camouflaged,
  title  = {Weighted Late Fusion of a CNN--Transformer Network and a
            Gradient-Aware Network for Camouflaged Animal Detection
            in Disaster Zones},
  author = {Khattak, Shahab Ullah and Shah, Syed Zulnoorain Hussain
            and Awan, Zain Ali and Shahid, Sayam},
  year   = {2026},
  note   = {Manuscript prepared for journal submission; code repository}
}
```

DGNet design credit: Ji et al., *Machine Intelligence Research*, 2023, DOI 10.1007/s11633-022-1365-9. COD10K credit: Fan et al.

## Limitations

RGB-only sensing; false positives on repetitive textures; two forward passes (360.83 MB combined checkpoints); evaluated on COD10K only, with no live field trials. Outputs are advisory and need human verification before any rescue dispatch.

## Licence

No licence is granted yet; all rights reserved by the authors. Third-party model code (CTF-Net, DGNet) and the COD10K dataset keep their own licences.
