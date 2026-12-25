# Camouflaged Animal Detection in Disaster Zones

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-evaluation-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-COD10K-0161CD)](https://github.com/DengPingFan/COD10K)
[![F1](https://img.shields.io/badge/Fusion%20F1-0.750-2da44e)](docs/results.md)
[![IoU](https://img.shields.io/badge/Fusion%20IoU-0.651-2da44e)](docs/results.md)
[![License](https://img.shields.io/badge/License-All%20rights%20reserved-lightgrey)](LICENSE)

**Weighted late fusion of a CNN-Transformer network (CTF-Net) and a
gradient-aware network (DGNet) for camouflaged animal detection.**

Floods, earthquakes and wildfires leave animals concealed in debris,
damaged vegetation and disturbed terrain. This project segments
camouflaged animals in RGB images so rescue teams can locate them faster,
with masks, contours and bounding boxes as output.

![Method diagram](assets/method-diagram.svg)

## Authors

1. **Shahab Ullah Khattak** — corresponding author — shahabkhattak0000@gmail.com
2. Syed Zulnoorain Hussain Shah — zulnoorainshah777@gmail.com
3. Zain Ali Awan — Malikzainaliawan4@gmail.com
4. Sayam Shahid — Sayamramay@gmail.com

Department of Computer Science, MY University, Islamabad, Pakistan.
Supervisor acknowledgement: Mr. Zafar Iqbal.

## Contact

Questions about this work are welcome. Please contact the corresponding
author first; if he is unavailable, any co-author above can respond.

## Features
- 🧠 Two complementary branches: CTF-Net (semantic/context) + DGNet (gradient/boundary)
- ⚖️ Weighted late fusion `F = 0.5 * P_CTF + 0.5 * P_DG`, threshold 0.45
- 📊 Corrected, strict-load evaluation on the full COD10K test split (n = 2,026)
- 🧪 Unit-tested fusion/metrics helpers that run without checkpoints or GPU
- 🔒 Manuscript, checkpoints and dataset intentionally excluded during review

## Method

Two complementary branches are trained independently on COD10K and fused
at inference time. Full details: [docs/method.md](docs/method.md).

## Measured results (COD10K test split, n = 2,026, threshold 0.45)

| Model | Precision | Recall | F1 | IoU | MAE |
|---|---:|---:|---:|---:|---:|
| DGNet | 0.773 | 0.727 | 0.727 | 0.623 | 0.034 |
| CTF-Net | 0.737 | 0.752 | 0.717 | 0.619 | 0.041 |
| **Fusion (0.5 CTF-Net + 0.5 DGNet)** | **0.776** | **0.768** | **0.750** | **0.651** | **0.037** |

![Results chart](assets/results-chart.svg)

Protocol, sweep and raw data: [docs/results.md](docs/results.md) ·
[`results/results.csv`](results/results.csv) ·
[`results/results.json`](results/results.json)

## Installation

```bash
git clone https://github.com/shahabk10/camouflaged-animal-detection-fusion.git
cd camouflaged-animal-detection-fusion
pip install -r requirements.txt        # full evaluation (PyTorch)
pip install -r requirements-dev.txt    # unit tests only (numpy + pytest)
```

## Usage

Model weights and the COD10K dataset are **not** distributed here.
Place upstream code, checkpoints and test data at the repo root as
described in [docs/reproducing.md](docs/reproducing.md), then:

```bash
python evaluate.py --out-prefix results/results
pytest   # fusion + metrics unit tests, no checkpoints needed
```

## Project structure

```text
.
├── src/camouflage_fusion/   # evaluate.py, fusion.py, metrics.py
├── tests/                   # unit tests (fusion, metrics)
├── docs/                    # method, results, reproducing guide
├── assets/                  # method diagram, results chart
├── results/                 # measured results.csv / results.json
├── .github/                 # issue/PR templates
├── evaluate.py              # backward-compatible entry point
├── CITATION.cff · requirements.txt · LICENSE · CHANGELOG.md
└── README.md
```

## Paper

Manuscript: *"Weighted Late Fusion of a CNN-Transformer Network and a
Gradient-Aware Network for Camouflaged Animal Detection in Disaster Zones."*

Status: **submitted and under journal peer review** (double-blind). The
full manuscript is intentionally not posted in this repository before
review, to protect double-blind anonymity and originality screening.
A link/DOI will be added here after acceptance.

## Citation

```bibtex
@misc{khattak2026camouflaged,
  title  = {Weighted Late Fusion of a CNN--Transformer Network and a
            Gradient-Aware Network for Camouflaged Animal Detection
            in Disaster Zones},
  author = {Khattak, Shahab Ullah and Shah, Syed Zulnoorain Hussain
            and Awan, Zain Ali and Shahid, Sayam},
  year   = {2026},
  note   = {Manuscript under journal peer review; code repository}
}
```

DGNet design credit: Ji et al., *Machine Intelligence Research*, 2023,
DOI 10.1007/s11633-022-1365-9. COD10K credit: Fan et al.

## Limitations

RGB-only sensing; false positives on repetitive textures; two forward
passes (360.83 MB combined checkpoints); evaluated on COD10K only, with
no live field trials. Outputs are advisory and need human verification
before any rescue dispatch.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Changes are tracked in
[CHANGELOG.md](CHANGELOG.md).

## Licence

No licence is granted yet; all rights reserved by the authors — see
[LICENSE](LICENSE). Third-party model code (CTF-Net, DGNet) and the
COD10K dataset keep their own licences.
