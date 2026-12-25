# Reproducing the evaluation

Model weights and the COD10K dataset are **not** distributed in this
repository. Download COD10K from its official source and respect its
licence; obtain checkpoints from the authors on request.

Place the upstream model code, checkpoints and test data at the repo root:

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

The script loads both checkpoints with `strict=True`, evaluates each
branch and the fusion-weight sweep at threshold 0.45, and writes CSV/JSON
summaries plus per-image metrics. Useful flags: `--limit`, `--offset`,
`--stride` for partial runs.

Unit tests for the fusion/metrics helpers need no checkpoints:

```bash
pip install -r requirements-dev.txt
pytest
```
