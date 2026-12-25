# Contributing

Thanks for your interest in this research code.

## Ground rules
- The manuscript is under double-blind peer review: please do not post
  manuscript text, checkpoints or dataset files in issues or PRs.
- Model weights and COD10K are not distributed here; see
  [docs/reproducing.md](docs/reproducing.md) for the expected local layout.

## Development
```bash
pip install -r requirements-dev.txt   # light deps for unit tests
pytest                                # fusion + metrics tests (no GPU/checkpoints)
```

## Pull requests
1. Branch from `main`, keep changes focused.
2. Ensure `pytest` passes; add tests for new metric/fusion logic.
3. Never commit checkpoints, datasets or manuscript files — `.gitignore`
   blocks them, do not force-add.
