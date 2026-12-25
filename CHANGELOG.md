# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [1.0.0] - 2026-12-25
### Changed
- Professional repository restructure: evaluation code moved to
  `src/camouflage_fusion/` (`evaluate.py`, `fusion.py`, `metrics.py`),
  documentation in `docs/`, diagrams/charts in `assets/`, unit tests in
  `tests/`, issue/PR templates in `.github/`.
- Root `evaluate.py` kept as a backward-compatible entry point; the
  documented command `python evaluate.py --out-prefix results/results`
  is unchanged. Default output prefix is now `results/results`.
- README updated: badges, structure, manuscript status (submitted,
  under review).

### Added
- `LICENSE` (all rights reserved during peer review), `CONTRIBUTING.md`,
  `requirements-dev.txt`, results chart, method diagram.
- Manuscript, checkpoints and dataset remain excluded by design.

## [0.1.0] - 2026-12-23
### Added
- Corrected evaluation code and measured COD10K results
  (fusion F1 0.750 / IoU 0.651, n = 2,026, threshold 0.45).
