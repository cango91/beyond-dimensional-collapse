# Changelog

All notable changes to the manuscript, codebase, and formalization are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed
- **Manuscript exposition and readability (`paper/main.tex`, `README.md`):**
  - Clarified the Introduction with an explicit change-of-variables decomposition (`Eq. (1)`) and added a self-contained terminology glossary (`Table 1`) distinguishing `Maha-1` (unnormalized single-Gaussian Mahalanobis) from `SSD-1` / `SSD-K` (`ℓ₂`-normalized `k`-means Mahalanobis).
  - Simplified main-text statements of `Propositions 1–3` with inline notation glosses and upfront definition of official minibatch scaling (`λ_eff`, `c_B`), pairing them with complete finite-batch and noisy-view statements in `Appendix A.1`.
  - Separated the CIFAR-10 augmentation ablations (`Section 3.3`, including both `89.0%` CLS and `86.1%` 32D-head linear probes on `ViT-Tiny/4` and convolutional vs. patch-aligned `PatchShuf` behavior) from the `224×224` Vision Transformer evaluation (`Section 3.4`) and all-class ImageNet-1K clustering analysis.
  - Smoothed `Appendices A–F` by breaking dense methodology paragraphs into focused blocks, promoting key Jacobian and QR log-determinant steps to display equations, framing `Appendix D` diagnostics around explicit questions and takeaways, and itemizing the seven continuum hypotheses at the Lean 4 boundary (`Appendix F`).
- **Invariance of technical artifacts:** All mathematical theorems, all 53 kernel-checked Lean 4 (`v4.37.1`) proofs in `lean/`, all Python library and experiment modules in `src/` and `scripts/`, and all deterministic benchmark TSV numbers in `results/` are unchanged from `v0.1.0`.

## [0.1.0] - 2026-12-22

### Added
- Initial public preprint (`paper/main.pdf`), Python package (`src/jepa_score/`), reproduction and figure scripts (`scripts/`), regression test suite (`tests/`), deterministic TSV result ledgers (`results/`), and 53-declaration Lean 4 (`v4.37.1` + Mathlib4 `v4.37.1`) formalization (`lean/`), archived on Zenodo.
