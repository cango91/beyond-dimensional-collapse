# Beyond Full Rank: Jacobian Volume Inversion in Gaussianized JEPAs

**Authors:** Recep Kerem Çelik\* and Can Göloğlu\* (\*Equal contribution) — **[Preprint PDF (`paper/main.pdf`)](paper/main.pdf)**

Code, machine-checked Lean 4 proofs, deterministic TSV ledgers, figure scripts, and LaTeX sources for **Beyond Full Rank: Jacobian Volume Inversion in Gaussianized JEPAs** (revision history in [CHANGELOG.md](CHANGELOG.md)).

## Overview

Joint-embedding models such as LeJEPA train an encoder to map data to a standard Gaussian `N(0, I_d)` while assigning augmented views of the same input to nearby embeddings. For an invertible Gaussianizing encoder, the change-of-variables formula links input log-density `log p(x)` to the Jacobian log-volume `s_vol(x) = Σ_k log σ_k(J_f(x))` (JEPA-SCORE). We show that view invariance can invert this volume ranking even when standard embedding health checks pass: matching a Gaussian stretches dense regions, whereas invariance flattens the encoder where training views concentrate.

1. **Dimension-preserving slope cap (`d = D`) vs. bijective KL.** Even when fiber ambiguity is absent, SIGReg's bounded characteristic-function gradient caps smooth 1D stationary slopes of the local Dirichlet surrogate at `4 / (η p(x))`, which shrinks as density grows (`Proposition 1`, `Eq. (5)` and `Eq. (9)`; for `d = D ≥ 2`, `∂_i(p ∂_j f_k) − ∂_j(p ∂_i f_k) = (∂_i p)(∂_j f_k) − (∂_j p)(∂_i f_k)` need not vanish and bounded row norms `‖∇f_k‖_2` cannot prevent row collinearity). Separated modes must then be joined by a steep valley cliff (`Δ > 0`, smoothed over width `O(σ_aug)` under the nonlocal two-view loss) or folded together (`Δ = 0`) well before representation collapse, whereas bijective KL (`Proposition 2`) contains a `-log|det J_f(x)|` barrier that keeps valley slopes proportional to `p(x)`. On a 4D Gaussian mixture with identical invertible `RealNVP4D` flows, replacing KL (`+0.939`) with SIGReg suffices to trigger inversion (`-0.312` at `ρ_inv = 2.30`, before bounded coupling layers relax toward the identity at `ρ_inv ≥ 249`), while unconstrained `ResMLP` reaches `-0.895` and exhibits a scale-invariant `RankMe` rebound (`3.41/4`) once variance collapses to `7.4×10⁻⁷` numerical noise.
2. **Healthy embeddings with inverted volume under mild jitter (`d ≪ D`).** In dimension-reducing encoders (`d ≪ D`), bijective input-space KL is undefined and any marginal latent matcher constrains only fiber integrals (`Table 8`). On FashionMNIST ConvNets (`λ = 0.50`, `Table 2`), the 32D SIGReg head uses nearly full rank (`RankMe = 31.58/32`, `CovErr = 0.309`) and supports `74.5%` head and `89.1%` backbone linear probes, yet full log-volume `S_1:32` scores `0.143` OOD AUROC on MNIST and `0.087` on histogram-matched `PatchShuf` (`0.5` is chance). Because the augmentations are mild, the leading singular value `log σ_1` survives (`0.927` and `0.870`), and 10-cluster `SSD-10` on `ℓ₂`-normalized features reaches `0.964` and `0.866` on the 32D head where single-Gaussian `Maha-1` on unnormalized features collapses (`0.231`, `0.300`; `Table 11`).
3. **Crops and color jitter drive full-spectrum inversion on CIFAR-10.** Concurrent work by Lu et al. (2026) shows that trained generative and self-supervised deep networks (unlike untrained Transformer/autoregressive initializations) consistently assign higher Jacobian or likelihood scores to low-complexity inputs across objectives and estimators. Holding a 200-epoch 4-stage CIFAR-10 `ResNet-10` (`λ_eff = 0.804`, `σ_noise = 0.02`, `Figure 4a`, `Table 12`) and training set fixed while varying only view augmentations—and testing on complexity-increasing, histogram-preserving `PatchShuf`—isolates view-invariance contraction as a direct objective-level driver: mild geometric jitter (`Geom`) keeps SVHN above chance (`0.737` head Top-1, `0.945` backbone `VJP-16`); standard PyTorch area-uniform crops `[0.35, 1.0]` (`A-Crop`, side length `[0.59, 1.0]`) already invert full head volume (`0.169`) and backbone `VJP-16` (`0.365`) while leaving head Top-1 at `0.551`; and aggressive linear-side crops (`Crop`, `0.238` Top-1) or color jitter (`G+Col` `0.192`, `A-C+Col` `0.082`, `C+Col` `0.071` Top-1, `0.050` full volume) invert all Jacobian scores while fitted `SSD-10` reaches `0.975`. Without convolutional seam straddling, a 400-epoch `ViT-Tiny/4` (`89.0%` CLS probe, `86.1%` 32D head probe, `Table 21`) inverts on SVHN (`0.020`), token-aligned `PatchShuf` (`0.156`), and CIFAR-100 (`0.196`).
4. **Pretrained and controlled 224×224 Vision Transformers.** Across native `224×224` LeJEPA-S/B (`lite_ssl`), I-JEPA-H/14, official DINO-S/16 (`2,000`-bootstrap SEs in `results/feature_space_controls_imagenette.tsv`), DINO+KoLeo, DINOv2-S/14 (`LVD-142M` overlap flagged), and five 3-seed Imagenette ViT-S/16 single-factor controls around our reference baseline `Ref-H64` (`Ref-NoBN`, `Ref-λ.931`, `Ref-NoBN-λ.931`, and `Ref-StopGrad`, `Table 4`), every model scores below chance (`0.217–0.468`) on both `PatchShuf` and `NINCO` (`Table 3`, with single-run `SE_tot` harmonized across `Tables 3, 17, 22`), while most backbones rank far-OOD textures (`DTD`) and species (`iNaturalist-OOD`) above chance (`Table 15`). Measuring 384D `CLS RankMe` (`results/native224_cls_diagnostics_3seed.tsv`, `Table 4`) shows that the CLS backbone never collapses (`178.1–236.4/384` with BatchNorm vs. `138.5–164.2/384` without); because `lejepa` multiplies SIGReg by `B` (`Remark 1`), `λ_ref = 0.02` drops from `λ_eff = 0.954` at `B = 1,024` to `0.723` at `B = 128` (`RankMe_H64 = 18.3/64`), while raising `λ_eff` to `0.931` (`Ref-λ.931`) restores 64D head rank (`57.9/64`, `CovErr = 0.62`, `89.1%` head probe) and deepens 64D volume inversion (`0.378` `PatchShuf`, `0.301` `NINCO`). Exact `float64` active-rank SVD (`n = 100`, `Table 20`) confirms inversion on `PatchShuf` and `NINCO` (including `0.298` and `0.324` on target-conditioned masked `I-JEPA-H/14`) and verifies `Proposition 3`'s upward `VJP-16` projection bias (`+186` to `+4,301` nats).
5. **1,000-class ImageNet-1K support, mean-pooled patch norms, and implementation audits.** With all 1,000 ImageNet-1K classes as ID (`N_fit = 45,000`, `n_ID = 1,000`, `Table 5` and `Table 19`), log-volume remains inverted on `NINCO` (`0.319–0.450`), while `SSD-100` or Deep `k`-NN recovers `0.531–0.717` across single-token ImageNet-1K LeJEPA and DINO readouts (`0.755–0.777` on DINOv2). On mean-pooled `I-JEPA-H/14`, spatial patch agreement is encoded in feature norm (`+\|h_pre\|_2 = 0.850`, `s_rad = 0.651`, `Patch Disp. = 0.669`), so `ℓ₂`-normalization inside `SSD` and cosine `k`-NN strips that signal and leaves `ℓ₂`-normalized fitted scores below chance (`0.337–0.490`). Averaging log-volume over 8–16 augmented views does not fix inversion (`Table 10`), and controlled audits (`Appendix D`, `Tables 7, 14, 16, 23`) isolate coarse-grid Epps–Pulley aliasing (`M = 3` in `lite_ssl` vs. `M ≥ 17` in `lejepa`), LayerNorm's two collapsed Jacobian directions and `1/std(h)` contrast scaling, and Pre-LN input-noise or upsampling-blur artifacts.

## Summary of Main Results

| Setting | Model | Main Observation | Ledger |
|---|---|---|---|
| **1D Variational Profiles** | 1D ResMLP, Even-Fold & RBF Flow | In the binding local-Dirichlet regime (`ρ_inv=33.7 > c₁=27.9`), Proposition 1 (Eq. (9); simplified in Eq. (5)) caps mode slope (`+0.17 < f₀'`) and SIGReg (`Δ>0`) forms a `+0.96` valley cliff vs `-7.65` in modes, while KL stays aligned and folding sets `Δ=0` | `results/variational_1d.tsv`, `results/variational_1d_summary.tsv` |
| **4D Phase Diagram & Bijective KL** | `RealNVP4D` & ResMLP (`D=4, d=4`, 3 seeds) | Replacing KL (`+0.939`) with SIGReg on `RealNVP4D` triggers inversion (`-0.312` before rebounding at `ρ_inv ≥ 249`), while unconstrained ResMLP reaches `-0.895` and `RankMe` rebounds to `3.41/4` at `tr Cov(z)/d = 7.4×10⁻⁷` numerical noise | `results/phase_diagram.tsv`, `results/kl_and_collapse.tsv` |
| **FashionMNIST & Multi-Cluster SSD** | `SmoothConvEncoder` (`d=32`, 5 seeds) | At `λ=0.50`, `S_1:32` (`0.143` MN, `0.087` Shuf) and `h_256` invert; `log σ₁(J_z)` (`0.927`, `0.870`) and `SSD-10` recover where `K=1` `Maha-1` fails | `results/fmnist_unified.tsv`, `results/fmnist_same_layer.tsv` |
| **200-Ep CIFAR-10 & 400-Ep ViT** | `ResNet-10` (`CIFARResNet18`) & `CIFARViTTiny` (3 seeds) | `Geom` keeps SVHN Top-1 (`0.737`) positive; `A-Crop` (`[0.35, 1.0]` area) already inverts full volume (`0.169`) and `h_256` `VJP-16` (`0.365`); `C+Col` inverts `ResNet-10` (`0.050`) and 400-ep ViT (`89.0%` CLS / `86.1%` head LP; `0.020` SVHN, `0.156` Shuf, `0.196` C100) while `SSD-10` reaches `0.791–0.997` | `results/cifar10_200ep.tsv`, `results/cifar10_crop_area_control.tsv`, `results/cifar10_vit.tsv` |
| **Native 224×224 Foundation JEPAs** | LeJEPA-S/B/16, I-JEPA-H/14, Caron & `lite_ssl` DINO, DINOv2 | Full-val `N=3,925` diagnostics; exact 64D LeJEPA `H64` and `n=100` active-rank `S_{1:r}` / pre-LN `S_{1:d}` invert on `PatchShuf` and `NINCO` (except DINO-K/16 pre-LN on PatchShuf, `0.505`) | `results/foundation_jepa_vits.tsv`, `results/official_dino_vits16.tsv`, `results/layernorm_rank_audit.tsv`, `results/ijepa_exact1280.tsv` |
| **3-Seed 224×224 LeJEPA Ablations** | Imagenette ViT-S/16, 200 ep, `B=128`, `M=17`, seeds 42–44 | `CLS` stays high-rank (`178.1–236.4/384` with BN); `Ref-λ.931` lifts `RankMe_H64` `18.3 → 57.9/64` and cuts `CovErr` `1.54 → 0.62` at `89.1%` head LP while deepening inversion (`0.378` Shuf, `0.301` NINCO); `Ref-NoBN` leaves `RankMe_H64 = 19.0/64` | `results/native224_lejepa_{ref,nobn,lam931,nobn_lam931,stopgrad}_3seed.tsv`, `results/native224_cls_diagnostics_3seed.tsv` |
| **1,000-Class ImageNet-1K & Blur** | LeJEPA-S/B heads & CLS, I-JEPA-H/14, DINO, DINOv2 (`N_fit=45k`) | Log-volume stays `<0.50` (`0.319–0.450`); on mean-pooled `I-JEPA-H/14`, `+\|h_pre\|_2 = 0.850` (`s_rad = 0.651`, `Patch Disp. = 0.669`) while `ℓ₂`-normalized fitted scores stay `0.337–0.490`; single-token readouts reach `0.531–0.717` (`0.755–0.777` on DINOv2); `32^2->224^2` blur lifts CIFAR-100 to `0.417–0.557` | `results/feature_space_controls_imagenet1k.tsv`, `results/zero_shot_imagenet1k.tsv`, `results/upsampling_blur_control.tsv` |
| **Nyquist, Norm & Noise Audits** | 10-seed ResMLP, 3/6-layer Conv, DINOv2 | `10/10` `1×`-init seeds alias on `lite_ssl`'s `t_max=3, M=3` grid (`CovErr = 9.32` versus `0.129` at `M=17`); frozen post-LN cuts MNIST AUROC `0.549 → 0.344` at fixed `69.8%` LP; `98^2` `σ_obs=0` `S_{1:382}=0.816` vs `VJP-16=0.482`, while `σ_obs=0.30` inflates VJP-16 to `0.965` | `results/ablation_nyquist.tsv`, `results/ablation_norm_contrast.tsv`, `results/vit_noise_confound.tsv` |

## Repository Layout

```text
beyond-full-rank/
├── CHANGELOG.md
├── pyproject.toml
├── src/jepa_score/
│   ├── sigreg.py                    # LeJEPA loss and folded Epps-Pulley SIGReg
│   ├── datasets.py                  # AnisotropicGMM, NoisySpiralManifold, ScaledDataset
│   ├── models.py                    # SmoothResidualEncoder, RealNVP4D, SmoothConvEncoder, ResidualConv6Encoder, CIFARResNet18
│   ├── pretrained_vits.py           # CIFARViTTiny and loaders for ImageNet-1K LeJEPA, I-JEPA, DINO, and DINOv2 ViTs
│   ├── jacobian.py                  # Exact SVD, Gram-matrix image SVD, BackboneFeatureModule, and VJP sketch evaluators
│   └── metrics.py                   # RankMe, CovErr, stratified splits, PatchShuf, SSL Mahalanobis, Deep k-NN, bootstrap SEs
├── scripts/
│   ├── run_synthetic.py             # 1D variational profiles, 4D phase diagram, RealNVP KL vs SIGReg, spiral8, 10-seed Nyquist
│   ├── run_vision.py                # FashionMNIST, 2x2 normalization, CIFAR-10 B-scaling, DINOv2 noise, and unified entrypoint
│   ├── run_extended_vision.py       # Same-layer FashionMNIST, 200-epoch CIFAR-10 2x2 ablation, and 224px foundation JEPAs
│   ├── run_native224_lejepa.py      # Native-224px Imagenette LeJEPA ViT-S/16 (Ref-H64 3-seed & NormFree-H64)
│   ├── run_feature_space_controls.py # SSD L2/K and Deep k-NN controls on Imagenette and ImageNet-1K val
│   ├── run_diagnostic_controls.py   # Full-val Wishart diagnostics, 32->224 blur match, view-averaging, and spectra
│   ├── run_spectral_and_crop_controls.py # Area-crop CIFAR-10, official Caron DINO, N_fit=0 baselines, float64 LayerNorm & I-JEPA n=100
│   ├── prepare_imagenet_val.py      # Convert authorized ImageNet-1K validation Parquet shards to ImageFolder
│   ├── make_figures.py              # Generates native 5.5-inch vector PDFs (`paper/figures/fig0..fig5.pdf`, >=7.4pt)
│   ├── build_paper.py               # Compiles preprint main.pdf and optional double-blind review.pdf / archives
│   ├── export_openreview_bundle.py  # Exports scrubbed double-blind LaTeX source and supplementary code/TSV archives
│   └── lint.py                      # Enforces comment hygiene, test bar docstrings, and module size caps
├── tests/                           # Behavioral, multi-crop objective, and blind-export regression tests
├── results/                         # Deterministic TSV ledgers backing every figure and table
├── lean/                            # Machine-checked Lean 4 + Mathlib4 formalization (53 verified declarations)
└── paper/                           # LaTeX manuscript, verified BibTeX, style files, and vector PDF figures
```

## Quickstart

Install dependencies with [uv](https://docs.astral.sh/uv/) (Python 3.11–3.13; runs on CPU, Apple Silicon MPS, or CUDA):

```bash
uv sync --python 3.12 --extra dev --extra vision
uv run pytest -q
uv run python scripts/lint.py --strict
```

Regenerate all six vector PDF figures from the precomputed TSV ledgers in `results/` and compile the paper:

```bash
uv run python scripts/make_figures.py
uv run python scripts/build_paper.py
```

- `paper/main.pdf` is compiled in non-anonymous preprint mode (`\iclrfinalcopy`) with author names and repository link.
- Passing `--blind` additionally compiles a gitignored double-blind conference copy at `paper/review.pdf` (or `--blind-main` to write the double-blind build directly to `paper/main.pdf`); `--bundle` exports the scrubbed double-blind archives `paper/iclr2027_anonymous_source.zip` and `paper/iclr2027_anonymous_supplementary.zip` (gitignored).

Verify all machine-checked Lean 4 (`v4.37.1` + Mathlib4 `v4.37.1`) proofs in `lean/`:

```bash
export PATH="$HOME/.elan/bin:$PATH"
cd lean && lake exe cache get && lake build
```

Re-run the synthetic and vision experiment suites from scratch:

```bash
uv run python scripts/run_synthetic.py --part all
uv run python scripts/run_vision.py --part all
uv run python scripts/run_extended_vision.py --part exact_cls384
# 200-epoch 3-seed Imagenette ViT-S/16 LeJEPA controls (seeds 42, 43, 44):
uv run python scripts/run_native224_lejepa.py --run-name native224_ref_s42 --official-recipe --epochs 200 --seed 42
uv run python scripts/run_native224_lejepa.py --run-name native224_nobn_s42 --official-recipe --no-projector-bn --epochs 200 --seed 42
uv run python scripts/run_native224_lejepa.py --run-name native224_lam931_s42 --official-recipe --lam-ref-override 0.09523809523809523 --epochs 200 --seed 42
uv run python scripts/run_native224_lejepa.py --run-name native224_nobn_lam931_s42 --official-recipe --no-projector-bn --lam-ref-override 0.09523809523809523 --epochs 200 --seed 42
uv run python scripts/run_native224_lejepa.py --run-name native224_stopgrad_s42 --official-recipe --detach-center --epochs 200 --seed 42
uv run python scripts/run_feature_space_controls.py --protocol imagenette
# Authorized canonical ImageNet-1K validation (50,000 images / 1,000 classes):
uv run python scripts/prepare_imagenet_val.py
uv run python scripts/run_feature_space_controls.py --protocol imagenet --imagenet-val data/imagenet-1k/val
```

## License and Copyright

- **Manuscript, figures, and compiled PDF (`paper/`):** Copyright © 2026 Recep Kerem Çelik and Can Göloğlu. All rights reserved. Redistribution or republication of the manuscript text, figures, or PDF without explicit written permission from both authors is prohibited (except as permitted under an applicable preprint server's distribution license once deposited by the authors).
- **Source code, scripts, tests, result tables, and Lean 4 formalization (`src/`, `scripts/`, `tests/`, `results/`, `lean/`):** Licensed under the MIT License — see [LICENSE](LICENSE).
