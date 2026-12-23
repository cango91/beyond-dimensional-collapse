# Beyond Full Rank: Jacobian Volume Inversion in Gaussianized JEPAs

**Authors:** Recep Kerem Çelik\* and Can Göloğlu\* (\*Equal contribution) — **[Preprint PDF (`paper/main.pdf`)](paper/main.pdf)**

Code, machine-checked Lean 4 proofs, deterministic TSV ledgers, figure scripts, and LaTeX sources for **Beyond Full Rank: Jacobian Volume Inversion in Gaussianized JEPAs** (revision history in [CHANGELOG.md](CHANGELOG.md)).

## Overview

Joint-embedding models such as LeJEPA train an encoder to map data to a standard Gaussian `N(0, I_d)` while assigning augmented views of the same input to nearby embeddings. For an invertible Gaussianizing encoder, the change-of-variables formula links input log-density `log p(x)` to the Jacobian log-volume `s_vol(x) = Σ_k log σ_k(J_f(x))` (JEPA-SCORE). We show that view invariance can invert this volume ranking even when standard embedding health checks pass: matching a Gaussian stretches dense regions, whereas invariance flattens the encoder where training views concentrate.

1. **Slope cap in square encoders (`d = D`) and KL contrast.** In one dimension, SIGReg's bounded gradient caps the encoder slope at `4 / (η p(x))`, which shrinks as density grows (`Proposition 1`, `Eq. (5)` and `Eq. (9)`). Separated modes must then be joined by a steep valley cliff (`Δ > 0`) or folded together (`Δ = 0`) well before representation collapse. On a 4D Gaussian mixture with identical invertible `RealNVP4D` flows, SIGReg inverts to `-0.312` Spearman correlation with `log p(x)` at `ρ_inv = 2.30`, whereas a KL objective (`Proposition 2`) contains a `-log|f'(x)|` barrier and stays aligned (`+0.939`) across `ρ_inv ∈ [1.5×10⁻³, 999]`.
2. **Healthy embeddings with inverted volume under mild jitter (`d < D`).** On FashionMNIST ConvNets (`λ = 0.50`), the 32D SIGReg head uses nearly full rank (`RankMe = 31.58/32`, `CovErr = 0.309`) and supports `74.5%` head and `89.1%` backbone linear probes, yet full log-volume `S_1:32` scores `0.143` OOD AUROC on MNIST and `0.087` on histogram-matched `PatchShuf` (`0.5` is chance). Because the augmentations are mild, the leading singular value `log σ_1` survives (`0.927` and `0.870`), and 10-cluster `SSD-10` on `ℓ₂`-normalized features reaches `0.964` and `0.866` on the 32D head where single-Gaussian `Maha-1` on unnormalized features collapses (`0.231`, `0.300`).
3. **Crops and color jitter drive full-spectrum inversion on CIFAR-10.** Holding a 200-epoch CIFAR-10 ResNet-18 fixed (`λ_eff = 0.804`) and varying only the views shows that mild geometric jitter keeps SVHN above chance (`0.737` head Top-1, `0.945` backbone `VJP-16`), whereas adding random crops, color jitter, or both drops all Jacobian scores to `0.238` or below (`0.050` full head volume on SVHN under `Crop+Col`, while backbone `SSD-10` reaches `0.975`). Without convolutional seam sensitivity, a 400-epoch `ViT-Tiny/4` (`89.0%` CLS probe, `86.1%` 32D head probe, `RankMe = 31.71/32`, `CovErr = 0.280`) inverts on SVHN (`0.020`), token-aligned `PatchShuf` (`0.156`), and CIFAR-100 (`0.196`).
4. **Pretrained and controlled 224×224 Vision Transformers.** Across native `224×224` LeJEPA-S/B (`lite_ssl`), I-JEPA-H/14, official DINO-S/16, DINO+KoLeo, DINOv2-S/14, and two Imagenette ViT-S/16 controls (`Ref-H64` at `89.5%` CLS probe and `NormFree-H64` restoring head rank to `62/64` at `CovErr = 0.48`), every model scores below chance (`0.217–0.454`) on both `PatchShuf` and `NINCO` (`Table 3`), while most backbones still rank far-OOD textures (`DTD`) and species (`iNaturalist-OOD`) above chance (`Table 13`). Exact `float64` active-rank SVD (`n = 100`, `Table 16`) confirms inversion on `PatchShuf` and `NINCO`, while verifying `Proposition 3`'s upward `VJP-16` projection bias (`+186` to `+4,301` nats). With Imagenette as ID, fitted `SSD` / `Maha-1` detectors reach `0.672–0.872` on `PatchShuf` and `0.937–0.992` (`SSD-1` / `SSD-10`; up to `0.993` `Maha-1`) on `NINCO` for ImageNet-pretrained backbones.
5. **All-class ImageNet-1K, view-averaging, and implementation audits.** With all 1,000 ImageNet-1K classes as ID (`N_fit = 45,000`, `n_ID = 1,000`, `Table 15`), log-volume stays inverted on `NINCO` (`0.319–0.450`); `SSD-10` drops near chance on several readouts because 10 centroids under-resolve 1,000 classes, while `SSD-50`/`100`, shared-covariance `Tied-SSD`, or `k`-NN recovers `0.528–0.769` on LeJEPA, DINO, and DINOv2 (leaving 1280D patch-pooled `I-JEPA-H/14` at `≤ 0.490`, vs. `0.651` for `s_rad`). Averaging log-volume over 8–16 augmented views does not fix the inversion (`Table 8`), and controlled audits (`Appendix D`) separate coarse-grid Epps–Pulley aliasing (`M = 3` in `lite_ssl` vs. `M ≥ 17` in `lejepa`), LayerNorm's two collapsed Jacobian directions and `1/std(h)` contrast scaling, and Pre-LN input-noise or upsampling-blur artifacts.

## Summary of Main Results

| Setting | Model | Main Observation | Ledger |
|---|---|---|---|
| **1D Variational Profiles** | 1D ResMLP, Even-Fold & RBF Flow | In the binding local-Dirichlet regime (`ρ_inv=33.7 > c₁=27.9`), Proposition 1 (Eq. (9); simplified in Eq. (5)) caps mode slope (`+0.17 < f₀'`) and SIGReg (`Δ>0`) forms a `+0.96` valley cliff vs `-7.65` in modes, while KL stays aligned and folding sets `Δ=0` | `results/variational_1d.tsv`, `results/variational_1d_summary.tsv` |
| **4D Phase Diagram & Bijective KL** | `RealNVP4D` & ResMLP (`D=4, d=4`, 3 seeds) | Sign inversion between `ρ_inv ≈ 0.43` and `0.94`; `RealNVP4D + SIGReg` drops to `-0.312` versus `+0.939` for `RealNVP4D + KL`; `tr Cov(z)/d → 7.4×10⁻⁷` at `ρ_inv = 999` while `RankMe` rebounds to `3.41/4` | `results/phase_diagram.tsv`, `results/kl_and_collapse.tsv` |
| **FashionMNIST & Multi-Cluster SSD** | `SmoothConvEncoder` (`d=32`, 5 seeds) | At `λ=0.50`, `S_1:32` (`0.143` MN, `0.087` Shuf) and `h_256` invert; `log σ₁(J_z)` (`0.927`, `0.870`) and `SSD-10` recover where `K=1` `Maha-1` fails | `results/fmnist_unified.tsv`, `results/fmnist_same_layer.tsv` |
| **200-Ep CIFAR-10 & 400-Ep ViT** | `CIFARResNet18` & `CIFARViTTiny` (3 seeds) | `Geom` keeps SVHN Top-1 (`0.737`) positive; `Crop+Col` (both linear and area-scale `[0.35, 1.0]`) inverts ResNet (`0.050`) and 400-ep ViT (`89.0%` CLS / `86.1%` head LP; `0.020` SVHN, `0.156` Shuf, `0.196` C100) while `SSD-10` reaches `0.791–0.997` | `results/cifar10_200ep.tsv`, `results/cifar10_crop_area_control.tsv`, `results/cifar10_vit.tsv` |
| **Native 224×224 Foundation JEPAs** | LeJEPA-S/B/16, I-JEPA-H/14, Caron & `lite_ssl` DINO, DINOv2 | Full-val `N=3,925` diagnostics; exact 64D LeJEPA `H64` and `n=100` active-rank `S_{1:r}` / pre-LN `S_{1:d}` invert on `PatchShuf` and `NINCO` (except DINO-K pre-LN on PatchShuf, `0.505`) | `results/foundation_jepa_vits.tsv`, `results/official_dino_vits16.tsv`, `results/layernorm_rank_audit.tsv`, `results/ijepa_exact1280.tsv` |
| **NormFree-H64 LeJEPA** | Imagenette ViT-S/16, 300 epochs, `M=33`, `λ_eff=0.931` | Full-val `RankMe=61.8/64`, `tr Cov/d=0.72`, `CovErr=0.48`, `79.8%`/`78.0%` probes; exact-64 gives `0.454` Shuf, `0.427` NINCO, `0.540` DTD (`view-MC`: `0.449`, `0.465`) | `results/native224_lejepa_lameff0931.tsv`, `results/view_averaged_jepa_score.tsv` |
| **ImageNet-1K & Blur Controls** | LeJEPA-S/B heads & CLS, I-JEPA-H/14, DINO, DINOv2 (`N_fit=45k`) | Zero-shot JEPA-SCORE (`0.319–0.450`) and 1280D I-JEPA fitted scorers (`0.337–0.490`; `s_rad=0.651`) stay `<0.50` on NINCO, while H64/CLS reach `0.528–0.717` (`0.738–0.786` on DINOv2); matched `32^2->224^2` blur lifts CIFAR-100 to `0.417–0.557` | `results/feature_space_controls_imagenet1k.tsv`, `results/upsampling_blur_control.tsv` |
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
uv run python scripts/run_native224_lejepa.py --epochs 300
# Optional continuation from the 300-epoch checkpoint with smooth LR decay:
uv run python scripts/run_native224_lejepa.py --epochs 400 --resume --smooth-extension
# Reference-matched lambda_eff = 0.931 at batch size 96:
uv run python scripts/run_native224_lejepa.py --run-name native224_lejepa_lameff0931 --batch-size 96 --lam-ref 0.1232296492389147 --compile
uv run python scripts/run_feature_space_controls.py --protocol imagenette
# Authorized canonical ImageNet-1K validation (50,000 images / 1,000 classes):
uv run python scripts/prepare_imagenet_val.py
uv run python scripts/run_feature_space_controls.py --protocol imagenet --imagenet-val data/imagenet-1k/val
```

## License and Copyright

- **Manuscript, figures, and compiled PDF (`paper/`):** Copyright © 2026 Recep Kerem Çelik and Can Göloğlu. All rights reserved. Redistribution or republication of the manuscript text, figures, or PDF without explicit written permission from both authors is prohibited (except as permitted under an applicable preprint server's distribution license once deposited by the authors).
- **Source code, scripts, tests, result tables, and Lean 4 formalization (`src/`, `scripts/`, `tests/`, `results/`, `lean/`):** Licensed under the MIT License — see [LICENSE](LICENSE).
