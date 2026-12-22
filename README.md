# Beyond Full Rank: Jacobian Volume Inversion in Gaussianized JEPAs

**Authors:** Recep Kerem Çelik\* and Can Göloğlu\* (\*Equal contribution) — **[Preprint PDF (`paper/main.pdf`)](paper/main.pdf)**

Code, machine-checked Lean 4 proofs, deterministic TSV ledgers, figure scripts, and LaTeX sources for **Beyond Full Rank: Jacobian Volume Inversion in Gaussianized JEPAs**.

## Overview

Joint-Embedding Predictive Architectures (JEPAs) regularized toward `N(0, I_d)` relate input log-density `log p(x)` to the encoder Jacobian log-volume, `JEPA-SCORE(x) = Σ_k log σ_k(J_f(x))`. When predictive view invariance competes with Gaussianization, density--volume alignment undergoes full-rank volume-ranking inversion via bounded restoring forces at `d = D` and coarea fiber ambiguity at `d < D`:

1. **Exact `1/p(x)` slope ceiling and bijective KL contrast.** In 1D, Euler–Lagrange stationarity and weighted Poincaré inequalities prove an inverse-density `1/p(x)` slope ceiling governed by `ρ_inv = ((1−λ)/λ)(σ_aug/σ_mode)^2`, forcing inter-mode valley cliffs whenever modes remain separated (`Δ > 0`, versus intra-mode slope capping under even mode folding `Δ = 0`) across a wide Poincaré window before amplitude collapse (`tr Cov(z) → 0`). On identical 6-layer bijective `RealNVP4D` flows, SIGReg drops to `-0.312` at `ρ_inv = 2.30` (`1.25` Spearman units below KL) whereas KL divergence stays positive across `ρ_inv ∈ [1.5×10⁻³, 999]`.
2. **Spectral ordering and multi-cluster SSD under small geometric jitter.** Under an anisotropic view-covariance heuristic, small local jitter spares leading singular values while intermediate directions invert. On FashionMNIST ConvNets (backbone linear probe `89.1%`, 32D head probe `74.5%`, `RankMe = 31.58/32` at `λ = 0.50`), `log σ₁(J_f)` reaches `0.927` OOD AUROC on MNIST and `0.870` on histogram-identical `FMNIST-PatchShuf` where full 32D JEPA-SCORE gets `0.143` and `0.087`, while `K=10` K-means `SSD` Mahalanobis recovers `0.964` and `0.866` on the 32D SIGReg head where unimodal (`K=1`) Mahalanobis collapses (`0.231`, `0.300`).
3. **Causal breakdown on natural images and native-224×224 foundation JEPAs.** A 200-epoch 2×2 CIFAR-10 ResNet-18 ablation in `bfloat16` (with evaluation BatchNorm folded into weights) shows that replacing small affine jitter with `RandomResizedCrop` (`0.737 → 0.238` on SVHN) or adding `ColorJitter` (`0.192`; `0.071` with both) inverts both full and Top-1 Jacobian scores while lifting pre-head `SSD-10` to `0.975`. A converged 400-epoch 32×32 CIFAR-10 `ViT-Tiny/4` (`V=4`, `λ_eff=0.838`, `M=33`, `RankMe=31.71/32`, `CovErr=0.280`, `LP=89.0%`) severely inverts on native SVHN (`0.020`), `PatchShuf` (`0.156`), and CIFAR-100 (`0.196`) while `SSD-10` reaches `0.844–0.997` and `0.809–0.813`. At native 224×224 without low-resolution upsampling (`n=500`, `R=5` orthonormal subspaces), exact 64D JEPA-SCORE on `lite_ssl` 300-epoch ImageNet-1K LeJEPA ViT-S/16 and ViT-B/16 heads inverts on `Imagenette-PatchShuf` (`0.260`, `0.228`), 64-class contamination-free `NINCO` (`0.345`, `0.287`), and `DTD` (`0.417`, `0.321`); `I-JEPA-H/14` also inverts under `VJP-16` (`0.441` Shuf, `0.417` NINCO) and `VJP-64` (`0.405`, `0.368`), whereas `SSD-10` and `CLS` Mahalanobis reach `0.672–0.872` on PatchShuf and `0.937–0.990` on NINCO.
4. **Implementation and architectural confounders.** Controlled audits isolate 10-seed Epps–Pulley Nyquist aliasing on `lite_ssl`'s `M=3` grid (`t_max=3`, `10/10` aliased seeds at `1×` init, `CovErr=9.32`, versus `0/10` on `lejepa`'s `M=17` default), per-sample `1/std(h)` contrast scaling via a frozen-backbone post-LayerNorm head control, and observation-noise OOD inflation on frozen Pre-LN ViTs.

5. **All-class ImageNet-1K, view-averaging, and blur controls.** Under a 45-shot/class ($N_{\mathrm{fit}}=45{,}000$) ImageNet-1K validation protocol with matched $n_{\mathrm{ID}}=1{,}000$ across all scorers, exact-64 LeJEPA heads (`0.319–0.362`) and $R=5$ VJP-16 CLS / I-JEPA-H/14 (`0.371–0.450`) stay inverted on NINCO; fitted scorers drop below chance on 1280D patch-pooled `I-JEPA-H/14` (`0.337–0.490`, where zero-shot `s_rad` reaches `0.651`), hover near chance for `SSD-10` on LeJEPA H64 and `DINO-K` (`0.511–0.527`), and reach `0.528–0.717` across H64/CLS taps (`0.738–0.786` on `DINOv2-S/14`), with non-parametric Deep `k`-NN outperforming `SSD-100` on `DINO-S/16` (`0.717` vs. `0.645`) and `DINO-K/16` (`0.636` vs. `0.557`) where $n_c < d$ limits per-cluster covariances. Monte Carlo view-averaging across 8–16 stochastic training views (Balestriero et al., 2025, Eq. 4) likewise remains inverted (`0.101–0.173` on FashionMNIST; `0.254–0.465` on `224×224` H64), and matching `32×32 -> 224×224` bilinear blur on Imagenette ID isolates Pre-LN patch-variance inflation (`0.417–0.557` on CIFAR-100 vs. `0.048–0.384` on lower-contrast SVHN).

6. **Imagenette 224px LeJEPA (`Ref-H64` 3-seed & `NormFree-H64`).** Three independent 200-epoch Imagenette ViT-S/16 seeds matching the official `galilai-group/lejepa` recipe (`Ref-H64`: folded `BatchNorm1d` projector, no final-head weight decay, symmetric `2:6` 8-view centering, `S=1,024`, `M=17`, `λ_ref=0.02`, `λ_eff=0.723`) reach `89.5% ± 0.6%` CLS and `88.2% ± 0.2%` head linear-probe accuracy, yet exact-64 JEPA-SCORE inverts to `0.425 ± 0.004` on PatchShuf, `0.324 ± 0.011` on NINCO, and `0.464 ± 0.011` on DTD (`SSD-10`: `0.642`, `0.796`, `0.829`), with all 64 singular ranks scoring below `0.50` on PatchShuf and NINCO. An exploratory `λ_eff = 0.931` sensitivity run (`NormFree-H64`, `M=33`, `RankMe=61.8/64`, `CovErr=0.48`) still leaves exact-64 JEPA-SCORE below chance on PatchShuf (`0.454`) and NINCO (`0.427`).

## Summary of Main Results

| Setting | Model | Main Observation | Ledger |
|---|---|---|---|
| **1D Variational Profiles** | 1D ResMLP, Even-Fold & RBF Flow | In the binding local-Dirichlet regime (`ρ_inv=33.7 > c₁=27.9`), Eq. (4) caps mode slope (`+0.17 < f₀'`) and SIGReg (`Δ>0`) forms a `+0.96` valley cliff vs `-7.65` in modes, while KL stays aligned and folding sets `Δ=0` | `results/variational_1d.tsv`, `results/variational_1d_summary.tsv` |
| **4D Phase Diagram & Bijective KL** | `RealNVP4D` & ResMLP (`D=4, d=4`, 3 seeds) | Sign inversion between `ρ_inv ≈ 0.43` and `0.94`; `RealNVP4D + SIGReg` drops to `-0.312` versus `+0.939` for `RealNVP4D + KL`; `tr Cov(z)/d → 7.4×10⁻⁷` at `ρ_inv = 999` while `RankMe` rebounds to `3.41/4` | `results/phase_diagram.tsv`, `results/kl_and_collapse.tsv` |
| **FashionMNIST & Multi-Cluster SSD** | `SmoothConvEncoder` (`d=32`, 5 seeds) | At `λ=0.50`, `S_1:32` (`0.143` MN, `0.087` Shuf) and `h_256` invert; `log σ₁(J_z)` (`0.927`, `0.870`) and `SSD-10` recover where `K=1` Maha fails | `results/fmnist_unified.tsv`, `results/fmnist_same_layer.tsv` |
| **200-Ep CIFAR-10 & 400-Ep ViT** | `CIFARResNet18` & `CIFARViTTiny` (3 seeds) | `Geom` keeps SVHN Top-1 (`0.737`) positive; `Crop+Col` (both linear and area-scale `[0.35, 1.0]`) inverts ResNet (`0.050`) and 400-ep `89.0%`-LP ViT (`0.020` SVHN, `0.156` Shuf, `0.196` C100) while `SSD-10` reaches `0.813–0.997` | `results/cifar10_200ep.tsv`, `results/cifar10_crop_area_control.tsv`, `results/cifar10_vit.tsv` |
| **Native 224×224 Foundation JEPAs** | LeJEPA-S/B/16, I-JEPA-H/14, Caron & `lite_ssl` DINO, DINOv2 | Full-val `N=3,925` diagnostics; exact 64D LeJEPA `H64` and `n=100` non-degenerate `S_{1:d-2}` / pre-LN `S_{1:d}` invert on `PatchShuf` and `NINCO` | `results/foundation_jepa_vits.tsv`, `results/official_dino_vits16.tsv`, `results/layernorm_rank_audit.tsv`, `results/ijepa_exact1280.tsv` |
| **NormFree-H64 LeJEPA** | Imagenette ViT-S/16, 300 epochs, `M=33`, `λ_eff=0.931` | Full-val `RankMe=61.8/64`, `tr Cov/d=0.72`, `CovErr=0.48`, `79.8%`/`78.0%` probes; exact-64 gives `0.454` Shuf, `0.427` NINCO, `0.540` DTD (`view-MC`: `0.449`, `0.465`) | `results/native224_lejepa_lameff0931.tsv`, `results/view_averaged_jepa_score.tsv` |
| **ImageNet-1K & Blur Controls** | LeJEPA-S/B heads & CLS, I-JEPA-H/14, DINO, DINOv2 (`N_fit=45k`) | Zero-shot JEPA-SCORE (`0.319–0.450`) and 1280D I-JEPA fitted scorers (`0.337–0.490`; `s_rad=0.651`) stay `<0.50` on NINCO, while H64/CLS reach `0.528–0.717` (`0.738–0.786` on DINOv2); matched `32^2->224^2` blur lifts CIFAR-100 to `0.417–0.557` | `results/feature_space_controls_imagenet1k.tsv`, `results/upsampling_blur_control.tsv` |
| **Nyquist, Norm & Noise Audits** | 10-seed ResMLP, 3/6-layer Conv, DINOv2 | `10/10` `1×`-init seeds alias on `lite_ssl`'s `t_max=3, M=3` grid (`CovErr = 9.32` versus `0.129` at `M=17`); frozen post-LN cuts MNIST AUROC `0.549 → 0.344` at fixed `69.8%` LP; `98^2` `σ_obs=0` `S_{1:382}=0.816` vs `VJP-16=0.482`, while `σ_obs=0.30` inflates VJP-16 to `0.965` | `results/ablation_nyquist.tsv`, `results/ablation_norm_contrast.tsv`, `results/vit_noise_confound.tsv` |

## Repository Layout

```text
beyond-full-rank/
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
