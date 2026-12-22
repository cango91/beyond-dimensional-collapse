# Lean 4 Formalization (`JepaScoreProofs`)

Machine-checked Lean 4 (`v4.37.1`) + Mathlib4 (`v4.37.1`) proofs for Section 2 and Appendix A of **Beyond Full Rank: Jacobian Volume Inversion in Gaussianized JEPAs** (see Appendix E of `paper/main.pdf`).

Seven continuum analytical steps are derived in Section 2 and Appendix A and enter the Lean theorems below as explicit hypotheses: (i) Gateaux first-variation derivations of the stationary Euler–Lagrange ODEs (`hode`), (ii) weak-$H^1(p)$ sequential compactness and Riemann–Lebesgue continuum mean boundedness in Proposition 1 Part 3, (iii) elliptic regularity bootstrapping ($H^1(p) \to C^\infty$) linking Part 3 weak minimizers to Parts 1–2 smooth stationary points, (iv) dense $L^\infty$ truncation $g_R \to C_{\mathrm{P}}(p)$ together with instantiating scalar `cPoincare` at $C_{\mathrm{P}}(p)$, (v) the integral Donsker–Varadhan implication $\mathrm{KL}(f_\# q \,\|\, \mathcal{N}(0, 1)) < \infty \implies qf \in L^1(\mathbb{R})$ (`hqf_int`), (vi) existence, integrability, isotropy, and invariant-subspace measure-zero of Haar measure on $\mathrm{St}(d, m)$, and (vii) second-order Taylor reductions from discrete views to local Dirichlet and anisotropic penalties.

## Modules

- `JepaScoreProofs/SlopeCeiling.lean`: Proposition 1 (Part 1 Epps–Pulley kernel bound, AM–GM boundary vanishing, dual integral representations, CDF and `1/p(x)` slope ceiling, population zero-force non-stationarity of exact Gaussianization for all `ρ_inv > 0`, and global envelope threshold `c₁(x₀)`; Part 2 inter-mode valley-cliff bound; Part 3 Poincaré amplitude non-collapse window).
- `JepaScoreProofs/FiniteBatch.lean`: Exact finite-minibatch (`B ≥ 1`) Epps–Pulley expectation bias identity, finite-`B` kernel bound `< 8(1 - 1/(2B))` and `1/p(x)` slope ceiling, tightened `M_mode^{(B)}` valley-cliff bound, exact finite-`B` Poincaré window (`C_{t_max}^{(B)}`, `C̃_{t_max}^{(B)}`), unconditional `B = 1` global collapse, and 1D `(2π / Δt)ℤ` Nyquist periodicity of `M`-knot trapezoidal SIGReg.
- `JepaScoreProofs/ScalingAndBatch.lean`: Corollary 1 (`ℝ^D` spatial rescaling invariance of joint views, Fréchet derivatives, `s_vol` / `s_CoV` / `s_rad`, Spearman rank order, and empirical OOD AUROC) and Remark 1 (`B×` minibatch scaling equivalence, `c_256 = 13.75`, gradient clipping, and AdamW `ε` homogeneity).
- `JepaScoreProofs/KLBarrier.lean`: Proposition 2 (pointwise Donsker–Varadhan KL quadratic tail inequality, general stationary slope root, clean-anchor `< 1/√η` ceiling and `0 < M̃_η(x) ≤ E_p[|X|]`, item (i) high-density/tail sandwich, item (ii) compact minimum and linear-in-`p(x)` valley barrier, item (iii) uniqueness under `E_p[X²] < ∞`, Gaussian closed form, and `e^{-x⁴}` super-Gaussian tail slope limit).
- `JepaScoreProofs/SubspaceVJP.lean`: Proposition 3 (Schur-complement resolvent identity, `A`-invariant subspace characterization, spectral resolvent `symLog` integral, strict upward expectation bias `E_U[ŝ_{VJP,m}] > S_{1:r}` on positive-definite rank-`r` Gram operators, ambient-probe QR `log det` decomposition `ambient_vjp_qr_logdet_decomp`, and single-token / mean-pooled terminal `LayerNorm` Jacobian null vectors `w₁ᵀ J_z(x) ≡ 0`).

## Build & Verify

```bash
export PATH="$HOME/.elan/bin:$PATH"
cd lean
lake exe cache get
lake build
```

All 53 exported declarations (44 core theorems and lemmas plus 9 `deriv`/kernel-linked corollaries, verified at compile time in `JepaScoreProofs/AxiomAudit.lean`) compile with zero `sorry` and depend only on Lean's three standard kernel axioms (`propext`, `Classical.choice`, `Quot.sound`).
