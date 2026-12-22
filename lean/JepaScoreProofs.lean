module

public import JepaScoreProofs.SlopeCeiling
public import JepaScoreProofs.FiniteBatch
public import JepaScoreProofs.ScalingAndBatch
public import JepaScoreProofs.KLBarrier
public import JepaScoreProofs.SubspaceVJP
public import JepaScoreProofs.AxiomAudit

/-!
# Formalized Section 2 & Appendix A Proofs (`JepaScoreProofs`)

Root module importing all machine-checked Lean 4 / Mathlib4 proofs for
*Beyond Dimensional Collapse: Full-Rank Jacobian Sign Inversion in Gaussianized JEPAs*:

* `JepaScoreProofs.SlopeCeiling`: Proposition 1 (Parts 1–3) & Gaussianization threshold `c₁(x₀)`.
* `JepaScoreProofs.FiniteBatch`: Finite-batch (`B ≥ 1`) Proposition 1 & 1D Nyquist periodicity.
* `JepaScoreProofs.ScalingAndBatch`: Corollary 1 (`ℝ^D` spatial rescaling) & Remark 1 (`B×` scaling).
* `JepaScoreProofs.KLBarrier`: Proposition 2 (Eq. 6, `M̃_η` bounds, items i–iii, uniqueness, tails).
* `JepaScoreProofs.SubspaceVJP`: Strict subspace-VJP Schur/Loewner Jensen bias (Eq. 14).
-/
