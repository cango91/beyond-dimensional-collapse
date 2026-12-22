module

public import Mathlib.Analysis.Calculus.FDeriv.Comp
public import Mathlib.Analysis.Calculus.FDeriv.Linear
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# Corollary 1 & Remark 1: Spatial Rescaling Invariance and Minibatch-`B` Scaling

Formalization of Corollary 1 (`cor:scaling`) and Remark 1 (`rem:batch_d`) from Section 2.1
and Appendix A of *Beyond Full Rank: Jacobian Volume Inversion in
Gaussianized JEPAs*.
-/

@[expose] public section

open scoped BigOperators

namespace JepaScoreProofs

/-! ## Corollary 1: Spatial Rescaling Invariance in `ℝ^D` -/

/-- Spatially rescaled encoder `f_s(x') = f(s⁻¹ • x')`. -/
noncomputable def rescaleEncoder {E F : Type*} [SMul ℝ E] (s : ℝ) (f : E → F) (x' : E) : F :=
  f (s⁻¹ • x')

/-- Spatially rescaled stochastic view map `g_v'(x') = s • g_v(s⁻¹ • x')`. -/
noncomputable def rescaleView {E : Type*} [SMul ℝ E] (s : ℝ) (gv : E → E) (x' : E) : E :=
  s • gv (s⁻¹ • x')

/-- Exact joint view invariance: `f_s(g_v'(s • x)) = f(g_v(x))` for every `s ≠ 0`,
matching both `L_pred` and `L_SIGReg` in Eq. (1). -/
theorem rescaleEncoder_comp_rescaleView
    {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {s : ℝ} (hs : s ≠ 0) (f : E → F) (gv : E → E) (x : E) :
    rescaleEncoder s f (rescaleView s gv (s • x)) = f (gv x) := by
  unfold rescaleEncoder rescaleView
  rw [inv_smul_smul₀ hs, inv_smul_smul₀ hs]

/-- Invariance ratio `ρ_inv = ((1 - λ) / λ) (σ_aug / σ_mode)²` is preserved under matched
view and mode rescaling `(σ_aug, σ_mode) ↦ (s σ_aug, s σ_mode)` (`s ≠ 0`). -/
theorem rhoInv_rescaled_eq {lam sigAug sigMode s : ℝ} (hs : s ≠ 0) :
    ((1 - lam) / lam) * ((s * sigAug) / (s * sigMode)) ^ 2 =
      ((1 - lam) / lam) * (sigAug / sigMode) ^ 2 := by
  rw [mul_div_mul_left sigAug sigMode hs]

/-- Fréchet chain rule for `f_s(x') = f(s⁻¹ • x')`: if `f` has derivative `J` at `x` and `s ≠ 0`,
then `f_s` has derivative `s⁻¹ • J` at `s • x`. -/
theorem hasFDerivAt_rescaleEncoder
    {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    {f : E → F} {J : E →L[ℝ] F} {x : E} {s : ℝ}
    (hs : s ≠ 0) (hf : HasFDerivAt f J x) :
    HasFDerivAt (rescaleEncoder s f) (s⁻¹ • J) (s • x) := by
  let scaleInv : E →L[ℝ] E := s⁻¹ • ContinuousLinearMap.id ℝ E
  have hscale : HasFDerivAt scaleInv scaleInv (s • x) := scaleInv.hasFDerivAt
  have hx_eq : scaleInv (s • x) = x := by
    change s⁻¹ • (s • x) = x
    exact inv_smul_smul₀ hs x
  have hf_at : HasFDerivAt f J (scaleInv (s • x)) := hx_eq.symm ▸ hf
  have hcomp : HasFDerivAt (f ∘ scaleInv) (J.comp scaleInv) (s • x) :=
    hf_at.comp (s • x) hscale
  have hlin_eq : J.comp scaleInv = s⁻¹ • J := by
    ext v
    simp [scaleInv]
  change HasFDerivAt (fun x' ↦ f (s⁻¹ • x')) (s⁻¹ • J) (s • x)
  simpa [Function.comp_def, scaleInv, hlin_eq] using hcomp

/-- Radial score `s_rad(x) = -(1/2) ‖f(x)‖²` is strictly invariant under `x' = s • x` (`s ≠ 0`). -/
theorem sRad_rescaled_eq
    {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [SeminormedAddCommGroup F]
    {s : ℝ} (hs : s ≠ 0) (f : E → F) (x : E) :
    -(1 / 2 : ℝ) * ‖rescaleEncoder s f (s • x)‖ ^ 2 = -(1 / 2 : ℝ) * ‖f x‖ ^ 2 := by
  unfold rescaleEncoder
  rw [inv_smul_smul₀ hs]

/-- **Corollary 1 (Singular-value, JEPA-SCORE, CoV, and ambient log-density shift laws).**
Rescaling positive singular values `σ_k ↦ s⁻¹ σ_k` (`k ∈ Fin r`, `s > 0`) shifts both
`s_vol = ∑_k log σ_k` and `s_CoV = s_rad + s_vol` by `-r log s`, while rescaling ambient density
`p'(x') = s^{-D} p(s⁻¹ • x')` shifts `log p'` by `-D log s`. -/
theorem corollary1_score_and_density_shifts
    {r D : ℕ} {s sRad px : ℝ} (hs : 0 < s) (hpx : 0 < px)
    {sig : Fin r → ℝ} (hsig : ∀ k, 0 < sig k) :
    (∑ k : Fin r, Real.log (s⁻¹ * sig k)) =
      (∑ k : Fin r, Real.log (sig k)) - (r : ℝ) * Real.log s ∧
    (sRad + ∑ k : Fin r, Real.log (s⁻¹ * sig k)) =
      (sRad + ∑ k : Fin r, Real.log (sig k)) - (r : ℝ) * Real.log s ∧
    Real.log ((s ^ (-(D : ℤ))) * px) = Real.log px - (D : ℝ) * Real.log s := by
  have hs_inv_pos : 0 < s⁻¹ := inv_pos.mpr hs
  have hvol : (∑ k : Fin r, Real.log (s⁻¹ * sig k)) =
      (∑ k : Fin r, Real.log (sig k)) - (r : ℝ) * Real.log s := by
    have hterm : ∀ k : Fin r, Real.log (s⁻¹ * sig k) = Real.log (sig k) - Real.log s := by
      intro k
      rw [Real.log_mul hs_inv_pos.ne' (hsig k).ne', Real.log_inv]
      ring
    simp_rw [hterm, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul]
  have hcov : (sRad + ∑ k : Fin r, Real.log (s⁻¹ * sig k)) =
      (sRad + ∑ k : Fin r, Real.log (sig k)) - (r : ℝ) * Real.log s := by
    rw [hvol]
    ring
  have hdens : Real.log ((s ^ (-(D : ℤ))) * px) = Real.log px - (D : ℝ) * Real.log s := by
    have hspow_pos : 0 < s ^ (-(D : ℤ)) := zpow_pos hs _
    rw [Real.log_mul hspow_pos.ne' hpx.ne', Real.log_zpow]
    push_cast
    ring
  exact ⟨hvol, hcov, hdens⟩

/-- Mann–Whitney / empirical AUROC pairwise comparison kernel (with `1/2` tie convention). -/
noncomputable def mwKernel (u v : ℝ) : ℝ :=
  if v < u then 1 else if v = u then 1 / 2 else 0

/-- Empirical OOD AUROC (ID higher-is-in-distribution convention) over finite ID and OOD sets. -/
noncomputable def empiricalAuroc {m n : ℕ} (idScores : Fin m → ℝ) (oodScores : Fin n → ℝ) : ℝ :=
  ((m : ℝ) * (n : ℝ))⁻¹ * ∑ i : Fin m, ∑ j : Fin n, mwKernel (idScores i) (oodScores j)

/-- Uniform additive constant shifts `u ↦ u - c` preserve all strict/equality order relations
(hence Spearman rank vectors) and leave empirical OOD AUROC identically unchanged. -/
theorem shift_preserves_order_and_auroc {m n : ℕ} (idScores : Fin m → ℝ) (oodScores : Fin n → ℝ)
    (c : ℝ) :
    (∀ u v : ℝ, (u - c < v - c ↔ u < v) ∧ (u - c ≤ v - c ↔ u ≤ v)) ∧
    empiricalAuroc (fun i ↦ idScores i - c) (fun j ↦ oodScores j - c) =
      empiricalAuroc idScores oodScores := by
  refine ⟨fun u v ↦ ⟨sub_lt_sub_iff_right c, sub_le_sub_iff_right c⟩, ?_⟩
  unfold empiricalAuroc mwKernel
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  have hlt : (oodScores j - c < idScores i - c) ↔ oodScores j < idScores i :=
    sub_lt_sub_iff_right c
  have heq : (oodScores j - c = idScores i - c) ↔ oodScores j = idScores i :=
    sub_left_inj
  simp only [hlt, heq]

/-! ## Remark 1: Minibatch-`B` Scaling and Gradient Clipping Equivalence -/

/-- Effective loss/gradient scale factor `c_B = (1 - λ_ref) + B λ_ref` under `B×` EP scaling. -/
def cBatch (lamRef B : ℝ) : ℝ :=
  (1 - lamRef) + B * lamRef

/-- Effective SIGReg weight `λ_eff = B λ_ref / c_B`. -/
noncomputable def lamEff (lamRef B : ℝ) : ℝ :=
  (B * lamRef) / cBatch lamRef B

/-- **Remark 1a (Loss and gradient equivalence under `B×` scaling).**
Multiplying `L_SIGReg` by `B` at weight `λ_ref ∈ (0, 1)` equals `c_B` times the dimension-averaged
objective at `λ_eff = B λ_ref / c_B ∈ (0, 1)`. -/
theorem remark1_batch_scaling_equivalence
    {lamRef B : ℝ} (hlam0 : 0 < lamRef) (hlam1 : lamRef < 1) (hB : 0 < B)
    (Lpred Lsig : ℝ) :
    0 < cBatch lamRef B ∧
    0 < lamEff lamRef B ∧
    lamEff lamRef B < 1 ∧
    (1 - lamRef) * Lpred + lamRef * (B * Lsig) =
      cBatch lamRef B * ((1 - lamEff lamRef B) * Lpred + lamEff lamRef B * Lsig) := by
  have h1lam : 0 < 1 - lamRef := sub_pos.mpr hlam1
  have hcB_pos : 0 < cBatch lamRef B := by
    unfold cBatch
    positivity
  have hlamEff_pos : 0 < lamEff lamRef B := by
    unfold lamEff
    positivity
  have hlamEff_lt1 : lamEff lamRef B < 1 := by
    unfold lamEff
    rw [div_lt_one hcB_pos]
    unfold cBatch
    linarith
  have heq : (1 - lamRef) * Lpred + lamRef * (B * Lsig) =
      cBatch lamRef B * ((1 - lamEff lamRef B) * Lpred + lamEff lamRef B * Lsig) := by
    unfold lamEff
    have hcB_ne : cBatch lamRef B ≠ 0 := hcB_pos.ne'
    field_simp [hcB_ne]
    unfold cBatch
    ring
  exact ⟨hcB_pos, hlamEff_pos, hlamEff_lt1, heq⟩

/-- Exact reference constants cited in Remark 1 (`B = 256`, `λ_ref = 0.05`):
`c_256 = 13.75` and `λ_eff = 256 / 275` (`|λ_eff - 0.9309| < 10⁻⁴`). -/
theorem remark1_reference_constants :
    cBatch (5 / 100) 256 = 55 / 4 ∧
    lamEff (5 / 100) 256 = 256 / 275 ∧
    |lamEff (5 / 100) 256 - 9309 / 10000| < 1 / 10000 := by
  unfold lamEff cBatch
  refine ⟨by norm_num, by norm_num, ?_⟩
  norm_num

/-- Norm-based gradient clipping operator `clip(τ, g) = min(1, τ / ‖g‖) • g`. -/
noncomputable def gradClip {G : Type*} [SeminormedAddCommGroup G] [Module ℝ G]
    (tau : ℝ) (g : G) : G :=
  if ‖g‖ ≤ tau then g else (tau / ‖g‖) • g

/-- **Remark 1b (Gradient clipping & AdamW `ε` scaling homogeneity vs. early clipping).**
Scaling the clip threshold `τ ↦ c_B τ` scales clipped gradients homogeneously by `c_B` (and scaling
AdamW `ε ↦ c_B ε` preserves the step identically), whereas keeping a fixed threshold `τ` clips
whenever `‖g‖ > τ / c_B` (`c_B×` earlier). -/
theorem remark1_clip_and_adamw_invariance
    {G : Type*} [NormedAddCommGroup G] [NormedSpace ℝ G]
    {c tau m v eps : ℝ} (hc : 0 < c) (g : G) :
    gradClip (c * tau) (c • g) = c • gradClip tau g ∧
    (‖c • g‖ > tau ↔ ‖g‖ > tau / c) ∧
    (c * m) / (Real.sqrt (c ^ 2 * v) + c * eps) = m / (Real.sqrt v + eps) := by
  have hc_ne : c ≠ 0 := hc.ne'
  have hnorm_smul : ‖c • g‖ = c * ‖g‖ := by
    rw [norm_smul, Real.norm_of_nonneg hc.le]
  have hclip : gradClip (c * tau) (c • g) = c • gradClip tau g := by
    rcases eq_or_ne g 0 with rfl | hg_ne
    · unfold gradClip
      simp
    · unfold gradClip
      rw [hnorm_smul]
      have hcond : (c * ‖g‖ ≤ c * tau) ↔ ‖g‖ ≤ tau := mul_le_mul_iff_of_pos_left hc
      have hnorm_ne : ‖g‖ ≠ 0 := norm_ne_zero_iff.mpr hg_ne
      by_cases hle : ‖g‖ ≤ tau
      · simp only [hcond.mpr hle, hle, ↓reduceIte]
      · simp only [hcond.not.mpr hle, hle, ↓reduceIte, smul_smul]
        congr 1
        field_simp [hc_ne, hnorm_ne]
  have hearly : ‖c • g‖ > tau ↔ ‖g‖ > tau / c := by
    rw [hnorm_smul, gt_iff_lt, gt_iff_lt, div_lt_iff₀' hc]
  have hadam : (c * m) / (Real.sqrt (c ^ 2 * v) + c * eps) = m / (Real.sqrt v + eps) := by
    rw [Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc.le]
    have hden : c * Real.sqrt v + c * eps = c * (Real.sqrt v + eps) := by ring
    rw [hden, mul_div_mul_left m (Real.sqrt v + eps) hc_ne]
  exact ⟨hclip, hearly, hadam⟩

end JepaScoreProofs
