module

public import Mathlib.Analysis.Matrix.PosDef
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.MeasureTheory.Integral.IntegralEqImproper

/-!
# Strict Subspace-VJP Jensen Bias (Section 2.2 & Appendix A, Eq. 14)

Formalization of the projected-subspace VJP upward Jensen bias from Section 2.2 and Appendix A
of *Beyond Full Rank: Jacobian Volume Inversion in Gaussianized JEPAs*:

1. Schur-complement resolvent identity `Uᵀ M_s⁻¹ U - (Uᵀ M_s U)⁻¹ = W_sᵀ M_s W_s ⪰ 0`
   for `M_s = A + s I_d ≻ 0` and orthonormal `U` (`Uᵀ U = I_m`).
2. Invariant-subspace characterization `tr(W_sᵀ M_s W_s) = 0 ↔ W_s = 0 ↔ A U = U (Uᵀ A U)`.
3. Exact integral identity (Eq. 14):
   `log det(Uᵀ A U) - tr(Uᵀ (symLog A) U) = ∫₀^∞ tr(W_sᵀ M_s W_s) ds ≥ 0`,
   with strict inequality `> 0` whenever `A U ≠ U (Uᵀ A U)`.
4. Strict upward expectation bias `E_U[ŝ_{VJP,m}] > S_{1:d}` when `E_U[U Uᵀ] = (m/d) I_d` and
   non-invariant `m`-planes occur with positive measure.
-/

@[expose] public section

open Matrix MeasureTheory Filter Topology
open scoped BigOperators

namespace JepaScoreProofs

/-! ## Positive-Definite Resolvent & Projected Subspace Helpers -/

lemma mulVec_injective_of_orthonormal {d m : ℕ} {U : Matrix (Fin d) (Fin m) ℝ}
    (hU : Uᵀ * U = 1) : Function.Injective U.mulVec := by
  intro x y hxy
  have h1 : (Uᵀ * U) *ᵥ x = (Uᵀ * U) *ᵥ y := by
    rw [← mulVec_mulVec, ← mulVec_mulVec, hxy]
  simpa [hU] using h1

lemma posDef_shifted {d : ℕ} {A : Matrix (Fin d) (Fin d) ℝ} (hA : A.PosDef)
    {s : ℝ} (hs : 0 < s) : (A + s • (1 : Matrix (Fin d) (Fin d) ℝ)).PosDef := by
  have hsym : (A + s • (1 : Matrix (Fin d) (Fin d) ℝ)).IsHermitian := by
    refine hA.isHermitian.add ?_
    simp [IsHermitian]
  refine PosDef.of_dotProduct_mulVec_pos hsym fun x hx ↦ ?_
  rw [add_mulVec, smul_mulVec, one_mulVec, dotProduct_add, dotProduct_smul, smul_eq_mul]
  have hAx : 0 < star x ⬝ᵥ (A *ᵥ x) := hA.dotProduct_mulVec_pos hx
  have hxx : 0 ≤ star x ⬝ᵥ x := by
    simp only [dotProduct, star_trivial]
    exact Finset.sum_nonneg fun i _ ↦ mul_self_nonneg (x i)
  linarith [mul_nonneg hs.le hxx]

lemma posDef_projected {d m : ℕ} {M : Matrix (Fin d) (Fin d) ℝ} (hM : M.PosDef)
    {U : Matrix (Fin d) (Fin m) ℝ} (hU : Uᵀ * U = 1) : (Uᵀ * M * U).PosDef := by
  have hconj : Uᴴ = Uᵀ := conjTranspose_eq_transpose_of_trivial U
  rw [← hconj]
  exact hM.conjTranspose_mul_mul_same (mulVec_injective_of_orthonormal hU)

/-- Shifted Gram matrix `M_s = A + s I_d`. -/
def shiftedGram {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) (s : ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  A + s • 1

/-- Schur-resolvent defect matrix `W_s = M_s⁻¹ U - U (Uᵀ M_s U)⁻¹`. -/
noncomputable def schurDefect {d m : ℕ} (A : Matrix (Fin d) (Fin d) ℝ)
    (U : Matrix (Fin d) (Fin m) ℝ) (s : ℝ) : Matrix (Fin d) (Fin m) ℝ :=
  (shiftedGram A s)⁻¹ * U - U * (Uᵀ * shiftedGram A s * U)⁻¹

/-- **Schur-Resolvent Identity (Appendix A):**
For `M_s = A + s I_d ≻ 0` and `Uᵀ U = I_m`,
`W_sᵀ M_s W_s = Uᵀ M_s⁻¹ U - (Uᵀ M_s U)⁻¹` and `(W_sᵀ M_s W_s).PosSemidef`. -/
theorem schur_resolvent_identity
    {d m : ℕ} {A : Matrix (Fin d) (Fin d) ℝ} (hA : A.PosDef)
    {U : Matrix (Fin d) (Fin m) ℝ} (hU : Uᵀ * U = 1) {s : ℝ} (hs : 0 < s) :
    let Ms := shiftedGram A s
    let Ws := schurDefect A U s
    Wsᵀ * Ms * Ws = Uᵀ * Ms⁻¹ * U - (Uᵀ * Ms * U)⁻¹ ∧ (Wsᵀ * Ms * Ws).PosSemidef := by
  intro Ms Ws
  have hMs : Ms.PosDef := posDef_shifted hA hs
  have hBs : (Uᵀ * Ms * U).PosDef := posDef_projected hMs hU
  have hMs_det : IsUnit Ms.det := (isUnit_iff_isUnit_det _).mp hMs.isUnit
  have hBs_det : IsUnit (Uᵀ * Ms * U).det := (isUnit_iff_isUnit_det _).mp hBs.isUnit
  have hMs_inv_sym : (Ms⁻¹)ᵀ = Ms⁻¹ := by simpa [IsHermitian] using hMs.inv.isHermitian
  have hBs_inv_sym : ((Uᵀ * Ms * U)⁻¹)ᵀ = (Uᵀ * Ms * U)⁻¹ := by
    simpa [IsHermitian] using hBs.inv.isHermitian
  have hpsd : (Wsᵀ * Ms * Ws).PosSemidef := by
    have hconj : Wsᴴ = Wsᵀ := conjTranspose_eq_transpose_of_trivial Ws
    rw [← hconj]
    exact hMs.posSemidef.conjTranspose_mul_mul_same Ws
  refine ⟨?_, hpsd⟩
  let Bs := Uᵀ * Ms * U
  change (Ms⁻¹ * U - U * Bs⁻¹)ᵀ * Ms * (Ms⁻¹ * U - U * Bs⁻¹) = Uᵀ * Ms⁻¹ * U - Bs⁻¹
  have hT : (Ms⁻¹ * U - U * Bs⁻¹)ᵀ = Uᵀ * Ms⁻¹ - Bs⁻¹ * Uᵀ := by
    rw [transpose_sub, transpose_mul, transpose_mul, hMs_inv_sym, hBs_inv_sym]
  rw [hT]
  have h1 : (Uᵀ * Ms⁻¹ - Bs⁻¹ * Uᵀ) * Ms = Uᵀ - Bs⁻¹ * Uᵀ * Ms := by
    rw [Matrix.sub_mul, Matrix.mul_assoc, Ms.nonsing_inv_mul hMs_det, Matrix.mul_one]
  rw [h1, Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub]
  have h2 : Bs⁻¹ * Uᵀ * Ms * (Ms⁻¹ * U) = Bs⁻¹ := by
    calc
      Bs⁻¹ * Uᵀ * Ms * (Ms⁻¹ * U)
        = Bs⁻¹ * (Uᵀ * (Ms * Ms⁻¹) * U) := by simp only [Matrix.mul_assoc]
      _ = Bs⁻¹ * (Uᵀ * (1 : Matrix (Fin d) (Fin d) ℝ) * U) := by rw [Ms.mul_nonsing_inv hMs_det]
      _ = Bs⁻¹ := by rw [Matrix.mul_one, hU, Matrix.mul_one]
  have h3 : Bs⁻¹ * Uᵀ * Ms * (U * Bs⁻¹) = Bs⁻¹ := by
    calc
      Bs⁻¹ * Uᵀ * Ms * (U * Bs⁻¹)
        = Bs⁻¹ * ((Uᵀ * Ms * U) * Bs⁻¹) := by simp only [Matrix.mul_assoc]
      _ = Bs⁻¹ * (Bs * Bs⁻¹) := rfl
      _ = Bs⁻¹ := by rw [Bs.mul_nonsing_inv hBs_det, Matrix.mul_one]
  have h4 : Uᵀ * (U * Bs⁻¹) = Bs⁻¹ := by
    rw [← Matrix.mul_assoc, hU, Matrix.one_mul]
  have h5 : Uᵀ * (Ms⁻¹ * U) = Uᵀ * Ms⁻¹ * U := (Matrix.mul_assoc _ _ _).symm
  rw [h2, h3, h4, h5, sub_self, sub_zero]

lemma trace_nonneg_of_posSemidef {k : ℕ} {P : Matrix (Fin k) (Fin k) ℝ} (hP : P.PosSemidef) :
    0 ≤ P.trace := by
  rw [Matrix.trace]
  refine Finset.sum_nonneg fun i _ ↦ ?_
  change 0 ≤ P i i
  have hdot := hP.re_dotProduct_nonneg (Pi.single i 1)
  simpa [dotProduct, mulVec, Pi.single_apply] using hdot

/-- **Invariant-Subspace Characterization (Appendix A):**
For `M_s = A + s I_d ≻ 0` (`s > 0`) and `Uᵀ U = I_m`,
`tr(W_sᵀ M_s W_s) ≥ 0`, and `tr(W_sᵀ M_s W_s) = 0 ↔ W_s = 0 ↔ A U = U (Uᵀ A U)`. -/
theorem trace_schur_eq_zero_iff_invariant
    {d m : ℕ} {A : Matrix (Fin d) (Fin d) ℝ} (hA : A.PosDef)
    {U : Matrix (Fin d) (Fin m) ℝ} (hU : Uᵀ * U = 1) {s : ℝ} (hs : 0 < s) :
    let Ms := shiftedGram A s
    let Ws := schurDefect A U s
    0 ≤ (Wsᵀ * Ms * Ws).trace ∧
    ((Wsᵀ * Ms * Ws).trace = 0 ↔ Ws = 0) ∧
    (Ws = 0 ↔ A * U = U * (Uᵀ * A * U)) := by
  intro Ms Ws
  have hMs : Ms.PosDef := posDef_shifted hA hs
  have hBs : (Uᵀ * Ms * U).PosDef := posDef_projected hMs hU
  have hMs_det : IsUnit Ms.det := (isUnit_iff_isUnit_det _).mp hMs.isUnit
  have hBs_det : IsUnit (Uᵀ * Ms * U).det := (isUnit_iff_isUnit_det _).mp hBs.isUnit
  have hpsd : (Wsᵀ * Ms * Ws).PosSemidef := (schur_resolvent_identity hA hU hs).2
  have htr_nonneg : 0 ≤ (Wsᵀ * Ms * Ws).trace := trace_nonneg_of_posSemidef hpsd
  have htr_iff : (Wsᵀ * Ms * Ws).trace = 0 ↔ Ws = 0 := by
    rw [hpsd.trace_eq_zero_iff]
    constructor
    · intro hzero
      by_contra hWs_ne
      have hex : ∃ i j, Ws i j ≠ 0 := by
        by_contra hall
        have hall' : ∀ i j, Ws i j = 0 := fun i j ↦ Decidable.byContradiction fun h ↦ hall ⟨i, j, h⟩
        exact hWs_ne (Matrix.ext hall')
      obtain ⟨i, j, hij⟩ := hex
      let col_j : Fin d → ℝ := fun r ↦ Ws r j
      have hcol_ne : col_j ≠ 0 := fun hc ↦ hij (congrFun hc i)
      have hpos : 0 < star col_j ⬝ᵥ (Ms *ᵥ col_j) := by
        simpa using hMs.re_dotProduct_pos hcol_ne
      have hentry : (Wsᵀ * Ms * Ws) j j = star col_j ⬝ᵥ (Ms *ᵥ col_j) := by
        simp only [Matrix.mul_apply, transpose_apply, dotProduct, mulVec, star_trivial, col_j,
          Finset.mul_sum, Finset.sum_mul]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun r _ ↦ Finset.sum_congr rfl fun c _ ↦ ?_
        ring
      have h0j : (Wsᵀ * Ms * Ws) j j = 0 := by rw [hzero]; rfl
      linarith
    · intro h0
      simp [h0]
  have hWs_iff_Ms : Ws = 0 ↔ Ms * U = U * (Uᵀ * Ms * U) := by
    unfold Ws schurDefect
    change Ms⁻¹ * U - U * (Uᵀ * Ms * U)⁻¹ = 0 ↔ Ms * U = U * (Uᵀ * Ms * U)
    rw [sub_eq_zero]
    let Bs := Uᵀ * Ms * U
    constructor
    · intro heq
      have h1 : Ms * (Ms⁻¹ * U) = Ms * (U * Bs⁻¹) := congrArg (Ms * ·) heq
      rw [← Matrix.mul_assoc, Ms.mul_nonsing_inv hMs_det, Matrix.one_mul] at h1
      have h2 : U * Bs = (Ms * (U * Bs⁻¹)) * Bs := congrArg (· * Bs) h1
      rw [Matrix.mul_assoc, Matrix.mul_assoc, Bs.nonsing_inv_mul hBs_det, Matrix.mul_one] at h2
      exact h2.symm
    · intro hinv_sub
      have h1 : Ms⁻¹ * (Ms * U) = Ms⁻¹ * (U * Bs) := congrArg (Ms⁻¹ * ·) hinv_sub
      rw [← Matrix.mul_assoc, Ms.nonsing_inv_mul hMs_det, Matrix.one_mul] at h1
      have h2 : U * Bs⁻¹ = (Ms⁻¹ * (U * Bs)) * Bs⁻¹ := congrArg (· * Bs⁻¹) h1
      rw [Matrix.mul_assoc, Matrix.mul_assoc, Bs.mul_nonsing_inv hBs_det, Matrix.mul_one] at h2
      exact h2.symm
  have hMs_iff_A : Ms * U = U * (Uᵀ * Ms * U) ↔ A * U = U * (Uᵀ * A * U) := by
    unfold Ms shiftedGram
    have hlhs : (A + s • 1) * U = A * U + s • U := by
      rw [Matrix.add_mul, Matrix.smul_mul, Matrix.one_mul]
    have hrhs : U * (Uᵀ * (A + s • 1) * U) = U * (Uᵀ * A * U) + s • U := by
      rw [Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, hU,
        Matrix.mul_add, Matrix.mul_smul, Matrix.mul_one]
    rw [hlhs, hrhs]
    exact add_left_inj (s • U)
  exact ⟨htr_nonneg, htr_iff, hWs_iff_Ms.trans hMs_iff_A⟩

/-! ## Scalar & Matrix Spectral Resolvent Integral for `log det` and `symLog` -/

/-- Scalar resolvent representation `∫₀^∞ (1 / (1 + s) - 1 / (λ + s)) ds = log λ` for `λ > 0`. -/
theorem scalar_resolvent_log {lam : ℝ} (hlam : 0 < lam) :
    IntegrableOn (fun s : ℝ ↦ 1 / (1 + s) - 1 / (lam + s)) (Set.Ioi 0) volume ∧
    (∫ s in Set.Ioi (0 : ℝ), (1 / (1 + s) - 1 / (lam + s))) = Real.log lam := by
  let F : ℝ → ℝ := fun s ↦ Real.log ((1 + s) / (lam + s))
  let dF : ℝ → ℝ := fun s ↦ 1 / (1 + s) - 1 / (lam + s)
  have hdF : ∀ s ∈ Set.Ici (0 : ℝ), HasDerivAt F (dF s) s := by
    intro s hs
    have hs0 : 0 ≤ s := hs
    have h1s : 0 < 1 + s := by linarith
    have hlams : 0 < lam + s := by linarith
    have hopen1 : IsOpen {r : ℝ | 0 < 1 + r} :=
      isOpen_lt continuous_const (continuous_const.add continuous_id)
    have hopen2 : IsOpen {r : ℝ | 0 < lam + r} :=
      isOpen_lt continuous_const (continuous_const.add continuous_id)
    have h_eq : ∀ᶠ r in 𝓝 s, F r = Real.log (1 + r) - Real.log (lam + r) := by
      filter_upwards [(hopen1.inter hopen2).mem_nhds ⟨h1s, hlams⟩] with r hr
      exact Real.log_div hr.1.ne' hr.2.ne'
    have h1 : HasDerivAt (fun r : ℝ ↦ Real.log (1 + r)) (1 / (1 + s)) s := by
      have hid : HasDerivAt (fun r : ℝ ↦ (1 : ℝ) + r) (0 + 1) s :=
        (hasDerivAt_const s (1 : ℝ)).add (hasDerivAt_id s)
      rw [zero_add] at hid
      simpa [one_div] using hid.log h1s.ne'
    have h2 : HasDerivAt (fun r : ℝ ↦ Real.log (lam + r)) (1 / (lam + s)) s := by
      have hid : HasDerivAt (fun r : ℝ ↦ lam + r) (0 + 1) s :=
        (hasDerivAt_const s lam).add (hasDerivAt_id s)
      rw [zero_add] at hid
      simpa [one_div] using hid.log hlams.ne'
    exact (h1.sub h2).congr_of_eventuallyEq h_eq
  have hlim : Tendsto F atTop (𝓝 0) := by
    have hrat : Tendsto (fun s : ℝ ↦ (1 + s) / (lam + s)) atTop (𝓝 1) := by
      have hnum : Tendsto (fun s : ℝ ↦ s⁻¹ + 1) atTop (𝓝 (0 + 1)) :=
        tendsto_inv_atTop_zero.add tendsto_const_nhds
      have hden : Tendsto (fun s : ℝ ↦ lam * s⁻¹ + 1) atTop (𝓝 (lam * 0 + 1)) :=
        (tendsto_inv_atTop_zero.const_mul lam).add tendsto_const_nhds
      have hdiv := hnum.div hden (by norm_num)
      simp only [zero_add, mul_zero, div_one] at hdiv
      refine hdiv.congr' ?_
      filter_upwards [Ioi_mem_atTop (0 : ℝ)] with s hs
      have hs_pos : 0 < s := hs
      have hs_ne : s ≠ 0 := hs_pos.ne'
      have hlams_ne : lam + s ≠ 0 := (by linarith : 0 < lam + s).ne'
      change (s⁻¹ + 1) / (lam * s⁻¹ + 1) = (1 + s) / (lam + s)
      field_simp [hs_ne, hlams_ne]
    have hlog := (Real.continuousAt_log one_ne_zero).tendsto.comp hrat
    simpa only [Real.log_one] using (show Tendsto F atTop (𝓝 (Real.log 1)) from hlog)
  have hF0 : 0 - F 0 = Real.log lam := by
    unfold F
    simp only [add_zero, zero_sub]
    rw [Real.log_div one_ne_zero hlam.ne', Real.log_one, zero_sub, neg_neg]
  rcases le_total 1 lam with hge1 | hle1
  · have hnonneg : ∀ s ∈ Set.Ioi (0 : ℝ), 0 ≤ dF s := by
      intro s hs
      unfold dF
      have hs_pos : 0 < s := hs
      rw [sub_nonneg]
      exact one_div_le_one_div_of_le (by linarith) (by linarith)
    have hint : IntegrableOn dF (Set.Ioi 0) volume :=
      integrableOn_Ioi_deriv_of_nonneg' hdF hnonneg hlim
    have hval := integral_Ioi_of_hasDerivAt_of_tendsto' hdF hint hlim
    exact ⟨hint, hval.trans hF0⟩
  · have hnonpos : ∀ s ∈ Set.Ioi (0 : ℝ), dF s ≤ 0 := by
      intro s hs
      unfold dF
      have hs_pos : 0 < s := hs
      rw [sub_nonpos]
      exact one_div_le_one_div_of_le (by linarith) (by linarith)
    have hint : IntegrableOn dF (Set.Ioi 0) volume :=
      integrableOn_Ioi_deriv_of_nonpos' hdF hnonpos hlim
    have hval := integral_Ioi_of_hasDerivAt_of_tendsto' hdF hint hlim
    exact ⟨hint, hval.trans hF0⟩

/-- Spectral matrix logarithm `symLog B = Q diag(log λ_i) Qᵀ` of a symmetric positive-definite
matrix `B ≻ 0`. -/
noncomputable def symLog {k : ℕ} (B : Matrix (Fin k) (Fin k) ℝ) (hB : B.PosDef) :
    Matrix (Fin k) (Fin k) ℝ :=
  let Q : Matrix (Fin k) (Fin k) ℝ := ↑hB.isHermitian.eigenvectorUnitary
  Q * Matrix.diagonal (fun i ↦ Real.log (hB.isHermitian.eigenvalues i)) * Qᵀ

/-- Weighted spectral resolvent trace formula: for any SPD matrix `B ≻ 0` and weight matrix `P`,
on `s > 0` the resolvent trace equals a smooth rational sum over eigenvalues of `B`, is integrable
on `(0, ∞)`, and integrates to `tr(P * symLog B)` (with `tr(symLog B) = log(det B)`). -/
theorem trace_mul_symLog_eq_resolvent_integral
    {k : ℕ} (B P : Matrix (Fin k) (Fin k) ℝ) (hB : B.PosDef) :
    let Q : Matrix (Fin k) (Fin k) ℝ := ↑hB.isHermitian.eigenvectorUnitary
    let ev : Fin k → ℝ := hB.isHermitian.eigenvalues
    let resTr := fun s : ℝ ↦
      (P * ((1 / (1 + s)) • (1 : Matrix (Fin k) (Fin k) ℝ) - (shiftedGram B s)⁻¹)).trace
    (symLog B hB).trace = Real.log B.det ∧
    (∀ s ∈ Set.Ioi (0 : ℝ),
      resTr s = ∑ i : Fin k, (Qᵀ * P * Q) i i * (1 / (1 + s) - 1 / (ev i + s))) ∧
    ContinuousOn resTr (Set.Ioi 0) ∧
    IntegrableOn resTr (Set.Ioi 0) volume ∧
    (P * symLog B hB).trace = ∫ s in Set.Ioi (0 : ℝ), resTr s := by
  intro Q ev resTr
  have hQ_right : Q * Qᵀ = 1 := by
    have h1 : Q * star Q = 1 := Unitary.coe_mul_star_self _
    have hstar : star Q = Qᵀ := by simp [Matrix.star_eq_conjTranspose]
    exact hstar ▸ h1
  have hQ_left : Qᵀ * Q = 1 := by
    have h1 : star Q * Q = 1 := Unitary.coe_star_mul_self _
    have hstar : star Q = Qᵀ := by simp [Matrix.star_eq_conjTranspose]
    exact hstar ▸ h1
  have hB_spec : B = Q * Matrix.diagonal ev * Qᵀ := by
    have h := hB.isHermitian.spectral_theorem
    simpa [Q, ev, Unitary.conjStarAlgAut_apply, Matrix.star_eq_conjTranspose] using h
  have htr_det : (symLog B hB).trace = Real.log B.det := by
    change (Q * Matrix.diagonal (fun i ↦ Real.log (ev i)) * Qᵀ).trace = Real.log B.det
    rw [Matrix.trace_mul_cycle, hQ_left, Matrix.one_mul, Matrix.trace_diagonal]
    have hdet : B.det = ∏ i, ev i := by
      simpa [ev] using hB.isHermitian.det_eq_prod_eigenvalues
    rw [hdet, Real.log_prod fun i _ ↦ (hB.eigenvalues_pos i).ne']
  have h_scalar_diag : ∀ c : ℝ,
      c • (1 : Matrix (Fin k) (Fin k) ℝ) = Q * Matrix.diagonal (fun _ ↦ c) * Qᵀ := by
    intro c
    have hd : Matrix.diagonal (fun _ : Fin k ↦ c) = c • (1 : Matrix (Fin k) (Fin k) ℝ) := by
      ext i j
      by_cases hij : i = j <;> simp [Matrix.diagonal, hij]
    rw [hd, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, hQ_right]
  have h_inv_spec : ∀ s > (0 : ℝ),
      (shiftedGram B s)⁻¹ = Q * Matrix.diagonal (fun i ↦ (ev i + s)⁻¹) * Qᵀ := by
    intro s hs
    have hBs : (shiftedGram B s).PosDef := posDef_shifted hB hs
    have hBs_det : IsUnit (shiftedGram B s).det := (isUnit_iff_isUnit_det _).mp hBs.isUnit
    have hBs_eq : shiftedGram B s = Q * Matrix.diagonal (fun i ↦ ev i + s) * Qᵀ := by
      unfold shiftedGram
      conv_lhs => rw [hB_spec]
      rw [h_scalar_diag s, ← Matrix.add_mul, ← Matrix.mul_add, Matrix.diagonal_add]
    let Cand := Q * Matrix.diagonal (fun i ↦ (ev i + s)⁻¹) * Qᵀ
    have hmul_one : shiftedGram B s * Cand = 1 := by
      rw [hBs_eq]
      unfold Cand
      calc
        (Q * Matrix.diagonal (fun i ↦ ev i + s) * Qᵀ) *
            (Q * Matrix.diagonal (fun i ↦ (ev i + s)⁻¹) * Qᵀ)
          = Q * (Matrix.diagonal (fun i ↦ ev i + s) *
              ((Qᵀ * Q) * Matrix.diagonal (fun i ↦ (ev i + s)⁻¹))) * Qᵀ :=
            by simp only [Matrix.mul_assoc]
        _ = Q * (Matrix.diagonal (fun i ↦ ev i + s) *
              Matrix.diagonal (fun i ↦ (ev i + s)⁻¹)) * Qᵀ := by
            rw [hQ_left, Matrix.one_mul]
        _ = Q * 1 * Qᵀ := by
            congr 2
            rw [Matrix.diagonal_mul_diagonal]
            rw [← Matrix.diagonal_one]
            congr 1; ext i
            have hev_pos : 0 < ev i := hB.eigenvalues_pos i
            exact mul_inv_cancel₀ (by linarith)
        _ = 1 := by rw [Matrix.mul_one, hQ_right]
    have hleft := congrArg ((shiftedGram B s)⁻¹ * ·) hmul_one
    rw [← Matrix.mul_assoc, (shiftedGram B s).nonsing_inv_mul hBs_det, Matrix.one_mul,
      Matrix.mul_one] at hleft
    exact hleft.symm
  let w : Fin k → ℝ := fun i ↦ (Qᵀ * P * Q) i i
  have htr_diag : ∀ g : Fin k → ℝ, (P * (Q * Matrix.diagonal g * Qᵀ)).trace = ∑ i, w i * g i := by
    intro g
    have hassoc : P * (Q * Matrix.diagonal g * Qᵀ) = (P * Q * Matrix.diagonal g) * Qᵀ := by
      simp only [Matrix.mul_assoc]
    rw [hassoc, Matrix.trace_mul_comm, ← Matrix.mul_assoc, ← Matrix.mul_assoc]
    simp [Matrix.trace, Matrix.mul_diagonal, w]
  have h_ptwise : ∀ s ∈ Set.Ioi (0 : ℝ),
      resTr s = ∑ i : Fin k, w i * (1 / (1 + s) - 1 / (ev i + s)) := by
    intro s hs
    unfold resTr
    rw [h_inv_spec s hs, h_scalar_diag (1 / (1 + s)), ← Matrix.sub_mul, ← Matrix.mul_sub,
      Matrix.diagonal_sub, htr_diag]
    simp only [one_div]
  have h_rat_cont : ContinuousOn
      (fun s : ℝ ↦ ∑ i : Fin k, w i * (1 / (1 + s) - 1 / (ev i + s))) (Set.Ioi 0) := by
    refine continuousOn_finsetSum _ fun i _ ↦ continuousOn_const.mul ?_
    have h1 : ContinuousOn (fun s : ℝ ↦ 1 / (1 + s)) (Set.Ioi 0) :=
      continuousOn_const.div (continuousOn_const.add continuousOn_id) fun s hs ↦ by
        have hs_pos : 0 < s := hs
        exact (by linarith : (0 : ℝ) < 1 + s).ne'
    have h2 : ContinuousOn (fun s : ℝ ↦ 1 / (ev i + s)) (Set.Ioi 0) :=
      continuousOn_const.div (continuousOn_const.add continuousOn_id) fun s hs ↦ by
        have hs_pos : 0 < s := hs
        have hev_pos : 0 < ev i := hB.eigenvalues_pos i
        exact (by linarith : (0 : ℝ) < ev i + s).ne'
    exact h1.sub h2
  have h_res_cont : ContinuousOn resTr (Set.Ioi 0) :=
    h_rat_cont.congr h_ptwise
  have h_sum_int : IntegrableOn
      (fun s : ℝ ↦ ∑ i : Fin k, w i * (1 / (1 + s) - 1 / (ev i + s))) (Set.Ioi 0) volume :=
    integrable_finsetSum _ fun i _ ↦
      (scalar_resolvent_log (hB.eigenvalues_pos i)).1.const_mul (w i)
  have hint_lhs : IntegrableOn resTr (Set.Ioi 0) volume :=
    h_sum_int.congr_fun (fun s hs ↦ (h_ptwise s hs).symm) measurableSet_Ioi
  have hint_val : (∫ s in Set.Ioi (0 : ℝ), resTr s) = (P * symLog B hB).trace := by
    rw [setIntegral_congr_fun measurableSet_Ioi h_ptwise,
      integral_finsetSum _ fun i _ ↦
        (scalar_resolvent_log (hB.eigenvalues_pos i)).1.const_mul (w i)]
    change (∑ i : Fin k, ∫ s in Set.Ioi (0 : ℝ), w i * (1 / (1 + s) - 1 / (ev i + s))) =
      (P * (Q * Matrix.diagonal (fun i ↦ Real.log (ev i)) * Qᵀ)).trace
    rw [htr_diag]
    refine Finset.sum_congr rfl fun i _ ↦ ?_
    rw [integral_const_mul, (scalar_resolvent_log (hB.eigenvalues_pos i)).2]
  exact ⟨htr_det, h_ptwise, h_res_cont, hint_lhs, hint_val.symm⟩

/-- **Strict Subspace-VJP Jensen Bias (Section 2.2 & Appendix A, Eq. 14):**
For any `A ≻ 0` (`A ∈ ℝ^{d×d}`) and orthonormal `U ∈ ℝ^{d×m}` (`Uᵀ U = I_m`),
`log det(Uᵀ A U) - tr(Uᵀ (symLog A) U) = ∫₀^∞ tr(W_sᵀ M_s W_s) ds ≥ 0`,
with strict inequality `> 0` if and only if `col(U)` is not an `A`-invariant subspace
(`A U ≠ U (Uᵀ A U)`). -/
theorem subspace_vjp_jensen_eq_and_strict
    {d m : ℕ} {A : Matrix (Fin d) (Fin d) ℝ} (hA : A.PosDef)
    {U : Matrix (Fin d) (Fin m) ℝ} (hU : Uᵀ * U = 1) :
    let integrand := fun s : ℝ ↦
      ((schurDefect A U s)ᵀ * shiftedGram A s * schurDefect A U s).trace
    IntegrableOn integrand (Set.Ioi 0) volume ∧
    Real.log (Uᵀ * A * U).det - (Uᵀ * symLog A hA * U).trace =
      ∫ s in Set.Ioi (0 : ℝ), integrand s ∧
    0 ≤ Real.log (Uᵀ * A * U).det - (Uᵀ * symLog A hA * U).trace ∧
    (0 < Real.log (Uᵀ * A * U).det - (Uᵀ * symLog A hA * U).trace ↔
      A * U ≠ U * (Uᵀ * A * U)) := by
  intro integrand
  have hB : (Uᵀ * A * U).PosDef := posDef_projected hA hU
  obtain ⟨htr_B, _, hcont_B, hint_B, hval_B⟩ :=
    trace_mul_symLog_eq_resolvent_integral (Uᵀ * A * U) 1 hB
  obtain ⟨_, _, hcont_A, hint_A, hval_A⟩ :=
    trace_mul_symLog_eq_resolvent_integral A (U * Uᵀ) hA
  rw [Matrix.one_mul] at hval_B
  have hlogB : Real.log (Uᵀ * A * U).det = (symLog (Uᵀ * A * U) hB).trace := htr_B.symm
  have htr_U : (Uᵀ * symLog A hA * U).trace = ((U * Uᵀ) * symLog A hA).trace := by
    have hassoc : Uᵀ * symLog A hA * U = (Uᵀ * symLog A hA) * U := rfl
    rw [hassoc, Matrix.trace_mul_comm, ← Matrix.mul_assoc]
  have h_shifted_proj : ∀ s : ℝ, shiftedGram (Uᵀ * A * U) s = Uᵀ * shiftedGram A s * U := by
    intro s
    unfold shiftedGram
    rw [Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, hU]
  have h_diff_eq : ∀ s ∈ Set.Ioi (0 : ℝ),
      ((1 : Matrix (Fin m) (Fin m) ℝ) *
        ((1 / (1 + s)) • (1 : Matrix (Fin m) (Fin m) ℝ) - (shiftedGram (Uᵀ * A * U) s)⁻¹)).trace -
      ((U * Uᵀ) *
        ((1 / (1 + s)) • (1 : Matrix (Fin d) (Fin d) ℝ) - (shiftedGram A s)⁻¹)).trace =
      integrand s := by
    intro s hs
    have hs_pos : 0 < s := hs
    rw [Matrix.one_mul, h_shifted_proj s]
    have hcycle : ((U * Uᵀ) *
        ((1 / (1 + s)) • (1 : Matrix (Fin d) (Fin d) ℝ) - (shiftedGram A s)⁻¹)).trace =
        (Uᵀ * ((1 / (1 + s)) • (1 : Matrix (Fin d) (Fin d) ℝ) - (shiftedGram A s)⁻¹) * U).trace := by
      have hassoc : (U * Uᵀ) *
          ((1 / (1 + s)) • (1 : Matrix (Fin d) (Fin d) ℝ) - (shiftedGram A s)⁻¹) =
          U * (Uᵀ * ((1 / (1 + s)) • (1 : Matrix (Fin d) (Fin d) ℝ) - (shiftedGram A s)⁻¹)) :=
        Matrix.mul_assoc _ _ _
      rw [hassoc, Matrix.trace_mul_comm, Matrix.mul_assoc]
    rw [hcycle, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one,
      hU, ← Matrix.trace_sub]
    have hcancel : ((1 / (1 + s)) • (1 : Matrix (Fin m) (Fin m) ℝ) -
        (Uᵀ * shiftedGram A s * U)⁻¹) -
        ((1 / (1 + s)) • (1 : Matrix (Fin m) (Fin m) ℝ) - Uᵀ * (shiftedGram A s)⁻¹ * U) =
        Uᵀ * (shiftedGram A s)⁻¹ * U - (Uᵀ * shiftedGram A s * U)⁻¹ := by
      abel
    rw [hcancel, ← (schur_resolvent_identity hA hU hs_pos).1]
  have hint_integrand : IntegrableOn integrand (Set.Ioi 0) volume :=
    (hint_B.sub hint_A).congr_fun h_diff_eq measurableSet_Ioi
  have hintegrand_contOn : ContinuousOn integrand (Set.Ioi 0) :=
    (hcont_B.sub hcont_A).congr fun s hs ↦ (h_diff_eq s hs).symm
  have h_eq14 : Real.log (Uᵀ * A * U).det - (Uᵀ * symLog A hA * U).trace =
      ∫ s in Set.Ioi (0 : ℝ), integrand s := by
    rw [hlogB, htr_U, hval_B, hval_A, ← integral_sub hint_B hint_A]
    exact setIntegral_congr_fun measurableSet_Ioi h_diff_eq
  have h_nonneg_ae : ∀ s ∈ Set.Ioi (0 : ℝ), 0 ≤ integrand s :=
    fun s hs ↦ (trace_schur_eq_zero_iff_invariant hA hU hs).1
  have h_ge_zero : 0 ≤ Real.log (Uᵀ * A * U).det - (Uᵀ * symLog A hA * U).trace := by
    rw [h_eq14]
    exact setIntegral_nonneg measurableSet_Ioi h_nonneg_ae
  have h_strict_iff :
      0 < Real.log (Uᵀ * A * U).det - (Uᵀ * symLog A hA * U).trace ↔
        A * U ≠ U * (Uᵀ * A * U) := by
    rw [h_eq14]
    constructor
    · intro hpos hinv
      have hzero_on : ∀ s ∈ Set.Ioi (0 : ℝ), integrand s = 0 := by
        intro s hs
        obtain ⟨_, htr_iff, hWs_iff⟩ := trace_schur_eq_zero_iff_invariant hA hU hs
        exact htr_iff.mpr (hWs_iff.mpr hinv)
      have hint0 : (∫ s in Set.Ioi (0 : ℝ), integrand s) = 0 := by
        rw [setIntegral_congr_fun measurableSet_Ioi hzero_on, integral_zero]
      linarith
    · intro hnot_inv
      have hpos1 : 0 < integrand 1 := by
        obtain ⟨hge, htr_iff, hWs_iff⟩ := trace_schur_eq_zero_iff_invariant hA hU zero_lt_one
        have hne : integrand 1 ≠ 0 := fun h0 ↦ hnot_inv (hWs_iff.mp (htr_iff.mp h0))
        exact lt_of_le_of_ne hge hne.symm
      have hcontAt1 : ContinuousAt integrand 1 :=
        hintegrand_contOn.continuousAt (isOpen_Ioi.mem_nhds (Set.mem_Ioi.mpr zero_lt_one))
      have hev : ∀ᶠ s in 𝓝 (1 : ℝ), 0 < integrand s :=
        hcontAt1.eventually (isOpen_Ioi.mem_nhds hpos1)
      obtain ⟨δ, hδ_pos, hδ_ball⟩ := Metric.eventually_nhds_iff.mp hev
      let r := min (δ / 2) (1 / 2)
      have hr_pos : 0 < r := lt_min (half_pos hδ_pos) (by norm_num)
      refine (setIntegral_pos_iff_support_of_nonneg_ae ?_ hint_integrand).mpr ?_
      · exact (ae_restrict_mem measurableSet_Ioi).mono h_nonneg_ae
      · have hsub : Set.Ioo (1 - r) (1 + r) ⊆ Function.support integrand ∩ Set.Ioi 0 := by
          intro s hs
          have hr_le_half : r ≤ 1 / 2 := min_le_right _ _
          have hr_le_d2 : r ≤ δ / 2 := min_le_left _ _
          refine ⟨?_, Set.mem_Ioi.mpr (by linarith [hs.1])⟩
          rw [Function.mem_support]
          have hdist : dist s 1 < δ := by
            rw [Real.dist_eq, abs_lt]
            exact ⟨by linarith [hs.1], by linarith [hs.2]⟩
          exact (hδ_ball hdist).ne'
        have hvol_pos : (0 : ENNReal) < volume (Set.Ioo (1 - r) (1 + r)) := by
          rw [Real.volume_Ioo]
          exact ENNReal.ofReal_pos.mpr (by linarith)
        exact hvol_pos.trans_le (measure_mono hsub)
  exact ⟨hint_integrand, h_eq14, h_ge_zero, h_strict_iff⟩

/-- **Expected Subspace-VJP Upward Bias (`E_U[ŝ_{VJP,m}] > S_{1:d}`):**
For `1 ≤ m`, `1 ≤ d`, `A = J_f J_fᵀ ≻ 0`, and any random `m`-frame `U : Ω → ℝ^{d×m}` on a
measure space `(Ω, μ)` obeying `(U ω)ᵀ (U ω) = I_m` everywhere, isotropic second moment
`∫ ω, (U ω * (U ω)ᵀ) i j ∂μ = (m / d) δ_{ij}`, and positive measure of non-invariant subspaces
`0 < μ ({ω | A * U ω ≠ U ω * ((U ω)ᵀ * A * U ω)})`, we have
`∫ ω, (d / (2m)) log det((U ω)ᵀ A (U ω)) ∂μ > (1 / 2) log det A`. -/
theorem expected_subspace_vjp_strict_bias
    {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {d m : ℕ} (hm : 1 ≤ m) (hd : 1 ≤ d)
    {A : Matrix (Fin d) (Fin d) ℝ} (hA : A.PosDef)
    {U : Ω → Matrix (Fin d) (Fin m) ℝ}
    (hU_orth : ∀ ω, (U ω)ᵀ * U ω = 1)
    (hlog_int : Integrable (fun ω ↦ Real.log ((U ω)ᵀ * A * U ω).det) μ)
    (hproj_int : ∀ i j : Fin d, Integrable (fun ω ↦ (U ω * (U ω)ᵀ) i j) μ)
    (hiso : ∀ i j : Fin d,
      (∫ ω, (U ω * (U ω)ᵀ) i j ∂μ) = if i = j then (m : ℝ) / (d : ℝ) else 0)
    (hnoninv_pos : 0 < μ {ω | A * U ω ≠ U ω * ((U ω)ᵀ * A * U ω)}) :
    (1 / 2 : ℝ) * Real.log A.det <
      ∫ ω, ((d : ℝ) / (2 * (m : ℝ))) * Real.log ((U ω)ᵀ * A * U ω).det ∂μ := by
  have hm_pos : 0 < (m : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero (Nat.one_le_iff_ne_zero.mp hm))
  have hd_pos : 0 < (d : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero (Nat.one_le_iff_ne_zero.mp hd))
  let L := symLog A hA
  have hcycle : ∀ ω, ((U ω)ᵀ * L * U ω).trace =
      ∑ i : Fin d, ∑ j : Fin d, (U ω * (U ω)ᵀ) i j * L j i := by
    intro ω
    have hassoc : (U ω)ᵀ * L * U ω = ((U ω)ᵀ * L) * U ω := rfl
    rw [hassoc, Matrix.trace_mul_comm, ← Matrix.mul_assoc]
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply]
  have htr_int : Integrable (fun ω ↦ ((U ω)ᵀ * L * U ω).trace) μ := by
    simp_rw [hcycle]
    exact integrable_finsetSum _ fun i _ ↦
      integrable_finsetSum _ fun j _ ↦ (hproj_int i j).mul_const (L j i)
  have htr_exp : (∫ ω, ((U ω)ᵀ * L * U ω).trace ∂μ) = ((m : ℝ) / (d : ℝ)) * Real.log A.det := by
    simp_rw [hcycle]
    rw [integral_finsetSum _ fun i _ ↦
      integrable_finsetSum _ fun j _ ↦ (hproj_int i j).mul_const (L j i)]
    have hinner : ∀ i : Fin d,
        (∫ ω, (∑ j : Fin d, (U ω * (U ω)ᵀ) i j * L j i) ∂μ) = ((m : ℝ) / (d : ℝ)) * L i i := by
      intro i
      rw [integral_finsetSum _ fun j _ ↦ (hproj_int i j).mul_const (L j i)]
      have hterm : ∀ j : Fin d,
          (∫ ω, (U ω * (U ω)ᵀ) i j * L j i ∂μ) =
            if i = j then ((m : ℝ) / (d : ℝ)) * L j i else 0 := by
        intro j
        rw [integral_mul_const, hiso i j]
        split_ifs <;> ring
      simp_rw [hterm]
      simp
    simp_rw [hinner, ← Finset.mul_sum]
    have hL_tr : (∑ i : Fin d, L i i) = Real.log A.det :=
      (trace_mul_symLog_eq_resolvent_integral A 1 hA).1
    rw [hL_tr]
  let gap : Ω → ℝ := fun ω ↦ Real.log ((U ω)ᵀ * A * U ω).det - ((U ω)ᵀ * L * U ω).trace
  have hgap_int : Integrable gap μ := hlog_int.sub htr_int
  have hgap_nonneg : ∀ ω, 0 ≤ gap ω :=
    fun ω ↦ (subspace_vjp_jensen_eq_and_strict hA (hU_orth ω)).2.2.1
  have hsupp_eq : Function.support gap = {ω | A * U ω ≠ U ω * ((U ω)ᵀ * A * U ω)} := by
    ext ω
    simp only [Function.mem_support, Set.mem_ofPred_eq]
    rw [← (subspace_vjp_jensen_eq_and_strict hA (hU_orth ω)).2.2.2]
    exact ⟨fun hne ↦ lt_of_le_of_ne (hgap_nonneg ω) hne.symm, ne_of_gt⟩
  have hgap_pos : 0 < ∫ ω, gap ω ∂μ := by
    rw [← setIntegral_univ]
    refine (setIntegral_pos_iff_support_of_nonneg_ae
      (Filter.Eventually.of_forall hgap_nonneg) hgap_int.integrableOn).mpr ?_
    rwa [Set.inter_univ, hsupp_eq]
  have hdiff : (∫ ω, ((U ω)ᵀ * L * U ω).trace ∂μ) <
      ∫ ω, Real.log ((U ω)ᵀ * A * U ω).det ∂μ := by
    have := integral_sub hlog_int htr_int
    unfold gap at hgap_pos
    linarith
  rw [htr_exp] at hdiff
  rw [integral_const_mul]
  have hscale_pos : 0 < (d : ℝ) / (2 * (m : ℝ)) := by positivity
  have hmul := mul_lt_mul_of_pos_left hdiff hscale_pos
  have hlhs : ((d : ℝ) / (2 * (m : ℝ))) * (((m : ℝ) / (d : ℝ)) * Real.log A.det) =
      (1 / 2 : ℝ) * Real.log A.det := by
    have hm_ne : (m : ℝ) ≠ 0 := hm_pos.ne'
    have hd_ne : (d : ℝ) ≠ 0 := hd_pos.ne'
    field_simp [hm_ne, hd_ne]
  linarith

/-! ## Terminal LayerNorm Hyperplane Constraint and Jacobian Null Direction (Section 2.2) -/

/-- Terminal `LayerNorm(d, eps)` map `z_i(h) = γ_i * (h_i - μ(h)) / √(ν(h) + eps) + β_i`
for `h : Fin d → ℝ`. -/
noncomputable def layerNormVec {d : ℕ} (γ β : Fin d → ℝ) (eps : ℝ) (h : Fin d → ℝ) : Fin d → ℝ :=
  let mu := (∑ j : Fin d, h j) / (d : ℝ)
  let var := (∑ j : Fin d, (h j - mu) ^ 2) / (d : ℝ)
  let invStd := (Real.sqrt (var + eps))⁻¹
  fun i ↦ γ i * ((h i - mu) * invStd) + β i

/-- **Terminal LayerNorm Codimension-1 Null Direction (`w₁ᵀ (z(x) - β) ≡ 0` and `w₁ᵀ J_z(x) ≡ 0`):**
For any `d ≥ 1`, nonzero scales `γ_i ≠ 0`, shifts `β_i`, `eps : ℝ`, and Fréchet-differentiable
composition `z = layerNormVec γ β eps ∘ h`, the nonzero vector `w₁ = γ⁻¹` satisfies
`∑ i, (γ i)⁻¹ * (z(x)_i - β_i) = 0` identically for all `x`, and its Fréchet derivative `Dz` at `x`
satisfies `∑ i, (γ i)⁻¹ * (Dz v)_i = 0` for every tangent vector `v` (proving `σ_d(J_z(x)) = 0` and
`J_z(x) J_z(x)ᵀ` is singular). -/
theorem layernorm_jacobian_null_direction
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {d : ℕ} (hd : 1 ≤ d)
    {γ β : Fin d → ℝ} (hγ : ∀ i, γ i ≠ 0) (eps : ℝ)
    {h : E → Fin d → ℝ} {x : E}
    {Dz : E →L[ℝ] (Fin d → ℝ)}
    (hz_deriv : HasFDerivAt (fun y ↦ layerNormVec γ β eps (h y)) Dz x) :
    let w1 : Fin d → ℝ := fun i ↦ (γ i)⁻¹
    (∃ i : Fin d, w1 i ≠ 0) ∧
    (∀ y : E, ∑ i : Fin d, w1 i * (layerNormVec γ β eps (h y) i - β i) = 0) ∧
    (∀ v : E, ∑ i : Fin d, w1 i * (Dz v i) = 0) := by
  intro w1
  have hd_pos : 0 < d := Nat.pos_of_ne_zero (Nat.one_le_iff_ne_zero.mp hd)
  have hd_ne : (d : ℝ) ≠ 0 := (Nat.cast_pos.mpr hd_pos).ne'
  have hw1_nz : ∃ i : Fin d, w1 i ≠ 0 :=
    ⟨⟨0, hd_pos⟩, inv_ne_zero (hγ ⟨0, hd_pos⟩)⟩
  have hident : ∀ y : E, ∑ i : Fin d, w1 i * (layerNormVec γ β eps (h y) i - β i) = 0 := by
    intro y
    unfold w1 layerNormVec
    have hterm : ∀ i : Fin d,
        (γ i)⁻¹ * (γ i * ((h y i - (∑ j : Fin d, h y j) / (d : ℝ)) *
          (Real.sqrt ((∑ j : Fin d, (h y j - (∑ k : Fin d, h y k) / (d : ℝ)) ^ 2) / (d : ℝ) + eps))⁻¹) +
          β i - β i) =
        (h y i - (∑ j : Fin d, h y j) / (d : ℝ)) *
          (Real.sqrt ((∑ j : Fin d, (h y j - (∑ k : Fin d, h y k) / (d : ℝ)) ^ 2) / (d : ℝ) + eps))⁻¹ := by
      intro i
      have hgi := hγ i
      field_simp [hgi]
      ring
    simp_rw [hterm, ← Finset.sum_mul, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul]
    have hsum_zero : (∑ x_1 : Fin d, h y x_1) - (d : ℝ) * ((∑ j : Fin d, h y j) / (d : ℝ)) = 0 := by
      field_simp [hd_ne]
      ring
    rw [hsum_zero, zero_mul]
  refine ⟨hw1_nz, hident, ?_⟩
  intro v
  -- Differentiate the linear functional `L(u) = ∑ i, w1 i * u i` composed with `y ↦ z(y) - β`.
  let L : (Fin d → ℝ) →L[ℝ] ℝ := ∑ i : Fin d, (w1 i) • ContinuousLinearMap.proj i
  have hL_apply : ∀ u : Fin d → ℝ, L u = ∑ i : Fin d, w1 i * u i := by
    intro u
    simp [L, smul_eq_mul]
  have hshift : HasFDerivAt (fun y ↦ layerNormVec γ β eps (h y) - β) Dz x :=
    hz_deriv.sub_const β
  have hcomp : HasFDerivAt (fun y ↦ L (layerNormVec γ β eps (h y) - β)) (L.comp Dz) x :=
    L.hasFDerivAt.comp x hshift
  have hfun_eq : (fun y ↦ L (layerNormVec γ β eps (h y) - β)) = fun _ ↦ (0 : ℝ) := by
    ext y
    rw [hL_apply]
    simpa [Pi.sub_apply] using hident y
  rw [hfun_eq] at hcomp
  have hzero : HasFDerivAt (fun _ : E ↦ (0 : ℝ)) (0 : E →L[ℝ] ℝ) x := hasFDerivAt_const (0 : ℝ) x
  have heq : L.comp Dz = 0 := hcomp.unique hzero
  have hv : (L.comp Dz) v = 0 := by rw [heq]; rfl
  simpa [ContinuousLinearMap.comp_apply, hL_apply] using hv

/-- **Mean-Pooled Terminal LayerNorm Codimension-1 Null Direction:**
For `T ≥ 1` tokens, `d ≥ 1`, nonzero scales `γ_i ≠ 0`, shifts `β_i`, `eps : ℝ`, and token
Fréchet-differentiable maps `y ↦ layerNormVec γ β eps (h t y)` with derivatives `Dz t` at `x`,
the mean-pooled representation `zMean(y)_i = T⁻¹ ∑_t layerNormVec γ β eps (h t y)_i` has
Fréchet derivative `DzMean = T⁻¹ • ∑_t Dz t` at `x`, and `w₁ = γ⁻¹` satisfies
`∑ i, w₁_i * (zMean(y)_i - β_i) = 0` for all `y` and `∑ i, w₁_i * (DzMean v)_i = 0` for all `v`. -/
theorem mean_layernorm_jacobian_null_direction
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {T d : ℕ} (hT : 1 ≤ T) (hd : 1 ≤ d)
    {γ β : Fin d → ℝ} (hγ : ∀ i, γ i ≠ 0) (eps : ℝ)
    {h : Fin T → E → Fin d → ℝ} {x : E}
    {Dz : Fin T → (E →L[ℝ] (Fin d → ℝ))}
    (hz_deriv : ∀ t : Fin T, HasFDerivAt (fun y ↦ layerNormVec γ β eps (h t y)) (Dz t) x) :
    let zMean : E → Fin d → ℝ :=
      fun y i ↦ (T : ℝ)⁻¹ * ∑ t : Fin T, layerNormVec γ β eps (h t y) i
    let DzMean : E →L[ℝ] (Fin d → ℝ) := (T : ℝ)⁻¹ • ∑ t : Fin T, Dz t
    let w1 : Fin d → ℝ := fun i ↦ (γ i)⁻¹
    (∃ i : Fin d, w1 i ≠ 0) ∧
    HasFDerivAt zMean DzMean x ∧
    (∀ y : E, ∑ i : Fin d, w1 i * (zMean y i - β i) = 0) ∧
    (∀ v : E, ∑ i : Fin d, w1 i * (DzMean v i) = 0) := by
  intro zMean DzMean w1
  have hT_pos : 0 < T := Nat.pos_of_ne_zero (Nat.one_le_iff_ne_zero.mp hT)
  have hT_ne : (T : ℝ) ≠ 0 := (Nat.cast_pos.mpr hT_pos).ne'
  have t0 : Fin T := ⟨0, hT_pos⟩
  have hw1_nz : ∃ i : Fin d, w1 i ≠ 0 :=
    (layernorm_jacobian_null_direction hd hγ eps (hz_deriv t0)).1
  have hz_fderiv : HasFDerivAt zMean DzMean x := by
    have hsum : HasFDerivAt (∑ t : Fin T, fun y ↦ layerNormVec γ β eps (h t y))
        (∑ t : Fin T, Dz t) x :=
      HasFDerivAt.sum fun t _ ↦ hz_deriv t
    have hsmul := hsum.const_smul (T : ℝ)⁻¹
    have hfun : ((T : ℝ)⁻¹ • ∑ t : Fin T, fun y ↦ layerNormVec γ β eps (h t y)) = zMean := by
      ext y i
      simp [zMean, Finset.sum_apply, smul_eq_mul]
    rwa [hfun] at hsmul
  have hident : ∀ y : E, ∑ i : Fin d, w1 i * (zMean y i - β i) = 0 := by
    intro y
    have hsub : ∀ i : Fin d,
        zMean y i - β i = (T : ℝ)⁻¹ * ∑ t : Fin T, (layerNormVec γ β eps (h t y) i - β i) := by
      intro i
      simp only [zMean, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, nsmul_eq_mul]
      field_simp [hT_ne]
    simp_rw [hsub]
    have hmul : ∀ i : Fin d,
        w1 i * ((T : ℝ)⁻¹ * ∑ t : Fin T, (layerNormVec γ β eps (h t y) i - β i)) =
        (T : ℝ)⁻¹ * ∑ t : Fin T, w1 i * (layerNormVec γ β eps (h t y) i - β i) := by
      intro i
      rw [← mul_assoc, mul_comm (w1 i) (T : ℝ)⁻¹, mul_assoc, Finset.mul_sum]
    simp_rw [hmul]
    rw [← Finset.mul_sum, Finset.sum_comm]
    have htok : ∀ t : Fin T,
        ∑ i : Fin d, w1 i * (layerNormVec γ β eps (h t y) i - β i) = 0 :=
      fun t ↦ (layernorm_jacobian_null_direction hd hγ eps (hz_deriv t)).2.1 y
    simp [htok]
  refine ⟨hw1_nz, hz_fderiv, hident, ?_⟩
  intro v
  have hv_eq : ∀ i : Fin d, DzMean v i = (T : ℝ)⁻¹ * ∑ t : Fin T, Dz t v i := by
    intro i
    simp [DzMean, Finset.sum_apply, smul_eq_mul]
  simp_rw [hv_eq]
  have hmul : ∀ i : Fin d,
      w1 i * ((T : ℝ)⁻¹ * ∑ t : Fin T, Dz t v i) =
      (T : ℝ)⁻¹ * ∑ t : Fin T, w1 i * Dz t v i := by
    intro i
    rw [← mul_assoc, mul_comm (w1 i) (T : ℝ)⁻¹, mul_assoc, Finset.mul_sum]
  simp_rw [hmul]
  rw [← Finset.mul_sum, Finset.sum_comm]
  have htok_v : ∀ t : Fin T, ∑ i : Fin d, w1 i * Dz t v i = 0 :=
    fun t ↦ (layernorm_jacobian_null_direction hd hγ eps (hz_deriv t)).2.2 v
  simp [htok_v]

/-! ## Ambient Probe QR Log-Det Decomposition on Rank-Deficient Operators -/

/-- **Ambient Probe QR Log-Det Decomposition:**
When an ambient orthonormal probe `U ∈ ℝ^{d×m}` (`Uᵀ U = I_m`) probes a rank-`r` symmetric PSD
operator `Q A Qᵀ` with `Qᵀ Q = I_r`, `A ≻ 0`, and thin QR factorization `Qᵀ U = Utilde R`
(`Utildeᵀ Utilde = I_m`, `det R ≠ 0`), the projected Gram matrix factors into the intrinsic
subspace Gram `Utildeᵀ A Utilde` and the geometric projection-shrinkage factor
`Uᵀ (Q Qᵀ) U = Rᵀ R` with `0 < det(Uᵀ (Q Qᵀ) U) ≤ 1` and `log det(Uᵀ (Q Qᵀ) U) ≤ 0`. -/
theorem ambient_vjp_qr_logdet_decomp
    {d r m : ℕ}
    {U : Matrix (Fin d) (Fin m) ℝ} (hU : Uᵀ * U = 1)
    {Q : Matrix (Fin d) (Fin r) ℝ} (hQ : Qᵀ * Q = 1)
    {A : Matrix (Fin r) (Fin r) ℝ} (hA : A.PosDef)
    {Utilde : Matrix (Fin r) (Fin m) ℝ} (hUtilde : Utildeᵀ * Utilde = 1)
    {R : Matrix (Fin m) (Fin m) ℝ} (hR : R.det ≠ 0)
    (hQR : Qᵀ * U = Utilde * R) :
    Uᵀ * (Q * A * Qᵀ) * U = Rᵀ * (Utildeᵀ * A * Utilde) * R ∧
    Uᵀ * (Q * Qᵀ) * U = Rᵀ * R ∧
    (0 < (Uᵀ * (Q * Qᵀ) * U).det ∧ (Uᵀ * (Q * Qᵀ) * U).det ≤ 1) ∧
    Real.log (Uᵀ * (Q * A * Qᵀ) * U).det =
      Real.log (Utildeᵀ * A * Utilde).det + Real.log (Uᵀ * (Q * Qᵀ) * U).det ∧
    Real.log (Uᵀ * (Q * Qᵀ) * U).det ≤ 0 ∧
    (Utildeᵀ * symLog A hA * Utilde).trace + Real.log (Uᵀ * (Q * Qᵀ) * U).det ≤
      Real.log (Uᵀ * (Q * A * Qᵀ) * U).det := by
  have hUQ : Uᵀ * Q = Rᵀ * Utildeᵀ := by
    have hT := congrArg Matrix.transpose hQR
    simpa [Matrix.transpose_mul, Matrix.transpose_transpose] using hT
  have hQAQ : Uᵀ * (Q * A * Qᵀ) * U = Rᵀ * (Utildeᵀ * A * Utilde) * R := by
    calc
      Uᵀ * (Q * A * Qᵀ) * U = (Uᵀ * Q) * A * (Qᵀ * U) := by simp only [Matrix.mul_assoc]
      _ = (Rᵀ * Utildeᵀ) * A * (Utilde * R) := by rw [hUQ, hQR]
      _ = Rᵀ * (Utildeᵀ * A * Utilde) * R := by simp only [Matrix.mul_assoc]
  let B : Matrix (Fin m) (Fin m) ℝ := Uᵀ * (Q * Qᵀ) * U
  have hB_R : B = Rᵀ * R := by
    calc
      Uᵀ * (Q * Qᵀ) * U = (Uᵀ * Q) * (Qᵀ * U) := by simp only [Matrix.mul_assoc]
      _ = (Rᵀ * Utildeᵀ) * (Utilde * R) := by rw [hUQ, hQR]
      _ = Rᵀ * (Utildeᵀ * Utilde) * R := by simp only [Matrix.mul_assoc]
      _ = Rᵀ * R := by rw [hUtilde, Matrix.mul_one]
  have hdet_B_pos : 0 < B.det := by
    rw [hB_R, Matrix.det_mul, Matrix.det_transpose]
    exact mul_self_pos.mpr hR
  have hB_herm : B.IsHermitian := by
    rw [Matrix.IsHermitian, conjTranspose_eq_transpose_of_trivial, hB_R,
      Matrix.transpose_mul, Matrix.transpose_transpose]
  let V : Matrix (Fin m) (Fin m) ℝ := ↑hB_herm.eigenvectorUnitary
  let ev : Fin m → ℝ := hB_herm.eigenvalues
  have hV_left : Vᵀ * V = 1 := by
    have h1 : star V * V = 1 := Unitary.coe_star_mul_self _
    have hstar : star V = Vᵀ := by simp [Matrix.star_eq_conjTranspose]
    exact hstar ▸ h1
  have hB_spec : B = V * Matrix.diagonal ev * Vᵀ := by
    have h := hB_herm.spectral_theorem
    simpa [V, ev, Unitary.conjStarAlgAut_apply, Matrix.star_eq_conjTranspose] using h
  have hVBV : Vᵀ * B * V = Matrix.diagonal ev := by
    calc
      Vᵀ * B * V = Vᵀ * (V * Matrix.diagonal ev * Vᵀ) * V := by rw [hB_spec]
      _ = (Vᵀ * V) * Matrix.diagonal ev * (Vᵀ * V) := by simp only [Matrix.mul_assoc]
      _ = Matrix.diagonal ev := by rw [hV_left, Matrix.one_mul, Matrix.mul_one]
  have hev_nonneg : ∀ i : Fin m, 0 ≤ ev i := by
    intro i
    have hi : ev i = ((R * V)ᵀ * (R * V)) i i := by
      calc
        ev i = (Matrix.diagonal ev) i i := (Matrix.diagonal_apply_eq _ _).symm
        _ = (Vᵀ * B * V) i i := by rw [hVBV]
        _ = ((R * V)ᵀ * (R * V)) i i := by
          rw [hB_R, Matrix.transpose_mul]
          simp only [Matrix.mul_assoc]
    rw [hi, Matrix.mul_apply]
    exact Finset.sum_nonneg fun k _ ↦ by
      rw [Matrix.transpose_apply]
      exact mul_self_nonneg _
  let W : Matrix (Fin d) (Fin m) ℝ := U - Q * (Qᵀ * U)
  have hWW : Wᵀ * W = 1 - B := by
    dsimp only [W, B]
    rw [Matrix.transpose_sub, Matrix.transpose_mul, Matrix.transpose_mul,
      Matrix.transpose_transpose, Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub]
    have h1 : Uᵀ * (Q * (Qᵀ * U)) = Uᵀ * (Q * Qᵀ) * U := by simp only [Matrix.mul_assoc]
    have h2 : Uᵀ * Q * Qᵀ * U = Uᵀ * (Q * Qᵀ) * U := by simp only [Matrix.mul_assoc]
    have h3 : Uᵀ * Q * Qᵀ * (Q * (Qᵀ * U)) = Uᵀ * (Q * Qᵀ) * U := by
      calc
        Uᵀ * Q * Qᵀ * (Q * (Qᵀ * U))
          = Uᵀ * Q * (Qᵀ * Q) * (Qᵀ * U) := by simp only [Matrix.mul_assoc]
        _ = Uᵀ * (Q * Qᵀ) * U := by rw [hQ, Matrix.mul_one]; simp only [Matrix.mul_assoc]
    rw [hU, h1, h2, h3, sub_self, sub_zero]
  have hev_le_one : ∀ i : Fin m, ev i ≤ 1 := by
    intro i
    have hi : 1 - ev i = ((W * V)ᵀ * (W * V)) i i := by
      calc
        1 - ev i = ((1 : Matrix (Fin m) (Fin m) ℝ) - Matrix.diagonal ev) i i := by
          simp [Matrix.sub_apply]
        _ = (Vᵀ * (1 - B) * V) i i := by
          rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, hV_left, hVBV]
        _ = ((W * V)ᵀ * (W * V)) i i := by
          rw [← hWW, Matrix.transpose_mul]
          simp only [Matrix.mul_assoc]
    have hnonneg : 0 ≤ ((W * V)ᵀ * (W * V)) i i := by
      rw [Matrix.mul_apply]
      exact Finset.sum_nonneg fun k _ ↦ by
        rw [Matrix.transpose_apply]
        exact mul_self_nonneg _
    linarith
  have hdet_B_le : B.det ≤ 1 := by
    have hdet_prod : B.det = ∏ i : Fin m, ev i := by
      simpa [ev] using hB_herm.det_eq_prod_eigenvalues
    rw [hdet_prod]
    exact Finset.prod_le_one₀ (fun i _ ↦ hev_nonneg i) (fun i _ ↦ hev_le_one i)
  have hA_proj : (Utildeᵀ * A * Utilde).PosDef := posDef_projected hA hUtilde
  have hdet_A_proj_pos : 0 < (Utildeᵀ * A * Utilde).det := by
    have hdet_eq : (Utildeᵀ * A * Utilde).det =
        ∏ i : Fin m, hA_proj.isHermitian.eigenvalues i := by
      simpa using hA_proj.isHermitian.det_eq_prod_eigenvalues
    rw [hdet_eq]
    exact Finset.prod_pos fun i _ ↦ hA_proj.eigenvalues_pos i
  have hlog_decomp : Real.log (Uᵀ * (Q * A * Qᵀ) * U).det =
      Real.log (Utildeᵀ * A * Utilde).det + Real.log B.det := by
    have hdet_fac : (Uᵀ * (Q * A * Qᵀ) * U).det = (Utildeᵀ * A * Utilde).det * B.det := by
      rw [hQAQ, hB_R, Matrix.det_mul, Matrix.det_mul, Matrix.det_mul]
      ring
    rw [hdet_fac, Real.log_mul hdet_A_proj_pos.ne' hdet_B_pos.ne']
  have hlog_B_nonpos : Real.log B.det ≤ 0 := Real.log_nonpos hdet_B_pos.le hdet_B_le
  have hjensen := (subspace_vjp_jensen_eq_and_strict hA hUtilde).2.2.1
  exact ⟨hQAQ, hB_R, ⟨hdet_B_pos, hdet_B_le⟩, hlog_decomp, hlog_B_nonpos, by linarith⟩

end JepaScoreProofs
