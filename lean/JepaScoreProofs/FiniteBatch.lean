module

public import JepaScoreProofs.SlopeCeiling

/-!
# Finite-Batch (`B < ∞`) Extension of Proposition 1 & Discrete Nyquist Periodicity

Formalization of the exact finite-minibatch (`B ≥ 1`) extension of Proposition 1 (Parts 1–3)
and the 1D `2π / Δt` Nyquist shift periodicity of `M`-knot trapezoidal SIGReg from Section 2.1,
Appendix C, and Appendix A of *Beyond Full Rank: Jacobian Volume Inversion
in Gaussianized JEPAs*:

1. `expected_ep_sq_bias_identity`: Exact empirical characteristic-function bias decomposition
   `E[|φ̂_h(t) - φ₀(t)|²] = |φ_h(t) - φ₀(t)|² + (1 / B) (1 - |φ_h(t)|²)` across `B ≥ 1`
   pairwise-uncorrelated draws with common characteristic-function components `(α, β)`.
2. `abs_psiKernelBatch_le_and_lt` & `prop1_part1_slope_ceiling_batch`: Finite-batch first-variation
   kernel bound `|Ψ_{f,q}^{(B)}(z)| ≤ 8(1 - 1/(2B))(1 - e^{-t_max²/2}) < 8(1 - 1/(2B))` and
   tightened `4λ(1 - 1/(2B)) / ((1 - λ) σ_aug² p(x))` slope ceiling (Eq. 4), plus finite-batch
   Gaussianization breakdown threshold `(1 - 1/(2B)) c₁(x₀)`.
3. `prop1_part2_valley_cliff_batch`: Tightened valley-cliff bound with `M_mode^{(B)}`.
4. `prop1_part3_zero_unique_min_constants_batch`, `prop1_part3_noncollapse_below_window_batch`,
   `prop1_part3_collapse_above_window_batch`, & `prop1_part3_b1_global_collapse`: Exact finite-`B`
   Poincaré window (`C_{t_max}^{(B)} = C_{t_max} - (1/B) C̃_{t_max}`,
   `C̃_{t_max}^{(B)} = (1 - 1/B) C̃_{t_max}`) and unconditional `B = 1` global collapse.
5. `discrete_sigreg_nyquist_shift_periodic`: Exact `(2π / Δt)ℤ` translation invariance and
   bounded-mean representative `[0, 2π / Δt)` for 1D `M`-knot trapezoidal SIGReg.
-/

@[expose] public section

open MeasureTheory Set Filter Topology
open scoped Real BigOperators

namespace JepaScoreProofs

/-! ## Exact Finite-Batch Epps–Pulley Expectation Identity -/

/-- **Finite-Batch Epps–Pulley Bias Decomposition (Section 2.1 & Appendix A):**
For `B ≥ 1` draws `h_0, ..., h_{B-1} : Ω → ℝ` on a probability space `(Ω, μ)` with common
characteristic-function components `α = E[cos(t h_b)]`, `β = E[sin(t h_b)]` and off-diagonal
independence `E[cos(t h_b) cos(t h_{b'}) + sin(t h_b) sin(t h_{b'})] = α² + β²` (`b ≠ b'`),
the empirical characteristic function `φ̂_h(t) = B⁻¹ ∑_b (cos(t h_b) + i sin(t h_b))` satisfies
`E[|φ̂_h(t) - φ₀(t)|²] = ((α - φ₀(t))² + β²) + (1 / B) (1 - (α² + β²))`. -/
theorem expected_ep_sq_bias_identity
    {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {B : ℕ} (hB : 1 ≤ B) (t alpha beta : ℝ)
    {h : Fin B → Ω → ℝ}
    (h_meas : ∀ b, AEStronglyMeasurable (h b) μ)
    (h_cos : ∀ b, (∫ ω, Real.cos (t * h b ω) ∂μ) = alpha)
    (_h_sin : ∀ b, (∫ ω, Real.sin (t * h b ω) ∂μ) = beta)
    (h_offdiag : ∀ b b' : Fin B, b ≠ b' →
      (∫ ω, (Real.cos (t * h b ω) * Real.cos (t * h b' ω) +
        Real.sin (t * h b ω) * Real.sin (t * h b' ω)) ∂μ) = alpha ^ 2 + beta ^ 2) :
    let hatRe : Ω → ℝ := fun ω ↦ (B : ℝ)⁻¹ * ∑ b : Fin B, Real.cos (t * h b ω)
    let hatIm : Ω → ℝ := fun ω ↦ (B : ℝ)⁻¹ * ∑ b : Fin B, Real.sin (t * h b ω)
    (∫ ω, ((hatRe ω - phi0 t) ^ 2 + hatIm ω ^ 2) ∂μ) =
      ((alpha - phi0 t) ^ 2 + beta ^ 2) + (1 / (B : ℝ)) * (1 - (alpha ^ 2 + beta ^ 2)) := by
  intro hatRe hatIm
  have hB_pos : 0 < (B : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero (Nat.one_le_iff_ne_zero.mp hB))
  have hB_ne : (B : ℝ) ≠ 0 := hB_pos.ne'
  have hmass : (∫ _ : Ω, (1 : ℝ) ∂μ) = 1 := by simp
  have hcos_int : ∀ b : Fin B, Integrable (fun ω ↦ Real.cos (t * h b ω)) μ := by
    intro b
    refine (integrable_const (1 : ℝ)).mono'
      (Real.continuous_cos.comp_aestronglyMeasurable ((h_meas b).const_mul t)) ?_
    filter_upwards with ω
    simpa [Real.norm_eq_abs] using Real.abs_cos_le_one (t * h b ω)
  have hsin_int : ∀ b : Fin B, Integrable (fun ω ↦ Real.sin (t * h b ω)) μ := by
    intro b
    refine (integrable_const (1 : ℝ)).mono'
      (Real.continuous_sin.comp_aestronglyMeasurable ((h_meas b).const_mul t)) ?_
    filter_upwards with ω
    simpa [Real.norm_eq_abs] using Real.abs_sin_le_one (t * h b ω)
  have hpair_int : ∀ b b' : Fin B, Integrable
      (fun ω ↦ Real.cos (t * h b ω) * Real.cos (t * h b' ω) +
        Real.sin (t * h b ω) * Real.sin (t * h b' ω)) μ := by
    intro b b'
    refine (integrable_const (2 : ℝ)).mono'
      (((Real.continuous_cos.comp_aestronglyMeasurable ((h_meas b).const_mul t)).mul
        (Real.continuous_cos.comp_aestronglyMeasurable ((h_meas b').const_mul t))).add
        ((Real.continuous_sin.comp_aestronglyMeasurable ((h_meas b).const_mul t)).mul
          (Real.continuous_sin.comp_aestronglyMeasurable ((h_meas b').const_mul t)))) ?_
    filter_upwards with ω
    rw [Real.norm_eq_abs]
    have hc1 := Real.abs_cos_le_one (t * h b ω)
    have hc2 := Real.abs_cos_le_one (t * h b' ω)
    have hs1 := Real.abs_sin_le_one (t * h b ω)
    have hs2 := Real.abs_sin_le_one (t * h b' ω)
    have hp1 : |Real.cos (t * h b ω) * Real.cos (t * h b' ω)| ≤ 1 := by
      rw [abs_mul]
      nlinarith [abs_nonneg (Real.cos (t * h b ω)), abs_nonneg (Real.cos (t * h b' ω))]
    have hp2 : |Real.sin (t * h b ω) * Real.sin (t * h b' ω)| ≤ 1 := by
      rw [abs_mul]
      nlinarith [abs_nonneg (Real.sin (t * h b ω)), abs_nonneg (Real.sin (t * h b' ω))]
    linarith [abs_add_le (Real.cos (t * h b ω) * Real.cos (t * h b' ω))
      (Real.sin (t * h b ω) * Real.sin (t * h b' ω))]
  let termDbl : Ω → ℝ := fun ω ↦
    ((B : ℝ) ^ 2)⁻¹ * (∑ b : Fin B, ∑ b' : Fin B,
      (Real.cos (t * h b ω) * Real.cos (t * h b' ω) +
        Real.sin (t * h b ω) * Real.sin (t * h b' ω)))
  let termLin : Ω → ℝ := fun ω ↦
    (2 * phi0 t * (B : ℝ)⁻¹) * (∑ b : Fin B, Real.cos (t * h b ω))
  -- Pointwise expansion into empirical square modulus, linear cross-term, and `φ₀(t)²`.
  have hpt : ∀ ω, (hatRe ω - phi0 t) ^ 2 + hatIm ω ^ 2 =
      (termDbl ω - termLin ω) + phi0 t ^ 2 := by
    intro ω
    unfold hatRe hatIm termDbl termLin
    have hre2 : (∑ b : Fin B, Real.cos (t * h b ω)) ^ 2 =
        ∑ b : Fin B, ∑ b' : Fin B, Real.cos (t * h b ω) * Real.cos (t * h b' ω) := by
      rw [sq, Finset.sum_mul]
      refine Finset.sum_congr rfl fun b _ ↦ ?_
      rw [Finset.mul_sum]
    have him2 : (∑ b : Fin B, Real.sin (t * h b ω)) ^ 2 =
        ∑ b : Fin B, ∑ b' : Fin B, Real.sin (t * h b ω) * Real.sin (t * h b' ω) := by
      rw [sq, Finset.sum_mul]
      refine Finset.sum_congr rfl fun b _ ↦ ?_
      rw [Finset.mul_sum]
    have hsum2 : (∑ b : Fin B, Real.cos (t * h b ω)) ^ 2 +
        (∑ b : Fin B, Real.sin (t * h b ω)) ^ 2 =
        ∑ b : Fin B, ∑ b' : Fin B,
          (Real.cos (t * h b ω) * Real.cos (t * h b' ω) +
            Real.sin (t * h b ω) * Real.sin (t * h b' ω)) := by
      rw [hre2, him2, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun b _ ↦ ?_
      rw [← Finset.sum_add_distrib]
    linear_combination ((B : ℝ) ^ 2)⁻¹ * hsum2
  simp_rw [hpt]
  have hdbl_int : Integrable (fun ω ↦ ∑ b : Fin B, ∑ b' : Fin B,
      (Real.cos (t * h b ω) * Real.cos (t * h b' ω) +
        Real.sin (t * h b ω) * Real.sin (t * h b' ω))) μ :=
    integrable_finsetSum _ fun b _ ↦ integrable_finsetSum _ fun b' _ ↦ hpair_int b b'
  have hsum_cos_int : Integrable (fun ω ↦ ∑ b : Fin B, Real.cos (t * h b ω)) μ :=
    integrable_finsetSum _ fun b _ ↦ hcos_int b
  have htermDbl_int : Integrable termDbl μ := hdbl_int.const_mul _
  have htermLin_int : Integrable termLin μ := hsum_cos_int.const_mul _
  have hsplit_int : (∫ ω, ((termDbl ω - termLin ω) + phi0 t ^ 2) ∂μ) =
      ((B : ℝ) ^ 2)⁻¹ * (∫ ω, (∑ b : Fin B, ∑ b' : Fin B,
        (Real.cos (t * h b ω) * Real.cos (t * h b' ω) +
          Real.sin (t * h b ω) * Real.sin (t * h b' ω))) ∂μ) -
      (2 * phi0 t * (B : ℝ)⁻¹) * (∫ ω, (∑ b : Fin B, Real.cos (t * h b ω)) ∂μ) + phi0 t ^ 2 := by
    have h1 := integral_add (htermDbl_int.sub htermLin_int) (integrable_const (phi0 t ^ 2))
    have h2 := integral_sub htermDbl_int htermLin_int
    have h3 : (∫ ω, termDbl ω ∂μ) = ((B : ℝ) ^ 2)⁻¹ * ∫ ω, (∑ b : Fin B, ∑ b' : Fin B,
        (Real.cos (t * h b ω) * Real.cos (t * h b' ω) +
          Real.sin (t * h b ω) * Real.sin (t * h b' ω))) ∂μ := integral_const_mul _ _
    have h4 : (∫ ω, termLin ω ∂μ) = (2 * phi0 t * (B : ℝ)⁻¹) *
        ∫ ω, (∑ b : Fin B, Real.cos (t * h b ω)) ∂μ := integral_const_mul _ _
    have h5 : (∫ _ : Ω, phi0 t ^ 2 ∂μ) = phi0 t ^ 2 := by
      simp
    simpa [Pi.add_apply, Pi.sub_apply, h2, h3, h4, h5] using h1
  rw [hsplit_int]
  have hlin_val : (∫ ω, (∑ b : Fin B, Real.cos (t * h b ω)) ∂μ) = (B : ℝ) * alpha := by
    rw [integral_finsetSum _ fun b _ ↦ hcos_int b]
    simp_rw [h_cos, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hdbl_val : (∫ ω, (∑ b : Fin B, ∑ b' : Fin B,
      (Real.cos (t * h b ω) * Real.cos (t * h b' ω) +
        Real.sin (t * h b ω) * Real.sin (t * h b' ω))) ∂μ) =
      (B : ℝ) + (B : ℝ) * ((B : ℝ) - 1) * (alpha ^ 2 + beta ^ 2) := by
    rw [integral_finsetSum _ fun b _ ↦ integrable_finsetSum _ fun b' _ ↦ hpair_int b b']
    have hrow : ∀ b : Fin B,
        (∫ ω, (∑ b' : Fin B, (Real.cos (t * h b ω) * Real.cos (t * h b' ω) +
          Real.sin (t * h b ω) * Real.sin (t * h b' ω))) ∂μ) =
        1 + ((B : ℝ) - 1) * (alpha ^ 2 + beta ^ 2) := by
      intro b
      rw [integral_finsetSum _ fun b' _ ↦ hpair_int b b']
      have hcell : ∀ b' : Fin B,
          (∫ ω, (Real.cos (t * h b ω) * Real.cos (t * h b' ω) +
            Real.sin (t * h b ω) * Real.sin (t * h b' ω)) ∂μ) =
          if b' = b then 1 - (alpha ^ 2 + beta ^ 2) + (alpha ^ 2 + beta ^ 2)
          else alpha ^ 2 + beta ^ 2 := by
        intro b'
        by_cases hbb : b' = b
        · subst hbb
          simp only [↓reduceIte]
          have h1 : (fun ω ↦ Real.cos (t * h b' ω) * Real.cos (t * h b' ω) +
              Real.sin (t * h b' ω) * Real.sin (t * h b' ω)) = fun _ ↦ (1 : ℝ) := by
            ext ω
            simpa [sq] using Real.cos_sq_add_sin_sq (t * h b' ω)
          rw [h1, hmass]
          ring
        · simp only [hbb, ↓reduceIte]
          exact h_offdiag b b' (Ne.symm hbb)
      simp_rw [hcell]
      have hsplit : (∑ b' : Fin B,
          (if b' = b then 1 - (alpha ^ 2 + beta ^ 2) + (alpha ^ 2 + beta ^ 2)
          else alpha ^ 2 + beta ^ 2)) =
          ∑ b' : Fin B, ((if b' = b then 1 - (alpha ^ 2 + beta ^ 2) else 0) +
            (alpha ^ 2 + beta ^ 2)) := by
        refine Finset.sum_congr rfl fun b' _ ↦ ?_
        split_ifs <;> ring
      rw [hsplit, Finset.sum_add_distrib]
      simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      ring
    simp_rw [hrow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring
  rw [hdbl_val, hlin_val]
  field_simp [hB_ne]
  ring

/-! ## Finite-Batch Part 1: Kernel Bound, Slope Ceiling, and `c₁^{(B)}(x₀)` -/

/-- Finite-batch (`B ≥ 1`) Epps–Pulley first-variation kernel
`Ψ_{f,q}^{(B)}(z) = -4 ∫₀^{t_max} t w(t) Im[((1 - 1/B) conj(φ(t)) - φ₀(t)) e^{itz}] dt`. -/
noncomputable def psiKernelBatch (B : ℕ) (tMax : ℝ) (phi : ℝ → ℂ) (z : ℝ) : ℝ :=
  -4 * ∫ t in (0 : ℝ)..tMax,
    t * phi0 t *
      ((((1 - 1 / (B : ℝ) : ℝ) : ℂ) * starRingEnd ℂ (phi t) - (phi0 t : ℂ)) *
        Complex.exp (Complex.I * z * t)).im

/-- Pointwise bound `|Ψ_{f,q}^{(B)}(z)| ≤ 8 (1 - 1/(2B)) (1 - e^{-t_max²/2}) < 8 (1 - 1/(2B))`
for any `B ≥ 1`, `t_max > 0`, and characteristic function satisfying `‖φ(t)‖ ≤ 1` on `[0, t_max]`. -/
theorem abs_psiKernelBatch_le_and_lt
    {B : ℕ} (hB : 1 ≤ B) {tMax : ℝ} (htMax : 0 < tMax) {phi : ℝ → ℂ}
    (hphi_cont : Continuous phi)
    (hphi_norm : ∀ t ∈ Icc (0 : ℝ) tMax, ‖phi t‖ ≤ 1) (z : ℝ) :
    |psiKernelBatch B tMax phi z| ≤ 8 * (1 - 1 / (2 * (B : ℝ))) * (1 - phi0 tMax) ∧
    8 * (1 - 1 / (2 * (B : ℝ))) * (1 - phi0 tMax) < 8 * (1 - 1 / (2 * (B : ℝ))) := by
  have hB_real : (1 : ℝ) ≤ (B : ℝ) := Nat.one_le_cast.mpr hB
  have hB_pos : 0 < (B : ℝ) := by linarith
  have h1B_le : 1 / (B : ℝ) ≤ 1 := div_le_one_of_le₀ hB_real hB_pos.le
  have h1B_nonneg : 0 ≤ 1 - 1 / (B : ℝ) := sub_nonneg.mpr h1B_le
  have h2B_pos : 0 < 1 - 1 / (2 * (B : ℝ)) := by
    have : 1 / (2 * (B : ℝ)) ≤ 1 / 2 :=
      one_div_le_one_div_of_le (by norm_num) (by linarith)
    linarith
  have hlt : 8 * (1 - 1 / (2 * (B : ℝ))) * (1 - phi0 tMax) < 8 * (1 - 1 / (2 * (B : ℝ))) := by
    have hp0 : 0 < phi0 tMax := phi0_pos tMax
    nlinarith
  refine ⟨?_, hlt⟩
  unfold psiKernelBatch
  rw [abs_mul, show |(-4 : ℝ)| = 4 by norm_num]
  let cB1 : ℝ := 2 - 1 / (B : ℝ)
  let g : ℝ → ℝ := fun t ↦
    t * phi0 t *
      ((((1 - 1 / (B : ℝ) : ℝ) : ℂ) * starRingEnd ℂ (phi t) - (phi0 t : ℂ)) *
        Complex.exp (Complex.I * z * t)).im
  have hg_cont : Continuous g := by
    unfold g phi0
    fun_prop
  have h_int_abs : |∫ t in (0 : ℝ)..tMax, g t| ≤ ∫ t in (0 : ℝ)..tMax, cB1 * (t * phi0 t) := by
    have habs_le : |∫ t in (0 : ℝ)..tMax, g t| ≤ ∫ t in (0 : ℝ)..tMax, |g t| :=
      intervalIntegral.abs_integral_le_integral_abs htMax.le
    refine habs_le.trans ?_
    apply intervalIntegral.integral_mono_on htMax.le (hg_cont.abs.intervalIntegrable 0 tMax)
    · apply Continuous.intervalIntegrable
      unfold phi0
      fun_prop
    · intro t ht
      have htp : 0 ≤ t * phi0 t := mul_nonneg ht.1 (phi0_pos t).le
      unfold g
      rw [abs_mul, abs_of_nonneg htp]
      have him :
          |((((1 - 1 / (B : ℝ) : ℝ) : ℂ) * starRingEnd ℂ (phi t) - (phi0 t : ℂ)) *
            Complex.exp (Complex.I * z * t)).im| ≤ cB1 := by
        calc
          |((((1 - 1 / (B : ℝ) : ℝ) : ℂ) * starRingEnd ℂ (phi t) - (phi0 t : ℂ)) *
              Complex.exp (Complex.I * z * t)).im|
            ≤ ‖(((1 - 1 / (B : ℝ) : ℝ) : ℂ) * starRingEnd ℂ (phi t) - (phi0 t : ℂ)) *
                Complex.exp (Complex.I * z * t)‖ := Complex.abs_im_le_norm _
          _ = ‖((1 - 1 / (B : ℝ) : ℝ) : ℂ) * starRingEnd ℂ (phi t) - (phi0 t : ℂ)‖ *
              ‖Complex.exp (Complex.I * z * t)‖ := norm_mul _ _
          _ = ‖((1 - 1 / (B : ℝ) : ℝ) : ℂ) * starRingEnd ℂ (phi t) - (phi0 t : ℂ)‖ * 1 := by
              congr 1
              have harg : Complex.I * (z : ℂ) * (t : ℂ) = ((z * t : ℝ) : ℂ) * Complex.I := by
                push_cast
                ring
              rw [harg, Complex.norm_exp_ofReal_mul_I]
          _ ≤ ‖((1 - 1 / (B : ℝ) : ℝ) : ℂ) * starRingEnd ℂ (phi t)‖ + ‖(phi0 t : ℂ)‖ := by
              rw [mul_one]
              exact norm_sub_le _ _
          _ = |1 - 1 / (B : ℝ)| * ‖phi t‖ + |phi0 t| := by
              rw [norm_mul, Complex.norm_real, Complex.norm_real, Real.norm_eq_abs,
                Real.norm_eq_abs, RingHomIsometric.norm_map]
          _ ≤ (1 - 1 / (B : ℝ)) * 1 + 1 := by
              rw [abs_of_nonneg h1B_nonneg, abs_of_pos (phi0_pos t)]
              have hm := mul_le_mul_of_nonneg_left (hphi_norm t ht) h1B_nonneg
              linarith [phi0_le_one t]
          _ = cB1 := by unfold cB1; ring
      simpa [mul_comm] using mul_le_mul_of_nonneg_left him htp
  rw [intervalIntegral.integral_const_mul, integral_t_mul_phi0] at h_int_abs
  have hcB1_eq : 4 * (cB1 * (1 - phi0 tMax)) =
      8 * (1 - 1 / (2 * (B : ℝ))) * (1 - phi0 tMax) := by
    unfold cB1
    have hB_ne : (B : ℝ) ≠ 0 := hB_pos.ne'
    field_simp [hB_ne]
    ring
  linarith

/-- **Proposition 1, Part 1 at Finite Batch Size `B ≥ 1` (Eq. 4):**
Every stationary point of `J_SIGReg^{(B)}` (`B ≥ 1`) with finite Dirichlet energy satisfies both
ray representations and the tightened `4λ(1 - 1/(2B)) / ((1 - λ) σ_aug² p(x))` ceiling. -/
theorem prop1_part1_slope_ceiling_batch
    {B : ℕ} (hB : 1 ≤ B)
    {lam sigAug : ℝ} (hlam0 : 0 < lam) (hlam1 : lam < 1) (hsig : 0 < sigAug)
    {p q f df psi : ℝ → ℝ}
    (hp_pos : ∀ x, 0 < p x)
    (hp_int : Integrable p volume)
    (hdir_int : Integrable (fun x ↦ p x * df x ^ 2) volume)
    (hq_nonneg : ∀ x, 0 ≤ q x)
    (hq_int : Integrable q volume)
    (hq_mass : ∫ u, q u = 1)
    (hpsi_meas : AEStronglyMeasurable (fun u ↦ psi (f u)) volume)
    (hpsi_bdd : ∀ u, |psi (f u)| ≤ 8 * (1 - 1 / (2 * (B : ℝ))))
    (hode : ∀ x, HasDerivAt (fun y ↦ p y * df y)
      ((lam / ((1 - lam) * sigAug ^ 2)) * (q x * psi (f x))) x)
    (x : ℝ) :
    let c := lam / ((1 - lam) * sigAug ^ 2)
    let Fq := ∫ u in Iic x, q u
    let facB := 1 - 1 / (2 * (B : ℝ))
    (p x * df x = c * ∫ u in Iic x, q u * psi (f u)) ∧
    (p x * df x = -c * ∫ u in Ioi x, q u * psi (f u)) ∧
    |df x| ≤ (8 * lam * facB / ((1 - lam) * sigAug ^ 2)) * (min Fq (1 - Fq) / p x) ∧
    (8 * lam * facB / ((1 - lam) * sigAug ^ 2)) * (min Fq (1 - Fq) / p x) ≤
      (4 * lam * facB / ((1 - lam) * sigAug ^ 2)) * (1 / p x) := by
  intro c Fq facB
  have hB_real : (1 : ℝ) ≤ (B : ℝ) := Nat.one_le_cast.mpr hB
  have hfac_pos : 0 < facB := by
    unfold facB
    have : 1 / (2 * (B : ℝ)) ≤ 1 / 2 :=
      one_div_le_one_div_of_le (by norm_num) (by linarith)
    linarith
  have hfac_le1 : facB ≤ 1 := by
    unfold facB
    have : 0 ≤ 1 / (2 * (B : ℝ)) := by positivity
    linarith
  have hbase := prop1_part1_slope_ceiling hlam0 hlam1 hsig
    (Mpsi := 8 * facB) (by positivity) (by linarith)
    hp_pos hp_int hdir_int hq_nonneg hq_int hq_mass hpsi_meas hpsi_bdd hode x
  rcases hbase with ⟨h_left, h_right, h_b1, _⟩
  have h_b1' : |df x| ≤ (8 * lam * facB / ((1 - lam) * sigAug ^ 2)) * (min Fq (1 - Fq) / p x) := by
    refine h_b1.trans_eq ?_
    ring
  have hFq_compl : ∫ u in Ioi x, q u = 1 - Fq := by
    have hunion : (∫ u in Iic x, q u) + (∫ u in Ioi x, q u) = ∫ u, q u := by
      rw [← setIntegral_union (Iic_disjoint_Ioi le_rfl) measurableSet_Ioi
        hq_int.integrableOn hq_int.integrableOn, Iic_union_Ioi, setIntegral_univ]
    linarith [hq_mass]
  have h_min_fq : min Fq (1 - Fq) ≤ 1 / 2 := by
    rcases min_cases Fq (1 - Fq) with ⟨_, hle⟩ | ⟨_, hle⟩ <;> linarith
  have h_b2' : (8 * lam * facB / ((1 - lam) * sigAug ^ 2)) * (min Fq (1 - Fq) / p x) ≤
      (4 * lam * facB / ((1 - lam) * sigAug ^ 2)) * (1 / p x) := by
    have hcoeff_nonneg : 0 ≤ (8 * lam * facB / ((1 - lam) * sigAug ^ 2)) / p x := by
      have h1 : 0 < 1 - lam := sub_pos.mpr hlam1
      have hp : 0 < p x := hp_pos x
      positivity
    have hm := mul_le_mul_of_nonneg_left h_min_fq hcoeff_nonneg
    calc
      (8 * lam * facB / ((1 - lam) * sigAug ^ 2)) * (min Fq (1 - Fq) / p x)
        = ((8 * lam * facB / ((1 - lam) * sigAug ^ 2)) / p x) * min Fq (1 - Fq) := by ring
      _ ≤ ((8 * lam * facB / ((1 - lam) * sigAug ^ 2)) / p x) * (1 / 2) := hm
      _ = (4 * lam * facB / ((1 - lam) * sigAug ^ 2)) * (1 / p x) := by ring
  exact ⟨h_left, h_right, h_b1', h_b2'⟩

/-- **Derivative-linked form of `prop1_part1_slope_ceiling_batch` (`deriv f`).**
States the finite-batch ODE, Dirichlet energy, and inverse-density slope ceiling directly on
Mathlib's `deriv f` for differentiable `f`. -/
theorem prop1_part1_slope_ceiling_batch_of_hasDerivAt
    {B : ℕ} (hB : 1 ≤ B)
    {lam sigAug : ℝ} (hlam0 : 0 < lam) (hlam1 : lam < 1) (hsig : 0 < sigAug)
    {p q f psi : ℝ → ℝ}
    (hf_diff : Differentiable ℝ f)
    (hp_pos : ∀ x, 0 < p x)
    (hp_int : Integrable p volume)
    (hdir_int : Integrable (fun x ↦ p x * (deriv f x) ^ 2) volume)
    (hq_nonneg : ∀ x, 0 ≤ q x)
    (hq_int : Integrable q volume)
    (hq_mass : ∫ u, q u = 1)
    (hpsi_meas : AEStronglyMeasurable (fun u ↦ psi (f u)) volume)
    (hpsi_bdd : ∀ u, |psi (f u)| ≤ 8 * (1 - 1 / (2 * (B : ℝ))))
    (hode : ∀ x, HasDerivAt (fun y ↦ p y * deriv f y)
      ((lam / ((1 - lam) * sigAug ^ 2)) * (q x * psi (f x))) x)
    (x : ℝ) :
    let c := lam / ((1 - lam) * sigAug ^ 2)
    let Fq := ∫ u in Iic x, q u
    let facB := 1 - 1 / (2 * (B : ℝ))
    HasDerivAt f (deriv f x) x ∧
    (p x * deriv f x = c * ∫ u in Iic x, q u * psi (f u)) ∧
    (p x * deriv f x = -c * ∫ u in Ioi x, q u * psi (f u)) ∧
    |deriv f x| ≤ (8 * lam * facB / ((1 - lam) * sigAug ^ 2)) * (min Fq (1 - Fq) / p x) ∧
    (8 * lam * facB / ((1 - lam) * sigAug ^ 2)) * (min Fq (1 - Fq) / p x) ≤
      (4 * lam * facB / ((1 - lam) * sigAug ^ 2)) * (1 / p x) := by
  exact ⟨(hf_diff x).hasDerivAt,
    prop1_part1_slope_ceiling_batch hB hlam0 hlam1 hsig
      hp_pos hp_int hdir_int hq_nonneg hq_int hq_mass hpsi_meas hpsi_bdd hode x⟩

/-- Continuity of `z ↦ Ψ_{f,q}^{(B)}(z)` for any continuous `φ : ℝ → ℂ` when `0 < t_max`. -/
lemma continuous_psiKernelBatch {B : ℕ} {tMax : ℝ} (htMax : 0 < tMax) {phi : ℝ → ℂ}
    (hphi_cont : Continuous phi) :
    Continuous (psiKernelBatch B tMax phi) := by
  have hint_cont : Continuous (fun z : ℝ ↦ ∫ t in Ioc (0 : ℝ) tMax,
      t * phi0 t *
        ((((1 - 1 / (B : ℝ) : ℝ) : ℂ) * starRingEnd ℂ (phi t) - (phi0 t : ℂ)) *
          Complex.exp (Complex.I * z * t)).im) := by
    let bound : ℝ → ℝ := fun t ↦ |t * phi0 t| * (|1 - 1 / (B : ℝ)| * ‖phi t‖ + |phi0 t|)
    have hbound_cont : Continuous bound := by unfold bound phi0; fun_prop
    refine continuous_of_dominated ?_ ?_ hbound_cont.integrableOn_Ioc ?_
    · intro z
      refine Continuous.aestronglyMeasurable ?_
      unfold phi0
      fun_prop
    · intro z
      filter_upwards [ae_restrict_mem measurableSet_Ioc] with t _
      rw [Real.norm_eq_abs, abs_mul]
      refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
      calc
        |((((1 - 1 / (B : ℝ) : ℝ) : ℂ) * starRingEnd ℂ (phi t) - (phi0 t : ℂ)) *
            Complex.exp (Complex.I * z * t)).im|
          ≤ ‖(((1 - 1 / (B : ℝ) : ℝ) : ℂ) * starRingEnd ℂ (phi t) - (phi0 t : ℂ)) *
              Complex.exp (Complex.I * z * t)‖ := Complex.abs_im_le_norm _
        _ = ‖((1 - 1 / (B : ℝ) : ℝ) : ℂ) * starRingEnd ℂ (phi t) - (phi0 t : ℂ)‖ * 1 := by
            rw [norm_mul]
            congr 1
            have harg : Complex.I * (z : ℂ) * (t : ℂ) = ((z * t : ℝ) : ℂ) * Complex.I := by
              push_cast; ring
            rw [harg, Complex.norm_exp_ofReal_mul_I]
        _ ≤ |1 - 1 / (B : ℝ)| * ‖phi t‖ + |phi0 t| := by
            rw [mul_one]
            refine (norm_sub_le _ _).trans ?_
            rw [norm_mul, Complex.norm_real, Complex.norm_real, Real.norm_eq_abs,
              Real.norm_eq_abs, RingHomIsometric.norm_map]
    · filter_upwards with t
      unfold phi0
      fun_prop
  have heq : psiKernelBatch B tMax phi = fun z : ℝ ↦ -4 * ∫ t in Ioc (0 : ℝ) tMax,
      t * phi0 t *
        ((((1 - 1 / (B : ℝ) : ℝ) : ℂ) * starRingEnd ℂ (phi t) - (phi0 t : ℂ)) *
          Complex.exp (Complex.I * z * t)).im := by
    ext z
    unfold psiKernelBatch
    rw [intervalIntegral.integral_of_le htMax.le]
  rw [heq]
  exact continuous_const.mul hint_cont

/-- **Kernel- and derivative-linked finite-batch Proposition 1, Part 1 (`Ψ = psiKernelBatch`, `df = f'`).** -/
theorem prop1_part1_slope_ceiling_psiKernelBatch
    {B : ℕ} (hB : 1 ≤ B)
    {lam sigAug tMax : ℝ} (hlam0 : 0 < lam) (hlam1 : lam < 1) (hsig : 0 < sigAug)
    (htMax : 0 < tMax) {phi : ℝ → ℂ}
    (hphi_cont : Continuous phi)
    (hphi_norm : ∀ t ∈ Icc (0 : ℝ) tMax, ‖phi t‖ ≤ 1)
    {p q f df : ℝ → ℝ}
    (hp_pos : ∀ x, 0 < p x)
    (hp_int : Integrable p volume)
    (hdir_int : Integrable (fun x ↦ p x * df x ^ 2) volume)
    (hq_nonneg : ∀ x, 0 ≤ q x)
    (hq_int : Integrable q volume)
    (hq_mass : ∫ u, q u = 1)
    (hf_deriv : ∀ x, HasDerivAt f (df x) x)
    (hode : ∀ x, HasDerivAt (fun y ↦ p y * df y)
      ((lam / ((1 - lam) * sigAug ^ 2)) * (q x * psiKernelBatch B tMax phi (f x))) x)
    (x : ℝ) :
    let c := lam / ((1 - lam) * sigAug ^ 2)
    let Fq := ∫ u in Iic x, q u
    let facB := 1 - 1 / (2 * (B : ℝ))
    (p x * df x = c * ∫ u in Iic x, q u * psiKernelBatch B tMax phi (f u)) ∧
    (p x * df x = -c * ∫ u in Ioi x, q u * psiKernelBatch B tMax phi (f u)) ∧
    |df x| ≤ (8 * lam * facB / ((1 - lam) * sigAug ^ 2)) * (min Fq (1 - Fq) / p x) ∧
    (8 * lam * facB / ((1 - lam) * sigAug ^ 2)) * (min Fq (1 - Fq) / p x) ≤
      (4 * lam * facB / ((1 - lam) * sigAug ^ 2)) * (1 / p x) := by
  have hf_cont : Continuous f := continuous_iff_continuousAt.mpr fun y ↦ (hf_deriv y).continuousAt
  have hpsi_cont : Continuous (fun u ↦ psiKernelBatch B tMax phi (f u)) :=
    (continuous_psiKernelBatch htMax hphi_cont).comp hf_cont
  exact prop1_part1_slope_ceiling_batch hB hlam0 hlam1 hsig
    hp_pos hp_int hdir_int hq_nonneg hq_int hq_mass
    hpsi_cont.aestronglyMeasurable
    (fun u ↦ (abs_psiKernelBatch_le_and_lt hB htMax hphi_cont hphi_norm (f u)).1.trans
      (abs_psiKernelBatch_le_and_lt hB htMax hphi_cont hphi_norm (f u)).2.le)
    hode x

/-- **Finite-Batch Valley-Cliff Bound (Proposition 1, Part 2, `B ≥ 1`):**
Tightened mode ceiling `M_mode^{(B)} = 4λ(1 - 1/(2B)) / ((1 - λ) σ_aug² p_mode)` forces a
strictly steeper inter-mode valley slope whenever `M_mode^{(B)} < Δ / (m₂ - m₁)`. -/
theorem prop1_part2_valley_cliff_batch
    {B : ℕ} (hB : 1 ≤ B)
    {lam sigAug pMode m1 m2 r Delta : ℝ}
    (hlam0 : 0 < lam) (hlam1 : lam < 1) (hsig : 0 < sigAug) (hpMode : 0 < pMode)
    (hr : 0 < r) (hsep_cores : m1 + r < m2 - r) (hDelta : 0 < Delta)
    {p f df : ℝ → ℝ}
    (hf_deriv : ∀ x, HasDerivAt f (df x) x)
    (hdf_cont : Continuous df)
    (hceil : ∀ x, |df x| ≤
      (4 * lam * (1 - 1 / (2 * (B : ℝ))) / ((1 - lam) * sigAug ^ 2)) * (1 / p x))
    (hp_cores : ∀ x ∈ Icc (m1 - r) (m1 + r) ∪ Icc (m2 - r) (m2 + r), pMode ≤ p x)
    (hsep_modes : Delta ≤ |f m2 - f m1|)
    (hM_lt : (4 * lam * (1 - 1 / (2 * (B : ℝ))) / ((1 - lam) * sigAug ^ 2 * pMode)) <
      Delta / (m2 - m1)) :
    let MmodeB := 4 * lam * (1 - 1 / (2 * (B : ℝ))) / ((1 - lam) * sigAug ^ 2 * pMode)
    ∃ xVal ∈ Ioo (m1 + r) (m2 - r),
      (Delta - 2 * r * MmodeB) / (m2 - m1 - 2 * r) ≤ |df xVal| ∧
      MmodeB < (Delta - 2 * r * MmodeB) / (m2 - m1 - 2 * r) ∧
      ∀ x ∈ Icc (m1 - r) (m1 + r) ∪ Icc (m2 - r) (m2 + r), |df x| ≤ MmodeB := by
  intro MmodeB
  have hB_real : (1 : ℝ) ≤ (B : ℝ) := Nat.one_le_cast.mpr hB
  let facB : ℝ := 1 - 1 / (2 * (B : ℝ))
  have hfac_pos : 0 < facB := by
    unfold facB
    have : 1 / (2 * (B : ℝ)) ≤ 1 / 2 :=
      one_div_le_one_div_of_le (by norm_num) (by linarith)
    linarith
  -- Absorb `facB > 0` into `sigAug' = sigAug / √facB` to reuse `prop1_part2_valley_cliff`.
  let sigAug' : ℝ := sigAug / Real.sqrt facB
  have hsqrt_pos : 0 < Real.sqrt facB := Real.sqrt_pos.mpr hfac_pos
  have hsig' : 0 < sigAug' := div_pos hsig hsqrt_pos
  have hsq_sig' : sigAug' ^ 2 = sigAug ^ 2 / facB := by
    unfold sigAug'
    rw [div_pow, Real.sq_sqrt hfac_pos.le]
  have hratio_eq : 4 * lam / ((1 - lam) * sigAug' ^ 2) =
      4 * lam * facB / ((1 - lam) * sigAug ^ 2) := by
    rw [hsq_sig']
    have h1 : 1 - lam ≠ 0 := (sub_pos.mpr hlam1).ne'
    have h2 : sigAug ^ 2 ≠ 0 := (sq_pos_of_pos hsig).ne'
    have h3 : facB ≠ 0 := hfac_pos.ne'
    field_simp [h1, h2, h3]
  have hM_eq : 4 * lam / ((1 - lam) * sigAug' ^ 2 * pMode) = MmodeB := by
    unfold MmodeB
    rw [hsq_sig']
    have h1 : 1 - lam ≠ 0 := (sub_pos.mpr hlam1).ne'
    have h2 : sigAug ^ 2 ≠ 0 := (sq_pos_of_pos hsig).ne'
    have h3 : facB ≠ 0 := hfac_pos.ne'
    have h4 : pMode ≠ 0 := hpMode.ne'
    have h5 : (B : ℝ) ≠ 0 := (by linarith : 0 < (B : ℝ)).ne'
    unfold facB
    field_simp [h1, h2, h3, h4, h5]
  have hceil' : ∀ x, |df x| ≤ (4 * lam / ((1 - lam) * sigAug' ^ 2)) * (1 / p x) := by
    intro x
    rw [hratio_eq]
    exact hceil x
  have hM_lt' : (4 * lam / ((1 - lam) * sigAug' ^ 2 * pMode)) < Delta / (m2 - m1) := by
    rwa [hM_eq]
  simpa [hM_eq] using prop1_part2_valley_cliff hlam0 hlam1 hsig' hpMode hr hsep_cores hDelta
    hf_deriv hdf_cont hceil' hp_cores hsep_modes hM_lt'

/-! ## Finite-Batch Part 3: Poincaré Window Constants and `B = 1` Global Collapse -/

/-- Finite-batch lower Poincaré constant `C_{t_max}^{(B)} = C_{t_max} - (1 / B) C̃_{t_max}`. -/
noncomputable def cTmaxBatch (B : ℕ) (tMax : ℝ) : ℝ :=
  cTmax tMax - (1 / (B : ℝ)) * cTildeTmax tMax

/-- Finite-batch upper Poincaré constant `C̃_{t_max}^{(B)} = (1 - 1 / B) C̃_{t_max}`. -/
noncomputable def cTildeTmaxBatch (B : ℕ) (tMax : ℝ) : ℝ :=
  (1 - 1 / (B : ℝ)) * cTildeTmax tMax

/-- Expected finite-batch 1D SIGReg variational functional `J_SIGReg^{(B)}[f]` (Eq. 3) for `q = p`. -/
noncomputable def jSigRegBatch (B : ℕ) (lam sigAug tMax : ℝ) (p f df : ℝ → ℝ) : ℝ :=
  ((1 - lam) / 2) * sigAug ^ 2 * (∫ x, p x * df x ^ 2) +
    2 * lam * ∫ t in (0 : ℝ)..tMax,
      phi0 t * ((((∫ x, p x * Real.cos (t * f x)) - phi0 t) ^ 2 +
        (∫ x, p x * Real.sin (t * f x)) ^ 2) +
        (1 / (B : ℝ)) * (1 - ((∫ x, p x * Real.cos (t * f x)) ^ 2 +
          (∫ x, p x * Real.sin (t * f x)) ^ 2)))

lemma jSigRegBatch_const_eq_jSigReg {B : ℕ} {lam sigAug tMax : ℝ} (c : ℝ)
    {p : ℝ → ℝ} (hp_mass : ∫ x, p x = 1) :
    jSigRegBatch B lam sigAug tMax p (fun _ ↦ c) (fun _ ↦ 0) =
      jSigReg lam sigAug tMax p (fun _ ↦ c) (fun _ ↦ 0) := by
  unfold jSigRegBatch jSigReg
  have hcos_c (t : ℝ) : (∫ x, p x * Real.cos (t * c)) = Real.cos (t * c) := by
    simp_rw [mul_comm (p _) (Real.cos (t * c)), integral_const_mul, hp_mass, mul_one]
  have hsin_c (t : ℝ) : (∫ x, p x * Real.sin (t * c)) = Real.sin (t * c) := by
    simp_rw [mul_comm (p _) (Real.sin (t * c)), integral_const_mul, hp_mass, mul_one]
  simp_rw [hcos_c, hsin_c]
  congr 2
  refine intervalIntegral.integral_congr fun t _ ↦ ?_
  have htrig : Real.cos (t * c) ^ 2 + Real.sin (t * c) ^ 2 = 1 := Real.cos_sq_add_sin_sq (t * c)
  rw [htrig, sub_self, mul_zero, add_zero]

/-- **Proposition 1, Part 3a at Finite Batch Size `B ≥ 1`:**
Because `1 - |e^{itc}|² = 0` on constants, `f ≡ 0` uniquely minimizes `J_SIGReg^{(B)}` over all
constant maps for every `B`. -/
theorem prop1_part3_zero_unique_min_constants_batch
    {B : ℕ} {lam sigAug tMax c : ℝ} (hlam0 : 0 < lam) (htMax : 0 < tMax) (hc : c ≠ 0)
    {p : ℝ → ℝ} (hp_mass : ∫ x, p x = 1) :
    jSigRegBatch B lam sigAug tMax p (fun _ ↦ 0) (fun _ ↦ 0) <
      jSigRegBatch B lam sigAug tMax p (fun _ ↦ c) (fun _ ↦ 0) := by
  rw [jSigRegBatch_const_eq_jSigReg 0 hp_mass, jSigRegBatch_const_eq_jSigReg c hp_mass]
  exact prop1_part3_zero_unique_min_constants hlam0 htMax hc hp_mass

private lemma ep_batch_alg (a b p0 invB e2V t2 : ℝ) :
    p0 * (((a - p0) ^ 2 + b ^ 2) + invB * (1 - (a ^ 2 + b ^ 2))) - p0 * (1 - p0) ^ 2 =
      -e2V * (t2 * p0 * (1 - invB - p0)) +
        2 * p0 * (1 - invB - p0) * (a - 1 + (e2V * t2 / 2)) +
        (1 - invB) * p0 * (a - 1) ^ 2 +
        (1 - invB) * p0 * b ^ 2 := by
  ring

/-- **Proposition 1, Part 3b at Finite Batch Size `B ≥ 1` (Lower Poincaré Window):**
Whenever `(1 - λ) σ_aug² ∫ p (g')² < 4 λ C_{t_max}^{(B)} Var_p(g)` for a bounded zero-mean
perturbation `g`, there exists `ε > 0` with `J_SIGReg^{(B)}[ε g] < J_SIGReg^{(B)}[0]`. -/
theorem prop1_part3_noncollapse_below_window_batch
    {B : ℕ} (hB : 1 ≤ B)
    {lam sigAug tMax M : ℝ}
    (hlam0 : 0 < lam) (_hlam1 : lam < 1) (_hsig : 0 < sigAug) (htMax : 0 < tMax) (hM : 0 < M)
    {p g dg : ℝ → ℝ}
    (hp_nonneg : ∀ x, 0 ≤ p x)
    (hp_int : Integrable p volume)
    (hp_mass : ∫ x, p x = 1)
    (hg_meas : AEStronglyMeasurable g volume)
    (hg_bdd : ∀ x, |g x| ≤ M)
    (hg_mean : ∫ x, p x * g x = 0)
    (_hg_dir_int : Integrable (fun x ↦ p x * dg x ^ 2) volume)
    (_hvar_pos : 0 < ∫ x, p x * g x ^ 2)
    (hwin : (1 - lam) * sigAug ^ 2 * (∫ x, p x * dg x ^ 2) <
      4 * lam * cTmaxBatch B tMax * (∫ x, p x * g x ^ 2)) :
    ∃ eps > 0,
      jSigRegBatch B lam sigAug tMax p (fun x ↦ eps * g x) (fun x ↦ eps * dg x) <
        jSigRegBatch B lam sigAug tMax p (fun _ ↦ 0) (fun _ ↦ 0) := by
  have hB_real : (1 : ℝ) ≤ (B : ℝ) := Nat.one_le_cast.mpr hB
  have hB_pos : 0 < (B : ℝ) := by linarith
  have h1B_le1 : 1 / (B : ℝ) ≤ 1 := div_le_one_of_le₀ hB_real hB_pos.le
  have h1B_nonneg : 0 ≤ 1 - 1 / (B : ℝ) := sub_nonneg.mpr h1B_le1
  set V := ∫ x, p x * g x ^ 2
  set D := ∫ x, p x * dg x ^ 2
  have hg1_int : Integrable (fun x ↦ p x * g x) volume := by
    refine (hp_int.const_mul M).mono' (hp_int.aestronglyMeasurable.mul hg_meas) ?_
    filter_upwards with x
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hp_nonneg x), mul_comm M]
    exact mul_le_mul_of_nonneg_left (hg_bdd x) (hp_nonneg x)
  have hg2_int : Integrable (fun x ↦ p x * g x ^ 2) volume := by
    refine (hp_int.const_mul (M ^ 2)).mono' (hp_int.aestronglyMeasurable.mul (hg_meas.pow 2)) ?_
    filter_upwards with x
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hp_nonneg x), abs_of_nonneg (sq_nonneg _),
      mul_comm (M ^ 2)]
    refine mul_le_mul_of_nonneg_left ?_ (hp_nonneg x)
    exact sq_le_sq.mpr (by rw [abs_of_pos hM]; exact hg_bdd x)
  let R_coef : ℝ := (M ^ 4 / 12 + M ^ 4 / 4) * tMax ^ 4 + (M ^ 6 / 36) * tMax ^ 6
  have hR_pos : 0 < R_coef := by unfold R_coef; positivity
  have gap_pos : 0 < 4 * lam * cTmaxBatch B tMax * V - (1 - lam) * sigAug ^ 2 * D :=
    sub_pos.mpr hwin
  let eps := min 1 ((4 * lam * cTmaxBatch B tMax * V - (1 - lam) * sigAug ^ 2 * D) /
    (8 * lam * tMax * R_coef))
  have heps_pos : 0 < eps := lt_min zero_lt_one (by positivity)
  have heps_le1 : eps ≤ 1 := min_le_left _ _
  refine ⟨eps, heps_pos, ?_⟩
  rw [jSigRegBatch_const_eq_jSigReg 0 hp_mass, jSigReg_zero hp_mass]
  unfold jSigRegBatch
  have hdir_eps : (∫ x, p x * (eps * dg x) ^ 2) = eps ^ 2 * D := by
    have hfun : (fun x ↦ p x * (eps * dg x) ^ 2) = fun x ↦ eps ^ 2 * (p x * dg x ^ 2) := by
      ext x; ring
    rw [hfun, integral_const_mul]
  let alpha : ℝ → ℝ := fun t ↦ ∫ x, p x * Real.cos (t * (eps * g x))
  let beta : ℝ → ℝ := fun t ↦ ∫ x, p x * Real.sin (t * (eps * g x))
  have halpha_cont : Continuous alpha :=
    continuous_int_cos hp_nonneg hp_int (hg_meas.const_mul eps)
  have hbeta_cont : Continuous beta :=
    continuous_int_sin hp_nonneg hp_int (hg_meas.const_mul eps)
  -- Pointwise finite-batch expansion handling the sign change of `1 - 1/B - φ₀(t)` on `[0, t_max]`.
  have h_ptwise : ∀ t ∈ Icc (0 : ℝ) tMax,
      phi0 t * (((alpha t - phi0 t) ^ 2 + beta t ^ 2) +
        (1 / (B : ℝ)) * (1 - (alpha t ^ 2 + beta t ^ 2))) - phi0 t * (1 - phi0 t) ^ 2 ≤
        -(eps ^ 2 * V) * (t ^ 2 * phi0 t * (1 - 1 / (B : ℝ) - phi0 t)) + eps ^ 4 * R_coef := by
    intro t ht
    have ht0 : 0 ≤ t := ht.1
    have htM : t ≤ tMax := ht.2
    have hcos_int : Integrable (fun x ↦ p x * Real.cos (t * (eps * g x))) volume := by
      refine hp_int.mono'
        (hp_int.aestronglyMeasurable.mul
          (Real.continuous_cos.comp_aestronglyMeasurable
            ((hg_meas.const_mul eps).const_mul t))) ?_
      filter_upwards with x
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hp_nonneg x)]
      exact mul_le_of_le_one_right (hp_nonneg x) (Real.abs_cos_le_one _)
    have hsin_int : Integrable (fun x ↦ p x * Real.sin (t * (eps * g x))) volume := by
      refine hp_int.mono'
        (hp_int.aestronglyMeasurable.mul
          (Real.continuous_sin.comp_aestronglyMeasurable
            ((hg_meas.const_mul eps).const_mul t))) ?_
      filter_upwards with x
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hp_nonneg x)]
      exact mul_le_of_le_one_right (hp_nonneg x) (Real.abs_sin_le_one _)
    -- Two-sided quartic remainder `|α(t) - 1 + (ε² t² / 2) V| ≤ (ε⁴ t⁴ / 24) M⁴`.
    have halpha_rem : |alpha t - 1 + (eps ^ 2 * t ^ 2 / 2) * V| ≤
        (eps ^ 4 * t ^ 4 / 24) * M ^ 4 := by
      have hid : alpha t - 1 + (eps ^ 2 * t ^ 2 / 2) * V =
          ∫ x, p x * (Real.cos (t * (eps * g x)) - (1 - (t * (eps * g x)) ^ 2 / 2)) := by
        let f_sub : ℝ → ℝ := fun x ↦ p x * Real.cos (t * (eps * g x)) - p x
        let f_q : ℝ → ℝ := fun x ↦ (eps ^ 2 * t ^ 2 / 2) * (p x * g x ^ 2)
        have hpt : (fun x ↦ p x * (Real.cos (t * (eps * g x)) - (1 - (t * (eps * g x)) ^ 2 / 2))) =
            fun x ↦ f_sub x + f_q x := by
          ext x
          unfold f_sub f_q
          ring
        have h1 : (∫ x, (f_sub x + f_q x)) = (∫ x, f_sub x) + (∫ x, f_q x) :=
          integral_add (hcos_int.sub hp_int) (hg2_int.const_mul _)
        have h2 : (∫ x, f_sub x) = alpha t - 1 := by
          unfold f_sub alpha
          rw [integral_sub hcos_int hp_int, hp_mass]
        have h3 : (∫ x, f_q x) = (eps ^ 2 * t ^ 2 / 2) * V :=
          integral_const_mul _ _
        rw [hpt, h1, h2, h3]
      rw [hid]
      calc
        |∫ x, p x * (Real.cos (t * (eps * g x)) - (1 - (t * (eps * g x)) ^ 2 / 2))|
          ≤ ∫ x, ‖p x * (Real.cos (t * (eps * g x)) - (1 - (t * (eps * g x)) ^ 2 / 2))‖ :=
            (Real.norm_eq_abs _) ▸ norm_integral_le_integral_norm _
        _ ≤ ∫ x, ((eps ^ 4 * t ^ 4 / 24) * M ^ 4) * p x := by
            have hrem_int : Integrable (fun x ↦
                p x * (Real.cos (t * (eps * g x)) - (1 - (t * (eps * g x)) ^ 2 / 2))) volume := by
              have hpt : (fun x ↦
                  p x * (Real.cos (t * (eps * g x)) - (1 - (t * (eps * g x)) ^ 2 / 2))) =
                  fun x ↦ (p x * Real.cos (t * (eps * g x)) - p x) +
                    (eps ^ 2 * t ^ 2 / 2) * (p x * g x ^ 2) := by
                ext x; ring
              rw [hpt]
              exact (hcos_int.sub hp_int).add (hg2_int.const_mul _)
            refine integral_mono_ae hrem_int.norm (hp_int.const_mul _) ?_
            filter_upwards with x
            rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hp_nonneg x)]
            have hc_ge : 1 - (t * (eps * g x)) ^ 2 / 2 ≤ Real.cos (t * (eps * g x)) :=
              Real.one_sub_sq_div_two_le_cos
            have hc_le : Real.cos (t * (eps * g x)) ≤
                1 - (t * (eps * g x)) ^ 2 / 2 + (t * (eps * g x)) ^ 4 / 24 :=
              Real.cos_le_one_sub_sq_div_two_add_pow_four (t * (eps * g x))
            have habs_c : |Real.cos (t * (eps * g x)) - (1 - (t * (eps * g x)) ^ 2 / 2)| ≤
                (t * (eps * g x)) ^ 4 / 24 := by
              rw [abs_le]
              constructor
              · linarith [pow_nonneg (sq_nonneg (t * (eps * g x))) 2,
                  show (t * (eps * g x)) ^ 4 = ((t * (eps * g x)) ^ 2) ^ 2 by ring]
              · linarith
            have hg4_le : g x ^ 4 ≤ M ^ 4 := by
              have hpow := pow_le_pow_left₀ (abs_nonneg (g x)) (hg_bdd x) 4
              simpa [Even.pow_abs (by decide : Even 4)] using hpow
            have hc4 : (t * (eps * g x)) ^ 4 / 24 ≤ (eps ^ 4 * t ^ 4 / 24) * M ^ 4 := by
              have hpos : 0 ≤ eps ^ 4 * t ^ 4 / 24 := by positivity
              linarith [mul_le_mul_of_nonneg_left hg4_le hpos,
                show (t * (eps * g x)) ^ 4 / 24 = (eps ^ 4 * t ^ 4 / 24) * g x ^ 4 by ring]
            exact (mul_le_mul_of_nonneg_left (habs_c.trans hc4) (hp_nonneg x)).trans_eq
              (mul_comm _ _)
        _ = (eps ^ 4 * t ^ 4 / 24) * M ^ 4 := by rw [integral_const_mul, hp_mass, mul_one]
    have halpha_abs : |alpha t - 1| ≤ (eps ^ 2 * t ^ 2 / 2) * M ^ 2 := by
      have h1 : alpha t - 1 = ∫ x, (p x * Real.cos (t * (eps * g x)) - p x) := by
        unfold alpha
        rw [← hp_mass, ← integral_sub hcos_int hp_int]
      rw [h1]
      calc
        |∫ x, (p x * Real.cos (t * (eps * g x)) - p x)|
          ≤ ∫ x, ‖p x * Real.cos (t * (eps * g x)) - p x‖ :=
            (Real.norm_eq_abs _) ▸ norm_integral_le_integral_norm _
        _ ≤ ∫ x, ((eps ^ 2 * t ^ 2 / 2) * M ^ 2) * p x := by
            refine integral_mono_ae (hcos_int.sub hp_int).norm (hp_int.const_mul _) ?_
            filter_upwards with x
            rw [Real.norm_eq_abs]
            have hcos_le1 : Real.cos (t * (eps * g x)) ≤ 1 := Real.cos_le_one _
            have hcos_ge : 1 - (t * (eps * g x)) ^ 2 / 2 ≤ Real.cos (t * (eps * g x)) :=
              Real.one_sub_sq_div_two_le_cos
            have habs_cos : |p x * Real.cos (t * (eps * g x)) - p x| ≤
                p x * ((t * (eps * g x)) ^ 2 / 2) := by
              have hnonpos : p x * Real.cos (t * (eps * g x)) - p x ≤ 0 :=
                sub_nonpos.mpr (mul_le_of_le_one_right (hp_nonneg x) hcos_le1)
              rw [abs_of_nonpos hnonpos]
              have hm := mul_le_mul_of_nonneg_left hcos_ge (hp_nonneg x)
              linarith [show p x * (1 - (t * (eps * g x)) ^ 2 / 2) =
                p x - p x * ((t * (eps * g x)) ^ 2 / 2) by ring]
            have hg2_le : g x ^ 2 ≤ M ^ 2 :=
              sq_le_sq.mpr (by rw [abs_of_pos hM]; exact hg_bdd x)
            have hstep : p x * ((t * (eps * g x)) ^ 2 / 2) ≤
                ((eps ^ 2 * t ^ 2 / 2) * M ^ 2) * p x := by
              have hc : 0 ≤ (eps ^ 2 * t ^ 2 / 2) * p x := by
                have := hp_nonneg x; positivity
              linarith [mul_le_mul_of_nonneg_left hg2_le hc,
                show p x * ((t * (eps * g x)) ^ 2 / 2) =
                  ((eps ^ 2 * t ^ 2 / 2) * p x) * g x ^ 2 by ring,
                show ((eps ^ 2 * t ^ 2 / 2) * p x) * M ^ 2 =
                  ((eps ^ 2 * t ^ 2 / 2) * M ^ 2) * p x by ring]
            exact habs_cos.trans hstep
        _ = (eps ^ 2 * t ^ 2 / 2) * M ^ 2 := by rw [integral_const_mul, hp_mass, mul_one]
    have hbeta_abs : |beta t| ≤ (eps ^ 3 * t ^ 3 / 6) * M ^ 3 := by
      have hlin_zero : ∫ x, (t * eps) * (p x * g x) = 0 := by
        rw [integral_const_mul, hg_mean, mul_zero]
      have h1 : beta t = ∫ x, (p x * Real.sin (t * (eps * g x)) - (t * eps) * (p x * g x)) := by
        unfold beta
        rw [integral_sub hsin_int (hg1_int.const_mul _), hlin_zero, sub_zero]
      rw [h1]
      calc
        |∫ x, (p x * Real.sin (t * (eps * g x)) - (t * eps) * (p x * g x))|
          ≤ ∫ x, ‖p x * Real.sin (t * (eps * g x)) - (t * eps) * (p x * g x)‖ :=
            (Real.norm_eq_abs _) ▸ norm_integral_le_integral_norm _
        _ ≤ ∫ x, ((eps ^ 3 * t ^ 3 / 6) * M ^ 3) * p x := by
            refine integral_mono_ae (hsin_int.sub (hg1_int.const_mul _)).norm
              (hp_int.const_mul _) ?_
            filter_upwards with x
            rw [Real.norm_eq_abs]
            have hfac : p x * Real.sin (t * (eps * g x)) - (t * eps) * (p x * g x) =
                -(p x * (t * (eps * g x) - Real.sin (t * (eps * g x)))) := by ring
            rw [hfac, abs_neg, abs_mul, abs_of_nonneg (hp_nonneg x)]
            have hsin3 := Real.abs_sub_sin_le (t * (eps * g x))
            have habs_arg : |t * (eps * g x)| ≤ eps * t * M := by
              rw [abs_mul, abs_mul, abs_of_nonneg ht0, abs_of_pos heps_pos]
              linarith [mul_le_mul_of_nonneg_left (hg_bdd x) (mul_nonneg ht0 heps_pos.le)]
            have hpow3 : |t * (eps * g x)| ^ 3 ≤ (eps * t * M) ^ 3 :=
              pow_le_pow_left₀ (abs_nonneg _) habs_arg 3
            have hstep : |t * (eps * g x) - Real.sin (t * (eps * g x))| ≤
                (eps ^ 3 * t ^ 3 / 6) * M ^ 3 := by
              linarith [show (eps * t * M) ^ 3 / 6 = (eps ^ 3 * t ^ 3 / 6) * M ^ 3 by ring]
            exact (mul_le_mul_of_nonneg_left hstep (hp_nonneg x)).trans_eq (mul_comm _ _)
        _ = (eps ^ 3 * t ^ 3 / 6) * M ^ 3 := by rw [integral_const_mul, hp_mass, mul_one]
    -- Exact algebraic decomposition into linear `(1 - 1/B - φ₀)` term + quadratic `(1 - 1/B)` terms.
    have halg : phi0 t * (((alpha t - phi0 t) ^ 2 + beta t ^ 2) +
          (1 / (B : ℝ)) * (1 - (alpha t ^ 2 + beta t ^ 2))) - phi0 t * (1 - phi0 t) ^ 2 =
        -(eps ^ 2 * V) * (t ^ 2 * phi0 t * (1 - 1 / (B : ℝ) - phi0 t)) +
          2 * phi0 t * (1 - 1 / (B : ℝ) - phi0 t) * (alpha t - 1 + (eps ^ 2 * t ^ 2 / 2) * V) +
          (1 - 1 / (B : ℝ)) * phi0 t * (alpha t - 1) ^ 2 +
          (1 - 1 / (B : ℝ)) * phi0 t * beta t ^ 2 := by
      have h := ep_batch_alg (alpha t) (beta t) (phi0 t) (1 / (B : ℝ)) (eps ^ 2 * V) (t ^ 2)
      have heq : (eps ^ 2 * V) * t ^ 2 / 2 = (eps ^ 2 * t ^ 2 / 2) * V := by ring
      rwa [heq] at h
    rw [halg]
    have hp0_pos : 0 < phi0 t := phi0_pos t
    have hp0_le1 : phi0 t ≤ 1 := phi0_le_one t
    have ht4_le : t ^ 4 ≤ tMax ^ 4 := pow_le_pow_left₀ ht0 htM 4
    have ht6_le : t ^ 6 ≤ tMax ^ 6 := pow_le_pow_left₀ ht0 htM 6
    have heps6_le : eps ^ 6 ≤ eps ^ 4 := by
      have h2 : eps ^ 2 ≤ 1 := pow_le_one₀ heps_pos.le heps_le1
      have h4 : 0 ≤ eps ^ 4 := pow_nonneg heps_pos.le 4
      calc
        eps ^ 6 = eps ^ 4 * eps ^ 2 := by ring
        _ ≤ eps ^ 4 * 1 := mul_le_mul_of_nonneg_left h2 h4
        _ = eps ^ 4 := mul_one _
    have h_abs_ker : |phi0 t * (1 - 1 / (B : ℝ) - phi0 t)| ≤ 1 := by
      rw [abs_mul, abs_of_pos hp0_pos]
      have habs_sub : |1 - 1 / (B : ℝ) - phi0 t| ≤ 1 := by
        rw [abs_le]
        have : 0 ≤ 1 / (B : ℝ) := by positivity
        constructor <;> linarith
      exact (mul_le_of_le_one_right hp0_pos.le habs_sub).trans hp0_le1
    have h1B_le_one : 1 - 1 / (B : ℝ) ≤ 1 := by
      have : 0 ≤ 1 / (B : ℝ) := by positivity
      linarith
    have h1B_p0_le : (1 - 1 / (B : ℝ)) * phi0 t ≤ 1 :=
      (mul_le_of_le_one_right h1B_nonneg hp0_le1).trans h1B_le_one
    have hterm1 : 2 * phi0 t * (1 - 1 / (B : ℝ) - phi0 t) *
        (alpha t - 1 + (eps ^ 2 * t ^ 2 / 2) * V) ≤ eps ^ 4 * (M ^ 4 / 12 * tMax ^ 4) := by
      have h1 : 2 * phi0 t * (1 - 1 / (B : ℝ) - phi0 t) *
          (alpha t - 1 + (eps ^ 2 * t ^ 2 / 2) * V) ≤
          2 * (|phi0 t * (1 - 1 / (B : ℝ) - phi0 t)| *
            |alpha t - 1 + (eps ^ 2 * t ^ 2 / 2) * V|) := by
        have hle := le_abs_self (phi0 t * (1 - 1 / (B : ℝ) - phi0 t) *
          (alpha t - 1 + (eps ^ 2 * t ^ 2 / 2) * V))
        rw [abs_mul] at hle
        linarith
      have h2 : |phi0 t * (1 - 1 / (B : ℝ) - phi0 t)| *
          |alpha t - 1 + (eps ^ 2 * t ^ 2 / 2) * V| ≤
          1 * ((eps ^ 4 * t ^ 4 / 24) * M ^ 4) :=
        mul_le_mul h_abs_ker halpha_rem (abs_nonneg _) zero_le_one
      have h3 : (eps ^ 4 * t ^ 4 / 12) * M ^ 4 ≤ eps ^ 4 * (M ^ 4 / 12 * tMax ^ 4) := by
        have hc : 0 ≤ eps ^ 4 * M ^ 4 / 12 := by positivity
        linarith [mul_le_mul_of_nonneg_left ht4_le hc]
      linarith
    have hterm2 : (1 - 1 / (B : ℝ)) * phi0 t * (alpha t - 1) ^ 2 ≤
        eps ^ 4 * (M ^ 4 / 4 * tMax ^ 4) := by
      have hsq_le : (alpha t - 1) ^ 2 ≤ ((eps ^ 2 * t ^ 2 / 2) * M ^ 2) ^ 2 := by
        simpa [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) halpha_abs 2
      calc
        (1 - 1 / (B : ℝ)) * phi0 t * (alpha t - 1) ^ 2
          ≤ 1 * ((eps ^ 2 * t ^ 2 / 2) * M ^ 2) ^ 2 :=
            mul_le_mul h1B_p0_le hsq_le (sq_nonneg _) zero_le_one
        _ = (eps ^ 4 * M ^ 4 / 4) * t ^ 4 := by ring
        _ ≤ (eps ^ 4 * M ^ 4 / 4) * tMax ^ 4 :=
            mul_le_mul_of_nonneg_left ht4_le (by positivity)
        _ = eps ^ 4 * (M ^ 4 / 4 * tMax ^ 4) := by ring
    have hterm3 : (1 - 1 / (B : ℝ)) * phi0 t * beta t ^ 2 ≤
        eps ^ 4 * (M ^ 6 / 36 * tMax ^ 6) := by
      have hsq_le : beta t ^ 2 ≤ ((eps ^ 3 * t ^ 3 / 6) * M ^ 3) ^ 2 := by
        simpa [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) hbeta_abs 2
      calc
        (1 - 1 / (B : ℝ)) * phi0 t * beta t ^ 2
          ≤ 1 * ((eps ^ 3 * t ^ 3 / 6) * M ^ 3) ^ 2 :=
            mul_le_mul h1B_p0_le hsq_le (sq_nonneg _) zero_le_one
        _ = eps ^ 6 * (M ^ 6 / 36 * t ^ 6) := by ring
        _ ≤ eps ^ 4 * (M ^ 6 / 36 * tMax ^ 6) := by
            refine mul_le_mul heps6_le ?_ (by positivity) (by positivity)
            exact mul_le_mul_of_nonneg_left ht6_le (by positivity)
    unfold R_coef
    linarith
  let lhs_fun : ℝ → ℝ := fun t ↦
    phi0 t * (((alpha t - phi0 t) ^ 2 + beta t ^ 2) +
      (1 / (B : ℝ)) * (1 - (alpha t ^ 2 + beta t ^ 2)))
  let zero_fun : ℝ → ℝ := fun t ↦ phi0 t * (1 - phi0 t) ^ 2
  let rhs_fun : ℝ → ℝ := fun t ↦
    -(eps ^ 2 * V) * (t ^ 2 * phi0 t * (1 - 1 / (B : ℝ) - phi0 t)) + eps ^ 4 * R_coef
  have hlhs_cont : Continuous lhs_fun := by unfold lhs_fun phi0; fun_prop
  have hzero_cont : Continuous zero_fun := by unfold zero_fun phi0; fun_prop
  have hrhs_cont : Continuous rhs_fun := by unfold rhs_fun phi0; fun_prop
  have hint_ker : (∫ t in (0 : ℝ)..tMax, t ^ 2 * phi0 t * (1 - 1 / (B : ℝ) - phi0 t)) =
      cTmaxBatch B tMax := by
    have hsplit : (fun t ↦ t ^ 2 * phi0 t * (1 - 1 / (B : ℝ) - phi0 t)) =
        fun t ↦ t ^ 2 * phi0 t * (1 - phi0 t) - (1 / (B : ℝ)) * (t ^ 2 * phi0 t) := by
      ext t; ring
    rw [hsplit, intervalIntegral.integral_sub
      ((Continuous.intervalIntegrable (by unfold phi0; fun_prop)) _ _)
      ((Continuous.intervalIntegrable (by unfold phi0; fun_prop)) _ _),
      intervalIntegral.integral_const_mul]
    rfl
  have hint_diff :
      (∫ t in (0 : ℝ)..tMax, lhs_fun t) - (∫ t in (0 : ℝ)..tMax, zero_fun t) ≤
        -(eps ^ 2 * V) * cTmaxBatch B tMax + eps ^ 4 * (tMax * R_coef) := by
    rw [← intervalIntegral.integral_sub (hlhs_cont.intervalIntegrable _ _)
      (hzero_cont.intervalIntegrable _ _)]
    have hmono := intervalIntegral.integral_mono_on (μ := volume) htMax.le
      ((hlhs_cont.sub hzero_cont).intervalIntegrable 0 tMax)
      (hrhs_cont.intervalIntegrable 0 tMax) h_ptwise
    refine hmono.trans_eq ?_
    unfold rhs_fun
    rw [intervalIntegral.integral_add
      ((Continuous.intervalIntegrable (by unfold phi0; fun_prop)) _ _)
      intervalIntegrable_const,
      intervalIntegral.integral_const_mul, hint_ker, intervalIntegral.integral_const]
    simp [smul_eq_mul]
    ring
  rw [hdir_eps]
  change ((1 - lam) / 2) * sigAug ^ 2 * (eps ^ 2 * D) +
      2 * lam * (∫ t in (0 : ℝ)..tMax, lhs_fun t) <
    2 * lam * (∫ t in (0 : ℝ)..tMax, zero_fun t)
  have heps_bound : eps * (8 * lam * tMax * R_coef) ≤
      4 * lam * cTmaxBatch B tMax * V - (1 - lam) * sigAug ^ 2 * D := by
    have hle : eps ≤ (4 * lam * cTmaxBatch B tMax * V - (1 - lam) * sigAug ^ 2 * D) /
        (8 * lam * tMax * R_coef) := min_le_right _ _
    exact (le_div_iff₀ (by positivity)).mp hle
  have heps2_pos : 0 < eps ^ 2 := sq_pos_of_pos heps_pos
  have heps4_le : eps ^ 4 * (2 * lam * (tMax * R_coef)) ≤
      (eps ^ 2 / 4) * (4 * lam * cTmaxBatch B tMax * V - (1 - lam) * sigAug ^ 2 * D) := by
    have h1 : eps ^ 2 ≤ eps := by
      have hm := mul_le_mul_of_nonneg_left heps_le1 heps_pos.le
      simpa [sq] using hm
    have h2 : eps ^ 4 * (8 * lam * tMax * R_coef) ≤
        eps ^ 2 * (eps * (8 * lam * tMax * R_coef)) := by
      have hpos : 0 ≤ 8 * lam * tMax * R_coef := by positivity
      have := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h1 heps2_pos.le) hpos
      linarith [show eps ^ 2 * eps ^ 2 * (8 * lam * tMax * R_coef) =
        eps ^ 4 * (8 * lam * tMax * R_coef) by ring,
        show eps ^ 2 * eps * (8 * lam * tMax * R_coef) =
          eps ^ 2 * (eps * (8 * lam * tMax * R_coef)) by ring]
    have h3 : eps ^ 2 * (eps * (8 * lam * tMax * R_coef)) ≤
        eps ^ 2 * (4 * lam * cTmaxBatch B tMax * V - (1 - lam) * sigAug ^ 2 * D) :=
      mul_le_mul_of_nonneg_left heps_bound heps2_pos.le
    linarith
  have hmul_lam := mul_le_mul_of_nonneg_left hint_diff (by positivity : 0 ≤ 2 * lam)
  have hgap2 : 0 < eps ^ 2 * (4 * lam * cTmaxBatch B tMax * V - (1 - lam) * sigAug ^ 2 * D) :=
    mul_pos heps2_pos gap_pos
  linarith

/-- **Derivative-linked form of `prop1_part3_noncollapse_below_window_batch` (`deriv`).**
States strict suboptimality of `f ≡ 0` directly on `jSigRegBatch ... (eps • g) (deriv (eps • g))`
for differentiable `g`. -/
theorem prop1_part3_noncollapse_below_window_batch_of_hasDerivAt
    {B : ℕ} (hB : 1 ≤ B)
    {lam sigAug tMax M : ℝ}
    (hlam0 : 0 < lam) (hlam1 : lam < 1) (hsig : 0 < sigAug) (htMax : 0 < tMax) (hM : 0 < M)
    {p g : ℝ → ℝ}
    (hg_diff : Differentiable ℝ g)
    (hp_nonneg : ∀ x, 0 ≤ p x)
    (hp_int : Integrable p volume)
    (hp_mass : ∫ x, p x = 1)
    (hg_bdd : ∀ x, |g x| ≤ M)
    (hg_mean : ∫ x, p x * g x = 0)
    (hg_dir_int : Integrable (fun x ↦ p x * (deriv g x) ^ 2) volume)
    (hvar_pos : 0 < ∫ x, p x * g x ^ 2)
    (hwin : (1 - lam) * sigAug ^ 2 * (∫ x, p x * (deriv g x) ^ 2) <
      4 * lam * cTmaxBatch B tMax * (∫ x, p x * g x ^ 2)) :
    ∃ eps > 0,
      jSigRegBatch B lam sigAug tMax p (fun x ↦ eps * g x) (deriv (fun x ↦ eps * g x)) <
        jSigRegBatch B lam sigAug tMax p (fun _ ↦ 0) (deriv (fun _ : ℝ ↦ (0 : ℝ))) := by
  obtain ⟨eps, heps, hlt⟩ := prop1_part3_noncollapse_below_window_batch hB hlam0 hlam1 hsig htMax hM
    hp_nonneg hp_int hp_mass hg_diff.continuous.aestronglyMeasurable hg_bdd hg_mean
    hg_dir_int hvar_pos hwin
  have hd_eps : deriv (fun x ↦ eps * g x) = fun x ↦ eps * deriv g x :=
    funext fun x ↦ (((hg_diff x).hasDerivAt).const_mul eps).deriv
  have hd_zero : deriv (fun _ : ℝ ↦ (0 : ℝ)) = fun _ ↦ 0 :=
    funext fun x ↦ (hasDerivAt_const x (0 : ℝ)).deriv
  refine ⟨eps, heps, ?_⟩
  rwa [hd_eps, hd_zero]

/-- **Proposition 1, Part 3c at Finite Batch Size `B ≥ 1` (Global Collapse Above Window):**
For any `B ≥ 1` and `f ∈ H¹(p)` with `Var_p(f) > 0` obeying `C_P(p) Var_p(f) ≤ ∫ p (f')²`,
`J_SIGReg^{(B)}[f] - J_SIGReg^{(B)}[0] ≥ (1/2)((1 - λ) σ_aug² C_P(p) - 4λ C̃_{t_max}^{(B)}) Var_p(f) > 0`
whenever `(1 - λ) σ_aug² / λ > 4 C̃_{t_max}^{(B)} / C_P(p)`.
As in the population theorem, `df` is deliberately an independent Dirichlet-energy candidate;
the `f'` interpretation requires `HasDerivAt f (df x) x` when instantiating the theorem. -/
theorem prop1_part3_collapse_above_window_batch
    {B : ℕ} (hB : 1 ≤ B)
    {lam sigAug tMax cPoincare : ℝ}
    (hlam0 : 0 < lam) (hlam1 : lam < 1) (hsig : 0 < sigAug) (htMax : 0 < tMax)
    (hcP : 0 < cPoincare)
    {p f df : ℝ → ℝ}
    (hp_nonneg : ∀ x, 0 ≤ p x)
    (hp_int : Integrable p volume)
    (hp_mass : ∫ x, p x = 1)
    (hf_meas : AEStronglyMeasurable f volume)
    (hvar_int : Integrable (fun x ↦ p x * (f x - ∫ u, p u * f u) ^ 2) volume)
    (hvar_pos : 0 < ∫ x, p x * (f x - ∫ u, p u * f u) ^ 2)
    (hpoincare : cPoincare * (∫ x, p x * (f x - ∫ u, p u * f u) ^ 2) ≤ ∫ x, p x * df x ^ 2)
    (hcollapse : ((1 - lam) * sigAug ^ 2) / lam > 4 * cTildeTmaxBatch B tMax / cPoincare) :
    let varF := ∫ x, p x * (f x - ∫ u, p u * f u) ^ 2
    ((1 - lam) * sigAug ^ 2 * cPoincare - 4 * lam * cTildeTmaxBatch B tMax) / 2 * varF ≤
      jSigRegBatch B lam sigAug tMax p f df -
        jSigRegBatch B lam sigAug tMax p (fun _ ↦ 0) (fun _ ↦ 0) ∧
    0 < ((1 - lam) * sigAug ^ 2 * cPoincare - 4 * lam * cTildeTmaxBatch B tMax) / 2 * varF := by
  intro varF
  have hB_real : (1 : ℝ) ≤ (B : ℝ) := Nat.one_le_cast.mpr hB
  have hB_pos : 0 < (B : ℝ) := by linarith
  have h1B_nonneg : 0 ≤ 1 - 1 / (B : ℝ) :=
    sub_nonneg.mpr (div_le_one_of_le₀ hB_real hB_pos.le)
  have hcoef_pos : 0 < (1 - lam) * sigAug ^ 2 * cPoincare - 4 * lam * cTildeTmaxBatch B tMax := by
    have hmul := mul_lt_mul_of_pos_right hcollapse (mul_pos hlam0 hcP)
    have hlam_ne : lam ≠ 0 := hlam0.ne'
    have hcP_ne : cPoincare ≠ 0 := hcP.ne'
    have hlhs : (((1 - lam) * sigAug ^ 2) / lam) * (lam * cPoincare) =
        (1 - lam) * sigAug ^ 2 * cPoincare := by field_simp
    have hrhs : (4 * cTildeTmaxBatch B tMax / cPoincare) * (lam * cPoincare) =
        4 * lam * cTildeTmaxBatch B tMax := by field_simp
    linarith
  refine ⟨?_, mul_pos (half_pos hcoef_pos) hvar_pos⟩
  set mu := ∫ u, p u * f u
  let alpha : ℝ → ℝ := fun t ↦ ∫ x, p x * Real.cos (t * f x)
  let beta : ℝ → ℝ := fun t ↦ ∫ x, p x * Real.sin (t * f x)
  have halpha_cont : Continuous alpha := continuous_int_cos hp_nonneg hp_int hf_meas
  have hbeta_cont : Continuous beta := continuous_int_sin hp_nonneg hp_int hf_meas
  have h_ptwise : ∀ t ∈ Icc (0 : ℝ) tMax,
      -((1 - 1 / (B : ℝ)) * (t ^ 2 * phi0 t) * varF) ≤
        phi0 t * (((alpha t - phi0 t) ^ 2 + beta t ^ 2) +
          (1 / (B : ℝ)) * (1 - (alpha t ^ 2 + beta t ^ 2))) - phi0 t * (1 - phi0 t) ^ 2 := by
    intro t _ht
    have hcos_int : Integrable (fun x ↦ p x * Real.cos (t * f x)) volume := by
      refine hp_int.mono'
        (hp_int.aestronglyMeasurable.mul
          (Real.continuous_cos.comp_aestronglyMeasurable (hf_meas.const_mul t))) ?_
      filter_upwards with x
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hp_nonneg x)]
      exact mul_le_of_le_one_right (hp_nonneg x) (Real.abs_cos_le_one _)
    have hsin_int : Integrable (fun x ↦ p x * Real.sin (t * f x)) volume := by
      refine hp_int.mono'
        (hp_int.aestronglyMeasurable.mul
          (Real.continuous_sin.comp_aestronglyMeasurable (hf_meas.const_mul t))) ?_
      filter_upwards with x
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hp_nonneg x)]
      exact mul_le_of_le_one_right (hp_nonneg x) (Real.abs_sin_le_one _)
    have hcent_int : Integrable (fun x ↦ p x * Real.cos (t * (f x - mu))) volume := by
      refine hp_int.mono'
        (hp_int.aestronglyMeasurable.mul
          (Real.continuous_cos.comp_aestronglyMeasurable
            ((hf_meas.sub aestronglyMeasurable_const).const_mul t))) ?_
      filter_upwards with x
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hp_nonneg x)]
      exact mul_le_of_le_one_right (hp_nonneg x) (Real.abs_cos_le_one _)
    have halpha_le1 : alpha t ≤ 1 := by
      unfold alpha
      rw [← hp_mass]
      refine integral_mono_ae hcos_int hp_int ?_
      filter_upwards with x
      exact mul_le_of_le_one_right (hp_nonneg x) (Real.cos_le_one _)
    have hcent_eq : (∫ x, p x * Real.cos (t * (f x - mu))) =
        alpha t * Real.cos (t * mu) + beta t * Real.sin (t * mu) := by
      have hfun : (fun x ↦ p x * Real.cos (t * (f x - mu))) =
          fun x ↦ Real.cos (t * mu) * (p x * Real.cos (t * f x)) +
            Real.sin (t * mu) * (p x * Real.sin (t * f x)) := by
        ext x
        have hsub : t * (f x - mu) = t * f x - t * mu := by ring
        rw [hsub, Real.cos_sub]
        ring
      rw [hfun, integral_add (hcos_int.const_mul _) (hsin_int.const_mul _),
        integral_const_mul, integral_const_mul]
      unfold alpha beta
      ring
    have hcent_ge : 1 - (t ^ 2 / 2) * varF ≤ ∫ x, p x * Real.cos (t * (f x - mu)) := by
      have hlb_int : Integrable (fun x ↦ p x - (t ^ 2 / 2) * (p x * (f x - mu) ^ 2)) volume :=
        hp_int.sub (hvar_int.const_mul _)
      have hmono : (∫ x, (p x - (t ^ 2 / 2) * (p x * (f x - mu) ^ 2))) ≤
          ∫ x, p x * Real.cos (t * (f x - mu)) := by
        refine integral_mono_ae hlb_int hcent_int ?_
        filter_upwards with x
        have hcos : 1 - (t * (f x - mu)) ^ 2 / 2 ≤ Real.cos (t * (f x - mu)) :=
          Real.one_sub_sq_div_two_le_cos
        have hmul := mul_le_mul_of_nonneg_left hcos (hp_nonneg x)
        linarith [show p x * (1 - (t * (f x - mu)) ^ 2 / 2) =
          p x - (t ^ 2 / 2) * (p x * (f x - mu) ^ 2) by ring]
      have hlb_val : (∫ x, (p x - (t ^ 2 / 2) * (p x * (f x - mu) ^ 2))) =
          1 - (t ^ 2 / 2) * varF := by
        rw [integral_sub hp_int (hvar_int.const_mul _), hp_mass, integral_const_mul]
      linarith
    have hcs : (alpha t * Real.cos (t * mu) + beta t * Real.sin (t * mu)) ^ 2 ≤
        alpha t ^ 2 + beta t ^ 2 := by
      have htrig : Real.cos (t * mu) ^ 2 + Real.sin (t * mu) ^ 2 = 1 :=
        Real.cos_sq_add_sin_sq (t * mu)
      have hsq : 0 ≤ (alpha t * Real.sin (t * mu) - beta t * Real.cos (t * mu)) ^ 2 :=
        sq_nonneg _
      nlinarith
    have hnorm2 : 1 - (alpha t ^ 2 + beta t ^ 2) ≤ t ^ 2 * varF := by
      rcases le_or_gt 0 (1 - (t ^ 2 / 2) * varF) with hpos | hneg
      · have hsq1 : (1 - (t ^ 2 / 2) * varF) ^ 2 ≤
            (alpha t * Real.cos (t * mu) + beta t * Real.sin (t * mu)) ^ 2 := by
          rw [← hcent_eq]
          exact pow_le_pow_left₀ hpos hcent_ge 2
        have hsq2 : 1 - t ^ 2 * varF ≤ (1 - (t ^ 2 / 2) * varF) ^ 2 := by
          nlinarith [sq_nonneg (t ^ 2 * varF)]
        linarith
      · have hnonneg : 0 ≤ alpha t ^ 2 + beta t ^ 2 := by positivity
        linarith
    have hp0_pos : 0 < phi0 t := phi0_pos t
    have halg : phi0 t * (((alpha t - phi0 t) ^ 2 + beta t ^ 2) +
          (1 / (B : ℝ)) * (1 - (alpha t ^ 2 + beta t ^ 2))) - phi0 t * (1 - phi0 t) ^ 2 =
        phi0 t * (-(1 - 1 / (B : ℝ)) * (1 - (alpha t ^ 2 + beta t ^ 2)) +
          2 * phi0 t * (1 - alpha t)) := by ring
    rw [halg]
    have h2p0 : 0 ≤ 2 * phi0 t * (1 - alpha t) := by
      have : 0 ≤ 1 - alpha t := sub_nonneg.mpr halpha_le1
      positivity
    have hscaled : (1 - 1 / (B : ℝ)) * (1 - (alpha t ^ 2 + beta t ^ 2)) ≤
        (1 - 1 / (B : ℝ)) * (t ^ 2 * varF) :=
      mul_le_mul_of_nonneg_left hnorm2 h1B_nonneg
    have hinner : -((1 - 1 / (B : ℝ)) * (t ^ 2 * varF)) ≤
        -(1 - 1 / (B : ℝ)) * (1 - (alpha t ^ 2 + beta t ^ 2)) + 2 * phi0 t * (1 - alpha t) := by
      linarith
    have hmul := mul_le_mul_of_nonneg_left hinner hp0_pos.le
    linarith [show phi0 t * -((1 - 1 / (B : ℝ)) * (t ^ 2 * varF)) =
      -((1 - 1 / (B : ℝ)) * (t ^ 2 * phi0 t) * varF) by ring]
  let lhs_fun : ℝ → ℝ := fun t ↦
    phi0 t * (((alpha t - phi0 t) ^ 2 + beta t ^ 2) +
      (1 / (B : ℝ)) * (1 - (alpha t ^ 2 + beta t ^ 2)))
  let zero_fun : ℝ → ℝ := fun t ↦ phi0 t * (1 - phi0 t) ^ 2
  let lb_fun : ℝ → ℝ := fun t ↦ (-(varF * (1 - 1 / (B : ℝ)))) * (t ^ 2 * phi0 t)
  have hlhs_cont : Continuous lhs_fun := by unfold lhs_fun phi0; fun_prop
  have hzero_cont : Continuous zero_fun := by unfold zero_fun phi0; fun_prop
  have hlb_cont : Continuous lb_fun := by unfold lb_fun phi0; fun_prop
  have hint_ge : -(varF * cTildeTmaxBatch B tMax) ≤
      (∫ t in (0 : ℝ)..tMax, lhs_fun t) - (∫ t in (0 : ℝ)..tMax, zero_fun t) := by
    rw [← intervalIntegral.integral_sub (hlhs_cont.intervalIntegrable _ _)
      (hzero_cont.intervalIntegrable _ _)]
    have hmono : (∫ t in (0 : ℝ)..tMax, lb_fun t) ≤
        ∫ t in (0 : ℝ)..tMax, (lhs_fun t - zero_fun t) := by
      apply intervalIntegral.integral_mono_on htMax.le (hlb_cont.intervalIntegrable _ _)
        ((hlhs_cont.sub hzero_cont).intervalIntegrable _ _)
      intro t ht
      simp only [Pi.sub_apply, lb_fun, lhs_fun, zero_fun]
      linarith [h_ptwise t ht]
    have hlb_val : (∫ t in (0 : ℝ)..tMax, lb_fun t) = -(varF * cTildeTmaxBatch B tMax) := by
      unfold lb_fun cTildeTmaxBatch cTildeTmax
      rw [intervalIntegral.integral_const_mul]
      ring
    linarith
  rw [jSigRegBatch_const_eq_jSigReg 0 hp_mass, jSigReg_zero hp_mass]
  unfold jSigRegBatch
  change ((1 - lam) * sigAug ^ 2 * cPoincare - 4 * lam * cTildeTmaxBatch B tMax) / 2 * varF ≤
    ((1 - lam) / 2) * sigAug ^ 2 * (∫ x, p x * df x ^ 2) +
      2 * lam * (∫ t in (0 : ℝ)..tMax, lhs_fun t) -
      2 * lam * (∫ t in (0 : ℝ)..tMax, zero_fun t)
  have hdir_ge : ((1 - lam) / 2) * sigAug ^ 2 * (cPoincare * varF) ≤
      ((1 - lam) / 2) * sigAug ^ 2 * (∫ x, p x * df x ^ 2) :=
    mul_le_mul_of_nonneg_left hpoincare (by positivity)
  have hsig_ge : 2 * lam * -(varF * cTildeTmaxBatch B tMax) ≤
      2 * lam * ((∫ t in (0 : ℝ)..tMax, lhs_fun t) - (∫ t in (0 : ℝ)..tMax, zero_fun t)) :=
    mul_le_mul_of_nonneg_left hint_ge (by positivity)
  linarith

/-- **Derivative-linked form of `prop1_part3_collapse_above_window_batch` (`deriv f`).**
States finite-batch global collapse directly on `jSigRegBatch ... p f (deriv f)`. -/
theorem prop1_part3_collapse_above_window_batch_of_hasDerivAt
    {B : ℕ} (hB : 1 ≤ B)
    {lam sigAug tMax cPoincare : ℝ}
    (hlam0 : 0 < lam) (hlam1 : lam < 1) (hsig : 0 < sigAug) (htMax : 0 < tMax)
    (hcP : 0 < cPoincare)
    {p f : ℝ → ℝ}
    (hf_diff : Differentiable ℝ f)
    (hp_nonneg : ∀ x, 0 ≤ p x)
    (hp_int : Integrable p volume)
    (hp_mass : ∫ x, p x = 1)
    (hvar_int : Integrable (fun x ↦ p x * (f x - ∫ u, p u * f u) ^ 2) volume)
    (hvar_pos : 0 < ∫ x, p x * (f x - ∫ u, p u * f u) ^ 2)
    (hpoincare : cPoincare * (∫ x, p x * (f x - ∫ u, p u * f u) ^ 2) ≤ ∫ x, p x * (deriv f x) ^ 2)
    (hcollapse : ((1 - lam) * sigAug ^ 2) / lam > 4 * cTildeTmaxBatch B tMax / cPoincare) :
    let varF := ∫ x, p x * (f x - ∫ u, p u * f u) ^ 2
    ((1 - lam) * sigAug ^ 2 * cPoincare - 4 * lam * cTildeTmaxBatch B tMax) / 2 * varF ≤
      jSigRegBatch B lam sigAug tMax p f (deriv f) -
        jSigRegBatch B lam sigAug tMax p (fun _ ↦ 0) (deriv (fun _ : ℝ ↦ (0 : ℝ))) ∧
    0 < ((1 - lam) * sigAug ^ 2 * cPoincare - 4 * lam * cTildeTmaxBatch B tMax) / 2 * varF := by
  have hd_zero : deriv (fun _ : ℝ ↦ (0 : ℝ)) = fun _ ↦ 0 :=
    funext fun x ↦ (hasDerivAt_const x (0 : ℝ)).deriv
  rw [hd_zero]
  exact prop1_part3_collapse_above_window_batch hB hlam0 hlam1 hsig htMax hcP
    hp_nonneg hp_int hp_mass hf_diff.continuous.aestronglyMeasurable hvar_int hvar_pos hpoincare hcollapse

/-- **Unconditional `B = 1` Global Collapse (Proposition 1, Part 3):**
At `B = 1`, `C_{t_max}^{(1)} < 0` and `C̃_{t_max}^{(1)} = 0`, so `f* ≡ 0` strictly beats every
nonconstant `f ∈ H¹(p)` (`Var_p(f) > 0`) for *every* `λ ∈ (0, 1)` and `σ_aug > 0`.
The formal statement retains the same independent `df` candidate convention as
`prop1_part3_collapse_above_window_batch`. -/
theorem prop1_part3_b1_global_collapse
    {lam sigAug tMax cPoincare : ℝ}
    (hlam0 : 0 < lam) (hlam1 : lam < 1) (hsig : 0 < sigAug) (htMax : 0 < tMax)
    (hcP : 0 < cPoincare)
    {p f df : ℝ → ℝ}
    (hp_nonneg : ∀ x, 0 ≤ p x)
    (hp_int : Integrable p volume)
    (hp_mass : ∫ x, p x = 1)
    (hf_meas : AEStronglyMeasurable f volume)
    (hvar_int : Integrable (fun x ↦ p x * (f x - ∫ u, p u * f u) ^ 2) volume)
    (hvar_pos : 0 < ∫ x, p x * (f x - ∫ u, p u * f u) ^ 2)
    (hpoincare : cPoincare * (∫ x, p x * (f x - ∫ u, p u * f u) ^ 2) ≤ ∫ x, p x * df x ^ 2) :
    cTildeTmaxBatch 1 tMax = 0 ∧
    cTmaxBatch 1 tMax < 0 ∧
    jSigRegBatch 1 lam sigAug tMax p (fun _ ↦ 0) (fun _ ↦ 0) <
      jSigRegBatch 1 lam sigAug tMax p f df := by
  have hcTilde1 : cTildeTmaxBatch 1 tMax = 0 := by
    unfold cTildeTmaxBatch
    simp
  have hcTmax1 : cTmaxBatch 1 tMax < 0 := by
    unfold cTmaxBatch cTmax cTildeTmax
    simp only [Nat.cast_one, div_one, one_mul]
    rw [← intervalIntegral.integral_sub
      ((Continuous.intervalIntegrable (by unfold phi0; fun_prop)) _ _)
      ((Continuous.intervalIntegrable (by unfold phi0; fun_prop)) _ _)]
    have hfun : (fun t ↦ t ^ 2 * phi0 t * (1 - phi0 t) - t ^ 2 * phi0 t) =
        fun t ↦ -(t ^ 2 * (phi0 t) ^ 2) := by
      ext t; ring
    rw [hfun, intervalIntegral.integral_neg, neg_lt_zero,
      intervalIntegral.integral_of_le htMax.le]
    refine (setIntegral_pos_iff_support_of_nonneg_ae
      (Filter.Eventually.of_forall fun t ↦ by positivity)
      ((Continuous.integrableOn_Ioc (by unfold phi0; fun_prop)))).mpr ?_
    have hsub : Ioo (tMax / 2) tMax ⊆
        Function.support (fun t ↦ t ^ 2 * (phi0 t) ^ 2) ∩ Ioc 0 tMax := by
      intro t ht
      refine ⟨?_, ⟨by linarith [ht.1], ht.2.le⟩⟩
      rw [Function.mem_support]
      have ht_pos : 0 < t := by linarith [ht.1]
      have hp0_pos : 0 < phi0 t := phi0_pos t
      positivity
    have hvol : (0 : ENNReal) < volume (Ioo (tMax / 2) tMax) := by
      rw [Real.volume_Ioo]
      exact ENNReal.ofReal_pos.mpr (by linarith)
    exact hvol.trans_le (measure_mono hsub)
  have h1lam : 0 < 1 - lam := sub_pos.mpr hlam1
  have hcol : ((1 - lam) * sigAug ^ 2) / lam > 4 * cTildeTmaxBatch 1 tMax / cPoincare := by
    rw [hcTilde1, mul_zero, zero_div]
    positivity
  have hmain := prop1_part3_collapse_above_window_batch (le_rfl : 1 ≤ 1)
    hlam0 hlam1 hsig htMax hcP hp_nonneg hp_int hp_mass hf_meas hvar_int hvar_pos hpoincare hcol
  exact ⟨hcTilde1, hcTmax1, by linarith [hmain.1, hmain.2]⟩

/-- **Derivative-linked form of `prop1_part3_b1_global_collapse` (`deriv f`).**
Certifies unconditional `B = 1` global collapse directly on `jSigRegBatch 1 ... p f (deriv f)`. -/
theorem prop1_part3_b1_global_collapse_of_hasDerivAt
    {lam sigAug tMax cPoincare : ℝ}
    (hlam0 : 0 < lam) (hlam1 : lam < 1) (hsig : 0 < sigAug) (htMax : 0 < tMax)
    (hcP : 0 < cPoincare)
    {p f : ℝ → ℝ}
    (hf_diff : Differentiable ℝ f)
    (hp_nonneg : ∀ x, 0 ≤ p x)
    (hp_int : Integrable p volume)
    (hp_mass : ∫ x, p x = 1)
    (hvar_int : Integrable (fun x ↦ p x * (f x - ∫ u, p u * f u) ^ 2) volume)
    (hvar_pos : 0 < ∫ x, p x * (f x - ∫ u, p u * f u) ^ 2)
    (hpoincare : cPoincare * (∫ x, p x * (f x - ∫ u, p u * f u) ^ 2) ≤ ∫ x, p x * (deriv f x) ^ 2) :
    cTildeTmaxBatch 1 tMax = 0 ∧
    cTmaxBatch 1 tMax < 0 ∧
    jSigRegBatch 1 lam sigAug tMax p (fun _ ↦ 0) (deriv (fun _ : ℝ ↦ (0 : ℝ))) <
      jSigRegBatch 1 lam sigAug tMax p f (deriv f) := by
  have hd_zero : deriv (fun _ : ℝ ↦ (0 : ℝ)) = fun _ ↦ 0 :=
    funext fun x ↦ (hasDerivAt_const x (0 : ℝ)).deriv
  rw [hd_zero]
  exact prop1_part3_b1_global_collapse hlam0 hlam1 hsig htMax hcP
    hp_nonneg hp_int hp_mass hf_diff.continuous.aestronglyMeasurable hvar_int hvar_pos hpoincare

/-! ## 1D Discrete `M`-Knot Nyquist Translation Periodicity -/

/-- Discrete `M`-knot trapezoidal Epps–Pulley penalty on `t_j = j Δt` (`j ∈ Fin M`). -/
noncomputable def discreteSigReg (M B : ℕ) (dt : ℝ) (w : Fin M → ℝ) (p f : ℝ → ℝ) : ℝ :=
  ∑ j : Fin M, w j *
    ((((∫ x, p x * Real.cos (((j : ℕ) : ℝ) * dt * f x)) - phi0 (((j : ℕ) : ℝ) * dt)) ^ 2 +
      (∫ x, p x * Real.sin (((j : ℕ) : ℝ) * dt * f x)) ^ 2) +
      (1 / (B : ℝ)) * (1 - ((∫ x, p x * Real.cos (((j : ℕ) : ℝ) * dt * f x)) ^ 2 +
        (∫ x, p x * Real.sin (((j : ℕ) : ℝ) * dt * f x)) ^ 2)))

/-- **Discrete `M`-Knot `(2π / Δt)ℤ` Translation Invariance & Mean Gauge-Fixing (Section 3.4 &
Appendix A):**
For any positive knot spacing `Δt > 0` with Nyquist alias period `L = 2π / Δt`, shifting
`f ↦ f + k L` (`k ∈ ℤ`) leaves every knot phase `t_j (f(x) + k L) = t_j f(x) + 2π j k`
(`j ∈ Fin M`) and discrete `L_SIGReg` identically unchanged, and choosing `k = -⌊μ / L⌋` places
the shifted `p`-mean `∫ p (f + k L) = μ + k L` inside `[0, L)`. -/
theorem discrete_sigreg_nyquist_shift_periodic
    {M B : ℕ} {dt : ℝ} (hdt : 0 < dt) (w : Fin M → ℝ)
    {p f : ℝ → ℝ} (hp_mass : ∫ x, p x = 1)
    (hpf_int : Integrable (fun x ↦ p x * f x) volume)
    (hp_int : Integrable p volume) :
    let L := 2 * Real.pi / dt
    (∀ k : ℤ, discreteSigReg M B dt w p (fun x ↦ f x + (k : ℝ) * L) =
      discreteSigReg M B dt w p f) ∧
    ∃ k : ℤ,
      0 ≤ (∫ x, p x * (f x + (k : ℝ) * L)) ∧
      (∫ x, p x * (f x + (k : ℝ) * L)) < L := by
  intro L
  set mu := ∫ x, p x * f x
  have hdt_ne : dt ≠ 0 := hdt.ne'
  have hL_pos : 0 < L := by unfold L; positivity
  refine ⟨?_, ?_⟩
  · intro k
    unfold discreteSigReg
    refine Finset.sum_congr rfl fun j _ ↦ ?_
    have harg : ∀ x, ((j : ℕ) : ℝ) * dt * (f x + (k : ℝ) * L) =
        ((j : ℕ) : ℝ) * dt * f x + (((j : ℕ) : ℤ) * k : ℤ) * (2 * Real.pi) := by
      intro x
      unfold L
      push_cast
      field_simp [hdt_ne]
    have hcos_eq : (fun x ↦ p x * Real.cos (((j : ℕ) : ℝ) * dt * (f x + (k : ℝ) * L))) =
        fun x ↦ p x * Real.cos (((j : ℕ) : ℝ) * dt * f x) := by
      ext x
      rw [harg x, Real.cos_add_int_mul_two_pi]
    have hsin_eq : (fun x ↦ p x * Real.sin (((j : ℕ) : ℝ) * dt * (f x + (k : ℝ) * L))) =
        fun x ↦ p x * Real.sin (((j : ℕ) : ℝ) * dt * f x) := by
      ext x
      rw [harg x, Real.sin_add_int_mul_two_pi]
    rw [hcos_eq, hsin_eq]
  · refine ⟨-⌊mu / L⌋, ?_⟩
    have hshift_mean : (∫ x, p x * (f x + ((-⌊mu / L⌋ : ℤ) : ℝ) * L)) =
        mu - (⌊mu / L⌋ : ℝ) * L := by
      have hfun : (fun x ↦ p x * (f x + ((-⌊mu / L⌋ : ℤ) : ℝ) * L)) =
          fun x ↦ p x * f x + (((-⌊mu / L⌋ : ℤ) : ℝ) * L) * p x := by
        ext x; ring
      rw [hfun, integral_add hpf_int (hp_int.const_mul _), integral_const_mul, hp_mass]
      push_cast
      ring
    rw [hshift_mean]
    have hfl_le : (⌊mu / L⌋ : ℝ) ≤ mu / L := Int.floor_le (mu / L)
    have hfl_lt : mu / L < (⌊mu / L⌋ : ℝ) + 1 := Int.lt_floor_add_one (mu / L)
    have hm1 := mul_le_mul_of_nonneg_right hfl_le hL_pos.le
    have hm2 := mul_lt_mul_of_pos_right hfl_lt hL_pos
    have hdivL : (mu / L) * L = mu := div_mul_cancel₀ mu hL_pos.ne'
    constructor <;> linarith

end JepaScoreProofs
