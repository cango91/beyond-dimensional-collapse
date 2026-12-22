module

public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.MeasureTheory.Integral.DominatedConvergence
public import Mathlib.MeasureTheory.Integral.IntegralEqImproper
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-!
# Proposition 2: KL Barrier in Inter-Mode Valleys vs. Far Tails

Formalization of Proposition 2 (`prop:kl`) from Section 2.1 and Appendix A of
*Beyond Full Rank: Jacobian Volume Inversion in Gaussianized JEPAs*,
covering Eq. (6), clean-anchor `M̃_η` bounds, items (i)–(iii), uniqueness under finite
variance, the exact Gaussian stationary solution, and the super-Gaussian tail slope limit.
-/

@[expose] public section

open MeasureTheory Set Filter Topology
open scoped Real

namespace JepaScoreProofs

/-! ## General Stationary Point Formula (Eq. 6) -/

/-- Pointwise KL-vs-quadratic moment bound (Donsker–Varadhan step in Appendix A):
for `u > 0` and standard normal density `φ(z) = (2π)^{-1/2} e^{-z²/2}`, let
`φ_{√2}(z) = (4π)^{-1/2} e^{-z²/4}`. Using `log t ≤ t - 1`, we have
`(1/4) z² u ≤ u log(u / φ(z)) + (1/2) (log 2) u + (φ_{√2}(z) - u)`,
which integrates over probability densities `∫ q_Z = ∫ φ_{√2} = 1` to
`(1/4) E[Z²] ≤ KL(q_Z ‖ N(0,1)) + (1/2) log 2`. -/
theorem kl_quadratic_tail_pointwise {u z : ℝ} (hu : 0 < u) :
    let phiStd := (Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-(z ^ 2) / 2)
    let phiWide := (Real.sqrt (4 * Real.pi))⁻¹ * Real.exp (-(z ^ 2) / 4)
    (1 / 4 : ℝ) * z ^ 2 * u ≤
      u * Real.log (u / phiStd) + (1 / 2 : ℝ) * Real.log 2 * u + (phiWide - u) := by
  intro phiStd phiWide
  have hpi : 0 < Real.pi := Real.pi_pos
  have hphiStd_pos : 0 < phiStd := by unfold phiStd; positivity
  have hphiWide_pos : 0 < phiWide := by unfold phiWide; positivity
  -- Apply `Real.log_le_sub_one_of_pos` to `phiWide / u > 0`.
  have hlog : Real.log (phiWide / u) ≤ phiWide / u - 1 :=
    Real.log_le_sub_one_of_pos (div_pos hphiWide_pos hu)
  have hmul : u * Real.log (phiWide / u) ≤ phiWide - u := by
    have hm := mul_le_mul_of_nonneg_left hlog hu.le
    have hne : u ≠ 0 := hu.ne'
    have hrhs : u * (phiWide / u - 1) = phiWide - u := by field_simp
    linarith
  -- Relate `log(phiWide / u)` to `-log(u / phiStd) - (1/2) log 2 + (1/4) z²`.
  have hratio : phiWide / u =
      (u / phiStd)⁻¹ * (Real.sqrt 2)⁻¹ * Real.exp (z ^ 2 / 4) := by
    unfold phiStd phiWide
    have h4pi : (4 : ℝ) * Real.pi = 2 * (2 * Real.pi) := by ring
    rw [h4pi, Real.sqrt_mul zero_le_two]
    have hexp : Real.exp (-(z ^ 2) / 4) = Real.exp (-(z ^ 2) / 2) * Real.exp (z ^ 2 / 4) := by
      rw [← Real.exp_add]
      congr 1
      ring
    rw [hexp]
    have hu_ne : u ≠ 0 := hu.ne'
    have hs2_ne : Real.sqrt 2 ≠ 0 := (Real.sqrt_pos.mpr zero_lt_two).ne'
    have hs2pi_ne : Real.sqrt (2 * Real.pi) ≠ 0 := (Real.sqrt_pos.mpr (by positivity)).ne'
    have hexp_ne : Real.exp (-(z ^ 2) / 2) ≠ 0 := (Real.exp_pos _).ne'
    field_simp
  have hlog_eq : Real.log (phiWide / u) =
      -Real.log (u / phiStd) - (1 / 2 : ℝ) * Real.log 2 + z ^ 2 / 4 := by
    rw [hratio]
    have h1_ne : (u / phiStd)⁻¹ ≠ 0 := inv_ne_zero (div_pos hu hphiStd_pos).ne'
    have h2_ne : (Real.sqrt 2)⁻¹ ≠ 0 := inv_ne_zero (Real.sqrt_pos.mpr zero_lt_two).ne'
    have h3_ne : Real.exp (z ^ 2 / 4) ≠ 0 := (Real.exp_pos _).ne'
    rw [Real.log_mul (mul_ne_zero h1_ne h2_ne) h3_ne, Real.log_mul h1_ne h2_ne,
      Real.log_inv, Real.log_inv, Real.log_sqrt zero_le_two, Real.log_exp]
    ring
  rw [hlog_eq] at hmul
  linarith

/-- Strict monotonicity of `f` when `HasDerivAt f (df x) x` with `df x > 0` everywhere. -/
lemma strictMono_of_hasDerivAt_pos {f df : ℝ → ℝ}
    (hf : ∀ x, HasDerivAt f (df x) x) (hdf : ∀ x, 0 < df x) : StrictMono f := by
  intro a b hab
  have hcont : ContinuousOn f (Icc a b) :=
    (continuous_iff_continuousAt.mpr fun x ↦ (hf x).continuousAt).continuousOn
  obtain ⟨c, _, hc_eq⟩ := exists_hasDerivAt_eq_slope f df hab hcont (fun x _ ↦ hf x)
  have hpos : 0 < (f b - f a) / (b - a) := hc_eq ▸ hdf c
  have hba : 0 < b - a := sub_pos.mpr hab
  have hsub : 0 < f b - f a := (div_pos_iff_of_pos_right hba).mp hpos
  linarith

/-- **Proposition 2 (General stationary slope formula, Eq. 6).**
Every smooth strictly increasing stationary point `f_KL*` (`f' > 0`) obeying the boundary
condition `lim_{|x| → ∞} (η p(x) f'(x) - q(x) / f'(x)) = 0` has zero `q`-mean (`∫ q f = 0`),
strictly positive accumulated mass `M_q(x) = -∫_{-∞}^x q f = ∫_x^∞ q f > 0` everywhere, and
unique positive quadratic root `f'(x) = 2 q(x) / (M_q(x) + √(M_q(x)² + 4 η p(x) q(x)))`. -/
theorem prop2_kl_slope_general
    {eta : ℝ} (heta : 0 < eta)
    {p q f df : ℝ → ℝ}
    (hp_pos : ∀ x, 0 < p x)
    (hq_pos : ∀ x, 0 < q x)
    (hf_deriv : ∀ x, HasDerivAt f (df x) x)
    (hdf_pos : ∀ x, 0 < df x)
    (hqf_int : Integrable (fun u ↦ q u * f u) volume)
    (hode : ∀ x, HasDerivAt (fun y ↦ eta * p y * df y - q y / df y) (q x * f x) x)
    (hlim_bot : Tendsto (fun y ↦ eta * p y * df y - q y / df y) atBot (𝓝 0))
    (hlim_top : Tendsto (fun y ↦ eta * p y * df y - q y / df y) atTop (𝓝 0))
    (x : ℝ) :
    let Mq := -∫ u in Iic x, q u * f u
    (∫ u, q u * f u = 0) ∧
    (Mq = ∫ u in Ioi x, q u * f u) ∧
    0 < Mq ∧
    df x = (2 * q x) / (Mq + Real.sqrt (Mq ^ 2 + 4 * eta * p x * q x)) := by
  intro Mq
  -- Zero `q`-mean by FTC over `ℝ`.
  have hmean : ∫ u, q u * f u = 0 := by
    have h := integral_of_hasDerivAt_of_tendsto hode hqf_int hlim_bot hlim_top
    simpa using h
  -- Dual integral formulas on `(-∞, x]` and `(x, ∞)`.
  have h_iic : ∫ u in Iic x, q u * f u = (eta * p x * df x - q x / df x) - 0 :=
    integral_Iic_of_hasDerivAt_of_tendsto' (a := x) (fun y _ ↦ hode y) hqf_int.integrableOn hlim_bot
  have h_ioi : ∫ u in Ioi x, q u * f u = 0 - (eta * p x * df x - q x / df x) :=
    integral_Ioi_of_hasDerivAt_of_tendsto' (a := x) (fun y _ ↦ hode y) hqf_int.integrableOn hlim_top
  have hMq_ioi : Mq = ∫ u in Ioi x, q u * f u := by
    unfold Mq
    linarith
  have hflux_eq : eta * p x * df x - q x / df x = -Mq := by
    unfold Mq
    linarith
  -- Strict positivity `0 < Mq` for all `x ∈ ℝ` from `StrictMono f`.
  have hmono : StrictMono f := strictMono_of_hasDerivAt_pos hf_deriv hdf_pos
  have hMq_pos : 0 < Mq := by
    rcases le_or_gt (f x) 0 with hfx_nonpos | hfx_pos
    · -- On `Iio x`, `u < x ⇒ f u < f x ≤ 0 ⇒ q u * (-f u) > 0`.
      have hMq_iio : Mq = ∫ u in Iio x, q u * (-f u) := by
        unfold Mq
        rw [integral_Iic_eq_integral_Iio]
        have hneg : (fun u ↦ q u * (-f u)) = fun u ↦ -(q u * f u) := by ext u; ring
        rw [hneg, integral_neg]
      rw [hMq_iio]
      have hneg_int : IntegrableOn (fun u ↦ q u * (-f u)) (Iio x) volume := by
        have : (fun u ↦ q u * (-f u)) = fun u ↦ -(q u * f u) := by ext u; ring
        rw [this]
        exact hqf_int.neg.integrableOn
      refine (setIntegral_pos_iff_support_of_nonneg_ae ?_ hneg_int).mpr ?_
      · refine (ae_restrict_mem measurableSet_Iio).mono (fun u hu ↦ ?_)
        have hfu : f u < 0 := (hmono hu).trans_le hfx_nonpos
        exact mul_nonneg (hq_pos u).le (neg_nonneg.mpr hfu.le)
      · have hsupp_eq : Function.support (fun u ↦ q u * (-f u)) ∩ Iio x = Iio x := by
          ext u
          simp only [mem_inter_iff, Function.mem_support, and_iff_right_iff_imp]
          intro hu
          have hfu : f u < 0 := (hmono hu).trans_le hfx_nonpos
          exact mul_ne_zero (hq_pos u).ne' (neg_ne_zero.mpr hfu.ne)
        rw [hsupp_eq, Real.volume_Iio]
        exact ENNReal.zero_lt_top
    · -- On `Ioi x`, `u > x ⇒ f u > f x > 0 ⇒ q u * f u > 0`.
      rw [hMq_ioi]
      refine (setIntegral_pos_iff_support_of_nonneg_ae ?_ hqf_int.integrableOn).mpr ?_
      · refine (ae_restrict_mem measurableSet_Ioi).mono (fun u hu ↦ ?_)
        have hfu : 0 < f u := hfx_pos.trans (hmono hu)
        exact mul_nonneg (hq_pos u).le hfu.le
      · have hsupp_eq : Function.support (fun u ↦ q u * f u) ∩ Ioi x = Ioi x := by
          ext u
          simp only [mem_inter_iff, Function.mem_support, and_iff_right_iff_imp]
          intro hu
          have hfu : 0 < f u := hfx_pos.trans (hmono hu)
          exact mul_ne_zero (hq_pos u).ne' hfu.ne'
        rw [hsupp_eq, Real.volume_Ioi]
        exact ENNReal.zero_lt_top
  -- Solve `η p (df x)² + Mq (df x) - q = 0` for `df x > 0` and rationalize into Eq. (6).
  have hdf_x : 0 < df x := hdf_pos x
  have hp_x : 0 < p x := hp_pos x
  have hq_x : 0 < q x := hq_pos x
  have hquad : eta * p x * (df x) ^ 2 + Mq * df x - q x = 0 := by
    have hdf_ne : df x ≠ 0 := hdf_x.ne'
    have hm := congrArg (fun z ↦ z * df x) hflux_eq
    have hlhs : (eta * p x * df x - q x / df x) * df x = eta * p x * (df x) ^ 2 - q x := by
      field_simp [hdf_ne]
    linarith
  have hdisc_pos : 0 < Mq ^ 2 + 4 * eta * p x * q x := by positivity
  have hsqrt_pos : 0 < Real.sqrt (Mq ^ 2 + 4 * eta * p x * q x) := Real.sqrt_pos.mpr hdisc_pos
  have hden_pos : 0 < Mq + Real.sqrt (Mq ^ 2 + 4 * eta * p x * q x) := add_pos hMq_pos hsqrt_pos
  have hroot : df x = (2 * q x) / (Mq + Real.sqrt (Mq ^ 2 + 4 * eta * p x * q x)) := by
    -- Complete the square: `(2 η p df + Mq)² = Mq² + 4 η p q`.
    have hsq_eq : (2 * eta * p x * df x + Mq) ^ 2 = Mq ^ 2 + 4 * eta * p x * q x := by
      linear_combination 4 * eta * p x * hquad
    have hlhs_pos : 0 < 2 * eta * p x * df x + Mq := by positivity
    have hlin : 2 * eta * p x * df x + Mq = Real.sqrt (Mq ^ 2 + 4 * eta * p x * q x) := by
      rw [← hsq_eq, Real.sqrt_sq hlhs_pos.le]
    -- Multiply Eq. (6)'s denominator by `(√(...) - Mq)`:
    have hconj : (Mq + Real.sqrt (Mq ^ 2 + 4 * eta * p x * q x)) *
        (Real.sqrt (Mq ^ 2 + 4 * eta * p x * q x) - Mq) = 4 * eta * p x * q x := by
      have hsq_sqrt : (Real.sqrt (Mq ^ 2 + 4 * eta * p x * q x)) ^ 2 =
          Mq ^ 2 + 4 * eta * p x * q x := Real.sq_sqrt hdisc_pos.le
      linear_combination hsq_sqrt
    rw [eq_div_iff hden_pos.ne']
    have hdf_expr : 2 * eta * p x * df x = Real.sqrt (Mq ^ 2 + 4 * eta * p x * q x) - Mq := by
      linarith
    have hprod : (2 * eta * p x) * (df x * (Mq + Real.sqrt (Mq ^ 2 + 4 * eta * p x * q x))) =
        (2 * eta * p x) * (2 * q x) := by
      calc
        (2 * eta * p x) * (df x * (Mq + Real.sqrt (Mq ^ 2 + 4 * eta * p x * q x)))
          = (Mq + Real.sqrt (Mq ^ 2 + 4 * eta * p x * q x)) * (2 * eta * p x * df x) := by ring
        _ = (Mq + Real.sqrt (Mq ^ 2 + 4 * eta * p x * q x)) *
            (Real.sqrt (Mq ^ 2 + 4 * eta * p x * q x) - Mq) := by rw [hdf_expr]
        _ = 4 * eta * p x * q x := hconj
        _ = (2 * eta * p x) * (2 * q x) := by ring
    exact mul_left_cancel₀ (by positivity : (2 * eta * p x) ≠ 0) hprod
  exact ⟨hmean, hMq_ioi, hMq_pos, hroot⟩

/-! ## Clean-Anchor (`q = p`) Ceiling, `1`-Lipschitz `g_η`, and `M̃_η` Bounds -/

/-- **Proposition 2 (Clean-anchor slope ceiling `< 1 / √η` and `0 < M̃_η(x) ≤ E_p[|X|]`).**
At `q = p`, writing `g_η = √η f_KL*` and `M̃_η(x) = -∫_{-∞}^x p g_η = √η M_p(x)` gives
`f_KL*'(x) < 1 / √η`, `|g_η(x) - g_η(y)| ≤ |x - y|`, `|g_η(x)| ≤ |x| + E_p[|X|]`, and
`0 < M̃_η(x) ≤ (1/2) E_p[|g_η|] ≤ E_p[|X|]`. -/
theorem prop2_clean_anchor_bounds
    {eta : ℝ} (heta : 0 < eta)
    {p f df : ℝ → ℝ}
    (hp_pos : ∀ x, 0 < p x)
    (hp_int : Integrable p volume)
    (hp_mass : ∫ u, p u = 1)
    (hmom1_int : Integrable (fun u ↦ p u * |u|) volume)
    (hf_deriv : ∀ x, HasDerivAt f (df x) x)
    (hdf_pos : ∀ x, 0 < df x)
    (hpf_int : Integrable (fun u ↦ p u * f u) volume)
    (hmean : ∫ u, p u * f u = 0)
    (hMq_ioi : ∀ x, -∫ u in Iic x, p u * f u = ∫ u in Ioi x, p u * f u)
    (hMq_pos : ∀ x, 0 < -∫ u in Iic x, p u * f u)
    (hslope : ∀ x,
      let Mp := -∫ u in Iic x, p u * f u
      df x = (2 * p x) / (Mp + Real.sqrt (Mp ^ 2 + 4 * eta * p x ^ 2))) :
    let gEta := fun u ↦ Real.sqrt eta * f u
    let mTilde := fun x ↦ -∫ u in Iic x, p u * gEta u
    let mom1 := ∫ u, p u * |u|
    (∀ x, df x < 1 / Real.sqrt eta) ∧
    (∀ x y, |gEta x - gEta y| ≤ |x - y|) ∧
    (∀ x, |gEta x| ≤ |x| + mom1) ∧
    (∀ x, 0 < mTilde x ∧ mTilde x ≤ (1 / 2 : ℝ) * (∫ u, p u * |gEta u|) ∧
      (1 / 2 : ℝ) * (∫ u, p u * |gEta u|) ≤ mom1) := by
  intro gEta mTilde mom1
  have hsqrt_eta : 0 < Real.sqrt eta := Real.sqrt_pos.mpr heta
  -- 1. Uniform ceiling `df x < 1 / √η`.
  have hdf_lt : ∀ x, df x < 1 / Real.sqrt eta := by
    intro x
    set Mp := -∫ u in Iic x, p u * f u
    have hMp_pos : 0 < Mp := hMq_pos x
    have hp_x : 0 < p x := hp_pos x
    have hsq_gt : (2 * Real.sqrt eta * p x) ^ 2 < Mp ^ 2 + 4 * eta * p x ^ 2 := by
      have hsq_eta : (Real.sqrt eta) ^ 2 = eta := Real.sq_sqrt heta.le
      have : (2 * Real.sqrt eta * p x) ^ 2 = 4 * eta * p x ^ 2 := by
        linear_combination 4 * p x ^ 2 * hsq_eta
      linarith [sq_pos_of_pos hMp_pos]
    have hsqrt_gt : 2 * Real.sqrt eta * p x < Real.sqrt (Mp ^ 2 + 4 * eta * p x ^ 2) := by
      rw [← Real.sqrt_sq (by positivity : 0 ≤ 2 * Real.sqrt eta * p x)]
      exact Real.sqrt_lt_sqrt (by positivity) hsq_gt
    have hden_gt : 2 * Real.sqrt eta * p x < Mp + Real.sqrt (Mp ^ 2 + 4 * eta * p x ^ 2) := by
      linarith
    have hformula : df x = (2 * p x) / (Mp + Real.sqrt (Mp ^ 2 + 4 * eta * p x ^ 2)) := by
      simpa [Mp] using hslope x
    rw [hformula, div_lt_div_iff₀ (by positivity) hsqrt_eta]
    nlinarith
  -- 2. `g_η = √η f` has derivative `0 < g_η' < 1`, hence is `1`-Lipschitz.
  have hg_deriv : ∀ x, HasDerivAt gEta (Real.sqrt eta * df x) x :=
    fun x ↦ (hf_deriv x).const_mul (Real.sqrt eta)
  have hdg_lt1 : ∀ x, |Real.sqrt eta * df x| ≤ 1 := by
    intro x
    rw [abs_of_pos (mul_pos hsqrt_eta (hdf_pos x))]
    have hlt := mul_lt_mul_of_pos_left (hdf_lt x) hsqrt_eta
    have hrhs : Real.sqrt eta * (1 / Real.sqrt eta) = 1 := by field_simp [hsqrt_eta.ne']
    linarith
  have hg_lip : ∀ x y, |gEta x - gEta y| ≤ |x - y| := by
    intro x y
    wlog hxy : y ≤ x generalizing x y
    · rw [abs_sub_comm, abs_sub_comm x y]
      exact this y x (le_of_not_ge hxy)
    rcases hxy.eq_or_lt with rfl | hlt
    · simp
    · have hcont : ContinuousOn gEta (Icc y x) :=
        (continuous_iff_continuousAt.mpr fun z ↦ (hg_deriv z).continuousAt).continuousOn
      obtain ⟨c, _, hc_eq⟩ := exists_hasDerivAt_eq_slope gEta _ hlt hcont (fun z _ ↦ hg_deriv z)
      have hxy_pos : 0 < x - y := sub_pos.mpr hlt
      have hbound : |(gEta x - gEta y) / (x - y)| ≤ 1 := hc_eq ▸ hdg_lt1 c
      rw [abs_div, abs_of_pos hxy_pos, div_le_one hxy_pos] at hbound
      rwa [abs_of_pos hxy_pos]
  -- 3. Bound `|gEta 0| ≤ mom1` and `|gEta x| ≤ |x| + mom1`.
  have hpg_int : Integrable (fun u ↦ p u * gEta u) volume := by
    have : (fun u ↦ p u * gEta u) = fun u ↦ Real.sqrt eta * (p u * f u) := by
      ext u; unfold gEta; ring
    rw [this]
    exact hpf_int.const_mul _
  have hpg_mean : ∫ u, p u * gEta u = 0 := by
    have : (fun u ↦ p u * gEta u) = fun u ↦ Real.sqrt eta * (p u * f u) := by
      ext u; unfold gEta; ring
    rw [this, integral_const_mul, hmean, mul_zero]
  have hg0_le : |gEta 0| ≤ mom1 := by
    have h1 : gEta 0 = ∫ u, (p u * gEta 0 - p u * gEta u) := by
      rw [integral_sub (hp_int.mul_const (gEta 0)) hpg_int, integral_mul_const, hp_mass,
        one_mul, hpg_mean, sub_zero]
    rw [h1]
    calc
      |∫ u, (p u * gEta 0 - p u * gEta u)|
        ≤ ∫ u, ‖p u * gEta 0 - p u * gEta u‖ := (Real.norm_eq_abs _) ▸ norm_integral_le_integral_norm _
      _ ≤ ∫ u, p u * |u| := by
          refine integral_mono_ae ((hp_int.mul_const (gEta 0)).sub hpg_int).norm hmom1_int ?_
          filter_upwards with u
          rw [Real.norm_eq_abs, ← mul_sub, abs_mul, abs_of_pos (hp_pos u)]
          have hlip0 := hg_lip 0 u
          rw [zero_sub, abs_neg] at hlip0
          exact mul_le_mul_of_nonneg_left hlip0 (hp_pos u).le
  have hgx_le : ∀ x, |gEta x| ≤ |x| + mom1 := by
    intro x
    have htri : |gEta x| ≤ |gEta x - gEta 0| + |gEta 0| := by
      simpa using abs_add_le (gEta x - gEta 0) (gEta 0)
    have hlipx := hg_lip x 0
    rw [sub_zero] at hlipx
    linarith
  -- 4. Bound `0 < mTilde x ≤ (1/2) E_p[|g_η|] ≤ E_p[|X|]`.
  have hpg_abs_int : Integrable (fun u ↦ p u * |gEta u|) volume := by
    have : (fun u ↦ p u * |gEta u|) = fun u ↦ |p u * gEta u| := by
      ext u; simp only [abs_mul, abs_of_pos (hp_pos u)]
    rw [this]
    exact hpg_int.abs
  have hmTilde_bounds : ∀ x, 0 < mTilde x ∧ mTilde x ≤ (1 / 2 : ℝ) * (∫ u, p u * |gEta u|) ∧
      (1 / 2 : ℝ) * (∫ u, p u * |gEta u|) ≤ mom1 := by
    intro x
    have hm_eq : mTilde x = Real.sqrt eta * (-∫ u in Iic x, p u * f u) := by
      unfold mTilde gEta
      have : (fun u ↦ p u * (Real.sqrt eta * f u)) = fun u ↦ Real.sqrt eta * (p u * f u) := by
        ext u; ring
      rw [this, integral_const_mul]
      ring
    have hm_pos : 0 < mTilde x := by
      rw [hm_eq]
      exact mul_pos hsqrt_eta (hMq_pos x)
    have hm_ioi : mTilde x = ∫ u in Ioi x, p u * gEta u := by
      rw [hm_eq, hMq_ioi x]
      unfold gEta
      have : (fun u ↦ p u * (Real.sqrt eta * f u)) = fun u ↦ Real.sqrt eta * (p u * f u) := by
        ext u; ring
      rw [this, integral_const_mul]
    have h_iic_le : (-∫ u in Iic x, p u * gEta u) ≤ ∫ u in Iic x, p u * |gEta u| := by
      have habs := norm_integral_le_integral_norm (μ := volume.restrict (Iic x))
        (fun u ↦ p u * gEta u)
      rw [Real.norm_eq_abs] at habs
      have h1 : -(∫ u in Iic x, p u * gEta u) ≤ |∫ u in Iic x, p u * gEta u| := neg_le_abs _
      refine h1.trans (habs.trans_eq ?_)
      congr 1; ext u
      rw [Real.norm_eq_abs, abs_mul, abs_of_pos (hp_pos u)]
    have h_ioi_le : (∫ u in Ioi x, p u * gEta u) ≤ ∫ u in Ioi x, p u * |gEta u| := by
      have habs := norm_integral_le_integral_norm (μ := volume.restrict (Ioi x))
        (fun u ↦ p u * gEta u)
      rw [Real.norm_eq_abs] at habs
      refine (le_abs_self _).trans (habs.trans_eq ?_)
      congr 1; ext u
      rw [Real.norm_eq_abs, abs_mul, abs_of_pos (hp_pos u)]
    have hunion_abs : (∫ u in Iic x, p u * |gEta u|) + (∫ u in Ioi x, p u * |gEta u|) =
        ∫ u, p u * |gEta u| := by
      rw [← setIntegral_union (Iic_disjoint_Ioi le_rfl) measurableSet_Ioi
        hpg_abs_int.integrableOn hpg_abs_int.integrableOn, Iic_union_Ioi, setIntegral_univ]
    have hm_le_half : mTilde x ≤ (1 / 2 : ℝ) * (∫ u, p u * |gEta u|) := by
      have h1 : mTilde x ≤ ∫ u in Iic x, p u * |gEta u| := h_iic_le
      have h2 : mTilde x ≤ ∫ u in Ioi x, p u * |gEta u| := hm_ioi ▸ h_ioi_le
      linarith
    have hhalf_le_mom1 : (1 / 2 : ℝ) * (∫ u, p u * |gEta u|) ≤ mom1 := by
      have hdom_int : Integrable (fun u ↦ p u * |u| + mom1 * p u) volume :=
        hmom1_int.add (hp_int.const_mul mom1)
      have hmono : (∫ u, p u * |gEta u|) ≤ ∫ u, (p u * |u| + mom1 * p u) := by
        refine integral_mono_ae hpg_abs_int hdom_int ?_
        filter_upwards with u
        have := mul_le_mul_of_nonneg_left (hgx_le u) (hp_pos u).le
        linarith
      have hdom_val : (∫ u, (p u * |u| + mom1 * p u)) = 2 * mom1 := by
        rw [integral_add hmom1_int (hp_int.const_mul mom1), integral_const_mul, hp_mass, mul_one]
        unfold mom1
        ring
      linarith
    exact ⟨hm_pos, hm_le_half, hhalf_le_mom1⟩
  exact ⟨hdf_lt, hg_lip, hgx_le, hmTilde_bounds⟩

/-! ## Items (i) & (ii): Sharp High-Density/Tail and Deep-Valley Barrier Sandwiches -/

/-- **Proposition 2, Item (i) (High-density / far-tail sandwich around `1 / √η`).**
With `S_η(x) = M̃_η(x) / (2 η p(x)) > 0`, Eq. (6) at `q = p` satisfies
`(1 - S_η(x)) / √η < f_KL*'(x) < (1 - S_η(x) + (1/2) S_η(x)²) / √η`. -/
theorem prop2_item_i_sandwich
    {eta px mTilde : ℝ} (heta : 0 < eta) (hpx : 0 < px) (hm : 0 < mTilde) :
    let Mp := mTilde / Real.sqrt eta
    let df := (2 * px) / (Mp + Real.sqrt (Mp ^ 2 + 4 * eta * px ^ 2))
    let S := mTilde / (2 * eta * px)
    (1 - S) / Real.sqrt eta < df ∧ df < (1 - S + (1 / 2 : ℝ) * S ^ 2) / Real.sqrt eta := by
  intro Mp df S
  have hsqrt_eta : 0 < Real.sqrt eta := Real.sqrt_pos.mpr heta
  have hS_pos : 0 < S := by unfold S; positivity
  -- Show `df = (√(1 + S²) - S) / √η`.
  have hMp_eq_S : Mp = (2 * Real.sqrt eta * px) * S := by
    unfold Mp S
    have hsq_eta : Real.sqrt eta * Real.sqrt eta = eta := Real.mul_self_sqrt heta.le
    have hse_ne : Real.sqrt eta ≠ 0 := hsqrt_eta.ne'
    have heta_ne : eta ≠ 0 := heta.ne'
    have hpx_ne : px ≠ 0 := hpx.ne'
    rw [div_eq_iff hse_ne]
    calc
      mTilde = (2 * eta * px) * (mTilde / (2 * eta * px)) := by field_simp [heta_ne, hpx_ne]
      _ = 2 * (Real.sqrt eta * Real.sqrt eta) * px * (mTilde / (2 * eta * px)) := by rw [hsq_eta]
      _ = 2 * Real.sqrt eta * px * (mTilde / (2 * eta * px)) * Real.sqrt eta := by ring
  have hdf_eq : df = (Real.sqrt (1 + S ^ 2) - S) / Real.sqrt eta := by
    unfold df
    have hsq_eta : (Real.sqrt eta) ^ 2 = eta := Real.sq_sqrt heta.le
    have hinside : Mp ^ 2 + 4 * eta * px ^ 2 = (2 * Real.sqrt eta * px) ^ 2 * (1 + S ^ 2) := by
      rw [hMp_eq_S]
      linear_combination -4 * px ^ 2 * hsq_eta
    rw [hinside, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (by positivity), hMp_eq_S]
    have hconj : (S + Real.sqrt (1 + S ^ 2)) * (Real.sqrt (1 + S ^ 2) - S) = 1 := by
      have hsq_s : (Real.sqrt (1 + S ^ 2)) ^ 2 = 1 + S ^ 2 := Real.sq_sqrt (by positivity)
      linear_combination hsq_s
    have hden_pos : 0 < 2 * Real.sqrt eta * px * S +
        2 * Real.sqrt eta * px * Real.sqrt (1 + S ^ 2) := by positivity
    rw [div_eq_div_iff hden_pos.ne' hsqrt_eta.ne']
    calc
      2 * px * Real.sqrt eta = (2 * px * Real.sqrt eta) * 1 := (mul_one _).symm
      _ = (2 * px * Real.sqrt eta) * ((S + Real.sqrt (1 + S ^ 2)) * (Real.sqrt (1 + S ^ 2) - S)) :=
          by rw [hconj]
      _ = (Real.sqrt (1 + S ^ 2) - S) *
          (2 * Real.sqrt eta * px * S + 2 * Real.sqrt eta * px * Real.sqrt (1 + S ^ 2)) := by ring
  -- Algebraic bounds `1 < √(1 + S²) < 1 + S² / 2` for `S > 0`.
  have h1_lt : 1 < Real.sqrt (1 + S ^ 2) := by
    rw [Real.lt_sqrt zero_le_one]
    nlinarith [sq_pos_of_pos hS_pos]
  have hlt_quad : Real.sqrt (1 + S ^ 2) < 1 + (1 / 2 : ℝ) * S ^ 2 := by
    rw [← Real.sqrt_sq (by positivity : 0 ≤ 1 + (1 / 2 : ℝ) * S ^ 2)]
    refine Real.sqrt_lt_sqrt (by positivity) ?_
    have hS4 : 0 < S ^ 4 := pow_pos hS_pos 4
    nlinarith
  rw [hdf_eq]
  exact ⟨div_lt_div_of_pos_right (by linarith) hsqrt_eta,
    div_lt_div_of_pos_right (by linarith) hsqrt_eta⟩

/-- **Proposition 2, Item (ii) (Compact positivity of `M̃_η` and linear-in-`p(x)` valley barrier).**
On any nonempty compact `K ⊂ ℝ`, `inf_{x ∈ K} M̃_η(x) > 0`, and for every `x ∈ ℝ` with
`M̃_η(x) = mTildeFun x > 0` and `p(x) > 0`, setting `R_η(x) = η p(x) / M̃_η(x) > 0` yields
`(√η p(x) / M̃_η(x)) (1 - R_η(x)²) < f_KL*'(x) < (√η p(x) / M̃_η(x)) min(1, 1 - R_η(x)² + 2 R_η(x)⁴)`. -/
theorem prop2_item_ii_valley_barrier
    {K : Set ℝ} (hK_comp : IsCompact K) (hK_ne : K.Nonempty)
    {p mTildeFun : ℝ → ℝ} (hm_cont : Continuous mTildeFun) (hm_pos : ∀ x, 0 < mTildeFun x)
    (hp_pos : ∀ x, 0 < p x) {eta : ℝ} (heta : 0 < eta) :
    (∃ c > 0, ∀ x ∈ K, c ≤ mTildeFun x) ∧
    (∀ x : ℝ,
      let mTilde := mTildeFun x
      let px := p x
      let Mp := mTilde / Real.sqrt eta
      let df := (2 * px) / (Mp + Real.sqrt (Mp ^ 2 + 4 * eta * px ^ 2))
      let R := (eta * px) / mTilde
      (Real.sqrt eta * px / mTilde) * (1 - R ^ 2) < df ∧
      df < (Real.sqrt eta * px / mTilde) * min 1 (1 - R ^ 2 + 2 * R ^ 4)) := by
  refine ⟨?_, ?_⟩
  · obtain ⟨x0, hx0_mem, hx0_min⟩ := hK_comp.exists_isMinOn hK_ne hm_cont.continuousOn
    exact ⟨mTildeFun x0, hm_pos x0, fun x hx ↦ hx0_min hx⟩
  · intro x mTilde px Mp df R
    have hm : 0 < mTilde := hm_pos x
    have hpx : 0 < px := hp_pos x
    have hsqrt_eta : 0 < Real.sqrt eta := Real.sqrt_pos.mpr heta
    have hR_pos : 0 < R := by unfold R; positivity
    -- Rewrite `df = (√η px / mTilde) * (2 / (1 + √(1 + 4 R²)))`.
    have hMpR : Mp * R = Real.sqrt eta * px := by
      unfold Mp R
      have hsq_eta : Real.sqrt eta * Real.sqrt eta = eta := Real.mul_self_sqrt heta.le
      have hse_ne : Real.sqrt eta ≠ 0 := hsqrt_eta.ne'
      have hm_ne : mTilde ≠ 0 := hm.ne'
      calc
        (mTilde / Real.sqrt eta) * (eta * px / mTilde) = eta * px / Real.sqrt eta := by
          field_simp [hse_ne, hm_ne]
        _ = (Real.sqrt eta * Real.sqrt eta) * px / Real.sqrt eta := by rw [hsq_eta]
        _ = Real.sqrt eta * px := by field_simp [hse_ne]
    have hdf_eq : df = (Real.sqrt eta * px / mTilde) * (2 / (1 + Real.sqrt (1 + 4 * R ^ 2))) := by
      unfold df
      have hMp_pos : 0 < Mp := by unfold Mp; positivity
      have hinside : Mp ^ 2 + 4 * eta * px ^ 2 = Mp ^ 2 * (1 + 4 * R ^ 2) := by
        have hsq_eta : (Real.sqrt eta) ^ 2 = eta := Real.sq_sqrt heta.le
        have h1 : (Mp * R) ^ 2 = eta * px ^ 2 := by
          rw [hMpR]
          linear_combination px ^ 2 * hsq_eta
        linear_combination -4 * h1
      rw [hinside, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hMp_pos.le]
      have hse_ne : Real.sqrt eta ≠ 0 := hsqrt_eta.ne'
      have hm_ne : mTilde ≠ 0 := hm.ne'
      have h1_pos : 0 < 1 + Real.sqrt (1 + 4 * R ^ 2) := by positivity
      have hden_pos : 0 < Mp + Mp * Real.sqrt (1 + 4 * R ^ 2) := by positivity
      rw [mul_div_assoc', div_eq_div_iff hden_pos.ne' h1_pos.ne']
      unfold Mp
      field_simp [hse_ne, hm_ne]
    -- Prove `1 - R² < 2 / (1 + √(1 + 4 R²)) < min 1 (1 - R² + 2 R⁴)` for `R > 0`.
    have hden_gt2 : 2 < 1 + Real.sqrt (1 + 4 * R ^ 2) := by
      have hgt1 : 1 < Real.sqrt (1 + 4 * R ^ 2) := by
        rw [Real.lt_sqrt zero_le_one]
        nlinarith [sq_pos_of_pos hR_pos]
      linarith
    have hden_pos : 0 < 1 + Real.sqrt (1 + 4 * R ^ 2) := by linarith
    have hlt1 : 2 / (1 + Real.sqrt (1 + 4 * R ^ 2)) < 1 := (div_lt_one hden_pos).mpr hden_gt2
    have hgt_lb : 1 - R ^ 2 < 2 / (1 + Real.sqrt (1 + 4 * R ^ 2)) := by
      rw [lt_div_iff₀ hden_pos]
      rcases le_or_gt (1 - R ^ 2) 0 with hnonpos | hpos_1R2
      · have : (1 - R ^ 2) * (1 + Real.sqrt (1 + 4 * R ^ 2)) ≤ 0 :=
          mul_nonpos_of_nonpos_of_nonneg hnonpos hden_pos.le
        linarith
      · -- Equivalent to `(1 - R²) √(1 + 4 R²) < 1 + R²`, checked by squaring positive sides!
        have hsq_lt : ((1 - R ^ 2) * Real.sqrt (1 + 4 * R ^ 2)) ^ 2 < (1 + R ^ 2) ^ 2 := by
          rw [mul_pow, Real.sq_sqrt (by positivity)]
          have hR6 : 0 < R ^ 6 := pow_pos hR_pos 6
          nlinarith [sq_nonneg R]
        have hlt_unsquared : (1 - R ^ 2) * Real.sqrt (1 + 4 * R ^ 2) < 1 + R ^ 2 := by
          nlinarith [Real.sqrt_pos.mpr (by positivity : 0 < 1 + 4 * R ^ 2)]
        linarith
    have hlt_ub2 : 2 / (1 + Real.sqrt (1 + 4 * R ^ 2)) < 1 - R ^ 2 + 2 * R ^ 4 := by
      rw [div_lt_iff₀ hden_pos]
      have hpos_poly : 0 < 1 - R ^ 2 + 2 * R ^ 4 := by
        nlinarith [sq_nonneg (R ^ 2 - 1 / 4)]
      -- Equivalent to `2 - (1 - R² + 2 R⁴) < (1 - R² + 2 R⁴) √(1 + 4 R²)`.
      rcases le_or_gt (2 - (1 - R ^ 2 + 2 * R ^ 4)) 0 with hle0 | hgt0
      · have hprod_pos : 0 < (1 - R ^ 2 + 2 * R ^ 4) * Real.sqrt (1 + 4 * R ^ 2) :=
          mul_pos hpos_poly (Real.sqrt_pos.mpr (by positivity))
        linarith
      · have hsq_lt : (2 - (1 - R ^ 2 + 2 * R ^ 4)) ^ 2 <
            ((1 - R ^ 2 + 2 * R ^ 4) * Real.sqrt (1 + 4 * R ^ 2)) ^ 2 := by
          rw [mul_pow, Real.sq_sqrt (by positivity)]
          have hR6 : 0 < R ^ 6 := pow_pos hR_pos 6
          have hident : ((1 - R ^ 2 + 2 * R ^ 4) ^ 2 * (1 + 4 * R ^ 2)) -
              (2 - (1 - R ^ 2 + 2 * R ^ 4)) ^ 2 =
              4 * R ^ 6 * (4 + (1 - 2 * R ^ 2) ^ 2) := by ring
          nlinarith [sq_nonneg (1 - 2 * R ^ 2)]
        have hrhs_pos : 0 < (1 - R ^ 2 + 2 * R ^ 4) * Real.sqrt (1 + 4 * R ^ 2) :=
          mul_pos hpos_poly (Real.sqrt_pos.mpr (by positivity))
        nlinarith
    have hpref_pos : 0 < Real.sqrt eta * px / mTilde := by positivity
    rw [hdf_eq]
    exact ⟨mul_lt_mul_of_pos_left hgt_lb hpref_pos,
      mul_lt_mul_of_pos_left (lt_min hlt1 hlt_ub2) hpref_pos⟩

/-! ## Item (iii): Uniqueness Under Finite Variance, Gaussian Solution, and Super-Gaussian Tail -/

/-- **Proposition 2, Item (iii-a) (Uniqueness of `f_KL*` under `E_p[X²] < ∞`).**
If `E_p[X²] < ∞` and `f₁, f₂` are smooth strictly increasing stationary points obeying the
clean-anchor KL Euler–Lagrange system, then `f₁(x) = f₂(x)` for all `x ∈ ℝ`. -/
theorem prop2_item_iii_uniqueness
    {eta mom1 : ℝ} (heta : 0 < eta) (hmom1 : 0 ≤ mom1)
    {p f1 df1 f2 df2 : ℝ → ℝ}
    (hp_pos : ∀ x, 0 < p x)
    (hp_int : Integrable p volume)
    (hmom2_int : Integrable (fun u ↦ p u * u ^ 2) volume)
    (hf1_deriv : ∀ x, HasDerivAt f1 (df1 x) x)
    (hf2_deriv : ∀ x, HasDerivAt f2 (df2 x) x)
    (hdf1_pos : ∀ x, 0 < df1 x)
    (hdf2_pos : ∀ x, 0 < df2 x)
    (hf1_lip_bdd : ∀ u, |f1 u| ≤ (|u| + mom1) / Real.sqrt eta)
    (hf2_lip_bdd : ∀ u, |f2 u| ≤ (|u| + mom1) / Real.sqrt eta)
    (hpf1_int : Integrable (fun u ↦ p u * f1 u) volume)
    (hpf2_int : Integrable (fun u ↦ p u * f2 u) volume)
    (hB1_ode : ∀ x, HasDerivAt (fun y ↦ eta * p y * df1 y - p y / df1 y) (p x * f1 x) x)
    (hB2_ode : ∀ x, HasDerivAt (fun y ↦ eta * p y * df2 y - p y / df2 y) (p x * f2 x) x)
    (hB1_iic : ∀ x, eta * p x * df1 x - p x / df1 x = ∫ u in Iic x, p u * f1 u)
    (hB2_iic : ∀ x, eta * p x * df2 x - p x / df2 x = ∫ u in Iic x, p u * f2 u)
    (hB1_ioi : ∀ x, eta * p x * df1 x - p x / df1 x = -∫ u in Ioi x, p u * f1 u)
    (hB2_ioi : ∀ x, eta * p x * df2 x - p x / df2 x = -∫ u in Ioi x, p u * f2 u) :
    ∀ x, f1 x = f2 x := by
  have hsqrt_eta : 0 < Real.sqrt eta := Real.sqrt_pos.mpr heta
  let B1 : ℝ → ℝ := fun x ↦ eta * p x * df1 x - p x / df1 x
  let B2 : ℝ → ℝ := fun x ↦ eta * p x * df2 x - p x / df2 x
  let Phi : ℝ → ℝ := fun x ↦ (f1 x - f2 x) * (B1 x - B2 x)
  let dPhi : ℝ → ℝ := fun x ↦
    p x * (df1 x - df2 x) ^ 2 * (eta + 1 / (df1 x * df2 x)) + p x * (f1 x - f2 x) ^ 2
  have hPhi_deriv : ∀ x, HasDerivAt Phi (dPhi x) x := by
    intro x
    have hdf_sub : HasDerivAt (fun y ↦ f1 y - f2 y) (df1 x - df2 x) x :=
      (hf1_deriv x).sub (hf2_deriv x)
    have hdB_sub : HasDerivAt (fun y ↦ B1 y - B2 y) (p x * f1 x - p x * f2 x) x :=
      (hB1_ode x).sub (hB2_ode x)
    convert hdf_sub.mul hdB_sub using 1
    unfold B1 B2 dPhi
    have h1_ne : df1 x ≠ 0 := (hdf1_pos x).ne'
    have h2_ne : df2 x ≠ 0 := (hdf2_pos x).ne'
    field_simp [h1_ne, h2_ne]
    ring
  have hdPhi_nonneg : ∀ x, 0 ≤ dPhi x := by
    intro x
    unfold dPhi
    have hp : 0 < p x := hp_pos x
    have h1 : 0 < df1 x := hdf1_pos x
    have h2 : 0 < df2 x := hdf2_pos x
    positivity
  -- `Phi` has nonnegative derivative everywhere, hence is monotone on `ℝ`.
  have hPhi_mono : Monotone Phi := by
    intro a b hab
    rcases hab.eq_or_lt with rfl | hlt
    · rfl
    · have hcont : ContinuousOn Phi (Icc a b) :=
        (continuous_iff_continuousAt.mpr fun z ↦ (hPhi_deriv z).continuousAt).continuousOn
      obtain ⟨c, _, hc_eq⟩ := exists_hasDerivAt_eq_slope Phi dPhi hlt hcont (fun z _ ↦ hPhi_deriv z)
      have hba : 0 < b - a := sub_pos.mpr hlt
      have hsl : 0 ≤ (Phi b - Phi a) / (b - a) := hc_eq ▸ hdPhi_nonneg c
      have hnum : 0 ≤ Phi b - Phi a := (div_nonneg_iff.mp hsl).resolve_right
        (fun h ↦ absurd h.2 (not_le.mpr hba)) |>.1
      linarith
  -- Dominated quadratic envelope `w(u) = (4 / η) p(u) (|u| + mom1)² ∈ L¹(ℝ)`.
  have hquad_int : Integrable (fun u ↦ p u * (|u| + mom1) ^ 2) volume := by
    -- Expand `p (|u| + mom1)² ≤ 2 p u² + 2 mom1² p`.
    refine ((hmom2_int.const_mul 2).add (hp_int.const_mul (2 * mom1 ^ 2))).mono' ?_ ?_
    · exact hp_int.aestronglyMeasurable.mul
        ((continuous_abs.add continuous_const).pow 2).aestronglyMeasurable
    · filter_upwards with u
      have hp : 0 ≤ p u := (hp_pos u).le
      simp only [Pi.add_apply, Real.norm_eq_abs]
      rw [abs_of_nonneg (mul_nonneg hp (sq_nonneg _))]
      have h2sq : (|u| + mom1) ^ 2 ≤ 2 * u ^ 2 + 2 * mom1 ^ 2 := by
        have habs2 : |u| ^ 2 = u ^ 2 := sq_abs u
        nlinarith [sq_nonneg (|u| - mom1)]
      have hm := mul_le_mul_of_nonneg_left h2sq hp
      linarith
  -- Show `Phi(L) → 0` as `L → +∞` via dominated convergence on `(Ioi L).indicator`.
  have hPhi_top : Tendsto Phi atTop (𝓝 0) := by
    have htail_tendsto :
        Tendsto (fun L : ℝ ↦ ∫ u in Ioi L, p u * (|u| + mom1) ^ 2) atTop (𝓝 0) := by
      have hind_eq : ∀ L : ℝ, (∫ u in Ioi L, p u * (|u| + mom1) ^ 2) =
          ∫ u, (Ioi L).indicator (fun v ↦ p v * (|v| + mom1) ^ 2) u :=
        fun L ↦ (integral_indicator measurableSet_Ioi).symm
      simp_rw [hind_eq]
      have h0_eq : (0 : ℝ) = ∫ _ : ℝ, (0 : ℝ) := by simp
      rw [h0_eq]
      refine tendsto_integral_filter_of_dominated_convergence
        (fun u ↦ p u * (|u| + mom1) ^ 2) ?_ ?_ hquad_int ?_
      · exact Filter.Eventually.of_forall fun L ↦
          hquad_int.aestronglyMeasurable.indicator measurableSet_Ioi
      · refine Filter.Eventually.of_forall fun L ↦ Filter.Eventually.of_forall fun u ↦ ?_
        by_cases hu : u ∈ Ioi L
        · simp [hu, abs_of_pos (hp_pos u)]
        · simp only [hu, indicator_of_notMem, not_false_eq_true, norm_zero]
          exact mul_nonneg (hp_pos u).le (sq_nonneg _)
      · refine Filter.Eventually.of_forall fun u ↦ ?_
        refine tendsto_const_nhds.congr' ?_
        filter_upwards [Ici_mem_atTop u] with L hL
        have hnot : u ∉ Ioi L := by
          rw [mem_Ioi]
          exact not_lt.mpr hL
        simp [hnot]
    have htail_scaled :
        Tendsto (fun L : ℝ ↦ (4 / eta) * ∫ u in Ioi L, p u * (|u| + mom1) ^ 2) atTop (𝓝 0) := by
      simpa using htail_tendsto.const_mul (4 / eta)
    refine squeeze_zero_norm' ?_ htail_scaled
    filter_upwards [Ici_mem_atTop (0 : ℝ)] with L (hL : 0 ≤ L)
    rw [Real.norm_eq_abs]
    unfold Phi B1 B2
    rw [abs_mul, hB1_ioi L, hB2_ioi L]
    have hsub_ioi : (-∫ u in Ioi L, p u * f1 u) - (-∫ u in Ioi L, p u * f2 u) =
        ∫ u in Ioi L, (p u * f2 u - p u * f1 u) := by
      rw [integral_sub hpf2_int.integrableOn hpf1_int.integrableOn]
      ring
    rw [hsub_ioi]
    have hfL_bdd : |f1 L - f2 L| ≤ 2 * (L + mom1) / Real.sqrt eta := by
      have htri : |f1 L - f2 L| ≤ |f1 L| + |f2 L| := abs_sub _ _
      have h1 := hf1_lip_bdd L
      have h2 := hf2_lip_bdd L
      rw [abs_of_nonneg hL] at h1 h2
      linarith [show (L + mom1) / Real.sqrt eta + (L + mom1) / Real.sqrt eta =
        2 * (L + mom1) / Real.sqrt eta by ring]
    have hB_bdd : |∫ u in Ioi L, (p u * f2 u - p u * f1 u)| ≤
        (2 / Real.sqrt eta) * ∫ u in Ioi L, p u * (|u| + mom1) := by
      have hlin_int : Integrable (fun u ↦ p u * (|u| + mom1)) volume := by
        -- Dominated by `p + p(|u|+mom1)²`.
        refine (hp_int.add hquad_int).mono'
          (hp_int.aestronglyMeasurable.mul (continuous_abs.add continuous_const).aestronglyMeasurable) ?_
        filter_upwards with u
        have hp : 0 ≤ p u := (hp_pos u).le
        simp only [Pi.add_apply, Real.norm_eq_abs, abs_mul, abs_of_nonneg hp,
          abs_of_nonneg (add_nonneg (abs_nonneg u) hmom1)]
        nlinarith [sq_nonneg ((|u| + mom1) - 1)]
      calc
        |∫ u in Ioi L, (p u * f2 u - p u * f1 u)|
          ≤ ∫ u in Ioi L, ‖p u * f2 u - p u * f1 u‖ := (Real.norm_eq_abs _) ▸ norm_integral_le_integral_norm _
        _ ≤ ∫ u in Ioi L, (2 / Real.sqrt eta) * (p u * (|u| + mom1)) := by
            refine integral_mono_ae (hpf2_int.sub hpf1_int).norm.integrableOn
              (hlin_int.const_mul _).integrableOn ?_
            filter_upwards with u
            rw [Real.norm_eq_abs, ← mul_sub, abs_mul, abs_of_pos (hp_pos u)]
            have htri : |f2 u - f1 u| ≤ (2 / Real.sqrt eta) * (|u| + mom1) := by
              have hab : |f2 u - f1 u| ≤ |f2 u| + |f1 u| := abs_sub _ _
              have h1 := hf1_lip_bdd u
              have h2 := hf2_lip_bdd u
              linarith [show (|u| + mom1) / Real.sqrt eta + (|u| + mom1) / Real.sqrt eta =
                (2 / Real.sqrt eta) * (|u| + mom1) by ring]
            have hm := mul_le_mul_of_nonneg_left htri (hp_pos u).le
            linarith
        _ = (2 / Real.sqrt eta) * ∫ u in Ioi L, p u * (|u| + mom1) := integral_const_mul _ _
    -- Multiply `(L + mom1)` inside the integral over `u ∈ Ioi L` where `L + mom1 ≤ |u| + mom1`.
    have hprod_le : |f1 L - f2 L| * |∫ u in Ioi L, (p u * f2 u - p u * f1 u)| ≤
        (4 / eta) * ∫ u in Ioi L, p u * (|u| + mom1) ^ 2 := by
      have hmul1 : |f1 L - f2 L| * |∫ u in Ioi L, (p u * f2 u - p u * f1 u)| ≤
          (2 * (L + mom1) / Real.sqrt eta) *
            ((2 / Real.sqrt eta) * ∫ u in Ioi L, p u * (|u| + mom1)) :=
        mul_le_mul hfL_bdd hB_bdd (abs_nonneg _) (by positivity)
      have hcoef : (2 * (L + mom1) / Real.sqrt eta) *
          ((2 / Real.sqrt eta) * ∫ u in Ioi L, p u * (|u| + mom1)) =
          (4 / eta) * ∫ u in Ioi L, (L + mom1) * (p u * (|u| + mom1)) := by
        rw [integral_const_mul, ← mul_assoc, div_mul_div_comm, Real.mul_self_sqrt heta.le]
        ring
      have hlin_int : Integrable (fun u ↦ p u * (|u| + mom1)) volume := by
        refine (hp_int.add hquad_int).mono'
          (hp_int.aestronglyMeasurable.mul (continuous_abs.add continuous_const).aestronglyMeasurable) ?_
        filter_upwards with u
        have hp : 0 ≤ p u := (hp_pos u).le
        simp only [Pi.add_apply, Real.norm_eq_abs, abs_mul, abs_of_nonneg hp,
          abs_of_nonneg (add_nonneg (abs_nonneg u) hmom1)]
        nlinarith [sq_nonneg ((|u| + mom1) - 1)]
      have hint_mono : (∫ u in Ioi L, (L + mom1) * (p u * (|u| + mom1))) ≤
          ∫ u in Ioi L, p u * (|u| + mom1) ^ 2 := by
        refine setIntegral_mono_on (hlin_int.const_mul _).integrableOn hquad_int.integrableOn
          measurableSet_Ioi ?_
        intro u hu
        have hu_ge : L ≤ |u| := hu.out.le.trans (le_abs_self u)
        have hLm : L + mom1 ≤ |u| + mom1 := by linarith
        have hpos_rhs : 0 ≤ p u * (|u| + mom1) := mul_nonneg (hp_pos u).le (by positivity)
        calc
          (L + mom1) * (p u * (|u| + mom1)) ≤ (|u| + mom1) * (p u * (|u| + mom1)) :=
            mul_le_mul_of_nonneg_right hLm hpos_rhs
          _ = p u * (|u| + mom1) ^ 2 := by ring
      exact hmul1.trans (hcoef.le.trans (mul_le_mul_of_nonneg_left hint_mono (by positivity)))
    exact hprod_le
  -- Symmetric `Phi(y) → 0` as `y → -∞` via dominated convergence on `(Iic y).indicator`.
  have hPhi_bot : Tendsto Phi atBot (𝓝 0) := by
    have htail_bot :
        Tendsto (fun y : ℝ ↦ ∫ u in Iic y, p u * (|u| + mom1) ^ 2) atBot (𝓝 0) := by
      have hind_eq : ∀ y : ℝ, (∫ u in Iic y, p u * (|u| + mom1) ^ 2) =
          ∫ u, (Iic y).indicator (fun v ↦ p v * (|v| + mom1) ^ 2) u :=
        fun y ↦ (integral_indicator measurableSet_Iic).symm
      simp_rw [hind_eq]
      have h0_eq : (0 : ℝ) = ∫ _ : ℝ, (0 : ℝ) := by simp
      rw [h0_eq]
      refine tendsto_integral_filter_of_dominated_convergence
        (fun u ↦ p u * (|u| + mom1) ^ 2) ?_ ?_ hquad_int ?_
      · exact Filter.Eventually.of_forall fun y ↦
          hquad_int.aestronglyMeasurable.indicator measurableSet_Iic
      · refine Filter.Eventually.of_forall fun y ↦ Filter.Eventually.of_forall fun u ↦ ?_
        by_cases hu : u ∈ Iic y
        · simp [hu, abs_of_pos (hp_pos u)]
        · simp only [hu, indicator_of_notMem, not_false_eq_true, norm_zero]
          exact mul_nonneg (hp_pos u).le (sq_nonneg _)
      · refine Filter.Eventually.of_forall fun u ↦ ?_
        refine tendsto_const_nhds.congr' ?_
        filter_upwards [Iio_mem_atBot u] with y hy
        have hnot : u ∉ Iic y := by
          rw [mem_Iic]
          exact not_le.mpr hy
        simp [hnot]
    have htail_bot_scaled :
        Tendsto (fun y : ℝ ↦ (4 / eta) * ∫ u in Iic y, p u * (|u| + mom1) ^ 2) atBot (𝓝 0) := by
      simpa using htail_bot.const_mul (4 / eta)
    refine squeeze_zero_norm' ?_ htail_bot_scaled
    filter_upwards [Iic_mem_atBot (0 : ℝ)] with y (hy : y ≤ 0)
    rw [Real.norm_eq_abs]
    unfold Phi B1 B2
    rw [abs_mul, hB1_iic y, hB2_iic y,
      ← integral_sub hpf1_int.integrableOn hpf2_int.integrableOn]
    have hfy_bdd : |f1 y - f2 y| ≤ 2 * (-y + mom1) / Real.sqrt eta := by
      have htri : |f1 y - f2 y| ≤ |f1 y| + |f2 y| := abs_sub _ _
      have h1 := hf1_lip_bdd y
      have h2 := hf2_lip_bdd y
      rw [abs_of_nonpos hy] at h1 h2
      linarith [show (-y + mom1) / Real.sqrt eta + (-y + mom1) / Real.sqrt eta =
        2 * (-y + mom1) / Real.sqrt eta by ring]
    have hlin_int : Integrable (fun u ↦ p u * (|u| + mom1)) volume := by
      refine (hp_int.add hquad_int).mono'
        (hp_int.aestronglyMeasurable.mul (continuous_abs.add continuous_const).aestronglyMeasurable) ?_
      filter_upwards with u
      have hp : 0 ≤ p u := (hp_pos u).le
      simp only [Pi.add_apply, Real.norm_eq_abs, abs_mul, abs_of_nonneg hp,
        abs_of_nonneg (add_nonneg (abs_nonneg u) hmom1)]
      nlinarith [sq_nonneg ((|u| + mom1) - 1)]
    have hB_bdd : |∫ u in Iic y, (p u * f1 u - p u * f2 u)| ≤
        (2 / Real.sqrt eta) * ∫ u in Iic y, p u * (|u| + mom1) := by
      calc
        |∫ u in Iic y, (p u * f1 u - p u * f2 u)|
          ≤ ∫ u in Iic y, ‖p u * f1 u - p u * f2 u‖ := (Real.norm_eq_abs _) ▸ norm_integral_le_integral_norm _
        _ ≤ ∫ u in Iic y, (2 / Real.sqrt eta) * (p u * (|u| + mom1)) := by
            refine integral_mono_ae (hpf1_int.sub hpf2_int).norm.integrableOn
              (hlin_int.const_mul _).integrableOn ?_
            filter_upwards with u
            rw [Real.norm_eq_abs, ← mul_sub, abs_mul, abs_of_pos (hp_pos u)]
            have htri : |f1 u - f2 u| ≤ (2 / Real.sqrt eta) * (|u| + mom1) := by
              have hab : |f1 u - f2 u| ≤ |f1 u| + |f2 u| := abs_sub _ _
              have h1 := hf1_lip_bdd u
              have h2 := hf2_lip_bdd u
              linarith [show (|u| + mom1) / Real.sqrt eta + (|u| + mom1) / Real.sqrt eta =
                (2 / Real.sqrt eta) * (|u| + mom1) by ring]
            have hm := mul_le_mul_of_nonneg_left htri (hp_pos u).le
            linarith
        _ = (2 / Real.sqrt eta) * ∫ u in Iic y, p u * (|u| + mom1) := integral_const_mul _ _
    have hy_nonneg : 0 ≤ -y + mom1 := by linarith
    have hmul1 : |f1 y - f2 y| * |∫ u in Iic y, (p u * f1 u - p u * f2 u)| ≤
        (2 * (-y + mom1) / Real.sqrt eta) *
          ((2 / Real.sqrt eta) * ∫ u in Iic y, p u * (|u| + mom1)) :=
      mul_le_mul hfy_bdd hB_bdd (abs_nonneg _)
        (div_nonneg (mul_nonneg zero_le_two hy_nonneg) hsqrt_eta.le)
    have hcoef : (2 * (-y + mom1) / Real.sqrt eta) *
        ((2 / Real.sqrt eta) * ∫ u in Iic y, p u * (|u| + mom1)) =
        (4 / eta) * ∫ u in Iic y, (-y + mom1) * (p u * (|u| + mom1)) := by
      rw [integral_const_mul, ← mul_assoc, div_mul_div_comm, Real.mul_self_sqrt heta.le]
      ring
    have hint_mono : (∫ u in Iic y, (-y + mom1) * (p u * (|u| + mom1))) ≤
        ∫ u in Iic y, p u * (|u| + mom1) ^ 2 := by
      refine setIntegral_mono_on (hlin_int.const_mul _).integrableOn hquad_int.integrableOn
        measurableSet_Iic ?_
      intro u hu
      have hu_le : u ≤ y := hu
      have habs_ge : -y ≤ |u| := by
        have : -y ≤ -u := by linarith
        exact this.trans (neg_le_abs u)
      have hym : -y + mom1 ≤ |u| + mom1 := by linarith
      have hpos_rhs : 0 ≤ p u * (|u| + mom1) := mul_nonneg (hp_pos u).le (by positivity)
      calc
        (-y + mom1) * (p u * (|u| + mom1)) ≤ (|u| + mom1) * (p u * (|u| + mom1)) :=
          mul_le_mul_of_nonneg_right hym hpos_rhs
        _ = p u * (|u| + mom1) ^ 2 := by ring
    exact hmul1.trans (hcoef.le.trans (mul_le_mul_of_nonneg_left hint_mono (by positivity)))
  -- Monotonicity + vanishing limits at `±∞` force `Phi ≡ 0`, hence `dPhi ≡ 0`, hence `f1 = f2`.
  have hPhi_eq_zero : ∀ x, Phi x = 0 := by
    intro x
    have hle_zero : Phi x ≤ 0 :=
      ge_of_tendsto hPhi_top (Filter.eventually_atTop.mpr ⟨x, fun y hy ↦ hPhi_mono hy⟩)
    have hge_zero : 0 ≤ Phi x :=
      le_of_tendsto hPhi_bot (Filter.eventually_atBot.mpr ⟨x, fun y hy ↦ hPhi_mono hy⟩)
    linarith
  intro x
  have hdPhi_zero : dPhi x = 0 := by
    have hconst : HasDerivAt Phi 0 x := by
      have hfun : Phi = fun _ ↦ 0 := funext hPhi_eq_zero
      rw [hfun]
      exact hasDerivAt_const x 0
    exact (hPhi_deriv x).unique hconst
  unfold dPhi at hdPhi_zero
  have hterm1_nonneg : 0 ≤ p x * (df1 x - df2 x) ^ 2 * (eta + 1 / (df1 x * df2 x)) := by
    have hp := hp_pos x
    have h1 := hdf1_pos x
    have h2 := hdf2_pos x
    positivity
  have hterm2_nonneg : 0 ≤ p x * (f1 x - f2 x) ^ 2 := mul_nonneg (hp_pos x).le (sq_nonneg _)
  have hterm2_zero : p x * (f1 x - f2 x) ^ 2 = 0 := by linarith
  have hsq_zero : (f1 x - f2 x) ^ 2 = 0 :=
    (mul_eq_zero.mp hterm2_zero).resolve_left (hp_pos x).ne'
  exact sub_eq_zero.mp (sq_eq_zero_iff.mp hsq_zero)

/-- **Proposition 2, Item (iii-b) (Exact Gaussian stationary point `f_KL*(x) = (η + σ²)^{-1/2} x`).**
For `p(x) = C e^{-x² / (2 σ²)}` (`σ > 0`, e.g. `C = (√(2π) σ)⁻¹`), the linear map
`f*(x) = (η + σ²)^{-1/2} x` satisfies `B(x) = -(η + σ²)^{-1/2} σ² p(x)` and the exact
stationary ODE `B'(x) = p(x) f*(x)` with constant positive slope `(η + σ²)^{-1/2}`. -/
theorem prop2_item_iii_gaussian_solution
    {eta sig C : ℝ} (heta : 0 < eta) (hsig : 0 < sig) (x : ℝ) :
    let p := fun y ↦ C * Real.exp (-(y ^ 2) / (2 * sig ^ 2))
    let cSlope := (Real.sqrt (eta + sig ^ 2))⁻¹
    let fStar := fun y ↦ cSlope * y
    let B := fun y ↦ eta * p y * cSlope - p y / cSlope
    0 < cSlope ∧
    B x = -cSlope * sig ^ 2 * p x ∧
    HasDerivAt B (p x * fStar x) x := by
  intro p cSlope fStar B
  have hsum_pos : 0 < eta + sig ^ 2 := by positivity
  have hsqrt_pos : 0 < Real.sqrt (eta + sig ^ 2) := Real.sqrt_pos.mpr hsum_pos
  have hcSlope_pos : 0 < cSlope := inv_pos.mpr hsqrt_pos
  have hsq_c : cSlope ^ 2 * (eta + sig ^ 2) = 1 := by
    unfold cSlope
    rw [inv_pow, Real.sq_sqrt hsum_pos.le, inv_mul_cancel₀ hsum_pos.ne']
  have hB_eq : ∀ y, B y = (-cSlope * sig ^ 2) * p y := by
    intro y
    unfold B
    have hc_ne : cSlope ≠ 0 := hcSlope_pos.ne'
    field_simp [hc_ne]
    linear_combination p y * hsq_c
  -- Differentiate `p(y) = C * exp(-y² / (2 σ²))`.
  have hp_deriv : HasDerivAt p (p x * (-x / sig ^ 2)) x := by
    unfold p
    have hquad : HasDerivAt (fun y : ℝ ↦ -(y ^ 2) / (2 * sig ^ 2)) (-x / sig ^ 2) x := by
      have hsq : HasDerivAt (fun y : ℝ ↦ y ^ 2) (2 * x) x := by
        simpa [sq] using hasDerivAt_pow 2 x
      convert hsq.neg.div_const (2 * sig ^ 2) using 1
      have hsig_ne : sig ≠ 0 := hsig.ne'
      field_simp [hsig_ne]
    convert (hquad.exp).const_mul C using 1
    ring
  have hB_deriv : HasDerivAt B (p x * fStar x) x := by
    have hfun : B = fun y ↦ (-cSlope * sig ^ 2) * p y := funext hB_eq
    rw [hfun]
    convert hp_deriv.const_mul (-cSlope * sig ^ 2) using 1
    unfold fStar
    have hsig2_ne : sig ^ 2 ≠ 0 := (sq_pos_of_pos hsig).ne'
    field_simp [hsig2_ne]
  exact ⟨hcSlope_pos, by simpa [mul_assoc] using hB_eq x, hB_deriv⟩

/-- **Proposition 2, Item (iii-c) (Super-Gaussian `p(x) = C e^{-x⁴}` tail slope limit `→ 1 / √η`).**
When `p(x) = C e^{-x⁴}` (`C > 0`), the `1`-Lipschitz bound `|g_η(u)| ≤ |u| + mom1` gives
`0 < M̃_η(x) ≤ ((1 + mom1) / (4 x²)) p(x)` for `|x| ≥ 1`, forcing `S_η(x) → 0` and
`f_KL*'(x) → 1 / √η` as `x → +∞` (and symmetrically as `x → -∞`). -/
theorem prop2_item_iii_supergaussian_tail
    {eta C mom1 : ℝ} (heta : 0 < eta) (hC : 0 < C) (hmom1 : 0 ≤ mom1)
    {gEta df : ℝ → ℝ}
    (hg_lip_bdd : ∀ u, |gEta u| ≤ |u| + mom1)
    (hm_ioi : ∀ x, 0 < -∫ u in Iic x, (C * Real.exp (-(u ^ 4))) * gEta u ∧
      -∫ u in Iic x, (C * Real.exp (-(u ^ 4))) * gEta u =
        ∫ u in Ioi x, (C * Real.exp (-(u ^ 4))) * gEta u)
    (hdf_formula : ∀ x,
      let px := C * Real.exp (-(x ^ 4))
      let Mp := (-∫ u in Iic x, (C * Real.exp (-(u ^ 4))) * gEta u) / Real.sqrt eta
      df x = (2 * px) / (Mp + Real.sqrt (Mp ^ 2 + 4 * eta * px ^ 2))) :
    (∀ x ≥ 1,
      (-∫ u in Iic x, (C * Real.exp (-(u ^ 4))) * gEta u) ≤
        ((1 + mom1) / (4 * x ^ 2)) * (C * Real.exp (-(x ^ 4)))) ∧
    Tendsto df atTop (𝓝 (1 / Real.sqrt eta)) := by
  let p : ℝ → ℝ := fun u ↦ C * Real.exp (-(u ^ 4))
  let mTilde : ℝ → ℝ := fun x ↦ -∫ u in Iic x, p u * gEta u
  -- Exact antiderivative `d/du (-C / 4 * e^{-u⁴}) = C u³ e^{-u⁴}`.
  have h_antideriv : ∀ u : ℝ,
      HasDerivAt (fun s ↦ -(C / 4) * Real.exp (-(s ^ 4))) (C * u ^ 3 * Real.exp (-(u ^ 4))) u := by
    intro u
    have hpow : HasDerivAt (fun s : ℝ ↦ -(s ^ 4)) (-(4 * u ^ 3)) u := by
      have hp4 : HasDerivAt (fun s : ℝ ↦ s ^ 4) (4 * u ^ 3) u := by
        simpa using hasDerivAt_pow 4 u
      exact hp4.neg
    convert (hpow.exp).const_mul (-(C / 4)) using 1
    ring
  have h_exp_top : Tendsto (fun s : ℝ ↦ -(C / 4) * Real.exp (-(s ^ 4))) atTop (𝓝 0) := by
    have h1 : Tendsto (fun s : ℝ ↦ s ^ 4) atTop atTop := tendsto_pow_atTop (by decide)
    have h2 : Tendsto (fun s : ℝ ↦ -(s ^ 4)) atTop atBot := tendsto_neg_atTop_atBot.comp h1
    have h3 : Tendsto (fun s : ℝ ↦ Real.exp (-(s ^ 4))) atTop (𝓝 0) :=
      Real.tendsto_exp_atBot.comp h2
    simpa using h3.const_mul (-(C / 4))
  -- Integrability of `C u³ e^{-u⁴}` on `(x, ∞)` for `x ≥ 1` via `integral_Ioi_of_hasDerivAt_of_nonneg'`.
  have h_tail_u3 : ∀ x ≥ (1 : ℝ),
      IntegrableOn (fun u ↦ C * u ^ 3 * Real.exp (-(u ^ 4))) (Ioi x) volume ∧
      (∫ u in Ioi x, C * u ^ 3 * Real.exp (-(u ^ 4))) = (C / 4) * Real.exp (-(x ^ 4)) := by
    intro x hx1
    have hnonneg : ∀ u ∈ Ioi x, 0 ≤ C * u ^ 3 * Real.exp (-(u ^ 4)) := by
      intro u hu
      have hu_pos : 0 < u := by linarith [hu.out]
      positivity
    have hint_on : IntegrableOn (fun u ↦ C * u ^ 3 * Real.exp (-(u ^ 4))) (Ioi x) volume :=
      integrableOn_Ioi_deriv_of_nonneg' (fun u _ ↦ h_antideriv u) hnonneg h_exp_top
    have hval := integral_Ioi_of_hasDerivAt_of_tendsto' (a := x)
      (fun u _ ↦ h_antideriv u) hint_on h_exp_top
    refine ⟨hint_on, ?_⟩
    linarith
  have hm_bound : ∀ x ≥ (1 : ℝ), mTilde x ≤ ((1 + mom1) / (4 * x ^ 2)) * p x := by
    intro x hx1
    have hx_pos : 0 < x := by linarith
    obtain ⟨hu3_int, hu3_val⟩ := h_tail_u3 x hx1
    have hm_eq : mTilde x = ∫ u in Ioi x, p u * gEta u := (hm_ioi x).2
    rw [hm_eq]
    have hpg_int : IntegrableOn (fun u ↦ p u * gEta u) (Ioi x) volume := by
      -- Since `mTilde x > 0` and `mTilde x = ∫_{Ioi x} p g_η`, `p g_η` is integrable on `Ioi x`
      -- (if it were not Bochner integrable, `∫_{Ioi x} p g_η` would be `0`, contradicting `mTilde x > 0`!).
      by_contra hnot
      have hzero : ∫ u in Ioi x, p u * gEta u = 0 := integral_undef hnot
      have hpos : 0 < mTilde x := (hm_ioi x).1
      linarith
    have hnorm_le : |∫ u in Ioi x, p u * gEta u| ≤ ∫ u in Ioi x, ‖p u * gEta u‖ := by
      simpa [Real.norm_eq_abs] using
        norm_integral_le_integral_norm (μ := volume.restrict (Ioi x)) (fun u ↦ p u * gEta u)
    refine (le_abs_self _).trans (hnorm_le.trans ?_)
    have hmono : (∫ u in Ioi x, ‖p u * gEta u‖) ≤
        ∫ u in Ioi x, ((1 + mom1) / x ^ 2) * (C * u ^ 3 * Real.exp (-(u ^ 4))) := by
      refine setIntegral_mono_on hpg_int.norm (hu3_int.const_mul _)
        measurableSet_Ioi ?_
      intro u hu
      have hu_gt : x < u := hu
      have hu_ge1 : 1 ≤ u := hx1.trans hu_gt.le
      have hp_u : 0 < p u := by unfold p; positivity
      rw [Real.norm_eq_abs, abs_mul, abs_of_pos hp_u]
      have hg_le : |gEta u| ≤ (1 + mom1) * (u ^ 3 / x ^ 2) := by
        have h1 : |gEta u| ≤ u + mom1 := by
          have h := hg_lip_bdd u
          rwa [abs_of_pos (a := u) (by linarith)] at h
        have hx2_le_u2 : x ^ 2 ≤ u ^ 2 := pow_le_pow_left₀ hx_pos.le hu_gt.le 2
        have h_u_le : u ≤ u ^ 3 / x ^ 2 := by
          rw [le_div_iff₀ (sq_pos_of_pos hx_pos)]
          have : u * x ^ 2 ≤ u * u ^ 2 := mul_le_mul_of_nonneg_left hx2_le_u2 (by linarith)
          linarith [show u * u ^ 2 = u ^ 3 by ring]
        have h_1_le : 1 ≤ u ^ 3 / x ^ 2 := le_trans hu_ge1 h_u_le
        have : u + mom1 ≤ (u ^ 3 / x ^ 2) + mom1 * (u ^ 3 / x ^ 2) :=
          add_le_add h_u_le (le_mul_of_one_le_right hmom1 h_1_le)
        linarith
      have hm := mul_le_mul_of_nonneg_left hg_le hp_u.le
      unfold p at hm
      linarith [show C * Real.exp (-(u ^ 4)) * ((1 + mom1) * (u ^ 3 / x ^ 2)) =
        ((1 + mom1) / x ^ 2) * (C * u ^ 3 * Real.exp (-(u ^ 4))) by ring]
    refine hmono.trans ?_
    rw [integral_const_mul, hu3_val]
    unfold p
    ring_nf
    rfl
  refine ⟨hm_bound, ?_⟩
  -- Deduce `df x → 1 / √η` as `x → +∞` from `prop2_item_i_sandwich` and `S_η(x) ≤ (1+mom1)/(8 η x²)`.
  have hsqrt_eta : 0 < Real.sqrt eta := Real.sqrt_pos.mpr heta
  let S : ℝ → ℝ := fun x ↦ mTilde x / (2 * eta * p x)
  have hS_tendsto : Tendsto S atTop (𝓝 0) := by
    have hinv_x2 : Tendsto (fun x : ℝ ↦ ((1 + mom1) / (8 * eta)) * (x ^ 2)⁻¹) atTop (𝓝 0) := by
      have h1 : Tendsto (fun x : ℝ ↦ (x ^ 2)⁻¹) atTop (𝓝 0) :=
        tendsto_inv_atTop_zero.comp (tendsto_pow_atTop (by decide))
      simpa using h1.const_mul ((1 + mom1) / (8 * eta))
    refine squeeze_zero' ?_ ?_ hinv_x2
    · filter_upwards [Ici_mem_atTop (1 : ℝ)] with x _
      unfold S
      have hm_pos : 0 < mTilde x := (hm_ioi x).1
      have hp_x : 0 < p x := by unfold p; positivity
      positivity
    · filter_upwards [Ici_mem_atTop (1 : ℝ)] with x hx1
      unfold S
      have hp_x : 0 < p x := by unfold p; positivity
      have hb := hm_bound x hx1
      rw [div_le_iff₀ (by positivity)]
      have heta_ne : eta ≠ 0 := heta.ne'
      have hx_pos : 0 < x := lt_of_lt_of_le zero_lt_one hx1
      have hx_ne : x ≠ 0 := hx_pos.ne'
      have hrhs : ((1 + mom1) / (8 * eta) * (x ^ 2)⁻¹) * (2 * eta * p x) =
          ((1 + mom1) / (4 * x ^ 2)) * p x := by field_simp [heta_ne, hx_ne]; ring
      linarith
  have hlb_tendsto : Tendsto (fun x ↦ (1 - S x) / Real.sqrt eta) atTop (𝓝 (1 / Real.sqrt eta)) := by
    have := ((tendsto_const_nhds (x := (1 : ℝ))).sub hS_tendsto).div_const (Real.sqrt eta)
    simpa using this
  have hub_tendsto :
      Tendsto (fun x ↦ (1 - S x + (1 / 2 : ℝ) * S x ^ 2) / Real.sqrt eta)
        atTop (𝓝 (1 / Real.sqrt eta)) := by
    have hS2 : Tendsto (fun x ↦ (1 / 2 : ℝ) * S x ^ 2) atTop (𝓝 0) := by
      simpa using (hS_tendsto.pow 2).const_mul (1 / 2 : ℝ)
    have := (((tendsto_const_nhds (x := (1 : ℝ))).sub hS_tendsto).add hS2).div_const (Real.sqrt eta)
    simpa using this
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' hlb_tendsto hub_tendsto ?_ ?_
  · filter_upwards [Ici_mem_atTop (1 : ℝ)] with x _
    have hp_x : 0 < p x := by unfold p; positivity
    have hm_pos : 0 < mTilde x := (hm_ioi x).1
    have hsand := prop2_item_i_sandwich heta hp_x hm_pos
    have hdf_x : df x = (2 * p x) /
        ((mTilde x / Real.sqrt eta) + Real.sqrt ((mTilde x / Real.sqrt eta) ^ 2 + 4 * eta * p x ^ 2)) :=
      hdf_formula x
    rw [hdf_x]
    exact hsand.1.le
  · filter_upwards [Ici_mem_atTop (1 : ℝ)] with x _
    have hp_x : 0 < p x := by unfold p; positivity
    have hm_pos : 0 < mTilde x := (hm_ioi x).1
    have hsand := prop2_item_i_sandwich heta hp_x hm_pos
    have hdf_x : df x = (2 * p x) /
        ((mTilde x / Real.sqrt eta) + Real.sqrt ((mTilde x / Real.sqrt eta) ^ 2 + 4 * eta * p x ^ 2)) :=
      hdf_formula x
    rw [hdf_x]
    exact hsand.2.le

end JepaScoreProofs
