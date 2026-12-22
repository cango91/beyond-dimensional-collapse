module

public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.SeriesBounds
public import Mathlib.MeasureTheory.Integral.IntegralEqImproper
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-!
# Proposition 1: Inverse-Density Slope Ceiling, Valley-Cliff Bound, and Poincaré Window

Formalization of Proposition 1 (Parts 1–3) and the exact-Gaussianization threshold `c₁(x₀)`
from Section 2.1 and Appendix A of *Beyond Full Rank: Jacobian Volume
Inversion in Gaussianized JEPAs*.
-/

@[expose] public section

open MeasureTheory Set Filter Topology
open scoped Real

namespace JepaScoreProofs

/-! ## Part 1: Epps–Pulley Kernel Bound and Exact `1 / p(x)` Slope Ceiling -/

/-- Standard normal characteristic function and Epps–Pulley weight `φ₀(t) = w(t) = e^{-t²/2}`. -/
noncomputable def phi0 (t : ℝ) : ℝ :=
  Real.exp (-(t ^ 2) / 2)

lemma phi0_pos (t : ℝ) : 0 < phi0 t :=
  Real.exp_pos _

lemma phi0_le_one (t : ℝ) : phi0 t ≤ 1 := by
  unfold phi0
  rw [Real.exp_le_one_iff]
  linarith [sq_nonneg t]

lemma phi0_lt_one_of_ne_zero {t : ℝ} (ht : t ≠ 0) : phi0 t < 1 := by
  unfold phi0
  rw [Real.exp_lt_one_iff]
  have hsq : 0 < t ^ 2 := sq_pos_of_ne_zero ht
  linarith

/-- Population Epps–Pulley first-variation kernel
`Ψ_{f,q}(z) = -4 ∫₀^{t_max} t w(t) Im[(conj(φ(t)) - φ₀(t)) e^{itz}] dt`. -/
noncomputable def psiKernel (tMax : ℝ) (phi : ℝ → ℂ) (z : ℝ) : ℝ :=
  -4 * ∫ t in (0 : ℝ)..tMax,
    t * phi0 t * ((starRingEnd ℂ (phi t) - (phi0 t : ℂ)) * Complex.exp (Complex.I * z * t)).im

lemma hasDerivAt_neg_phi0 (t : ℝ) :
    HasDerivAt (fun s : ℝ ↦ -phi0 s) (t * phi0 t) t := by
  unfold phi0
  have h1 : HasDerivAt (fun s : ℝ ↦ -(s ^ 2) / 2) (-t) t := by
    have hsq : HasDerivAt (fun s : ℝ ↦ s ^ 2) (2 * t) t := by
      simpa [sq] using (hasDerivAt_pow 2 t)
    convert hsq.neg.div_const 2 using 1
    ring
  have hexp : HasDerivAt (fun s : ℝ ↦ Real.exp (-(s ^ 2) / 2))
      (Real.exp (-(t ^ 2) / 2) * (-t)) t :=
    HasDerivAt.comp (h₂ := Real.exp) t (Real.hasDerivAt_exp (-(t ^ 2) / 2)) h1
  convert hexp.neg using 1
  ring

/-- Exact closed-form integral `∫₀^{t_max} t e^{-t²/2} dt = 1 - e^{-t_max²/2}`. -/
theorem integral_t_mul_phi0 (tMax : ℝ) :
    (∫ t in (0 : ℝ)..tMax, t * phi0 t) = 1 - phi0 tMax := by
  have hderiv : ∀ t ∈ uIcc (0 : ℝ) tMax, HasDerivAt (fun s ↦ -phi0 s) (t * phi0 t) t :=
    fun t _ ↦ hasDerivAt_neg_phi0 t
  have hint : IntervalIntegrable (fun t ↦ t * phi0 t) volume 0 tMax := by
    apply Continuous.intervalIntegrable
    unfold phi0
    fun_prop
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv hint]
  simp only [phi0, sq, zero_mul, neg_zero, zero_div, Real.exp_zero]
  ring

/-- Pointwise bound `|Ψ_{f,q}(z)| ≤ 8 (1 - e^{-t_max²/2}) < 8` for any characteristic
function satisfying `‖φ(t)‖ ≤ 1` on `[0, t_max]` with `t_max > 0`. -/
theorem abs_psiKernel_le_and_lt_eight
    {tMax : ℝ} (htMax : 0 < tMax) {phi : ℝ → ℂ}
    (hphi_cont : Continuous phi)
    (hphi_norm : ∀ t ∈ Icc (0 : ℝ) tMax, ‖phi t‖ ≤ 1) (z : ℝ) :
    |psiKernel tMax phi z| ≤ 8 * (1 - phi0 tMax) ∧ 8 * (1 - phi0 tMax) < 8 := by
  have hlt : 8 * (1 - phi0 tMax) < 8 := by linarith [phi0_pos tMax]
  refine ⟨?_, hlt⟩
  unfold psiKernel
  rw [abs_mul, show |(-4 : ℝ)| = 4 by norm_num]
  let g : ℝ → ℝ := fun t ↦
    t * phi0 t * ((starRingEnd ℂ (phi t) - (phi0 t : ℂ)) * Complex.exp (Complex.I * z * t)).im
  have hg_cont : Continuous g := by
    unfold g phi0
    fun_prop
  have h_int_abs : |∫ t in (0 : ℝ)..tMax, g t| ≤ ∫ t in (0 : ℝ)..tMax, 2 * (t * phi0 t) := by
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
          |((starRingEnd ℂ (phi t) - (phi0 t : ℂ)) * Complex.exp (Complex.I * z * t)).im| ≤ 2 := by
        calc
          |((starRingEnd ℂ (phi t) - (phi0 t : ℂ)) * Complex.exp (Complex.I * z * t)).im|
            ≤ ‖(starRingEnd ℂ (phi t) - (phi0 t : ℂ)) * Complex.exp (Complex.I * z * t)‖ :=
              Complex.abs_im_le_norm _
          _ = ‖starRingEnd ℂ (phi t) - (phi0 t : ℂ)‖ * ‖Complex.exp (Complex.I * z * t)‖ :=
              norm_mul _ _
          _ = ‖starRingEnd ℂ (phi t) - (phi0 t : ℂ)‖ * 1 := by
              congr 1
              have harg : Complex.I * (z : ℂ) * (t : ℂ) = ((z * t : ℝ) : ℂ) * Complex.I := by
                push_cast
                ring
              rw [harg, Complex.norm_exp_ofReal_mul_I]
          _ ≤ ‖starRingEnd ℂ (phi t)‖ + ‖(phi0 t : ℂ)‖ := by
              rw [mul_one]
              exact norm_sub_le _ _
          _ = ‖phi t‖ + |phi0 t| := by simp
          _ ≤ 1 + 1 := by
              rw [abs_of_pos (phi0_pos t)]
              linarith [hphi_norm t ht, phi0_le_one t]
          _ = 2 := by norm_num
      linarith [mul_le_mul_of_nonneg_left him htp]
  rw [intervalIntegral.integral_const_mul, integral_t_mul_phi0] at h_int_abs
  linarith

/-- Finite Dirichlet energy `∫ p (f')² < ∞` on a density `p ∈ L¹(ℝ)` (`p > 0`) implies
`p f' ∈ L¹(ℝ)` via AM–GM `2 |p f'| ≤ p + p (f')²`. -/
lemma integrable_density_mul_deriv
    {p df : ℝ → ℝ}
    (hp_pos : ∀ x, 0 < p x)
    (hp_int : Integrable p volume)
    (hdir_int : Integrable (fun x ↦ p x * df x ^ 2) volume)
    (hcont : Continuous (fun x ↦ p x * df x)) :
    Integrable (fun x ↦ p x * df x) volume := by
  refine (hp_int.add hdir_int).mono' hcont.aestronglyMeasurable ?_
  filter_upwards with x
  have hp : 0 < p x := hp_pos x
  simp only [Pi.add_apply, Real.norm_eq_abs, abs_mul, abs_of_pos hp]
  have hsq : 0 ≤ p x * (|df x| - 1) ^ 2 := mul_nonneg hp.le (sq_nonneg _)
  have hsq_eq : df x ^ 2 = |df x| ^ 2 := (sq_abs (df x)).symm
  rw [hsq_eq]
  nlinarith

/-- **Proposition 1, Part 1 (Dual Euler–Lagrange integral representations & exact `1 / p(x)`
slope ceiling, Eqs. 4 & 10).**
From stationarity `(p f*')' = (λ / ((1 - λ) σ_aug²)) q (Ψ ∘ f*)` and finite Dirichlet energy
`∫ p (f*')² < ∞` (with no boundary hypothesis assumed a priori), `p(x) f*'(x) → 0` as `x → ±∞`,
giving both integral formulas in Eq. (10) and the sharp CDF and `1 / p(x)` bounds in Eq. (4). -/
theorem prop1_part1_slope_ceiling
    {lam sigAug Mpsi : ℝ} (hlam0 : 0 < lam) (hlam1 : lam < 1) (hsig : 0 < sigAug)
    (hMpsi : 0 ≤ Mpsi) (hMpsi8 : Mpsi ≤ 8)
    {p q f df psi : ℝ → ℝ}
    (hp_pos : ∀ x, 0 < p x)
    (hp_int : Integrable p volume)
    (hdir_int : Integrable (fun x ↦ p x * df x ^ 2) volume)
    (hq_nonneg : ∀ x, 0 ≤ q x)
    (hq_int : Integrable q volume)
    (hq_mass : ∫ u, q u = 1)
    (hpsi_meas : AEStronglyMeasurable (fun u ↦ psi (f u)) volume)
    (hpsi_bdd : ∀ u, |psi (f u)| ≤ Mpsi)
    (hode : ∀ x, HasDerivAt (fun y ↦ p y * df y)
      ((lam / ((1 - lam) * sigAug ^ 2)) * (q x * psi (f x))) x)
    (x : ℝ) :
    let c := lam / ((1 - lam) * sigAug ^ 2)
    let Fq := ∫ u in Iic x, q u
    (p x * df x = c * ∫ u in Iic x, q u * psi (f u)) ∧
    (p x * df x = -c * ∫ u in Ioi x, q u * psi (f u)) ∧
    |df x| ≤ (Mpsi * lam / ((1 - lam) * sigAug ^ 2)) * (min Fq (1 - Fq) / p x) ∧
    (Mpsi * lam / ((1 - lam) * sigAug ^ 2)) * (min Fq (1 - Fq) / p x) ≤
      (4 * lam / ((1 - lam) * sigAug ^ 2)) * (1 / p x) := by
  intro c Fq
  have hc_pos : 0 < c := by
    change 0 < lam / ((1 - lam) * sigAug ^ 2)
    have h1 : 0 < 1 - lam := sub_pos.mpr hlam1
    positivity
  have hpdf_cont : Continuous (fun y ↦ p y * df y) :=
    continuous_iff_continuousAt.mpr fun y ↦ (hode y).continuousAt
  have hpdf_int : Integrable (fun y ↦ p y * df y) volume :=
    integrable_density_mul_deriv hp_pos hp_int hdir_int hpdf_cont
  have hqpsi_int : Integrable (fun u ↦ q u * psi (f u)) volume := by
    refine (hq_int.const_mul Mpsi).mono' (hq_int.aestronglyMeasurable.mul hpsi_meas) ?_
    filter_upwards with u
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hq_nonneg u)]
    exact (mul_le_mul_of_nonneg_left (hpsi_bdd u) (hq_nonneg u)).trans_eq (mul_comm _ _)
  have hrhs_int : Integrable (fun u ↦ c * (q u * psi (f u))) volume :=
    hqpsi_int.const_mul c
  have hlim_bot : Tendsto (fun y ↦ p y * df y) atBot (𝓝 0) :=
    tendsto_zero_of_hasDerivAt_of_integrableOn_Iic (a := 0)
      (fun y _ ↦ hode y) hrhs_int.integrableOn hpdf_int.integrableOn
  have hlim_top : Tendsto (fun y ↦ p y * df y) atTop (𝓝 0) :=
    tendsto_zero_of_hasDerivAt_of_integrableOn_Ioi (a := 0)
      (fun y _ ↦ hode y) hrhs_int.integrableOn hpdf_int.integrableOn
  have h_left : p x * df x = c * ∫ u in Iic x, q u * psi (f u) := by
    have hftc := integral_Iic_of_hasDerivAt_of_tendsto' (a := x)
      (fun y _ ↦ hode y) hrhs_int.integrableOn hlim_bot
    rw [integral_const_mul, sub_zero] at hftc
    exact hftc.symm
  have h_right : p x * df x = -c * ∫ u in Ioi x, q u * psi (f u) := by
    have hftc := integral_Ioi_of_hasDerivAt_of_tendsto' (a := x)
      (fun y _ ↦ hode y) hrhs_int.integrableOn hlim_top
    rw [integral_const_mul, zero_sub] at hftc
    linarith
  have hFq_compl : ∫ u in Ioi x, q u = 1 - Fq := by
    have hunion : (∫ u in Iic x, q u) + (∫ u in Ioi x, q u) = ∫ u, q u := by
      rw [← setIntegral_union (Iic_disjoint_Ioi le_rfl) measurableSet_Ioi
        hq_int.integrableOn hq_int.integrableOn, Iic_union_Ioi, setIntegral_univ]
    linarith [hq_mass]
  have h_abs_left : |p x * df x| ≤ c * (Mpsi * Fq) := by
    rw [h_left, abs_mul, abs_of_pos hc_pos]
    refine mul_le_mul_of_nonneg_left ?_ hc_pos.le
    calc
      |∫ u in Iic x, q u * psi (f u)|
        ≤ ∫ u in Iic x, ‖q u * psi (f u)‖ := (Real.norm_eq_abs _) ▸ norm_integral_le_integral_norm _
      _ ≤ ∫ u in Iic x, Mpsi * q u := by
          refine integral_mono_ae hqpsi_int.norm.integrableOn
            (hq_int.const_mul Mpsi).integrableOn ?_
          filter_upwards with u
          rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hq_nonneg u), mul_comm Mpsi]
          exact mul_le_mul_of_nonneg_left (hpsi_bdd u) (hq_nonneg u)
      _ = Mpsi * Fq := integral_const_mul Mpsi _
  have h_abs_right : |p x * df x| ≤ c * (Mpsi * (1 - Fq)) := by
    rw [h_right, abs_mul, abs_neg, abs_of_pos hc_pos]
    refine mul_le_mul_of_nonneg_left ?_ hc_pos.le
    calc
      |∫ u in Ioi x, q u * psi (f u)|
        ≤ ∫ u in Ioi x, ‖q u * psi (f u)‖ := (Real.norm_eq_abs _) ▸ norm_integral_le_integral_norm _
      _ ≤ ∫ u in Ioi x, Mpsi * q u := by
          refine integral_mono_ae hqpsi_int.norm.integrableOn
            (hq_int.const_mul Mpsi).integrableOn ?_
          filter_upwards with u
          rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hq_nonneg u), mul_comm Mpsi]
          exact mul_le_mul_of_nonneg_left (hpsi_bdd u) (hq_nonneg u)
      _ = Mpsi * (1 - Fq) := by rw [integral_const_mul, hFq_compl]
  have hp_x : 0 < p x := hp_pos x
  have h_min_fq : min Fq (1 - Fq) ≤ 1 / 2 := by
    rcases min_cases Fq (1 - Fq) with ⟨hmin, hle⟩ | ⟨hmin, hle⟩ <;> linarith
  have hFq_nonneg : 0 ≤ Fq := setIntegral_nonneg measurableSet_Iic (fun u _ ↦ hq_nonneg u)
  have h1Fq_nonneg : 0 ≤ 1 - Fq := by
    rw [← hFq_compl]
    exact setIntegral_nonneg measurableSet_Ioi (fun u _ ↦ hq_nonneg u)
  have hmin_nonneg : 0 ≤ min Fq (1 - Fq) := le_min hFq_nonneg h1Fq_nonneg
  have h_bound1 : |df x| ≤ (Mpsi * lam / ((1 - lam) * sigAug ^ 2)) * (min Fq (1 - Fq) / p x) := by
    have habs_min : |p x * df x| ≤ c * Mpsi * min Fq (1 - Fq) := by
      rcases le_total Fq (1 - Fq) with hle | hle
      · rw [min_eq_left hle]
        linarith
      · rw [min_eq_right hle]
        linarith
    rw [abs_mul, abs_of_pos hp_x] at habs_min
    have hdiv : |df x| ≤ (c * Mpsi * min Fq (1 - Fq)) / p x :=
      (le_div_iff₀' hp_x).mpr habs_min
    refine hdiv.trans_eq ?_
    change (lam / ((1 - lam) * sigAug ^ 2) * Mpsi * min Fq (1 - Fq)) / p x = _
    ring
  have h_bound2 :
      (Mpsi * lam / ((1 - lam) * sigAug ^ 2)) * (min Fq (1 - Fq) / p x) ≤
        (4 * lam / ((1 - lam) * sigAug ^ 2)) * (1 / p x) := by
    have hprod : Mpsi * min Fq (1 - Fq) ≤ 4 := by nlinarith
    have hfac : 0 ≤ lam / ((1 - lam) * sigAug ^ 2) / p x := by
      have h1 : 0 < 1 - lam := sub_pos.mpr hlam1
      positivity
    have hmul := mul_le_mul_of_nonneg_right hprod hfac
    calc
      (Mpsi * lam / ((1 - lam) * sigAug ^ 2)) * (min Fq (1 - Fq) / p x)
        = (Mpsi * min Fq (1 - Fq)) * (lam / ((1 - lam) * sigAug ^ 2) / p x) := by ring
      _ ≤ 4 * (lam / ((1 - lam) * sigAug ^ 2) / p x) := hmul
      _ = (4 * lam / ((1 - lam) * sigAug ^ 2)) * (1 / p x) := by ring
  exact ⟨h_left, h_right, h_bound1, h_bound2⟩

/-- **Derivative-linked form of `prop1_part1_slope_ceiling` (`deriv f`).**
Eliminates any separate candidate `df` by stating the stationary ODE, Dirichlet energy, and
inverse-density slope ceiling directly in terms of Mathlib's `deriv f` for differentiable `f`. -/
theorem prop1_part1_slope_ceiling_of_hasDerivAt
    {lam sigAug Mpsi : ℝ} (hlam0 : 0 < lam) (hlam1 : lam < 1) (hsig : 0 < sigAug)
    (hMpsi : 0 ≤ Mpsi) (hMpsi8 : Mpsi ≤ 8)
    {p q f psi : ℝ → ℝ}
    (hf_diff : Differentiable ℝ f)
    (hp_pos : ∀ x, 0 < p x)
    (hp_int : Integrable p volume)
    (hdir_int : Integrable (fun x ↦ p x * (deriv f x) ^ 2) volume)
    (hq_nonneg : ∀ x, 0 ≤ q x)
    (hq_int : Integrable q volume)
    (hq_mass : ∫ u, q u = 1)
    (hpsi_meas : AEStronglyMeasurable (fun u ↦ psi (f u)) volume)
    (hpsi_bdd : ∀ u, |psi (f u)| ≤ Mpsi)
    (hode : ∀ x, HasDerivAt (fun y ↦ p y * deriv f y)
      ((lam / ((1 - lam) * sigAug ^ 2)) * (q x * psi (f x))) x)
    (x : ℝ) :
    let c := lam / ((1 - lam) * sigAug ^ 2)
    let Fq := ∫ u in Iic x, q u
    HasDerivAt f (deriv f x) x ∧
    (p x * deriv f x = c * ∫ u in Iic x, q u * psi (f u)) ∧
    (p x * deriv f x = -c * ∫ u in Ioi x, q u * psi (f u)) ∧
    |deriv f x| ≤ (Mpsi * lam / ((1 - lam) * sigAug ^ 2)) * (min Fq (1 - Fq) / p x) ∧
    (Mpsi * lam / ((1 - lam) * sigAug ^ 2)) * (min Fq (1 - Fq) / p x) ≤
      (4 * lam / ((1 - lam) * sigAug ^ 2)) * (1 / p x) := by
  exact ⟨(hf_diff x).hasDerivAt,
    prop1_part1_slope_ceiling hlam0 hlam1 hsig hMpsi hMpsi8
      hp_pos hp_int hdir_int hq_nonneg hq_int hq_mass hpsi_meas hpsi_bdd hode x⟩

/-- Continuity of `z ↦ Ψ_{f,q}(z)` for any continuous `φ : ℝ → ℂ` when `0 < t_max`. -/
lemma continuous_psiKernel {tMax : ℝ} (htMax : 0 < tMax) {phi : ℝ → ℂ}
    (hphi_cont : Continuous phi) :
    Continuous (psiKernel tMax phi) := by
  have hint_cont : Continuous (fun z : ℝ ↦ ∫ t in Ioc (0 : ℝ) tMax,
      t * phi0 t * ((starRingEnd ℂ (phi t) - (phi0 t : ℂ)) * Complex.exp (Complex.I * z * t)).im) := by
    let bound : ℝ → ℝ := fun t ↦ |t * phi0 t| * (‖phi t‖ + |phi0 t|)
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
        |((starRingEnd ℂ (phi t) - (phi0 t : ℂ)) * Complex.exp (Complex.I * z * t)).im|
          ≤ ‖(starRingEnd ℂ (phi t) - (phi0 t : ℂ)) * Complex.exp (Complex.I * z * t)‖ :=
            Complex.abs_im_le_norm _
        _ = ‖starRingEnd ℂ (phi t) - (phi0 t : ℂ)‖ * 1 := by
            rw [norm_mul]
            congr 1
            have harg : Complex.I * (z : ℂ) * (t : ℂ) = ((z * t : ℝ) : ℂ) * Complex.I := by
              push_cast; ring
            rw [harg, Complex.norm_exp_ofReal_mul_I]
        _ ≤ ‖phi t‖ + |phi0 t| := by
            rw [mul_one]
            refine (norm_sub_le _ _).trans ?_
            simp
    · filter_upwards with t
      unfold phi0
      fun_prop
  have heq : psiKernel tMax phi = fun z : ℝ ↦ -4 * ∫ t in Ioc (0 : ℝ) tMax,
      t * phi0 t * ((starRingEnd ℂ (phi t) - (phi0 t : ℂ)) * Complex.exp (Complex.I * z * t)).im := by
    ext z
    unfold psiKernel
    rw [intervalIntegral.integral_of_le htMax.le]
  rw [heq]
  exact continuous_const.mul hint_cont

/-- **Kernel- and derivative-linked Proposition 1, Part 1 (`Ψ = psiKernel`, `df = f'`).**
Instantiates `prop1_part1_slope_ceiling` directly on `psiKernel tMax phi` using the proved bound
`abs_psiKernel_le_and_lt_eight` (`Mpsi = 8 (1 - e^{-t_max²/2}) < 8`) and `HasDerivAt f (df x) x`. -/
theorem prop1_part1_slope_ceiling_psiKernel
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
      ((lam / ((1 - lam) * sigAug ^ 2)) * (q x * psiKernel tMax phi (f x))) x)
    (x : ℝ) :
    let c := lam / ((1 - lam) * sigAug ^ 2)
    let Fq := ∫ u in Iic x, q u
    let Mpsi := 8 * (1 - phi0 tMax)
    (p x * df x = c * ∫ u in Iic x, q u * psiKernel tMax phi (f u)) ∧
    (p x * df x = -c * ∫ u in Ioi x, q u * psiKernel tMax phi (f u)) ∧
    |df x| ≤ (Mpsi * lam / ((1 - lam) * sigAug ^ 2)) * (min Fq (1 - Fq) / p x) ∧
    (Mpsi * lam / ((1 - lam) * sigAug ^ 2)) * (min Fq (1 - Fq) / p x) ≤
      (4 * lam / ((1 - lam) * sigAug ^ 2)) * (1 / p x) := by
  have hf_cont : Continuous f := continuous_iff_continuousAt.mpr fun y ↦ (hf_deriv y).continuousAt
  have hpsi_cont : Continuous (fun u ↦ psiKernel tMax phi (f u)) :=
    (continuous_psiKernel htMax hphi_cont).comp hf_cont
  have hM0 : 0 ≤ 8 * (1 - phi0 tMax) := by linarith [phi0_le_one tMax]
  have hM8 : 8 * (1 - phi0 tMax) ≤ 8 :=
    (abs_psiKernel_le_and_lt_eight htMax hphi_cont hphi_norm 0).2.le
  exact prop1_part1_slope_ceiling hlam0 hlam1 hsig hM0 hM8
    hp_pos hp_int hdir_int hq_nonneg hq_int hq_mass
    hpsi_cont.aestronglyMeasurable
    (fun u ↦ (abs_psiKernel_le_and_lt_eight htMax hphi_cont hphi_norm (f u)).1)
    hode x

/-- **Gaussianization threshold `c₁(x₀)` (Section 2.1).**
Exact 1D Gaussianization at `x₀` requires `|f₀'(x₀)| = √(2π) p(x₀) e^{f₀(x₀)²/2} ≥ √(2π) p(x₀)`,
which no stationary point obeying Eq. (4) can attain once
`ρ_inv = ((1 - λ) / λ) (σ_aug / σ_mode)² > 4 / (√(2π) σ_mode² p(x₀)²)`. -/
theorem no_exact_gaussianization_above_c1
    {lam sigAug sigMode px0 f0x0 dfStar : ℝ}
    (hlam0 : 0 < lam) (hlam1 : lam < 1) (hsig : 0 < sigAug) (hmode : 0 < sigMode)
    (hpx0 : 0 < px0)
    (hceil : |dfStar| ≤ (4 * lam / ((1 - lam) * sigAug ^ 2)) * (1 / px0))
    (hrho : ((1 - lam) / lam) * (sigAug / sigMode) ^ 2 >
      4 / (Real.sqrt (2 * Real.pi) * sigMode ^ 2 * px0 ^ 2)) :
    |dfStar| < Real.sqrt (2 * Real.pi) * px0 * Real.exp (f0x0 ^ 2 / 2) := by
  have h1lam : 0 < 1 - lam := sub_pos.mpr hlam1
  have hsqrt : 0 < Real.sqrt (2 * Real.pi) := Real.sqrt_pos.mpr (by positivity)
  have hexp_ge : 1 ≤ Real.exp (f0x0 ^ 2 / 2) := by
    rw [Real.one_le_exp_iff]
    positivity
  have hceil_lt : (4 * lam / ((1 - lam) * sigAug ^ 2)) * (1 / px0) <
      Real.sqrt (2 * Real.pi) * px0 := by
    have hprod_gt : ((1 - lam) * sigAug ^ 2) * (Real.sqrt (2 * Real.pi) * px0 ^ 2) > 4 * lam := by
      have h1 : (((1 - lam) / lam) * (sigAug / sigMode) ^ 2) *
          (lam * (Real.sqrt (2 * Real.pi) * sigMode ^ 2 * px0 ^ 2)) >
          (4 / (Real.sqrt (2 * Real.pi) * sigMode ^ 2 * px0 ^ 2)) *
          (lam * (Real.sqrt (2 * Real.pi) * sigMode ^ 2 * px0 ^ 2)) :=
        mul_lt_mul_of_pos_right hrho (by positivity)
      have hne_lam : lam ≠ 0 := hlam0.ne'
      have hne_mode : sigMode ≠ 0 := hmode.ne'
      have hne_den : Real.sqrt (2 * Real.pi) * sigMode ^ 2 * px0 ^ 2 ≠ 0 := by positivity
      have lhs_eq : (((1 - lam) / lam) * (sigAug / sigMode) ^ 2) *
          (lam * (Real.sqrt (2 * Real.pi) * sigMode ^ 2 * px0 ^ 2)) =
          ((1 - lam) * sigAug ^ 2) * (Real.sqrt (2 * Real.pi) * px0 ^ 2) := by
        field_simp
      have rhs_eq : (4 / (Real.sqrt (2 * Real.pi) * sigMode ^ 2 * px0 ^ 2)) *
          (lam * (Real.sqrt (2 * Real.pi) * sigMode ^ 2 * px0 ^ 2)) = 4 * lam := by
        field_simp
      linarith
    rw [div_mul_div_comm, mul_one, div_lt_iff₀ (by positivity)]
    nlinarith
  have htarget_ge : Real.sqrt (2 * Real.pi) * px0 ≤
      Real.sqrt (2 * Real.pi) * px0 * Real.exp (f0x0 ^ 2 / 2) :=
    le_mul_of_one_le_right (by positivity) hexp_ge
  exact hceil.trans_lt (hceil_lt.trans_le htarget_ge)

/-- **Zero-force non-stationarity of exact Gaussianization for all `ρ_inv > 0` (Section 2.1).**
At population `B = ∞`, any map achieving exact standard-normal characteristic function
`φ(t) = φ₀(t)` satisfies `Ψ_{f,q}(z) = 0` identically (`Mpsi = 0`), forcing every finite-energy
stationary point of `J_SIGReg` to have `f'(x) = 0` everywhere; hence exact Gaussianization
(`|f₀'(x₀)| ≥ √(2π) p(x₀) > 0`) is non-stationary for every `λ ∈ (0, 1)` and `σ_aug > 0`,
whereas `c₁(x₀)` is the distribution-free worst-case envelope over arbitrary `φ`. -/
theorem no_exact_gaussianization_stationary_any_pos_sig
    {lam sigAug tMax : ℝ} (hlam0 : 0 < lam) (hlam1 : lam < 1) (hsig : 0 < sigAug)
    {p q f df : ℝ → ℝ}
    (hp_pos : ∀ x, 0 < p x)
    (hp_int : Integrable p volume)
    (hdir_int : Integrable (fun x ↦ p x * df x ^ 2) volume)
    (hq_nonneg : ∀ x, 0 ≤ q x)
    (hq_int : Integrable q volume)
    (hq_mass : ∫ u, q u = 1)
    (hode : ∀ x, HasDerivAt (fun y ↦ p y * df y)
      ((lam / ((1 - lam) * sigAug ^ 2)) *
        (q x * psiKernel tMax (fun t ↦ (phi0 t : ℂ)) (f x))) x)
    (x0 f0x0 : ℝ) :
    (∀ z, psiKernel tMax (fun t ↦ (phi0 t : ℂ)) z = 0) ∧
    df x0 = 0 ∧
    |df x0| < Real.sqrt (2 * Real.pi) * p x0 * Real.exp (f0x0 ^ 2 / 2) := by
  have hpsi_zero : ∀ z, psiKernel tMax (fun t ↦ (phi0 t : ℂ)) z = 0 := by
    intro z
    unfold psiKernel
    simp
  have hdf0 : df x0 = 0 := by
    have hceil := (prop1_part1_slope_ceiling hlam0 hlam1 hsig le_rfl (by norm_num)
      hp_pos hp_int hdir_int hq_nonneg hq_int hq_mass
      (by simpa [hpsi_zero] using aestronglyMeasurable_const)
      (fun u ↦ by simp [hpsi_zero]) hode x0).2.2.1
    simp only [zero_mul, zero_div] at hceil
    exact abs_nonpos_iff.mp hceil
  have hpos_target : 0 < Real.sqrt (2 * Real.pi) * p x0 * Real.exp (f0x0 ^ 2 / 2) := by
    have h1 : 0 < Real.sqrt (2 * Real.pi) := Real.sqrt_pos.mpr (by positivity)
    have h2 : 0 < p x0 := hp_pos x0
    have h3 : 0 < Real.exp (f0x0 ^ 2 / 2) := Real.exp_pos _
    positivity
  refine ⟨hpsi_zero, hdf0, ?_⟩
  simpa [hdf0] using hpos_target

/-! ## Part 2: Inter-Mode Valley-Cliff Bound -/

/-- **Proposition 1, Part 2 (Valley-cliff bound, Eqs. 5 & 11).**
If two mode cores `I₁ = [m₁ - r, m₁ + r]` and `I₂ = [m₂ - r, m₂ + r]` (`r > 0`,
`m₁ + r < m₂ - r`) have density `p(x) ≥ p_mode > 0`, `|f*(x)'| ≤ 4λ / ((1-λ)σ_aug² p(x))`,
mode separation `|f*(m₂) - f*(m₁)| ≥ Δ > 0`, and `M_mode < Δ / (m₂ - m₁)`, then there exists
an inter-mode valley point `x_val ∈ (m₁ + r, m₂ - r)` obeying Eq. (5). -/
theorem prop1_part2_valley_cliff
    {lam sigAug pMode m1 m2 r Delta : ℝ}
    (hlam0 : 0 < lam) (hlam1 : lam < 1) (hsig : 0 < sigAug) (hpMode : 0 < pMode)
    (hr : 0 < r) (hsep_cores : m1 + r < m2 - r) (_hDelta : 0 < Delta)
    {p f df : ℝ → ℝ}
    (hf_deriv : ∀ x, HasDerivAt f (df x) x)
    (hdf_cont : Continuous df)
    (hceil : ∀ x, |df x| ≤ (4 * lam / ((1 - lam) * sigAug ^ 2)) * (1 / p x))
    (hp_cores : ∀ x ∈ Icc (m1 - r) (m1 + r) ∪ Icc (m2 - r) (m2 + r), pMode ≤ p x)
    (hsep_modes : Delta ≤ |f m2 - f m1|)
    (hM_lt : (4 * lam / ((1 - lam) * sigAug ^ 2 * pMode)) < Delta / (m2 - m1)) :
    let Mmode := 4 * lam / ((1 - lam) * sigAug ^ 2 * pMode)
    ∃ xVal ∈ Ioo (m1 + r) (m2 - r),
      (Delta - 2 * r * Mmode) / (m2 - m1 - 2 * r) ≤ |df xVal| ∧
      Mmode < (Delta - 2 * r * Mmode) / (m2 - m1 - 2 * r) ∧
      ∀ x ∈ Icc (m1 - r) (m1 + r) ∪ Icc (m2 - r) (m2 + r), |df x| ≤ Mmode := by
  intro Mmode
  have h1lam : 0 < 1 - lam := sub_pos.mpr hlam1
  have hcore_cap : ∀ x ∈ Icc (m1 - r) (m1 + r) ∪ Icc (m2 - r) (m2 + r), |df x| ≤ Mmode := by
    intro x hx
    have hpx_ge : pMode ≤ p x := hp_cores x hx
    calc
      |df x| ≤ (4 * lam / ((1 - lam) * sigAug ^ 2)) * (1 / p x) := hceil x
      _ ≤ (4 * lam / ((1 - lam) * sigAug ^ 2)) * (1 / pMode) := by
          refine mul_le_mul_of_nonneg_left ?_ (by positivity)
          exact one_div_le_one_div_of_le hpMode hpx_ge
      _ = Mmode := by
          change (4 * lam / ((1 - lam) * sigAug ^ 2)) * (1 / pMode) =
            4 * lam / ((1 - lam) * sigAug ^ 2 * pMode)
          field_simp
  have h_left_drift : |f (m1 + r) - f m1| ≤ r * Mmode := by
    have hftc : ∫ x in m1..(m1 + r), df x = f (m1 + r) - f m1 :=
      intervalIntegral.integral_eq_sub_of_hasDerivAt
        (fun x _ ↦ hf_deriv x) (hdf_cont.intervalIntegrable _ _)
    rw [← hftc]
    refine (intervalIntegral.abs_integral_le_integral_abs (by linarith)).trans ?_
    have hmono : (∫ x in m1..(m1 + r), |df x|) ≤ ∫ x in m1..(m1 + r), Mmode := by
      apply intervalIntegral.integral_mono_on (by linarith)
        (hdf_cont.abs.intervalIntegrable _ _) intervalIntegrable_const
      intro x hx
      exact hcore_cap x (Or.inl ⟨by linarith [hx.1], hx.2⟩)
    simpa [intervalIntegral.integral_const, smul_eq_mul] using hmono
  have h_right_drift : |f m2 - f (m2 - r)| ≤ r * Mmode := by
    have hftc : ∫ x in (m2 - r)..m2, df x = f m2 - f (m2 - r) :=
      intervalIntegral.integral_eq_sub_of_hasDerivAt
        (fun x _ ↦ hf_deriv x) (hdf_cont.intervalIntegrable _ _)
    rw [← hftc]
    refine (intervalIntegral.abs_integral_le_integral_abs (by linarith)).trans ?_
    have hmono : (∫ x in (m2 - r)..m2, |df x|) ≤ ∫ x in (m2 - r)..m2, Mmode := by
      apply intervalIntegral.integral_mono_on (by linarith)
        (hdf_cont.abs.intervalIntegrable _ _) intervalIntegrable_const
      intro x hx
      exact hcore_cap x (Or.inr ⟨hx.1, by linarith [hx.2]⟩)
    simpa [intervalIntegral.integral_const, smul_eq_mul] using hmono
  have h_inner_sep : Delta - 2 * r * Mmode ≤ |f (m2 - r) - f (m1 + r)| := by
    have h1 : |f m2 - f m1| ≤ |f m2 - f (m2 - r)| + |f (m2 - r) - f m1| :=
      abs_sub_le (f m2) (f (m2 - r)) (f m1)
    have h2 : |f (m2 - r) - f m1| ≤ |f (m2 - r) - f (m1 + r)| + |f (m1 + r) - f m1| :=
      abs_sub_le (f (m2 - r)) (f (m1 + r)) (f m1)
    linarith
  have hf_cont : ContinuousOn f (Icc (m1 + r) (m2 - r)) :=
    (continuous_iff_continuousAt.mpr fun x ↦ (hf_deriv x).continuousAt).continuousOn
  obtain ⟨xVal, hxVal_mem, hxVal_eq⟩ := exists_hasDerivAt_eq_slope f df hsep_cores
    hf_cont (fun x _ ↦ hf_deriv x)
  have hlen_pos : 0 < m2 - m1 - 2 * r := by linarith
  have hlen_eq : (m2 - r) - (m1 + r) = m2 - m1 - 2 * r := by ring
  have hslope_ge : (Delta - 2 * r * Mmode) / (m2 - m1 - 2 * r) ≤ |df xVal| := by
    rw [hxVal_eq, hlen_eq, abs_div, abs_of_pos hlen_pos]
    exact div_le_div_of_nonneg_right h_inner_sep hlen_pos.le
  have hstrict_gt : Mmode < (Delta - 2 * r * Mmode) / (m2 - m1 - 2 * r) := by
    rw [lt_div_iff₀ hlen_pos]
    have hm2m1_pos : 0 < m2 - m1 := by linarith
    have hM_mul : Mmode * (m2 - m1) < Delta := (lt_div_iff₀ hm2m1_pos).mp hM_lt
    linarith
  exact ⟨xVal, hxVal_mem, hslope_ge, hstrict_gt, hcore_cap⟩

/-! ## Part 3: Poincaré Amplitude Non-Collapse Window -/

/-- Window constant `C_{t_max} = ∫₀^{t_max} t² w(t) (1 - φ₀(t)) dt`. -/
noncomputable def cTmax (tMax : ℝ) : ℝ :=
  ∫ t in (0 : ℝ)..tMax, t ^ 2 * phi0 t * (1 - phi0 t)

/-- Collapse constant `C̃_{t_max} = ∫₀^{t_max} t² w(t) dt`. -/
noncomputable def cTildeTmax (tMax : ℝ) : ℝ :=
  ∫ t in (0 : ℝ)..tMax, t ^ 2 * phi0 t

/-- Population 1D SIGReg variational functional `J_SIGReg[f]` (Eq. 3) for `q = p`,
written with real/imaginary characteristic-function components
`φ_{f#p}(t) = (∫ p cos(t f)) + i (∫ p sin(t f))`. -/
noncomputable def jSigReg (lam sigAug tMax : ℝ) (p f df : ℝ → ℝ) : ℝ :=
  ((1 - lam) / 2) * sigAug ^ 2 * (∫ x, p x * df x ^ 2) +
    2 * lam * ∫ t in (0 : ℝ)..tMax,
      phi0 t * (((∫ x, p x * Real.cos (t * f x)) - phi0 t) ^ 2 +
        (∫ x, p x * Real.sin (t * f x)) ^ 2)

lemma jSigReg_zero {lam sigAug tMax : ℝ} {p : ℝ → ℝ} (hp_mass : ∫ x, p x = 1) :
    jSigReg lam sigAug tMax p (fun _ ↦ 0) (fun _ ↦ 0) =
      2 * lam * ∫ t in (0 : ℝ)..tMax, phi0 t * (1 - phi0 t) ^ 2 := by
  unfold jSigReg
  simp only [mul_zero, Real.cos_zero, mul_one, hp_mass, Real.sin_zero]
  have h0 : (0 : ℝ) ^ 2 = 0 := by norm_num
  simp only [h0, mul_zero, integral_zero, zero_add, add_zero]

lemma continuous_int_cos {p f : ℝ → ℝ} (hp_nonneg : ∀ x, 0 ≤ p x)
    (hp_int : Integrable p volume) (hf_meas : AEStronglyMeasurable f volume) :
    Continuous (fun t : ℝ ↦ ∫ x, p x * Real.cos (t * f x)) := by
  refine continuous_of_dominated ?_ ?_ hp_int ?_
  · intro t
    exact hp_int.aestronglyMeasurable.mul
      (Real.continuous_cos.comp_aestronglyMeasurable (hf_meas.const_mul t))
  · intro t
    filter_upwards with x
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hp_nonneg x)]
    exact mul_le_of_le_one_right (hp_nonneg x) (Real.abs_cos_le_one _)
  · filter_upwards with x
    fun_prop

lemma continuous_int_sin {p f : ℝ → ℝ} (hp_nonneg : ∀ x, 0 ≤ p x)
    (hp_int : Integrable p volume) (hf_meas : AEStronglyMeasurable f volume) :
    Continuous (fun t : ℝ ↦ ∫ x, p x * Real.sin (t * f x)) := by
  refine continuous_of_dominated ?_ ?_ hp_int ?_
  · intro t
    exact hp_int.aestronglyMeasurable.mul
      (Real.continuous_sin.comp_aestronglyMeasurable (hf_meas.const_mul t))
  · intro t
    filter_upwards with x
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hp_nonneg x)]
    exact mul_le_of_le_one_right (hp_nonneg x) (Real.abs_sin_le_one _)
  · filter_upwards with x
    fun_prop

/-- **Proposition 1, Part 3a (Zero map uniquely minimizes `J_SIGReg` over constants).**
For any nonzero constant `c ≠ 0` and `t_max > 0`, `J_SIGReg[c] > J_SIGReg[0]`. -/
theorem prop1_part3_zero_unique_min_constants
    {lam sigAug tMax c : ℝ} (hlam0 : 0 < lam) (htMax : 0 < tMax) (hc : c ≠ 0)
    {p : ℝ → ℝ} (hp_mass : ∫ x, p x = 1) :
    jSigReg lam sigAug tMax p (fun _ ↦ 0) (fun _ ↦ 0) <
      jSigReg lam sigAug tMax p (fun _ ↦ c) (fun _ ↦ 0) := by
  rw [jSigReg_zero hp_mass]
  unfold jSigReg
  have h0 : (0 : ℝ) ^ 2 = 0 := by norm_num
  simp only [h0, mul_zero, integral_zero, zero_add]
  refine mul_lt_mul_of_pos_left ?_ (by positivity)
  have hcos_c (t : ℝ) : (∫ x, p x * Real.cos (t * c)) = Real.cos (t * c) := by
    simp_rw [mul_comm (p _) (Real.cos (t * c)), integral_const_mul, hp_mass, mul_one]
  have hsin_c (t : ℝ) : (∫ x, p x * Real.sin (t * c)) = Real.sin (t * c) := by
    simp_rw [mul_comm (p _) (Real.sin (t * c)), integral_const_mul, hp_mass, mul_one]
  simp_rw [hcos_c, hsin_c]
  let f0 : ℝ → ℝ := fun t ↦ phi0 t * (1 - phi0 t) ^ 2
  let fc : ℝ → ℝ := fun t ↦
    phi0 t * ((Real.cos (t * c) - phi0 t) ^ 2 + Real.sin (t * c) ^ 2)
  have hdiff_eq : ∀ t, fc t - f0 t = 2 * (phi0 t) ^ 2 * (1 - Real.cos (t * c)) := by
    intro t
    unfold fc f0
    have htrig : Real.cos (t * c) ^ 2 + Real.sin (t * c) ^ 2 = 1 :=
      Real.cos_sq_add_sin_sq (t * c)
    linear_combination phi0 t * htrig
  have hf0_cont : Continuous f0 := by unfold f0 phi0; fun_prop
  have hfc_cont : Continuous fc := by unfold fc phi0; fun_prop
  rw [← sub_pos, ← intervalIntegral.integral_sub (hfc_cont.intervalIntegrable _ _)
    (hf0_cont.intervalIntegrable _ _)]
  let t0 := min (tMax / 2) (Real.pi / (2 * |c|))
  have hc_abs : 0 < |c| := abs_pos.mpr hc
  have ht0_pos : 0 < t0 := lt_min (half_pos htMax) (div_pos Real.pi_pos (by positivity))
  have ht0_lt : t0 < tMax := (min_le_left _ _).trans_lt (half_lt_self htMax)
  have ht0c_abs : |t0 * c| ≤ Real.pi / 2 := by
    rw [abs_mul, abs_of_pos ht0_pos]
    have hle : t0 ≤ Real.pi / (2 * |c|) := min_le_right _ _
    calc
      t0 * |c| ≤ (Real.pi / (2 * |c|)) * |c| := mul_le_mul_of_nonneg_right hle hc_abs.le
      _ = Real.pi / 2 := by
          have hcne : |c| ≠ 0 := hc_abs.ne'
          field_simp
  have ht0c_ne : t0 * c ≠ 0 := mul_ne_zero ht0_pos.ne' hc
  have hcos_lt : Real.cos (t0 * c) < 1 := by
    have hbound := Real.cos_le_one_sub_mul_cos_sq (x := t0 * c) (by linarith [Real.pi_pos])
    have hpos_term : 0 < 2 / Real.pi ^ 2 * (t0 * c) ^ 2 := by
      have hsq : 0 < (t0 * c) ^ 2 := sq_pos_of_ne_zero ht0c_ne
      positivity
    linarith
  have hpos_at_t0 : 0 < fc t0 - f0 t0 := by
    rw [hdiff_eq t0]
    have hp0 : 0 < phi0 t0 := phi0_pos t0
    have h1cos : 0 < 1 - Real.cos (t0 * c) := sub_pos.mpr hcos_lt
    positivity
  rw [intervalIntegral.integral_of_le htMax.le]
  exact (setIntegral_pos_iff_support_of_nonneg_ae
    (Filter.Eventually.of_forall fun t ↦ by
      simp only [Pi.zero_apply, Pi.sub_apply]
      rw [hdiff_eq t]
      have hp0 : 0 ≤ (phi0 t) ^ 2 := sq_nonneg _
      have h1cos : 0 ≤ 1 - Real.cos (t * c) := sub_nonneg.mpr (Real.cos_le_one _)
      positivity)
    ((hfc_cont.sub hf0_cont).integrableOn_Ioc)).mpr <| by
      have hcont_diff : Continuous (fun t ↦ fc t - f0 t) := hfc_cont.sub hf0_cont
      have hopen : IsOpen {t | 0 < fc t - f0 t} := isOpen_lt continuous_const hcont_diff
      obtain ⟨δ, hδ_pos, hδ_sub⟩ := Metric.isOpen_iff.mp hopen t0 hpos_at_t0
      let a := max 0 (t0 - δ / 2)
      let b := min tMax (t0 + δ / 2)
      have hab : a < b := by
        unfold a b
        exact max_lt (lt_min htMax (by linarith)) (lt_min (by linarith) (by linarith))
      have hsub : Ioo a b ⊆ Function.support (fc - f0) ∩ Ioc 0 tMax := by
        intro t ht
        refine ⟨?_, ⟨(le_max_left 0 _).trans_lt ht.1, ht.2.le.trans (min_le_left _ _)⟩⟩
        rw [Function.mem_support, Pi.sub_apply]
        have hball : t ∈ Metric.ball t0 δ := by
          rw [Metric.mem_ball, Real.dist_eq, abs_lt]
          constructor
          · have : t0 - δ / 2 < t := (le_max_right 0 _).trans_lt ht.1
            linarith
          · have : t < t0 + δ / 2 := ht.2.trans_le (min_le_right _ _)
            linarith
        exact (hδ_sub hball).ne'
      have hmeas_pos : (0 : ENNReal) < volume (Ioo a b) := by
        rw [Real.volume_Ioo]
        exact ENNReal.ofReal_pos.mpr (sub_pos.mpr hab)
      exact hmeas_pos.trans_le (measure_mono hsub)

/-- **Proposition 1, Part 3b (Suboptimality of all constants below the lower Poincaré threshold,
Eq. 12).**
For any bounded zero-mean perturbation `g ∈ H¹(p) ∩ L^∞` (`|g| ≤ M`, `∫ p g = 0`, `Var_p(g) > 0`)
satisfying `(1 - λ) σ_aug² ∫ p (g')² < 4 λ C_{t_max} Var_p(g)` (which holds whenever
`(1 - λ) σ_aug² / λ < 4 C_{t_max} / C_P(p)` by the infimum definition of `C_P(p)`), there exists
`ε > 0` such that `J_SIGReg[ε g] < J_SIGReg[0]`. -/
theorem prop1_part3_noncollapse_below_window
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
      4 * lam * cTmax tMax * (∫ x, p x * g x ^ 2)) :
    ∃ eps > 0,
      jSigReg lam sigAug tMax p (fun x ↦ eps * g x) (fun x ↦ eps * dg x) <
        jSigReg lam sigAug tMax p (fun _ ↦ 0) (fun _ ↦ 0) := by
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
  have gap_pos : 0 < 4 * lam * cTmax tMax * V - (1 - lam) * sigAug ^ 2 * D := sub_pos.mpr hwin
  let eps := min 1 ((4 * lam * cTmax tMax * V - (1 - lam) * sigAug ^ 2 * D) /
    (8 * lam * tMax * R_coef))
  have heps_pos : 0 < eps := lt_min zero_lt_one (by positivity)
  have heps_le1 : eps ≤ 1 := min_le_left _ _
  refine ⟨eps, heps_pos, ?_⟩
  rw [jSigReg_zero hp_mass]
  unfold jSigReg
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
  have h_ptwise : ∀ t ∈ Icc (0 : ℝ) tMax,
      phi0 t * ((alpha t - phi0 t) ^ 2 + beta t ^ 2) - phi0 t * (1 - phi0 t) ^ 2 ≤
        -(eps ^ 2 * V) * (t ^ 2 * phi0 t * (1 - phi0 t)) + eps ^ 4 * R_coef := by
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
    have halpha_sub : alpha t - 1 ≤
        -(eps ^ 2 * t ^ 2 / 2) * V + (eps ^ 4 * t ^ 4 / 24) * M ^ 4 := by
      have h1 : alpha t - 1 = ∫ x, (p x * Real.cos (t * (eps * g x)) - p x) := by
        unfold alpha
        rw [← hp_mass, ← integral_sub hcos_int hp_int]
      rw [h1]
      let ub : ℝ → ℝ := fun x ↦
        -(eps ^ 2 * t ^ 2 / 2) * (p x * g x ^ 2) + (eps ^ 4 * t ^ 4 / 24) * M ^ 4 * p x
      have hub_int : Integrable ub volume :=
        (hg2_int.const_mul _).add (hp_int.const_mul _)
      have hle_int : (∫ x, (p x * Real.cos (t * (eps * g x)) - p x)) ≤ ∫ x, ub x := by
        refine integral_mono_ae (hcos_int.sub hp_int) hub_int ?_
        filter_upwards with x
        unfold ub
        have hcos4 := Real.cos_le_one_sub_sq_div_two_add_pow_four (t * (eps * g x))
        have hg4_le : g x ^ 4 ≤ M ^ 4 := by
          have hpow := pow_le_pow_left₀ (abs_nonneg (g x)) (hg_bdd x) 4
          simpa [Even.pow_abs (by decide : Even 4)] using hpow
        have h1_pt : p x * Real.cos (t * (eps * g x)) - p x ≤
            p x * (-(t * (eps * g x)) ^ 2 / 2 + (t * (eps * g x)) ^ 4 / 24) := by
          have := mul_le_mul_of_nonneg_left hcos4 (hp_nonneg x)
          linarith
        have h2_pt : p x * (-(t * (eps * g x)) ^ 2 / 2 + (t * (eps * g x)) ^ 4 / 24) ≤
            -(eps ^ 2 * t ^ 2 / 2) * (p x * g x ^ 2) + (eps ^ 4 * t ^ 4 / 24) * M ^ 4 * p x := by
          have hnonneg : 0 ≤ (eps ^ 4 * t ^ 4 / 24) * p x := by
            have : 0 ≤ p x := hp_nonneg x
            positivity
          have hterm4 := mul_le_mul_of_nonneg_left hg4_le hnonneg
          linarith [show p x * (-(t * (eps * g x)) ^ 2 / 2 + (t * (eps * g x)) ^ 4 / 24) =
            -(eps ^ 2 * t ^ 2 / 2) * (p x * g x ^ 2) + (eps ^ 4 * t ^ 4 / 24) * p x * g x ^ 4 by
              ring,
            show (eps ^ 4 * t ^ 4 / 24) * p x * M ^ 4 =
              (eps ^ 4 * t ^ 4 / 24) * M ^ 4 * p x by ring]
        exact h1_pt.trans h2_pt
      have hub_val : ∫ x, ub x = -(eps ^ 2 * t ^ 2 / 2) * V + (eps ^ 4 * t ^ 4 / 24) * M ^ 4 := by
        unfold ub
        rw [integral_add (hg2_int.const_mul _) (hp_int.const_mul _),
          integral_const_mul, integral_const_mul, hp_mass, mul_one]
      exact hle_int.trans_eq hub_val
    have halpha_abs : |alpha t - 1| ≤ (eps ^ 2 * t ^ 2 / 2) * M ^ 2 := by
      have h1 : alpha t - 1 = ∫ x, (p x * Real.cos (t * (eps * g x)) - p x) := by
        unfold alpha
        rw [← hp_mass, ← integral_sub hcos_int hp_int]
      rw [h1]
      calc
        |∫ x, (p x * Real.cos (t * (eps * g x)) - p x)|
          ≤ ∫ x, ‖p x * Real.cos (t * (eps * g x)) - p x‖ := (Real.norm_eq_abs _) ▸ norm_integral_le_integral_norm _
        _ ≤ ∫ x, ((eps ^ 2 * t ^ 2 / 2) * M ^ 2) * p x := by
            refine integral_mono_ae (hcos_int.sub hp_int).norm (hp_int.const_mul _) ?_
            filter_upwards with x
            rw [Real.norm_eq_abs]
            have hcos_le1 : Real.cos (t * (eps * g x)) ≤ 1 := Real.cos_le_one _
            have hcos_ge : 1 - (t * (eps * g x)) ^ 2 / 2 ≤ Real.cos (t * (eps * g x)) :=
              Real.one_sub_sq_div_two_le_cos
            have habs_cos : |p x * Real.cos (t * (eps * g x)) - p x| ≤
                p x * ((t * (eps * g x)) ^ 2 / 2) := by
              have hnonpos : p x * Real.cos (t * (eps * g x)) - p x ≤ 0 := by
                nlinarith [hp_nonneg x]
              rw [abs_of_nonpos hnonpos]
              nlinarith [hp_nonneg x]
            have hg2_le : g x ^ 2 ≤ M ^ 2 :=
              sq_le_sq.mpr (by rw [abs_of_pos hM]; exact hg_bdd x)
            have hstep : p x * ((t * (eps * g x)) ^ 2 / 2) ≤
                ((eps ^ 2 * t ^ 2 / 2) * M ^ 2) * p x := by
              have hc : 0 ≤ (eps ^ 2 * t ^ 2 / 2) * p x := by
                have := hp_nonneg x; positivity
              have := mul_le_mul_of_nonneg_left hg2_le hc
              linarith [show p x * ((t * (eps * g x)) ^ 2 / 2) =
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
              have := mul_le_mul_of_nonneg_left (hg_bdd x) (mul_nonneg ht0 heps_pos.le)
              linarith
            have hpow3 : |t * (eps * g x)| ^ 3 ≤ (eps * t * M) ^ 3 :=
              pow_le_pow_left₀ (abs_nonneg _) habs_arg 3
            have hstep : |t * (eps * g x) - Real.sin (t * (eps * g x))| ≤
                (eps ^ 3 * t ^ 3 / 6) * M ^ 3 := by
              linarith [show (eps * t * M) ^ 3 / 6 = (eps ^ 3 * t ^ 3 / 6) * M ^ 3 by ring]
            exact (mul_le_mul_of_nonneg_left hstep (hp_nonneg x)).trans_eq (mul_comm _ _)
        _ = (eps ^ 3 * t ^ 3 / 6) * M ^ 3 := by rw [integral_const_mul, hp_mass, mul_one]
    -- Combine the three bounds into the identity `2 φ₀ (1 - φ₀) (α - 1) + φ₀ (α - 1)² + φ₀ β²`.
    have halg : phi0 t * ((alpha t - phi0 t) ^ 2 + beta t ^ 2) - phi0 t * (1 - phi0 t) ^ 2 =
        2 * phi0 t * (1 - phi0 t) * (alpha t - 1) +
          phi0 t * (alpha t - 1) ^ 2 + phi0 t * beta t ^ 2 := by ring
    rw [halg]
    have hp0_pos : 0 < phi0 t := phi0_pos t
    have hp0_le1 : phi0 t ≤ 1 := phi0_le_one t
    have h1p0_nonneg : 0 ≤ 1 - phi0 t := sub_nonneg.mpr hp0_le1
    have h1p0_le1 : 1 - phi0 t ≤ 1 := by linarith
    have ht4_le : t ^ 4 ≤ tMax ^ 4 := pow_le_pow_left₀ ht0 htM 4
    have ht6_le : t ^ 6 ≤ tMax ^ 6 := pow_le_pow_left₀ ht0 htM 6
    have heps6_le : eps ^ 6 ≤ eps ^ 4 := by
      have h2 : eps ^ 2 ≤ 1 := by nlinarith [heps_pos, heps_le1]
      nlinarith [pow_nonneg heps_pos.le 4]
    have hterm1 : 2 * phi0 t * (1 - phi0 t) * (alpha t - 1) ≤
        -(eps ^ 2 * V) * (t ^ 2 * phi0 t * (1 - phi0 t)) +
          eps ^ 4 * (M ^ 4 / 12 * tMax ^ 4) := by
      have hm1 := mul_le_mul_of_nonneg_left halpha_sub (by positivity : 0 ≤ 2 * phi0 t * (1 - phi0 t))
      have h_coeff : phi0 t * (1 - phi0 t) ≤ 1 := by nlinarith
      have h_rem : 2 * phi0 t * (1 - phi0 t) * ((eps ^ 4 * t ^ 4 / 24) * M ^ 4) ≤
          eps ^ 4 * (M ^ 4 / 12 * tMax ^ 4) := by
        have h_nonneg : 0 ≤ eps ^ 4 * M ^ 4 / 12 := by positivity
        have h_a : phi0 t * (1 - phi0 t) * t ^ 4 ≤ 1 * tMax ^ 4 :=
          mul_le_mul h_coeff ht4_le (by positivity) zero_le_one
        linarith [mul_le_mul_of_nonneg_left h_a h_nonneg]
      linarith [show 2 * phi0 t * (1 - phi0 t) * (-(eps ^ 2 * t ^ 2 / 2) * V +
          (eps ^ 4 * t ^ 4 / 24) * M ^ 4) =
          -(eps ^ 2 * V) * (t ^ 2 * phi0 t * (1 - phi0 t)) +
          2 * phi0 t * (1 - phi0 t) * ((eps ^ 4 * t ^ 4 / 24) * M ^ 4) by ring]
    have hterm2 : phi0 t * (alpha t - 1) ^ 2 ≤ eps ^ 4 * (M ^ 4 / 4 * tMax ^ 4) := by
      have hsq_le : (alpha t - 1) ^ 2 ≤ ((eps ^ 2 * t ^ 2 / 2) * M ^ 2) ^ 2 := by
        simpa [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) halpha_abs 2
      calc
        phi0 t * (alpha t - 1) ^ 2 ≤ 1 * ((eps ^ 2 * t ^ 2 / 2) * M ^ 2) ^ 2 :=
          mul_le_mul hp0_le1 hsq_le (sq_nonneg _) zero_le_one
        _ = (eps ^ 4 * M ^ 4 / 4) * t ^ 4 := by ring
        _ ≤ (eps ^ 4 * M ^ 4 / 4) * tMax ^ 4 :=
          mul_le_mul_of_nonneg_left ht4_le (by positivity)
        _ = eps ^ 4 * (M ^ 4 / 4 * tMax ^ 4) := by ring
    have hterm3 : phi0 t * beta t ^ 2 ≤ eps ^ 4 * (M ^ 6 / 36 * tMax ^ 6) := by
      have hsq_le : beta t ^ 2 ≤ ((eps ^ 3 * t ^ 3 / 6) * M ^ 3) ^ 2 := by
        simpa [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) hbeta_abs 2
      calc
        phi0 t * beta t ^ 2 ≤ 1 * ((eps ^ 3 * t ^ 3 / 6) * M ^ 3) ^ 2 :=
          mul_le_mul hp0_le1 hsq_le (sq_nonneg _) zero_le_one
        _ = eps ^ 6 * (M ^ 6 / 36 * t ^ 6) := by ring
        _ ≤ eps ^ 4 * (M ^ 6 / 36 * tMax ^ 6) := by
          refine mul_le_mul heps6_le ?_ (by positivity) (by positivity)
          exact mul_le_mul_of_nonneg_left ht6_le (by positivity)
    unfold R_coef
    linarith
  -- Integrate `h_ptwise` over `[0, tMax]` and conclude strict negativity.
  let lhs_fun : ℝ → ℝ := fun t ↦ phi0 t * ((alpha t - phi0 t) ^ 2 + beta t ^ 2)
  let zero_fun : ℝ → ℝ := fun t ↦ phi0 t * (1 - phi0 t) ^ 2
  let rhs_fun : ℝ → ℝ := fun t ↦ -(eps ^ 2 * V) * (t ^ 2 * phi0 t * (1 - phi0 t)) + eps ^ 4 * R_coef
  have hlhs_cont : Continuous lhs_fun := by unfold lhs_fun phi0; fun_prop
  have hzero_cont : Continuous zero_fun := by unfold zero_fun phi0; fun_prop
  have hrhs_cont : Continuous rhs_fun := by unfold rhs_fun phi0; fun_prop
  have hint_diff :
      (∫ t in (0 : ℝ)..tMax, lhs_fun t) - (∫ t in (0 : ℝ)..tMax, zero_fun t) ≤
        -(eps ^ 2 * V) * cTmax tMax + eps ^ 4 * (tMax * R_coef) := by
    rw [← intervalIntegral.integral_sub (hlhs_cont.intervalIntegrable _ _)
      (hzero_cont.intervalIntegrable _ _)]
    have hmono := intervalIntegral.integral_mono_on (μ := volume) htMax.le
      ((hlhs_cont.sub hzero_cont).intervalIntegrable 0 tMax)
      (hrhs_cont.intervalIntegrable 0 tMax) h_ptwise
    refine hmono.trans_eq ?_
    unfold rhs_fun cTmax
    rw [intervalIntegral.integral_add
      ((Continuous.intervalIntegrable (by unfold phi0; fun_prop)) _ _)
      intervalIntegrable_const,
      intervalIntegral.integral_const_mul, intervalIntegral.integral_const]
    simp [smul_eq_mul]
    ring
  rw [hdir_eps]
  change ((1 - lam) / 2) * sigAug ^ 2 * (eps ^ 2 * D) +
      2 * lam * (∫ t in (0 : ℝ)..tMax, lhs_fun t) <
    2 * lam * (∫ t in (0 : ℝ)..tMax, zero_fun t)
  have heps_bound : eps * (8 * lam * tMax * R_coef) ≤
      4 * lam * cTmax tMax * V - (1 - lam) * sigAug ^ 2 * D := by
    have hle : eps ≤ (4 * lam * cTmax tMax * V - (1 - lam) * sigAug ^ 2 * D) /
        (8 * lam * tMax * R_coef) := min_le_right _ _
    exact (le_div_iff₀ (by positivity)).mp hle
  have heps2_pos : 0 < eps ^ 2 := sq_pos_of_pos heps_pos
  have heps4_le : eps ^ 4 * (2 * lam * (tMax * R_coef)) ≤
      (eps ^ 2 / 4) * (4 * lam * cTmax tMax * V - (1 - lam) * sigAug ^ 2 * D) := by
    have h1 : eps ^ 2 ≤ eps := by nlinarith [heps_pos, heps_le1]
    have h2 : eps ^ 4 * (8 * lam * tMax * R_coef) ≤
        eps ^ 2 * (eps * (8 * lam * tMax * R_coef)) := by
      have hpos : 0 ≤ 8 * lam * tMax * R_coef := by positivity
      have := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h1 heps2_pos.le) hpos
      linarith [show eps ^ 2 * eps ^ 2 * (8 * lam * tMax * R_coef) =
        eps ^ 4 * (8 * lam * tMax * R_coef) by ring,
        show eps ^ 2 * eps * (8 * lam * tMax * R_coef) =
          eps ^ 2 * (eps * (8 * lam * tMax * R_coef)) by ring]
    have h3 : eps ^ 2 * (eps * (8 * lam * tMax * R_coef)) ≤
        eps ^ 2 * (4 * lam * cTmax tMax * V - (1 - lam) * sigAug ^ 2 * D) :=
      mul_le_mul_of_nonneg_left heps_bound heps2_pos.le
    linarith
  have hmul_lam := mul_le_mul_of_nonneg_left hint_diff (by positivity : 0 ≤ 2 * lam)
  nlinarith

/-- **Derivative-linked form of `prop1_part3_noncollapse_below_window` (`deriv`).**
States strict suboptimality of `f ≡ 0` directly on `jSigReg ... (eps • g) (deriv (eps • g))`
for differentiable `g`, actively proving `deriv (fun x ↦ eps * g x) = fun x ↦ eps * deriv g x`. -/
theorem prop1_part3_noncollapse_below_window_of_hasDerivAt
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
      4 * lam * cTmax tMax * (∫ x, p x * g x ^ 2)) :
    ∃ eps > 0,
      jSigReg lam sigAug tMax p (fun x ↦ eps * g x) (deriv (fun x ↦ eps * g x)) <
        jSigReg lam sigAug tMax p (fun _ ↦ 0) (deriv (fun _ : ℝ ↦ (0 : ℝ))) := by
  obtain ⟨eps, heps, hlt⟩ := prop1_part3_noncollapse_below_window hlam0 hlam1 hsig htMax hM
    hp_nonneg hp_int hp_mass hg_diff.continuous.aestronglyMeasurable hg_bdd hg_mean
    hg_dir_int hvar_pos hwin
  have hd_eps : deriv (fun x ↦ eps * g x) = fun x ↦ eps * deriv g x :=
    funext fun x ↦ (((hg_diff x).hasDerivAt).const_mul eps).deriv
  have hd_zero : deriv (fun _ : ℝ ↦ (0 : ℝ)) = fun _ ↦ 0 :=
    funext fun x ↦ (hasDerivAt_const x (0 : ℝ)).deriv
  refine ⟨eps, heps, ?_⟩
  rwa [hd_eps, hd_zero]

/-- **Proposition 1, Part 3c (Global collapse above the upper Poincaré threshold, Eq. 13).**
For any `f ∈ H¹(p)` obeying the Poincaré inequality `C_P(p) Var_p(f) ≤ ∫ p (f')²` with
`Var_p(f) > 0`, `J_SIGReg[f] - J_SIGReg[0] ≥ (1/2) ((1 - λ) σ_aug² C_P(p) - 4 λ C̃_{t_max}) Var_p(f)`,
which is strictly positive whenever `(1 - λ) σ_aug² / λ > 4 C̃_{t_max} / C_P(p)`.
The formal inequality is deliberately more general: `df` is an independent Dirichlet-energy
candidate. Interpreting it as `f'` requires a `HasDerivAt f (df x) x` hypothesis at the
instantiation site, but that extra hypothesis is not needed by this algebraic statement. -/
theorem prop1_part3_collapse_above_window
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
    (hcollapse : ((1 - lam) * sigAug ^ 2) / lam > 4 * cTildeTmax tMax / cPoincare) :
    let varF := ∫ x, p x * (f x - ∫ u, p u * f u) ^ 2
    ((1 - lam) * sigAug ^ 2 * cPoincare - 4 * lam * cTildeTmax tMax) / 2 * varF ≤
      jSigReg lam sigAug tMax p f df -
        jSigReg lam sigAug tMax p (fun _ ↦ 0) (fun _ ↦ 0) ∧
    0 < ((1 - lam) * sigAug ^ 2 * cPoincare - 4 * lam * cTildeTmax tMax) / 2 * varF := by
  intro varF
  have h1lam : 0 < 1 - lam := sub_pos.mpr hlam1
  -- First prove positivity of the linear variance coefficient.
  have hcoef_pos : 0 < (1 - lam) * sigAug ^ 2 * cPoincare - 4 * lam * cTildeTmax tMax := by
    have hmul := mul_lt_mul_of_pos_right hcollapse (mul_pos hlam0 hcP)
    have hlam_ne : lam ≠ 0 := hlam0.ne'
    have hcP_ne : cPoincare ≠ 0 := hcP.ne'
    have hlhs : (((1 - lam) * sigAug ^ 2) / lam) * (lam * cPoincare) =
        (1 - lam) * sigAug ^ 2 * cPoincare := by field_simp
    have hrhs : (4 * cTildeTmax tMax / cPoincare) * (lam * cPoincare) =
        4 * lam * cTildeTmax tMax := by field_simp
    linarith
  have hstrict_rhs :
      0 < ((1 - lam) * sigAug ^ 2 * cPoincare - 4 * lam * cTildeTmax tMax) / 2 * varF :=
    mul_pos (half_pos hcoef_pos) hvar_pos
  refine ⟨?_, hstrict_rhs⟩
  -- Pointwise characteristic-function lower bound: `|(α(t) - φ₀(t))|² + β(t)² - (1 - φ₀(t))² ≥ -t² varF`.
  set mu := ∫ u, p u * f u
  let alpha : ℝ → ℝ := fun t ↦ ∫ x, p x * Real.cos (t * f x)
  let beta : ℝ → ℝ := fun t ↦ ∫ x, p x * Real.sin (t * f x)
  have halpha_cont : Continuous alpha := continuous_int_cos hp_nonneg hp_int hf_meas
  have hbeta_cont : Continuous beta := continuous_int_sin hp_nonneg hp_int hf_meas
  have h_ptwise : ∀ t ∈ Icc (0 : ℝ) tMax,
      -(t ^ 2 * phi0 t * varF) ≤
        phi0 t * ((alpha t - phi0 t) ^ 2 + beta t ^ 2) - phi0 t * (1 - phi0 t) ^ 2 := by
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
    -- `alpha t ≤ 1`.
    have halpha_le1 : alpha t ≤ 1 := by
      unfold alpha
      rw [← hp_mass]
      refine integral_mono_ae hcos_int hp_int ?_
      filter_upwards with x
      exact mul_le_of_le_one_right (hp_nonneg x) (Real.cos_le_one _)
    -- `∫ p cos(t(f - mu)) = alpha t * cos(t mu) + beta t * sin(t mu)`.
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
    -- `∫ p cos(t(f - mu)) ≥ 1 - (t² / 2) varF`.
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
    -- Cauchy–Schwarz in ℝ²: `(α cos + β sin)² ≤ α² + β²`.
    have hcs : (alpha t * Real.cos (t * mu) + beta t * Real.sin (t * mu)) ^ 2 ≤
        alpha t ^ 2 + beta t ^ 2 := by
      have htrig : Real.cos (t * mu) ^ 2 + Real.sin (t * mu) ^ 2 = 1 :=
        Real.cos_sq_add_sin_sq (t * mu)
      have hsq : 0 ≤ (alpha t * Real.sin (t * mu) - beta t * Real.cos (t * mu)) ^ 2 :=
        sq_nonneg _
      nlinarith
    -- Hence `1 - (α² + β²) ≤ t² varF`.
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
    have halg : phi0 t * ((alpha t - phi0 t) ^ 2 + beta t ^ 2) - phi0 t * (1 - phi0 t) ^ 2 =
        phi0 t * (-(1 - (alpha t ^ 2 + beta t ^ 2)) + 2 * phi0 t * (1 - alpha t)) := by ring
    rw [halg]
    have h2p0 : 0 ≤ 2 * phi0 t * (1 - alpha t) := by
      have : 0 ≤ 1 - alpha t := sub_nonneg.mpr halpha_le1
      positivity
    have hinner : -(t ^ 2 * varF) ≤ -(1 - (alpha t ^ 2 + beta t ^ 2)) + 2 * phi0 t * (1 - alpha t) :=
      by linarith
    have hmul := mul_le_mul_of_nonneg_left hinner hp0_pos.le
    linarith [show phi0 t * -(t ^ 2 * varF) = -(t ^ 2 * phi0 t * varF) by ring]
  -- Integrate `h_ptwise` over `[0, tMax]` and combine with `hpoincare`.
  let lhs_fun : ℝ → ℝ := fun t ↦ phi0 t * ((alpha t - phi0 t) ^ 2 + beta t ^ 2)
  let zero_fun : ℝ → ℝ := fun t ↦ phi0 t * (1 - phi0 t) ^ 2
  let lb_fun : ℝ → ℝ := fun t ↦ -(varF * (t ^ 2 * phi0 t))
  have hlhs_cont : Continuous lhs_fun := by unfold lhs_fun phi0; fun_prop
  have hzero_cont : Continuous zero_fun := by unfold zero_fun phi0; fun_prop
  have hlb_cont : Continuous lb_fun := by unfold lb_fun phi0; fun_prop
  have hint_ge : -(varF * cTildeTmax tMax) ≤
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
    have hlb_val : (∫ t in (0 : ℝ)..tMax, lb_fun t) = -(varF * cTildeTmax tMax) := by
      unfold lb_fun cTildeTmax
      have : (fun t ↦ -(varF * (t ^ 2 * phi0 t))) = fun t ↦ (-varF) * (t ^ 2 * phi0 t) := by
        ext t; ring
      rw [this, intervalIntegral.integral_const_mul]
      ring
    linarith
  rw [jSigReg_zero hp_mass]
  unfold jSigReg
  change ((1 - lam) * sigAug ^ 2 * cPoincare - 4 * lam * cTildeTmax tMax) / 2 * varF ≤
    ((1 - lam) / 2) * sigAug ^ 2 * (∫ x, p x * df x ^ 2) +
      2 * lam * (∫ t in (0 : ℝ)..tMax, lhs_fun t) -
      2 * lam * (∫ t in (0 : ℝ)..tMax, zero_fun t)
  have hdir_ge : ((1 - lam) / 2) * sigAug ^ 2 * (cPoincare * varF) ≤
      ((1 - lam) / 2) * sigAug ^ 2 * (∫ x, p x * df x ^ 2) :=
    mul_le_mul_of_nonneg_left hpoincare (by positivity)
  have hsig_ge : 2 * lam * -(varF * cTildeTmax tMax) ≤
      2 * lam * ((∫ t in (0 : ℝ)..tMax, lhs_fun t) - (∫ t in (0 : ℝ)..tMax, zero_fun t)) :=
    mul_le_mul_of_nonneg_left hint_ge (by positivity)
  linarith

/-- **Derivative-linked form of `prop1_part3_collapse_above_window` (`deriv f`).**
States global collapse directly on `jSigReg ... p f (deriv f)` for differentiable `f`. -/
theorem prop1_part3_collapse_above_window_of_hasDerivAt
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
    (hcollapse : ((1 - lam) * sigAug ^ 2) / lam > 4 * cTildeTmax tMax / cPoincare) :
    let varF := ∫ x, p x * (f x - ∫ u, p u * f u) ^ 2
    ((1 - lam) * sigAug ^ 2 * cPoincare - 4 * lam * cTildeTmax tMax) / 2 * varF ≤
      jSigReg lam sigAug tMax p f (deriv f) -
        jSigReg lam sigAug tMax p (fun _ ↦ 0) (deriv (fun _ : ℝ ↦ (0 : ℝ))) ∧
    0 < ((1 - lam) * sigAug ^ 2 * cPoincare - 4 * lam * cTildeTmax tMax) / 2 * varF := by
  have hd_zero : deriv (fun _ : ℝ ↦ (0 : ℝ)) = fun _ ↦ 0 :=
    funext fun x ↦ (hasDerivAt_const x (0 : ℝ)).deriv
  rw [hd_zero]
  exact prop1_part3_collapse_above_window hlam0 hlam1 hsig htMax hcP
    hp_nonneg hp_int hp_mass hf_diff.continuous.aestronglyMeasurable hvar_int hvar_pos hpoincare hcollapse

end JepaScoreProofs
