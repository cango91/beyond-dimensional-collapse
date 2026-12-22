module

public import JepaScoreProofs.SlopeCeiling
public import JepaScoreProofs.FiniteBatch
public import JepaScoreProofs.ScalingAndBatch
public import JepaScoreProofs.KLBarrier
public import JepaScoreProofs.SubspaceVJP

/-!
# Compile-Time Kernel Axiom Audit

Verifies via `#guard_msgs` during `lake build` that every formalized theorem in
`JepaScoreProofs` depends exclusively on Lean's three standard kernel axioms
`[propext, Classical.choice, Quot.sound]`, with zero `sorryAx` or custom `axiom` declarations.
-/

@[expose] public section

/-- info: 'JepaScoreProofs.integral_t_mul_phi0' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.integral_t_mul_phi0

/-- info: 'JepaScoreProofs.abs_psiKernel_le_and_lt_eight' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.abs_psiKernel_le_and_lt_eight

/-- info: 'JepaScoreProofs.prop1_part1_slope_ceiling' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop1_part1_slope_ceiling

/-- info: 'JepaScoreProofs.prop1_part1_slope_ceiling_of_hasDerivAt' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop1_part1_slope_ceiling_of_hasDerivAt

/-- info: 'JepaScoreProofs.prop1_part1_slope_ceiling_psiKernel' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop1_part1_slope_ceiling_psiKernel

/-- info: 'JepaScoreProofs.no_exact_gaussianization_above_c1' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.no_exact_gaussianization_above_c1

/-- info: 'JepaScoreProofs.no_exact_gaussianization_stationary_any_pos_sig' depends on axioms: [propext,
 Classical.choice,
 Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.no_exact_gaussianization_stationary_any_pos_sig

/-- info: 'JepaScoreProofs.prop1_part2_valley_cliff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop1_part2_valley_cliff

/-- info: 'JepaScoreProofs.prop1_part3_zero_unique_min_constants' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop1_part3_zero_unique_min_constants

/-- info: 'JepaScoreProofs.prop1_part3_noncollapse_below_window' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop1_part3_noncollapse_below_window

/-- info: 'JepaScoreProofs.prop1_part3_noncollapse_below_window_of_hasDerivAt' depends on axioms: [propext,
 Classical.choice,
 Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop1_part3_noncollapse_below_window_of_hasDerivAt

/-- info: 'JepaScoreProofs.prop1_part3_collapse_above_window' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop1_part3_collapse_above_window

/-- info: 'JepaScoreProofs.prop1_part3_collapse_above_window_of_hasDerivAt' depends on axioms: [propext,
 Classical.choice,
 Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop1_part3_collapse_above_window_of_hasDerivAt

/-- info: 'JepaScoreProofs.rescaleEncoder_comp_rescaleView' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.rescaleEncoder_comp_rescaleView

/-- info: 'JepaScoreProofs.rhoInv_rescaled_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.rhoInv_rescaled_eq

/-- info: 'JepaScoreProofs.hasFDerivAt_rescaleEncoder' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.hasFDerivAt_rescaleEncoder

/-- info: 'JepaScoreProofs.sRad_rescaled_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.sRad_rescaled_eq

/-- info: 'JepaScoreProofs.corollary1_score_and_density_shifts' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.corollary1_score_and_density_shifts

/-- info: 'JepaScoreProofs.shift_preserves_order_and_auroc' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.shift_preserves_order_and_auroc

/-- info: 'JepaScoreProofs.remark1_batch_scaling_equivalence' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.remark1_batch_scaling_equivalence

/-- info: 'JepaScoreProofs.remark1_reference_constants' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.remark1_reference_constants

/-- info: 'JepaScoreProofs.remark1_clip_and_adamw_invariance' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.remark1_clip_and_adamw_invariance

/-- info: 'JepaScoreProofs.kl_quadratic_tail_pointwise' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.kl_quadratic_tail_pointwise

/-- info: 'JepaScoreProofs.prop2_kl_slope_general' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop2_kl_slope_general

/-- info: 'JepaScoreProofs.prop2_clean_anchor_bounds' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop2_clean_anchor_bounds

/-- info: 'JepaScoreProofs.prop2_item_i_sandwich' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop2_item_i_sandwich

/-- info: 'JepaScoreProofs.prop2_item_ii_valley_barrier' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop2_item_ii_valley_barrier

/-- info: 'JepaScoreProofs.prop2_item_iii_uniqueness' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop2_item_iii_uniqueness

/-- info: 'JepaScoreProofs.prop2_item_iii_gaussian_solution' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop2_item_iii_gaussian_solution

/-- info: 'JepaScoreProofs.prop2_item_iii_supergaussian_tail' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop2_item_iii_supergaussian_tail

/-- info: 'JepaScoreProofs.schur_resolvent_identity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.schur_resolvent_identity

/-- info: 'JepaScoreProofs.trace_schur_eq_zero_iff_invariant' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.trace_schur_eq_zero_iff_invariant

/-- info: 'JepaScoreProofs.scalar_resolvent_log' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.scalar_resolvent_log

/-- info: 'JepaScoreProofs.trace_mul_symLog_eq_resolvent_integral' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.trace_mul_symLog_eq_resolvent_integral

/-- info: 'JepaScoreProofs.subspace_vjp_jensen_eq_and_strict' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.subspace_vjp_jensen_eq_and_strict

/-- info: 'JepaScoreProofs.expected_subspace_vjp_strict_bias' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.expected_subspace_vjp_strict_bias

/-- info: 'JepaScoreProofs.layernorm_jacobian_null_direction' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.layernorm_jacobian_null_direction

/-- info: 'JepaScoreProofs.mean_layernorm_jacobian_null_direction' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.mean_layernorm_jacobian_null_direction

/-- info: 'JepaScoreProofs.ambient_vjp_qr_logdet_decomp' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.ambient_vjp_qr_logdet_decomp

/-- info: 'JepaScoreProofs.expected_ep_sq_bias_identity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.expected_ep_sq_bias_identity

/-- info: 'JepaScoreProofs.abs_psiKernelBatch_le_and_lt' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.abs_psiKernelBatch_le_and_lt

/-- info: 'JepaScoreProofs.prop1_part1_slope_ceiling_batch' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop1_part1_slope_ceiling_batch

/-- info: 'JepaScoreProofs.prop1_part1_slope_ceiling_batch_of_hasDerivAt' depends on axioms: [propext,
 Classical.choice,
 Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop1_part1_slope_ceiling_batch_of_hasDerivAt

/-- info: 'JepaScoreProofs.prop1_part1_slope_ceiling_psiKernelBatch' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop1_part1_slope_ceiling_psiKernelBatch

/-- info: 'JepaScoreProofs.prop1_part2_valley_cliff_batch' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop1_part2_valley_cliff_batch

/-- info: 'JepaScoreProofs.prop1_part3_zero_unique_min_constants_batch' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop1_part3_zero_unique_min_constants_batch

/-- info: 'JepaScoreProofs.prop1_part3_noncollapse_below_window_batch' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop1_part3_noncollapse_below_window_batch

/-- info: 'JepaScoreProofs.prop1_part3_noncollapse_below_window_batch_of_hasDerivAt' depends on axioms: [propext,
 Classical.choice,
 Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop1_part3_noncollapse_below_window_batch_of_hasDerivAt

/-- info: 'JepaScoreProofs.prop1_part3_collapse_above_window_batch' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop1_part3_collapse_above_window_batch

/-- info: 'JepaScoreProofs.prop1_part3_collapse_above_window_batch_of_hasDerivAt' depends on axioms: [propext,
 Classical.choice,
 Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop1_part3_collapse_above_window_batch_of_hasDerivAt

/-- info: 'JepaScoreProofs.prop1_part3_b1_global_collapse' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop1_part3_b1_global_collapse

/-- info: 'JepaScoreProofs.prop1_part3_b1_global_collapse_of_hasDerivAt' depends on axioms: [propext,
 Classical.choice,
 Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.prop1_part3_b1_global_collapse_of_hasDerivAt

/-- info: 'JepaScoreProofs.discrete_sigreg_nyquist_shift_periodic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms JepaScoreProofs.discrete_sigreg_nyquist_shift_periodic
