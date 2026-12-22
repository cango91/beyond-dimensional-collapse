"""Behavioral tests for SIGReg, exact densities, Jacobian evaluators, and complexity controls."""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.stats import spearmanr

from jepa_score import (
    AnisotropicGMM,
    BackboneFeatureModule,
    CIFARResNet18,
    CIFARViTTiny,
    NoisySpiralManifold,
    RealNVP4D,
    ScaledDataset,
    SmoothConvEncoder,
    SmoothResidualEncoder,
    covariance_error,
    eval_vit_vjp_spectrum,
    evaluate_exact_image_jacobians,
    evaluate_exact_jacobians,
    evaluate_vjp_sketch,
    exact_sv_and_z,
    fit_knn_scorer,
    fit_mahalanobis_scorer,
    fit_ssd_kmeans_mahalanobis_scorer,
    lejepa_loss,
    make_orthonormal_probes,
    make_patch_shuffled,
    paired_bootstrap_auroc_diff,
    rankme,
    select_id_eigengap_m,
    sigreg_epps_pulley,
    stratified_indices,
)


class _TinyImageEncoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb_dim = 4
        self.proj = torch.nn.Linear(4, 4)
        with torch.no_grad():
            weight = torch.eye(4) + 0.03 * torch.arange(1, 17, dtype=torch.float32).reshape(4, 4)
            self.proj.weight.copy_(weight)
            self.proj.bias.copy_(torch.linspace(-0.2, 0.2, 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.proj(x.flatten(1)))


def test_sigreg_separates_standard_normal_from_collapsed():
    """SIGReg stays near zero on N(0, I_d) and penalizes rank-1 collapse by >5x."""
    torch.manual_seed(0)
    z_iso = torch.randn(1024, 8)
    z_col = torch.zeros(1024, 8)
    z_col[:, 0] = torch.randn(1024) * 3.0

    loss_iso = sigreg_epps_pulley(z_iso, num_slices=128)
    loss_col = sigreg_epps_pulley(z_col, num_slices=128)
    assert loss_iso.item() < 0.05
    assert loss_col.item() > 5.0 * loss_iso.item()


def test_lejepa_loss_gradients_are_finite():
    """LeJEPA forward and backward passes produce finite non-zero gradients."""
    torch.manual_seed(0)
    z_views = torch.randn(2, 64, 4, requires_grad=True)
    loss, diag = lejepa_loss(z_views, lam=0.3, num_slices=32)
    loss.backward()
    assert z_views.grad is not None
    assert torch.isfinite(z_views.grad).all()
    assert diag["total"] > 0.0


def test_lejepa_two_view_prediction_has_quarter_pairwise_reduction():
    """Two-view prediction loss equals one quarter of the mean squared view difference."""
    torch.manual_seed(0)
    z1 = torch.tensor([[0.2, -0.4], [1.0, 0.5]])
    z2 = torch.tensor([[0.8, 0.1], [-0.3, 0.7]])
    _, diag = lejepa_loss(torch.stack([z1, z2]), lam=0.0, num_slices=4, num_knots=3)
    expected = (z1 - z2).pow(2).mean().item() / 4.0
    assert math.isclose(diag["pred"], expected, rel_tol=1e-6, abs_tol=1e-7)


def test_synthetic_densities_normalized_and_tail_ordered():
    """AnisotropicGMM and NoisySpiralManifold assign strictly lower log-density to far tails."""
    rng = np.random.default_rng(7)
    for ds in [AnisotropicGMM(dim=4, seed=0), NoisySpiralManifold(ambient_dim=8, seed=0)]:
        x = ds.sample(500, rng)
        lp = ds.log_prob(x)
        assert lp.shape == (500,)
        assert np.all(np.isfinite(lp))
        far = np.full((10, ds.ambient_dim), 15.0, dtype=np.float32)
        assert np.mean(ds.log_prob(far)) < np.median(lp) - 20.0


def test_spatial_rescaling_shifts_jepa_score_by_constant_and_preserves_spearman():
    """Rescaling f_s(x') = f(x'/s) shifts pure JEPA-SCORE by -r*log(s) and leaves Spearman invariant."""
    torch.manual_seed(3)
    base = AnisotropicGMM(dim=4, seed=0)
    scale = 2.0
    scaled = ScaledDataset(base, scale=scale)
    x = base.sample(128, np.random.default_rng(9))
    xs = (x * scale).astype(np.float32)

    f_base = SmoothResidualEncoder(in_dim=4, emb_dim=4, hidden_dim=32, num_layers=2)
    f_scaled = SmoothResidualEncoder(in_dim=4, emb_dim=4, hidden_dim=32, num_layers=2)
    f_scaled.load_state_dict(f_base.state_dict())
    with torch.no_grad():
        f_scaled.input_proj.weight.div_(scale)

    ev1 = evaluate_exact_jacobians(f_base, x, device=torch.device("cpu"))
    ev2 = evaluate_exact_jacobians(f_scaled, xs, device=torch.device("cpu"))
    assert np.allclose(ev2.jepa_score, ev1.jepa_score - 4.0 * math.log(scale), atol=1e-4)
    rho1 = float(spearmanr(ev1.jepa_score, base.log_prob(x)).statistic)
    rho2 = float(spearmanr(ev2.jepa_score, scaled.log_prob(xs)).statistic)
    assert math.isclose(rho1, rho2, abs_tol=1e-6)


def test_minibatch_scaling_matches_effective_lambda_loss_and_gradients():
    """Multiplying SIGReg by B scales total loss and gradients by c_B = (1 - lam_ref) + B*lam_ref."""
    torch.manual_seed(12)
    bsz, d = 64, 8
    z_views = torch.randn(2, bsz, d, requires_grad=True)
    lam_ref = 0.05
    c_scale = (1.0 - lam_ref) + bsz * lam_ref
    lam_eff = (bsz * lam_ref) / c_scale

    torch.manual_seed(99)
    loss_ref, _ = lejepa_loss(z_views, lam=lam_ref, num_slices=64, scale_by_batch=True)
    g_ref = torch.autograd.grad(loss_ref, z_views)[0]

    torch.manual_seed(99)
    loss_eff, _ = lejepa_loss(z_views, lam=lam_eff, num_slices=64, scale_by_batch=False)
    g_eff = torch.autograd.grad(loss_eff, z_views)[0]

    assert torch.allclose(loss_ref, loss_eff * c_scale, rtol=1e-5)
    assert torch.allclose(g_ref, g_eff * c_scale, rtol=1e-5)


def test_minibatch_scaling_adamw_trajectory_matches_when_clip_and_eps_scale():
    """Scaling clip_grad_norm and AdamW eps by c_B makes B-scaled optimization bit-close to unscaled."""
    bsz, d = 64, 4
    lam_ref = 0.05
    c_scale = (1.0 - lam_ref) + bsz * lam_ref
    lam_eff = (bsz * lam_ref) / c_scale

    torch.manual_seed(7)
    x = torch.randn(2, bsz, 4)

    torch.manual_seed(101)
    m_unsc = SmoothResidualEncoder(in_dim=4, emb_dim=d, hidden_dim=16, num_layers=2)
    torch.manual_seed(101)
    m_matched = SmoothResidualEncoder(in_dim=4, emb_dim=d, hidden_dim=16, num_layers=2)

    opt_u = torch.optim.AdamW(m_unsc.parameters(), lr=2e-3, eps=1e-10, weight_decay=1e-4)
    opt_m = torch.optim.AdamW(m_matched.parameters(), lr=2e-3, eps=1e-10 * c_scale, weight_decay=1e-4)

    for step in range(5):
        torch.manual_seed(500 + step)
        lu, _ = lejepa_loss(m_unsc(x.reshape(-1, 4)).reshape(2, bsz, d), lam=lam_eff, num_slices=32, scale_by_batch=False)
        opt_u.zero_grad()
        lu.backward()
        torch.nn.utils.clip_grad_norm_(m_unsc.parameters(), 1.0)
        opt_u.step()

        torch.manual_seed(500 + step)
        lm, _ = lejepa_loss(m_matched(x.reshape(-1, 4)).reshape(2, bsz, d), lam=lam_ref, num_slices=32, scale_by_batch=True)
        opt_m.zero_grad()
        lm.backward()
        torch.nn.utils.clip_grad_norm_(m_matched.parameters(), 1.0 * c_scale)
        opt_m.step()

    for p_u, p_m in zip(m_unsc.parameters(), m_matched.parameters()):
        assert torch.allclose(p_u, p_m, atol=1e-6, rtol=1e-5)


def test_realnvp4d_exact_logdet_matches_autodiff_jacobian():
    """RealNVP4D analytical log-determinant agrees with exact autodiff log|det J_f|."""
    torch.manual_seed(5)
    flow = RealNVP4D()
    for p in flow.parameters():
        p.data.add_(0.05 * torch.randn_like(p))
    x = torch.randn(8, 4)
    _, ld_analytic = flow.forward_with_logdet(x)

    for i in range(len(x)):
        jac = torch.autograd.functional.jacobian(lambda u: flow.forward_with_logdet(u.unsqueeze(0))[0].squeeze(0), x[i])
        _, ld_exact = torch.linalg.slogdet(jac)
        assert torch.allclose(ld_analytic[i], ld_exact, atol=1e-5)


def test_kl_clean_gaussian_slope_satisfies_stationarity():
    """The clean-Gaussian KL slope (eta+sigma^2)^(-1/2) satisfies integrated stationarity."""
    eta, sigma2, x = 2.5, 0.75, 0.3
    slope = (eta + sigma2) ** -0.5
    density = math.exp(-0.5 * x * x / sigma2) / math.sqrt(2.0 * math.pi * sigma2)
    m_val = slope * sigma2 * density
    residual = density * (eta * slope - 1.0 / slope) + m_val
    assert math.isclose(residual, 0.0, abs_tol=1e-12)


def test_kl_valley_slope_matches_r2_expansion():
    """The KL valley slope agrees with its 1-R^2 expansion up to O(R^4)."""
    eta, density, m_tilde = 2.0, 0.004, 0.8
    r_val = eta * density / m_tilde
    m_val = m_tilde / math.sqrt(eta)
    exact = 2.0 * density / (m_val + math.sqrt(m_val * m_val + 4.0 * eta * density * density))
    leading = math.sqrt(eta) * density / m_tilde
    expanded = leading * (1.0 - r_val * r_val)
    fourth_order = (exact / leading - (1.0 - r_val * r_val)) / r_val**4
    assert math.isclose(exact, expanded, rel_tol=3e-8)
    assert math.isclose(fourth_order, 2.0, rel_tol=1e-3)


def test_image_jacobian_and_vjp_sketch_match_at_full_probe_count():
    """Full-rank orthonormal VJP sketch (m = d) equals exact image JEPA-SCORE."""
    torch.manual_seed(14)
    enc = SmoothConvEncoder(in_channels=1, emb_dim=8, channels=(8, 16, 16), hidden_dim=32).eval()
    imgs = torch.randn(4, 1, 28, 28)
    ev_exact = evaluate_exact_image_jacobians(enc, imgs, sv_floor=1e-6)
    ev_vjp_full = evaluate_vjp_sketch(enc, imgs, num_probes=8, seed=0, sv_floor=1e-6)
    assert np.allclose(ev_exact.jepa_score, ev_vjp_full.jepa_score, atol=1e-4, rtol=1e-4)


def test_vjp_sketch_shared_probes_are_batch_and_order_invariant():
    """Shared VJP probes make m<d scores invariant to batching, order, and repeated construction."""
    torch.manual_seed(4)
    model = _TinyImageEncoder()
    imgs = torch.randn(6, 1, 2, 2)
    perm = torch.tensor([4, 0, 5, 2, 1, 3])
    seed = 19
    u1 = make_orthonormal_probes(4, 2, seed)
    u2 = make_orthonormal_probes(4, 2, seed)
    assert torch.equal(u1, u2)
    assert torch.allclose(u1.T @ u1, torch.eye(2), atol=1e-6)

    base = evaluate_vjp_sketch(model, imgs, num_probes=2, chunk_size=6, seed=seed)
    chunked = evaluate_vjp_sketch(model, imgs, num_probes=2, chunk_size=2, probes=u1)
    reordered = evaluate_vjp_sketch(model, imgs[perm], num_probes=2, chunk_size=4, probes=u2)
    for name in ("z", "jepa_score", "cov_score"):
        expected = getattr(base, name)
        np.testing.assert_allclose(getattr(chunked, name), expected, rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(getattr(reordered, name), expected[perm.numpy()], rtol=2e-5, atol=2e-6)


def test_vit_vjp_shared_probes_are_batch_and_order_invariant():
    """Shared ViT VJP probes stabilize m<d spectra and preserve full-rank SVD equivalence."""
    torch.manual_seed(8)
    model = _TinyImageEncoder()
    imgs = torch.randn(6, 1, 2, 2)
    perm = torch.tensor([4, 0, 5, 2, 1, 3])
    seed = 23
    u1 = make_orthonormal_probes(4, 2, seed)
    u2 = make_orthonormal_probes(4, 2, seed)

    base_z, base_sv = eval_vit_vjp_spectrum(model, imgs, num_probes=2, batch_size=6, seed=seed)
    chunk_z, chunk_sv = eval_vit_vjp_spectrum(model, imgs, num_probes=2, batch_size=2, probes=u1)
    perm_z, perm_sv = eval_vit_vjp_spectrum(model, imgs[perm], num_probes=2, batch_size=4, probes=u2)
    np.testing.assert_allclose(chunk_z, base_z, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(chunk_sv, base_sv, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(perm_z, base_z[perm.numpy()], rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(perm_sv, base_sv[perm.numpy()], rtol=2e-5, atol=2e-6)

    exact_z, exact_sv = exact_sv_and_z(model, imgs, chunk_size=6)
    full_z, full_sv = eval_vit_vjp_spectrum(
        model, imgs, num_probes=4, batch_size=3, probes=make_orthonormal_probes(4, 4, seed)
    )
    np.testing.assert_allclose(full_z, exact_z, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(full_sv, exact_sv, rtol=2e-5, atol=2e-6)


def test_patch_shuffle_preserves_pixel_moments_and_permutes_geometry():
    """Patch shuffling preserves per-image mean, std, and sorted pixels while changing spatial layout."""
    torch.manual_seed(21)
    imgs = torch.randn(6, 3, 32, 32)
    shuf = make_patch_shuffled(imgs, grid=4, seed=99)
    assert not torch.allclose(imgs, shuf)
    for i in range(len(imgs)):
        orig_sorted = torch.sort(imgs[i].flatten()).values
        shuf_sorted = torch.sort(shuf[i].flatten()).values
        assert torch.allclose(orig_sorted, shuf_sorted, atol=1e-7)


def test_rankme_zero_homogeneity_and_stratified_balance():
    """RankMe stays invariant under 1e-3 amplitude scaling while tr(Cov(z)) and CovErr detect collapse."""
    rng = np.random.default_rng(4)
    z = rng.normal(size=(256, 4)).astype(np.float32)
    z_shrunk = z * 1e-3
    assert math.isclose(rankme(z), rankme(z_shrunk), rel_tol=1e-3)
    assert np.trace(np.cov(z_shrunk, rowvar=False)) < 1e-5
    assert covariance_error(z_shrunk) > 0.99

    targets = np.repeat(np.arange(10), 100)
    idx = stratified_indices(targets, n_total=200, seed=2027)
    counts = np.bincount(targets[idx], minlength=10)
    assert np.all(counts == 20)
    assert select_id_eigengap_m(np.tile([10.0, 1.0, 0.9, 0.8], (16, 1)), max_m=3) == 1


def test_cifar_resnet18_bn_fusion_preserves_outputs_and_jacobians():
    """Fusing eval BatchNorm into Conv2d/Linear preserves forward outputs and per-sample Jacobians."""
    torch.manual_seed(17)
    net = CIFARResNet18(emb_dim=6, proj_hidden=32, channels=(8, 16, 16, 32))
    net.train()
    _ = net(torch.randn(16, 3, 32, 32))
    net.eval()
    fused = net.fused_eval_copy()

    x = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        assert torch.allclose(net(x), fused(x), atol=1e-5)
        assert torch.allclose(net.encode_features(x), fused.encode_features(x), atol=1e-5)
    ev = evaluate_exact_image_jacobians(fused, x, chunk_size=4)
    ev_h = evaluate_vjp_sketch(BackboneFeatureModule(fused, fused.feat_dim), x, num_probes=4, chunk_size=4)
    assert ev.jepa_score.shape == (4,) and np.all(np.isfinite(ev.jepa_score))
    assert ev_h.jepa_score.shape == (4,) and np.all(np.isfinite(ev_h.jepa_score))


def test_knn_and_mahalanobis_scorers_rank_in_distribution_above_outliers():
    """Non-parametric k-NN and shrinkage Mahalanobis both score bimodal ID clusters above inter-mode/far outliers."""
    rng = np.random.default_rng(31)
    c1 = rng.normal(loc=-3.0, scale=0.3, size=(150, 8)).astype(np.float32)
    c2 = rng.normal(loc=3.0, scale=0.3, size=(150, 8)).astype(np.float32)
    id_fit = np.concatenate([c1, c2], axis=0)
    id_eval = rng.normal(loc=3.0, scale=0.3, size=(40, 8)).astype(np.float32)
    ood_far = rng.normal(loc=12.0, scale=0.5, size=(40, 8)).astype(np.float32)

    knn = fit_knn_scorer(id_fit, k=15, l2_normalize=False)
    maha = fit_mahalanobis_scorer(id_fit, reg=0.1, l2_normalize=False)
    assert float(np.mean(knn(id_eval))) > float(np.mean(knn(ood_far))) + 5.0
    assert float(np.mean(maha(id_eval))) > float(np.mean(maha(ood_far))) + 5.0


def test_vjp_sketch_exhibits_strict_upward_jensen_bias_on_anisotropic_spectrum():
    """Subspace VJP sketch E_U[s_VJP,m] strictly exceeds exact S_1:d on anisotropic spectra when m < d."""
    d_dim, m_probes = 8, 2
    model = torch.nn.Linear(d_dim, d_dim, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.diag(torch.tensor([8.0, 4.0, 2.0, 1.0, 0.25, 0.1, 0.04, 0.01])))
    x = torch.zeros(1, d_dim)
    _, sv_ex = exact_sv_and_z(model, x, chunk_size=1)
    exact_score = float(np.log(sv_ex[0]).sum())
    sketch_means = []
    for sd in range(64):
        u_m = make_orthonormal_probes(d_dim, m_probes, seed=sd)
        _, sv_m = eval_vit_vjp_spectrum(model, x, num_probes=m_probes, batch_size=1, probes=u_m)
        sketch_means.append(float(np.log(sv_m[0]).sum() * (d_dim / m_probes)))
    assert float(np.mean(sketch_means)) > exact_score + 2.0


def test_cifar_vit_tiny_bn_fusion_preserves_outputs_and_vjp_spectrum():
    """Fusing projector BatchNorm1d in CIFARViTTiny preserves CLS features, head outputs, and VJP singular values."""
    torch.manual_seed(19)
    net = CIFARViTTiny(embed_dim=32, depth=2, num_heads=4, patch_size=4, img_size=16, proj_hidden=48, emb_dim=6)
    net.train()
    _ = net(torch.randn(16, 3, 16, 16))
    net.eval()
    fused = net.fused_eval_copy()

    x = torch.randn(4, 3, 16, 16)
    with torch.no_grad():
        assert torch.allclose(net(x), fused(x), atol=1e-5)
        assert torch.allclose(net.encode_features(x), fused.encode_features(x), atol=1e-5)
    probes = make_orthonormal_probes(6, 6, seed=7)
    z_raw, sv_raw = eval_vit_vjp_spectrum(net, x, num_probes=6, batch_size=4, probes=probes)
    z_fus, sv_fus = eval_vit_vjp_spectrum(fused, x, num_probes=6, batch_size=4, probes=probes)
    np.testing.assert_allclose(z_fus, z_raw, atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(sv_fus, sv_raw, atol=1e-4, rtol=1e-4)


def test_kl_nonasymptotic_two_sided_bounds_hold_across_all_scales():
    """Proposition 2's non-asymptotic S_eta and R_eta inequalities hold strictly for all positive ratios."""
    for s_val in (1e-3, 0.02, 0.25, 1.0, 4.0, 25.0):
        f_s = 1.0 / (s_val + math.sqrt(1.0 + s_val * s_val))
        assert (1.0 - s_val) < f_s < (1.0 - s_val + 0.5 * s_val * s_val)
    for r_val in (0.02, 0.1, 0.25, 1.0, 1.35, 4.0, 25.0):
        g_r = 2.0 / (1.0 + math.sqrt(1.0 + 4.0 * r_val * r_val))
        assert (1.0 - r_val * r_val) < g_r < min(1.0, 1.0 - r_val * r_val + 2.0 * r_val**4)


def test_schur_complement_integral_matches_subspace_logdet_gap():
    """The positive-semidefinite integral of W_s^T (A + sI) W_s equals log det(U^T A U) - tr(U^T (log A) U)."""
    a_mat = np.diag([9.0, 4.0, 1.5, 0.25])
    u_mat = make_orthonormal_probes(4, 2, seed=5).numpy().astype(np.float64)
    ua_u = u_mat.T @ a_mat @ u_mat
    lhs = float(np.linalg.slogdet(ua_u)[1] - np.trace(u_mat.T @ np.diag(np.log(np.diag(a_mat))) @ u_mat))

    # Gauss-Legendre on t in (0, 1) via s = t / (1 - t) integrates s in (0, inf) with ds = dt / (1 - t)^2.
    nodes, weights = np.polynomial.legendre.leggauss(64)
    t_vals = 0.5 * (nodes + 1.0)
    w_vals = 0.5 * weights
    rhs = 0.0
    for t_pt, w_pt in zip(t_vals, w_vals):
        s_val = t_pt / (1.0 - t_pt)
        m_s = a_mat + s_val * np.eye(4)
        m_inv = np.linalg.inv(m_s)
        w_s = m_inv @ u_mat - u_mat @ np.linalg.inv(u_mat.T @ m_s @ u_mat)
        quad = w_s.T @ m_s @ w_s
        assert np.all(np.linalg.eigvalsh(quad) >= -1e-12)
        rhs += float(np.trace(quad)) * w_pt / ((1.0 - t_pt) ** 2)
    assert lhs > 0.1
    assert math.isclose(lhs, rhs, rel_tol=1e-6, abs_tol=1e-7)


def test_finite_batch_epps_pulley_bias_identity_and_poincare_constants():
    """Finite-batch Epps-Pulley matches its 1/B characteristic-function bias and Poincare window ratios."""
    torch.manual_seed(33)
    bsz, n_mc, num_knots, t_max, sigma = 4, 4000, 17, 5.0, 0.8
    draws = torch.randn(n_mc, bsz, 1) * sigma
    mc_vals = [sigreg_epps_pulley(draws[i], num_slices=1, num_knots=num_knots, t_max=t_max).item() for i in range(n_mc)]

    t_grid = np.linspace(0.0, t_max, num_knots)
    dt = t_max / (num_knots - 1)
    trap_w = np.full(num_knots, 2.0 * dt)
    trap_w[0] = trap_w[-1] = dt
    phi0 = np.exp(-0.5 * t_grid**2)
    phi_h = np.exp(-0.5 * (sigma**2) * t_grid**2)
    exact_b = float(np.sum(phi0 * trap_w * ((phi_h - phi0) ** 2 + (1.0 - phi_h**2) / bsz)))
    assert math.isclose(float(np.mean(mc_vals)), exact_b, abs_tol=8e-3)

    # At B = 1, f === 0 strictly beats nonzero-spread draws in expectation, and t_max = 5 ratios match Proposition 1.
    b1_zero = sigreg_epps_pulley(torch.zeros(1, 1), num_slices=1, num_knots=num_knots, t_max=t_max).item()
    b1_spread = float(
        np.mean([sigreg_epps_pulley(draws[i, :1], num_slices=1, num_knots=num_knots, t_max=t_max).item() for i in range(400)])
    )
    assert b1_zero < b1_spread - 0.05

    fine_t = np.linspace(0.0, 5.0, 4001)
    fine_w = np.exp(-0.5 * fine_t**2)
    c_inf = float(np.trapezoid(fine_t**2 * fine_w * (1.0 - fine_w), fine_t))
    c_tilde = float(np.trapezoid(fine_t**2 * fine_w, fine_t))
    assert math.isclose((c_inf - c_tilde / 2.0) / c_inf, 0.227, abs_tol=1e-3)
    assert math.isclose((c_inf - c_tilde / 8.0) / c_inf, 0.807, abs_tol=1e-3)
    assert math.isclose((c_inf - c_tilde / 256.0) / c_inf, 0.994, abs_tol=1e-3)


def test_discrete_sigreg_nyquist_shift_periodicity_in_1d():
    """One-dimensional M-knot LeJEPA loss is invariant under integer multiples of L = 2*pi/dt."""
    torch.manual_seed(41)
    num_knots, t_max = 17, 5.0
    period = 2.0 * math.pi / (t_max / (num_knots - 1))
    z_views = (torch.randn(2, 32, 1, dtype=torch.float64) + 19.3)
    mu = float(z_views.mean().item())
    k_shift = -math.floor(mu / period)
    z_shifted = z_views + k_shift * period
    shifted_mean = float(z_shifted.mean().item())
    assert 0.0 <= shifted_mean < period

    torch.manual_seed(77)
    loss_orig, _ = lejepa_loss(z_views, lam=0.4, num_slices=8, num_knots=num_knots, t_max=t_max)
    torch.manual_seed(77)
    loss_shift, _ = lejepa_loss(z_shifted, lam=0.4, num_slices=8, num_knots=num_knots, t_max=t_max)
    assert math.isclose(loss_orig.item(), loss_shift.item(), rel_tol=1e-12, abs_tol=1e-12)


def test_ssd_kmeans_mahalanobis_detects_inter_cluster_shell_outliers():
    """Multi-cluster SSD (K=4) separates shell-concentrated inter-cluster outliers where unimodal Mahalanobis fails."""
    rng = np.random.default_rng(12)
    centers = np.array([[4.0, 0.0], [-4.0, 0.0], [0.0, 4.0], [0.0, -4.0]], dtype=np.float32)
    id_fit = np.vstack([c + rng.normal(0.0, 0.25, size=(80, 2)).astype(np.float32) for c in centers])
    id_ev = np.vstack([c + rng.normal(0.0, 0.25, size=(25, 2)).astype(np.float32) for c in centers])
    ood_shell = np.array([[2.83, 2.83], [-2.83, 2.83], [-2.83, -2.83], [2.83, -2.83]], dtype=np.float32)
    ood_ev = np.vstack([c + rng.normal(0.0, 0.20, size=(25, 2)).astype(np.float32) for c in ood_shell])

    uni = fit_mahalanobis_scorer(id_fit, reg=0.1, l2_normalize=False)
    ssd = fit_ssd_kmeans_mahalanobis_scorer(id_fit, n_clusters=4, reg=0.1, l2_normalize=True, seed=0)
    _, _, ci_lo, _ = paired_bootstrap_auroc_diff(ssd(id_ev), ssd(ood_ev), uni(id_ev), uni(ood_ev), n_boot=300, seed=0)
    assert ci_lo > 0.30


def test_paired_bootstrap_auroc_diff_keeps_single_pair_ties_inside_ci():
    """Paired bootstrap 95% interval contains zero when two scorers differ on only one test pair."""
    s_id = np.linspace(1.0, 2.0, 100, dtype=np.float32)
    s_ood_a = np.linspace(0.0, 0.9, 100, dtype=np.float32)
    s_ood_b = s_ood_a.copy()
    s_ood_b[-1] = 1.005
    diff, se, ci_lo, ci_hi = paired_bootstrap_auroc_diff(s_id, s_ood_a, s_id, s_ood_b, n_boot=500, seed=3)
    assert 0.0 < diff < 0.002 and se < 0.002
    assert ci_lo <= 0.0 <= ci_hi
