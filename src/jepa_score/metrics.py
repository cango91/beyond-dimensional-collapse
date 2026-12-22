"""Representation diagnostics, complexity-matched controls, and bootstrap uncertainty."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score


def sample_sd(vals: list[float] | np.ndarray) -> float:
    """Unbiased sample standard deviation (`ddof=1`) across independent runs."""
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0


def rankme(z: np.ndarray, eps: float = 1e-7) -> float:
    """Effective rank of centered embeddings `z` (Garrido et al., 2023)."""
    z_centered = z - z.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(z_centered, compute_uv=False)
    p = sv / (np.sum(sv) + eps)
    p = p[p > eps]
    return float(np.exp(-np.sum(p * np.log(p))))


def covariance_error(z: np.ndarray) -> float:
    """Normalized Frobenius deviation `||Cov(z) - I_d||_F / sqrt(d)`."""
    cov = np.cov(z, rowvar=False)
    d = z.shape[-1]
    return float(np.linalg.norm(cov - np.eye(d), ord="fro") / math.sqrt(d))


def stratified_indices(targets: np.ndarray | list[int], n_total: int, seed: int = 2027) -> np.ndarray:
    """Deterministic class-balanced index subset drawn without replacement."""
    y = np.asarray(targets, dtype=np.int64)
    classes = np.unique(y)
    n_classes = len(classes)
    base_per_cls = n_total // n_classes
    rem = n_total - base_per_cls * n_classes
    rng = np.random.default_rng(seed)
    chosen = []
    for ci, c in enumerate(classes):
        idx_c = np.flatnonzero(y == c)
        take = base_per_cls + (1 if ci < rem else 0)
        chosen.append(rng.choice(idx_c, size=min(take, len(idx_c)), replace=False))
    out = np.concatenate(chosen)
    rng.shuffle(out)
    return out


def make_patch_shuffled(imgs: torch.Tensor, grid: int = 4, seed: int = 999) -> torch.Tensor:
    """Permute non-overlapping `grid x grid` patches per image, preserving pixel histograms."""
    n, c, h, w = imgs.shape
    if h % grid != 0 or w % grid != 0:
        raise ValueError(f"Image size ({h}, {w}) must be divisible by grid={grid}")
    ph, pw = h // grid, w // grid
    patches = imgs.reshape(n, c, grid, ph, grid, pw).permute(0, 2, 4, 1, 3, 5).reshape(n, grid * grid, c, ph, pw)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out = torch.empty_like(patches)
    for i in range(n):
        perm = torch.randperm(grid * grid, generator=gen).to(imgs.device)
        if torch.all(perm == torch.arange(grid * grid, device=imgs.device)):
            perm = perm.roll(1)
        out[i] = patches[i, perm]
    return out.reshape(n, grid, grid, c, ph, pw).permute(0, 3, 1, 4, 2, 5).reshape(n, c, h, w).contiguous()


def fit_mahalanobis_scorer(
    h_fit: np.ndarray,
    reg: float = 0.1,
    l2_normalize: bool = False,
) -> Callable[[np.ndarray], np.ndarray]:
    """Fit an unsupervised unimodal (K=1) shrinkage Mahalanobis score `-0.5 * (h - mu)^T Sigma^{-1} (h - mu)`.

    Unlike the supervised class-conditional tied-covariance estimator of Lee et al. (2018),
    Maha-1 uses no class labels and fits a single global Gaussian on `h_fit`.
    """
    x_fit = h_fit.astype(np.float32)
    if l2_normalize:
        x_fit = x_fit / np.maximum(np.linalg.norm(x_fit, axis=1, keepdims=True), 1e-8)
    mu = x_fit.mean(0, keepdims=True).astype(np.float32)
    hc = x_fit - mu
    cov = (hc.T @ hc) / max(1, len(x_fit) - 1)
    d = x_fit.shape[1]
    avg_var = max(float(np.trace(cov)) / float(d), 1e-6)
    prec = np.linalg.inv(cov + (reg * avg_var) * np.eye(d, dtype=np.float32)).astype(np.float32)

    def score_fn(h: np.ndarray) -> np.ndarray:
        xh = h.astype(np.float32)
        if l2_normalize:
            xh = xh / np.maximum(np.linalg.norm(xh, axis=1, keepdims=True), 1e-8)
        diff = xh - mu
        return (-0.5 * np.einsum("ni,ij,nj->n", diff, prec, diff)).astype(np.float32)

    return score_fn


def fit_ssd_kmeans_mahalanobis_scorer(
    h_fit: np.ndarray,
    n_clusters: int = 10,
    reg: float = 0.1,
    l2_normalize: bool = False,
    tied_covariance: bool = False,
    seed: int = 0,
) -> Callable[[np.ndarray], np.ndarray]:
    """Fit multi-cluster K-means SSD Mahalanobis scores (Sehwag et al., 2021).

    Normalization defaults to False, matching `fit_mahalanobis_scorer`; experiments
    must opt into L2 normalization explicitly so clustering and radial projection
    are not conflated by differing defaults. When `tied_covariance=True`, cluster
    residuals are pooled into a single shared precision matrix across all `N_fit`
    samples, avoiding per-cluster `n_c < d` rank deficiency at large `K`.
    """
    x_fit = h_fit.astype(np.float32)
    if l2_normalize:
        x_fit = x_fit / np.maximum(np.linalg.norm(x_fit, axis=1, keepdims=True), 1e-8)
    n_samples, d = x_fit.shape
    k_eff = min(max(1, n_clusters), n_samples)
    km = KMeans(n_clusters=k_eff, n_init=10, random_state=seed)
    labels = km.fit_predict(x_fit)

    g_hc = x_fit - x_fit.mean(0, keepdims=True)
    g_cov = (g_hc.T @ g_hc) / max(1, n_samples - 1)
    means: list[np.ndarray] = []
    precs: list[np.ndarray] = []
    eye_d = np.eye(d, dtype=np.float32)

    if tied_covariance:
        residuals: list[np.ndarray] = []
        for c in range(k_eff):
            xc = x_fit[labels == c]
            mu_c = km.cluster_centers_[c].astype(np.float32) if len(xc) == 0 else xc.mean(0).astype(np.float32)
            means.append(mu_c)
            if len(xc) > 0:
                residuals.append(xc - mu_c[None, :])
        pooled = np.concatenate(residuals, axis=0) if residuals else g_hc
        dof = max(1, n_samples - k_eff)
        cov_tied = (pooled.T @ pooled) / float(dof)
        avg_var = max(float(np.trace(cov_tied)) / float(d), 1e-6)
        prec_tied = np.linalg.inv(cov_tied + (reg * avg_var) * eye_d).astype(np.float32)
        precs = [prec_tied for _ in range(k_eff)]
    else:
        for c in range(k_eff):
            xc = x_fit[labels == c]
            if len(xc) < 2:
                mu_c = km.cluster_centers_[c].astype(np.float32)
                cov_c = g_cov
            else:
                mu_c = xc.mean(0).astype(np.float32)
                diff_c = xc - mu_c[None, :]
                cov_c = (diff_c.T @ diff_c) / float(len(xc) - 1)
            avg_var = max(float(np.trace(cov_c)) / float(d), 1e-6)
            prec_c = np.linalg.inv(cov_c + (reg * avg_var) * eye_d).astype(np.float32)
            means.append(mu_c)
            precs.append(prec_c)

    if tied_covariance:
        means_mat = np.stack(means, axis=0)
        shared_prec = precs[0]

        def tied_score_fn(h: np.ndarray) -> np.ndarray:
            xh = h.astype(np.float32)
            if l2_normalize:
                xh = xh / np.maximum(np.linalg.norm(xh, axis=1, keepdims=True), 1e-8)
            # -0.5 * (xh - mu_c)^T P (xh - mu_c) = -0.5 * xh^T P xh + xh^T P mu_c - 0.5 * mu_c^T P mu_c
            quad_x = -0.5 * np.einsum("ni,ij,nj->n", xh, shared_prec, xh)
            proj_mu = shared_prec @ means_mat.T  # (d, K)
            quad_mu = -0.5 * np.sum(means_mat * proj_mu.T, axis=1)  # (K,)
            cross = xh @ proj_mu  # (N, K)
            return (quad_x[:, None] + cross + quad_mu[None, :]).max(axis=1).astype(np.float32)

        return tied_score_fn

    def score_fn(h: np.ndarray) -> np.ndarray:
        xh = h.astype(np.float32)
        if l2_normalize:
            xh = xh / np.maximum(np.linalg.norm(xh, axis=1, keepdims=True), 1e-8)
        best = np.full(len(xh), -np.inf, dtype=np.float32)
        for mu_c, prec_c in zip(means, precs):
            diff = xh - mu_c[None, :]
            sc = (-0.5 * np.einsum("ni,ij,nj->n", diff, prec_c, diff)).astype(np.float32)
            best = np.maximum(best, sc)
        return best

    return score_fn


def fit_knn_scorer(
    h_fit: np.ndarray,
    k: int = 50,
    l2_normalize: bool = True,
) -> Callable[[np.ndarray], np.ndarray]:
    """Fit non-parametric k-NN OOD score `-||h_norm - h_{(k)}||_2` (Sun et al., 2022)."""
    bank = h_fit.astype(np.float32)
    if l2_normalize:
        bank = bank / np.maximum(np.linalg.norm(bank, axis=1, keepdims=True), 1e-8)
    k_eff = min(max(1, k), len(bank))
    b_norm2 = np.sum(bank**2, axis=1)

    def score_fn(h: np.ndarray) -> np.ndarray:
        q = h.astype(np.float32)
        if l2_normalize:
            q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-8)
        q_norm2 = np.sum(q**2, axis=1, keepdims=True)
        sq_d = np.maximum(q_norm2 + b_norm2[None, :] - 2.0 * (q @ bank.T), 0.0)
        kth_sq = np.partition(sq_d, kth=k_eff - 1, axis=1)[:, k_eff - 1]
        return (-np.sqrt(kth_sq)).astype(np.float32)

    return score_fn


def bootstrap_auroc_se(
    scores_id: np.ndarray,
    scores_ood: np.ndarray,
    n_boot: int = 200,
    seed: int = 0,
) -> tuple[float, float]:
    """Point estimate and bootstrap standard error of OOD AUROC (ID=1, OOD=0)."""
    y = np.concatenate([np.ones(len(scores_id)), np.zeros(len(scores_ood))])
    s = np.concatenate([scores_id, scores_ood])
    est = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    n1, n0 = len(scores_id), len(scores_ood)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        i1 = rng.integers(0, n1, size=n1)
        i0 = rng.integers(0, n0, size=n0)
        vals[b] = roc_auc_score(y, np.concatenate([scores_id[i1], scores_ood[i0]]))
    return est, float(np.std(vals, ddof=1))


def bootstrap_spearman_se(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 200,
    seed: int = 0,
) -> tuple[float, float]:
    """Point estimate and bootstrap standard error of Spearman rank correlation."""
    est = float(spearmanr(a, b).statistic)
    rng = np.random.default_rng(seed)
    n = len(a)
    vals = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[bi] = float(spearmanr(a[idx], b[idx]).statistic)
    return est, float(np.std(vals, ddof=1))


def paired_bootstrap_auroc_diff(
    scores_id_a: np.ndarray,
    scores_ood_a: np.ndarray,
    scores_id_b: np.ndarray,
    scores_ood_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[float, float, float, float]:
    """Paired bootstrap AUROC difference `AUROC(A) - AUROC(B)` with `(diff, se, ci_2.5, ci_97.5)`."""
    n1, n0 = len(scores_id_a), len(scores_ood_a)
    if len(scores_id_b) != n1 or len(scores_ood_b) != n0:
        raise ValueError("Paired bootstrap requires matching ID and OOD lengths.")
    y = np.concatenate([np.ones(n1), np.zeros(n0)])
    est_a = float(roc_auc_score(y, np.concatenate([scores_id_a, scores_ood_a])))
    est_b = float(roc_auc_score(y, np.concatenate([scores_id_b, scores_ood_b])))
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b_idx in range(n_boot):
        i1 = rng.integers(0, n1, size=n1)
        i0 = rng.integers(0, n0, size=n0)
        au_a = float(roc_auc_score(y, np.concatenate([scores_id_a[i1], scores_ood_a[i0]])))
        au_b = float(roc_auc_score(y, np.concatenate([scores_id_b[i1], scores_ood_b[i0]])))
        diffs[b_idx] = au_a - au_b
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    return est_a - est_b, float(np.std(diffs, ddof=1)), float(ci_lo), float(ci_hi)
