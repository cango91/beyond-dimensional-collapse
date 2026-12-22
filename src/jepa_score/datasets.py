"""Synthetic ground-truth density benchmarks with exact or quadrature-exact log p(x)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np


class DensityDataset(ABC):
    """Interface for synthetic distributions with known log-density `log_prob`."""

    name: str
    ambient_dim: int
    intrinsic_dim: int

    @abstractmethod
    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw `n` float32 samples of shape (n, ambient_dim)."""

    @abstractmethod
    def log_prob(self, x: np.ndarray) -> np.ndarray:
        """Evaluate log p(x) as float32 of shape (n,)."""

    def sample_views(
        self,
        x: np.ndarray,
        num_views: int,
        aug_sigma: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Draw `num_views` isotropic Gaussian perturbations around `x`: shape (V, B, D)."""
        noise = rng.normal(0.0, aug_sigma, size=(num_views, *x.shape)).astype(np.float32)
        return x[None, :, :] + noise


class ScaledDataset(DensityDataset):
    """Spatial rescaling X' = s * X with log p'(x') = log p(x'/s) - D * log(s)."""

    def __init__(self, base: DensityDataset, scale: float) -> None:
        self.base = base
        self.scale = float(scale)
        self.name = f"{base.name}_s{scale:.1f}"
        self.ambient_dim = base.ambient_dim
        self.intrinsic_dim = base.intrinsic_dim

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return (self.base.sample(n, rng) * self.scale).astype(np.float32)

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        return (self.base.log_prob(x / self.scale) - self.ambient_dim * np.log(self.scale)).astype(np.float32)


class AnisotropicGMM(DensityDataset):
    """Six-mode anisotropic Gaussian mixture spanning sharp peaks and broad tails."""

    def __init__(self, dim: int = 4, seed: int = 0) -> None:
        self.name = f"aniso_gmm_{dim}d"
        self.ambient_dim = dim
        self.intrinsic_dim = dim
        rng = np.random.default_rng(seed)

        self.weights = np.array([0.28, 0.24, 0.18, 0.14, 0.09, 0.07], dtype=np.float64)
        self.weights /= self.weights.sum()

        self.means = rng.uniform(-2.4, 2.4, size=(6, dim)).astype(np.float64)
        self.means[0] = np.zeros(dim)
        self.means[0, 0] = -1.6
        self.means[1] = np.zeros(dim)
        self.means[1, 0] = 1.6

        scales = [0.22, 0.28, 0.55, 0.65, 1.15, 1.40]
        self.covs = []
        self.chols = []
        self.precisions = []
        self.log_dets = []
        for idx, base_s in enumerate(scales):
            q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
            eig_spread = np.geomspace(base_s * 0.6, base_s * 1.8, dim)
            if idx < 2:
                eig_spread = np.geomspace(base_s * 0.5, base_s * 1.2, dim)
            cov = q @ np.diag(eig_spread**2) @ q.T
            cov = 0.5 * (cov + cov.T)
            chol = np.linalg.cholesky(cov)
            prec = np.linalg.inv(cov)
            sign, logdet = np.linalg.slogdet(cov)
            assert sign > 0
            self.covs.append(cov)
            self.chols.append(chol)
            self.precisions.append(prec)
            self.log_dets.append(logdet)

        self.log_weights = np.log(self.weights)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        comps = rng.choice(len(self.weights), size=n, p=self.weights)
        out = np.empty((n, self.ambient_dim), dtype=np.float64)
        for k in range(len(self.weights)):
            mask = comps == k
            cnt = int(mask.sum())
            if cnt == 0:
                continue
            eps = rng.normal(size=(cnt, self.ambient_dim))
            out[mask] = self.means[k] + eps @ self.chols[k].T
        return out.astype(np.float32)

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        x64 = np.asarray(x, dtype=np.float64)
        n, d = x64.shape
        const = -0.5 * d * math.log(2.0 * math.pi)
        comp_lp = np.empty((len(self.weights), n), dtype=np.float64)
        for k in range(len(self.weights)):
            diff = x64 - self.means[k]
            maha = np.einsum("ni,ij,nj->n", diff, self.precisions[k], diff)
            comp_lp[k] = self.log_weights[k] + const - 0.5 * (self.log_dets[k] + maha)
        max_lp = np.max(comp_lp, axis=0, keepdims=True)
        lse = max_lp[0] + np.log(np.sum(np.exp(comp_lp - max_lp), axis=0))
        return lse.astype(np.float32)


class NoisySpiralManifold(DensityDataset):
    """Non-self-intersecting 1D curve embedded orthogonally in R^D with ambient Gaussian noise.

    Marginal log p(x) is evaluated by trapezoidal quadrature over u in [-2.0, 9.5] (>6 sigma).
    """

    def __init__(
        self,
        ambient_dim: int = 8,
        noise_std: float = 0.18,
        quad_points: int = 1600,
        seed: int = 0,
    ) -> None:
        if ambient_dim < 4:
            raise ValueError(f"ambient_dim must be >= 4, got {ambient_dim}")
        self.name = f"noisy_spiral_{ambient_dim}d"
        self.ambient_dim = ambient_dim
        self.intrinsic_dim = 1
        self.noise_std = noise_std
        rng = np.random.default_rng(seed)

        q, _ = np.linalg.qr(rng.normal(size=(ambient_dim, ambient_dim)))
        self.proj = q[:, :4].astype(np.float64)

        self.u_weights = np.array([0.45, 0.35, 0.20], dtype=np.float64)
        self.u_means = np.array([1.2, 3.6, 5.2], dtype=np.float64)
        self.u_stds = np.array([0.28, 0.55, 1.05], dtype=np.float64)

        self.u_grid = np.linspace(-2.0, 9.5, quad_points, dtype=np.float64)
        du = self.u_grid[1] - self.u_grid[0]
        trap_w = np.full(quad_points, du, dtype=np.float64)
        trap_w[0] *= 0.5
        trap_w[-1] *= 0.5
        pu = self._latent_pdf(self.u_grid)
        self.log_quad_w = np.log(np.maximum(pu * trap_w, 1e-300))
        self.curve_grid = self._embed_u(self.u_grid)

    def _latent_pdf(self, u: np.ndarray) -> np.ndarray:
        pdf = np.zeros_like(u, dtype=np.float64)
        for w, m, s in zip(self.u_weights, self.u_means, self.u_stds):
            pdf += w * np.exp(-0.5 * ((u - m) / s) ** 2) / (math.sqrt(2.0 * math.pi) * s)
        return pdf

    def _embed_u(self, u: np.ndarray) -> np.ndarray:
        r = 0.6 + 0.35 * u
        feats = np.stack(
            [
                r * np.cos(1.3 * u),
                r * np.sin(1.3 * u),
                0.7 * np.cos(0.55 * u),
                0.45 * u - 1.2,
            ],
            axis=-1,
        )
        return feats @ self.proj.T

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        comps = rng.choice(len(self.u_weights), size=n, p=self.u_weights)
        u = rng.normal(self.u_means[comps], self.u_stds[comps])
        clean = self._embed_u(u)
        noisy = clean + rng.normal(0.0, self.noise_std, size=clean.shape)
        return noisy.astype(np.float32)

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        x64 = np.asarray(x, dtype=np.float64)
        n, d = x64.shape
        inv_var = 1.0 / (self.noise_std**2)
        const = -0.5 * d * math.log(2.0 * math.pi * self.noise_std**2)

        out = np.empty(n, dtype=np.float64)
        chunk = 256
        g_norm2 = np.sum(self.curve_grid**2, axis=1)
        for start in range(0, n, chunk):
            xb = x64[start : start + chunk]
            x_norm2 = np.sum(xb**2, axis=1, keepdims=True)
            sq_dist = np.maximum(x_norm2 + g_norm2[None, :] - 2.0 * (xb @ self.curve_grid.T), 0.0)
            log_terms = self.log_quad_w[None, :] + const - 0.5 * inv_var * sq_dist
            m = np.max(log_terms, axis=1, keepdims=True)
            out[start : start + chunk] = m[:, 0] + np.log(np.sum(np.exp(log_terms - m), axis=1))
        return out.astype(np.float32)
