"""Exact Jacobian SVD and orthonormal VJP sketch evaluators for JEPA-SCORE."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.func import jacrev, vjp, vmap

SV_FLOOR = 1e-6


def make_orthonormal_probes(emb_dim: int, num_probes: int, seed: int) -> torch.Tensor:
    """Construct a deterministic CPU float32 matrix with orthonormal columns."""
    if emb_dim < 1 or not 1 <= num_probes <= emb_dim:
        raise ValueError(f"Require emb_dim >= 1 and 1 <= num_probes <= emb_dim, got {emb_dim}, {num_probes}")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    raw_u = torch.randn(emb_dim, num_probes, generator=gen, dtype=torch.float32)
    q_u, _ = torch.linalg.qr(raw_u, mode="reduced")
    return q_u


def _prepare_probes(probes: torch.Tensor | None, emb_dim: int, num_probes: int, seed: int) -> torch.Tensor:
    if probes is None:
        return make_orthonormal_probes(emb_dim, num_probes, seed)
    if tuple(probes.shape) != (emb_dim, num_probes):
        raise ValueError(f"Expected probes with shape {(emb_dim, num_probes)}, got {tuple(probes.shape)}")
    return probes.detach()


def _gram_singular_values(y: torch.Tensor, sv_floor: float = SV_FLOOR, col_chunk: int = 16384) -> torch.Tensor:
    """Compute descending singular values of `y` (B, m, D) via chunked float64 Gram accumulation."""
    if y.device.type == "mps":
        eigs = torch.linalg.eigvalsh(y @ y.transpose(-1, -2)).clamp_min(0.0)
        return torch.sqrt(eigs.flip(-1)).clamp_min(sv_floor)
    bsz, m_rows, d_in = y.shape
    g64 = torch.zeros((bsz, m_rows, m_rows), device=y.device, dtype=torch.float64)
    for c0 in range(0, d_in, col_chunk):
        yc = y[:, :, c0 : c0 + col_chunk].to(torch.float64)
        g64.baddbmm_(yc, yc.transpose(-1, -2))
    eigs = torch.linalg.eigvalsh(g64).clamp_min(0.0)
    return torch.sqrt(eigs.flip(-1)).to(dtype=y.dtype).clamp_min(sv_floor)


@dataclass
class PointwiseJacobianEval:
    """Embeddings, singular values, pure JEPA-SCORE, and CoV score on vector inputs."""

    z: np.ndarray
    svals: np.ndarray
    jepa_score: np.ndarray
    cov_score: np.ndarray


@dataclass
class ImageScoreEval:
    """Embeddings, pure JEPA-SCORE, and CoV score on image batches."""

    z: np.ndarray
    jepa_score: np.ndarray
    cov_score: np.ndarray


@torch.no_grad()
def evaluate_exact_jacobians(
    encoder: nn.Module,
    points: np.ndarray,
    device: torch.device,
    chunk_size: int = 256,
    sv_floor: float = SV_FLOOR,
) -> PointwiseJacobianEval:
    """Evaluate exact singular values of `J_f(x)` on `points` of shape (N, D)."""
    encoder.eval()
    x_arr = np.asarray(points, dtype=np.float32)

    def single_forward(x_single: torch.Tensor) -> torch.Tensor:
        return encoder(x_single.unsqueeze(0)).squeeze(0)

    batched_jac = vmap(jacrev(single_forward))
    z_chunks: list[np.ndarray] = []
    sv_chunks: list[np.ndarray] = []

    for start in range(0, len(x_arr), chunk_size):
        xb = torch.from_numpy(x_arr[start : start + chunk_size]).to(device)
        zb = encoder(xb)
        jb = batched_jac(xb)
        svb = torch.linalg.svdvals(jb)
        z_chunks.append(zb.cpu().numpy())
        sv_chunks.append(svb.cpu().numpy())

    z_all = np.concatenate(z_chunks, axis=0)
    sv_all = np.concatenate(sv_chunks, axis=0)
    safe_sv = np.maximum(sv_all, sv_floor)
    jepa_score = np.sum(np.log(safe_sv), axis=-1).astype(np.float32)
    gauss_logp = -0.5 * np.sum(z_all**2, axis=-1).astype(np.float32)
    cov_score = (jepa_score + gauss_logp).astype(np.float32)
    return PointwiseJacobianEval(z=z_all, svals=sv_all, jepa_score=jepa_score, cov_score=cov_score)


@torch.no_grad()
def exact_sv_and_z(
    model: nn.Module,
    imgs: torch.Tensor,
    chunk_size: int = 32,
    sv_floor: float = SV_FLOOR,
) -> tuple[np.ndarray, np.ndarray]:
    """Return embeddings `z` (N, d) and descending singular values `sv` (N, d) on images.

    Forms the (B, d, d) Gram matrix `J_f J_f^T` before `eigvalsh` so wide image
    Jacobians (d << C*H*W) stay within Apple Metal threadgroup limits.
    """
    model.eval()
    dev = next(model.parameters()).device

    def single_f(x1: torch.Tensor) -> torch.Tensor:
        return model(x1.unsqueeze(0)).squeeze(0)

    bjac = vmap(jacrev(single_f))
    z_l, sv_l = [], []
    for i in range(0, len(imgs), chunk_size):
        xb = imgs[i : i + chunk_size].to(dev)
        zb = model(xb)
        jb = bjac(xb).flatten(2)
        sv = _gram_singular_values(jb, sv_floor=sv_floor)
        z_l.append(zb.cpu().numpy())
        sv_l.append(sv.cpu().numpy())
    return np.concatenate(z_l, axis=0), np.concatenate(sv_l, axis=0)


@torch.no_grad()
def evaluate_exact_image_jacobians(
    encoder: nn.Module,
    imgs: torch.Tensor,
    chunk_size: int = 32,
    sv_floor: float = SV_FLOOR,
) -> ImageScoreEval:
    """Evaluate exact image JEPA-SCORE with singular values floored at `sv_floor`."""
    z, sv = exact_sv_and_z(encoder, imgs, chunk_size=chunk_size, sv_floor=sv_floor)
    js = np.sum(np.log(sv), axis=-1).astype(np.float32)
    cs = (js - 0.5 * np.sum(z**2, axis=-1)).astype(np.float32)
    return ImageScoreEval(z=z, jepa_score=js, cov_score=cs)


@torch.no_grad()
def evaluate_vjp_sketch(
    encoder: nn.Module,
    imgs: torch.Tensor,
    num_probes: int = 8,
    chunk_size: int = 64,
    seed: int = 0,
    sv_floor: float = SV_FLOOR,
    probes: torch.Tensor | None = None,
) -> ImageScoreEval:
    """Estimate JEPA-SCORE with one shared orthonormal output-space probe matrix `U`."""
    encoder.eval()
    dev = next(encoder.parameters()).device
    emb_dim = int(encoder.emb_dim)
    q_u = _prepare_probes(probes, emb_dim, num_probes, seed).to(dev)

    def single_f(x1: torch.Tensor) -> torch.Tensor:
        return encoder(x1.unsqueeze(0)).squeeze(0)

    def single_vjp(x1: torch.Tensor, u1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_out, vjp_fn = vjp(single_f, x1)
        (g_out,) = vjp_fn(u1)
        return z_out, g_out.reshape(-1)

    batched_vjp = vmap(single_vjp)

    z_l, js_l, cs_l = [], [], []
    for start in range(0, len(imgs), chunk_size):
        xb = imgs[start : start + chunk_size].to(dev)
        bsz = xb.shape[0]
        u_b = q_u.to(dtype=xb.dtype)

        rows = []
        zb = None
        for p_idx in range(num_probes):
            u_batch = u_b[:, p_idx].unsqueeze(0).expand(bsz, -1)
            z_out, g_out = batched_vjp(xb, u_batch)
            if zb is None:
                zb = z_out
            rows.append(g_out)
        assert zb is not None
        y_mat = torch.stack(rows, dim=1)
        sv = _gram_singular_values(y_mat, sv_floor=sv_floor)

        js = torch.log(sv).sum(dim=-1) * (emb_dim / float(num_probes))
        cs = js - 0.5 * zb.pow(2).sum(dim=-1)
        z_l.append(zb.cpu().numpy())
        js_l.append(js.cpu().numpy())
        cs_l.append(cs.cpu().numpy())

    return ImageScoreEval(
        z=np.concatenate(z_l, axis=0),
        jepa_score=np.concatenate(js_l, axis=0).astype(np.float32),
        cov_score=np.concatenate(cs_l, axis=0).astype(np.float32),
    )


def eval_vit_vjp_spectrum(
    model: nn.Module,
    imgs: torch.Tensor,
    num_probes: int = 16,
    batch_size: int = 32,
    seed: int = 0,
    sv_floor: float = SV_FLOOR,
    probes: torch.Tensor | None = None,
    compute_dtype: torch.dtype | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate `z` and singular values of `U^T J_f` with one shared probe matrix `U`.

    Uses reverse-mode `autograd.grad` instead of `torch.func.vjp` to support frozen
    Vision Transformers whose attention kernels are not `vmap`-compatible. Pass
    `compute_dtype=torch.float64` to eliminate float32 roundoff near terminal
    `LayerNorm` null directions.
    """
    import copy

    dev = next(model.parameters()).device
    run_mod = copy.deepcopy(model).to(device=dev, dtype=compute_dtype).eval() if compute_dtype is not None else model
    in_dtype = compute_dtype if compute_dtype is not None else imgs.dtype
    first_x = imgs[:batch_size].detach().clone().to(device=dev, dtype=in_dtype).requires_grad_(True)
    first_z = run_mod(first_x)
    emb_d = int(first_z.shape[1])
    q_u = _prepare_probes(probes, emb_d, num_probes, seed).to(device=dev, dtype=first_z.dtype)
    if compute_dtype == torch.float64:
        q_u, _ = torch.linalg.qr(q_u, mode="reduced")
    z_l, sv_l = [], []
    for i in range(0, len(imgs), batch_size):
        if i == 0:
            xb, zb = first_x, first_z
        else:
            xb = imgs[i : i + batch_size].detach().clone().to(device=dev, dtype=in_dtype).requires_grad_(True)
            zb = run_mod(xb)
        u_b = q_u.to(dtype=zb.dtype)
        rows = []
        for p in range(num_probes):
            g = torch.autograd.grad((zb * u_b[:, p]).sum(), xb, retain_graph=(p < num_probes - 1))[0]
            rows.append(g.detach().flatten(1))
        y = torch.stack(rows, dim=1)
        sv = _gram_singular_values(y, sv_floor=sv_floor)
        z_l.append(zb.detach().cpu().numpy())
        sv_l.append(sv.detach().cpu().numpy())
    out_dt = np.float64 if compute_dtype == torch.float64 else np.float32
    if run_mod is not model:
        del run_mod
    return np.concatenate(z_l, axis=0).astype(np.float32), np.concatenate(sv_l, axis=0).astype(out_dt)


class BackboneFeatureModule(nn.Module):
    """Module adapter exposing `encoder.encode_features(x)` for same-layer Jacobian scoring."""

    def __init__(self, encoder: nn.Module, emb_dim: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.emb_dim = emb_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder.encode_features(x)  # type: ignore[operator]


def select_id_eigengap_m(sv_id_val: np.ndarray, max_m: int = 8, sv_floor: float = SV_FLOOR) -> int:
    """Select truncation prefix `m in {1, ..., max_m}` maximizing the mean ID log-singular-value gap."""
    mean_lsv = np.mean(np.log(np.maximum(sv_id_val, sv_floor)), axis=0)
    gaps = mean_lsv[:max_m] - mean_lsv[1 : max_m + 1]
    return int(np.argmax(gaps) + 1)
