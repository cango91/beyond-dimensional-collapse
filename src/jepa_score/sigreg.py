"""LeJEPA objective with Sketched Isotropic Gaussian Regularization (SIGReg)."""

from __future__ import annotations

import torch


def sigreg_epps_pulley(
    z: torch.Tensor,
    num_slices: int = 256,
    num_knots: int = 33,
    t_max: float = 3.0,
    scale_by_batch: bool = False,
) -> torch.Tensor:
    """Sliced Epps-Pulley distance from `z` (B, d) to N(0, I_d) on [0, t_max].

    When `scale_by_batch` is True, multiplies the quadrature integral by B so the
    null statistic is O(1), matching lam_eff = B*lam / (1 - lam + B*lam).
    """
    if z.ndim != 2:
        raise ValueError(f"Expected 2D tensor (B, d), got shape {tuple(z.shape)}")
    bsz, d = z.shape
    device, dtype = z.device, z.dtype

    dirs = torch.randn(d, num_slices, device=device, dtype=dtype)
    dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp_min(1e-12)
    proj = z @ dirs

    # Fold [-t_max, t_max] onto [0, t_max] via even symmetry of |phi(t) - phi_0(t)|^2 * w(t).
    t = torch.linspace(0.0, t_max, num_knots, device=device, dtype=dtype)
    dt = t_max / (num_knots - 1)
    trap_w = torch.full((num_knots,), 2.0 * dt, device=device, dtype=dtype)
    trap_w[0] = dt
    trap_w[-1] = dt

    phi0 = torch.exp(-0.5 * t.pow(2))
    gauss_w = phi0 * trap_w

    angles = proj.unsqueeze(-1) * t
    ecf_real = torch.cos(angles).mean(dim=0)
    ecf_imag = torch.sin(angles).mean(dim=0)

    sq_err = (ecf_real - phi0).pow(2) + ecf_imag.pow(2)
    out = (sq_err * gauss_w).sum(dim=-1).mean()
    return out * float(bsz) if scale_by_batch else out


def lejepa_loss(
    z_views: torch.Tensor,
    lam: float = 0.25,
    num_slices: int = 256,
    num_knots: int = 33,
    t_max: float = 3.0,
    pred_reduce: str = "mean",
    scale_by_batch: bool = False,
    return_stats: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute (1 - lam) * L_pred + lam * L_SIGReg over views `z_views` of shape (V, B, d).

    `pred_reduce="mean"` averages view variance by 1/d to match the E[u_j^2] = 1/d
    slice gradient scaling of SIGReg; `"sum"` sums over d.
    """
    if z_views.ndim != 3:
        raise ValueError(f"Expected 3D tensor (V, B, d), got shape {tuple(z_views.shape)}")
    v_count = z_views.shape[0]
    z_mean = z_views.mean(dim=0, keepdim=True)
    if pred_reduce == "mean":
        pred_loss = (z_views - z_mean).pow(2).mean()
    elif pred_reduce == "sum":
        pred_loss = (z_views - z_mean).pow(2).sum(dim=-1).mean()
    else:
        raise ValueError(f"Unknown pred_reduce: {pred_reduce}")

    reg_terms = [
        sigreg_epps_pulley(
            z_views[v],
            num_slices=num_slices,
            num_knots=num_knots,
            t_max=t_max,
            scale_by_batch=scale_by_batch,
        )
        for v in range(v_count)
    ]
    reg_loss = torch.stack(reg_terms).mean()
    total = (1.0 - lam) * pred_loss + lam * reg_loss
    if not return_stats:
        return total, {}

    return total, {
        "total": float(total.detach()),
        "pred": float(pred_loss.detach()),
        "sigreg": float(reg_loss.detach()),
    }
