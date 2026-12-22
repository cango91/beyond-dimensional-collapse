#!/usr/bin/env python3
"""Synthetic benchmarks for 1D variational profiles, phase transition, KL contrast, manifold embedding, and Nyquist aliasing."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import math
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

from jepa_score.datasets import AnisotropicGMM, DensityDataset, NoisySpiralManifold, ScaledDataset
from jepa_score.jacobian import evaluate_exact_jacobians
from jepa_score.metrics import covariance_error, rankme, sample_sd
from jepa_score.models import RealNVP4D, SmoothResidualEncoder
from jepa_score.sigreg import lejepa_loss, sigreg_epps_pulley

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"


class _Monotone1DFlow(nn.Module):
    """Strictly increasing 1D map parameterized by positive softplus-RBF derivative."""

    def __init__(self, num_centers: int = 64, bound: float = 3.5) -> None:
        super().__init__()
        self.register_buffer("centers", torch.linspace(-bound, bound, num_centers))
        self.log_width = nn.Parameter(torch.tensor(math.log(0.22)))
        self.weights = nn.Parameter(torch.full((num_centers,), -2.0))
        self.base_log_slope = nn.Parameter(torch.tensor(-12.0))
        self.shift = nn.Parameter(torch.tensor(0.0))

    def forward_and_deriv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x1 = x.squeeze(-1)
        c = self.centers
        w = torch.exp(self.log_width).clamp(0.06, 1.5)
        # Integral of exp(-((u - c)/w)^2) du = 0.5 * sqrt(pi) * w * erf((x - c)/w).
        diff = (x1.unsqueeze(-1) - c.unsqueeze(0)) / w
        pos_w = F.softplus(self.weights) * 0.15
        base = torch.exp(self.base_log_slope)
        deriv = base + (torch.exp(-diff.pow(2)) * pos_w.unsqueeze(0)).sum(dim=-1)
        val = self.shift + base * x1 + (0.5 * math.sqrt(math.pi) * w * torch.erf(diff) * pos_w.unsqueeze(0)).sum(dim=-1)
        return val, deriv


def run_variational_1d() -> None:
    print("\n=== [0/5] 1D Variational Profiles: SIGReg Cliffs vs Mode-Folding vs KL ===")
    rng = np.random.default_rng(2027)
    n_tr = 12000
    # Asymmetric bimodal mixture (weights 0.60, 0.40 at -1.5, +1.5; sigma_mode = 0.25).
    sigma_m = 0.25
    comps = rng.choice(2, size=n_tr, p=[0.60, 0.40])
    means = np.array([-1.5, 1.5], dtype=np.float64)
    x_tr = (means[comps] + rng.normal(0.0, sigma_m, size=n_tr)).astype(np.float32)[:, None]

    # Symmetric bimodal mixture for the even mode-folding comparison.
    comps_sym = rng.choice(2, size=n_tr, p=[0.50, 0.50])
    x_sym = (means[comps_sym] + rng.normal(0.0, sigma_m, size=n_tr)).astype(np.float32)[:, None]

    def pdf_bimodal(xg: np.ndarray, w0: float = 0.60) -> np.ndarray:
        c = 1.0 / (math.sqrt(2.0 * math.pi) * sigma_m)
        p0 = w0 * c * np.exp(-0.5 * ((xg + 1.5) / sigma_m) ** 2)
        p1 = (1.0 - w0) * c * np.exp(-0.5 * ((xg - 1.5) / sigma_m) ** 2)
        return p0 + p1

    def train_1d_sigreg(x_data: np.ndarray, lam: float, aug: float, even_fold: bool = False, seed: int = 42) -> nn.Module:
        torch.manual_seed(seed)
        r = np.random.default_rng(seed)
        base = SmoothResidualEncoder(in_dim=1, emb_dim=1, hidden_dim=96, num_layers=3)
        if not even_fold:
            # Initialize near identity so separated modes start distinct unless invariance collapses them.
            with torch.no_grad():
                base.out_proj.weight.mul_(0.5)

        class _Wrap(nn.Module):
            def __init__(self, net: nn.Module, fold: bool) -> None:
                super().__init__()
                self.net = net
                self.fold = fold

            def forward(self, u: torch.Tensor) -> torch.Tensor:
                inp = torch.sqrt(u.pow(2) + 1e-6) if self.fold else u
                return self.net(inp)

        model = _Wrap(base, even_fold)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1500, eta_min=1e-5)
        for _ in range(1500):
            ix = r.integers(0, len(x_data), size=512)
            xb = torch.from_numpy(x_data[ix])
            v1 = xb + torch.randn_like(xb) * aug
            v2 = xb + torch.randn_like(xb) * aug
            zv = torch.stack([model(v1), model(v2)], dim=0)
            loss, _ = lejepa_loss(zv, lam=lam, num_slices=16, num_knots=33, pred_reduce="mean")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        model.eval()
        return model

    # Low rho_inv = 0.0102 (aligned), moderate rho_inv = 4.00, and binding local-Dirichlet rho_inv = 33.73 > c_1(-1.5) = 27.85
    # where sigma_aug / sigma_mode = 0.065 / 0.25 = 0.26 << 1 and Eq. (4) strictly caps mode log-slope below exact Gaussianization.
    m_sig_lo = train_1d_sigreg(x_tr, lam=0.85, aug=0.06, even_fold=False, seed=42)
    m_sig_hi = train_1d_sigreg(x_tr, lam=0.15, aug=0.21, even_fold=False, seed=42)
    m_sig_bind = train_1d_sigreg(x_tr, lam=0.002, aug=0.065, even_fold=False, seed=42)
    m_fold_hi = train_1d_sigreg(x_sym, lam=0.15, aug=0.21, even_fold=True, seed=42)
    m_fold_asym = train_1d_sigreg(x_tr, lam=0.15, aug=0.21, even_fold=True, seed=42)
    m_fold_bind = train_1d_sigreg(x_tr, lam=0.002, aug=0.065, even_fold=True, seed=42)

    def train_1d_kl(x_data: np.ndarray, lam_v: float, aug_v: float, seed: int = 42) -> _Monotone1DFlow:
        torch.manual_seed(seed)
        r_kl = np.random.default_rng(seed)
        m_k = _Monotone1DFlow()
        opt_kl = torch.optim.AdamW(m_k.parameters(), lr=2e-2, eps=1e-12, weight_decay=0.0)
        sched_kl = torch.optim.lr_scheduler.CosineAnnealingLR(opt_kl, T_max=2000, eta_min=1e-4)
        inv_weight = (1.0 - lam_v) / lam_v
        for _ in range(2000):
            ix = r_kl.integers(0, len(x_data), size=512)
            xb = torch.from_numpy(x_data[ix])
            v1 = xb + torch.randn_like(xb) * aug_v
            v2 = xb + torch.randn_like(xb) * aug_v
            z1, d1 = m_k.forward_and_deriv(v1)
            z2, d2 = m_k.forward_and_deriv(v2)
            zm = 0.5 * (z1 + z2)
            pred = 0.5 * ((z1 - zm).pow(2).mean() + (z2 - zm).pow(2).mean())
            kl = (0.25 * (z1.pow(2) + z2.pow(2)) - 0.5 * (torch.log(d1) + torch.log(d2))).mean()
            loss_kl = inv_weight * pred + kl
            opt_kl.zero_grad(set_to_none=True)
            loss_kl.backward()
            opt_kl.step()
            sched_kl.step()
        return m_k

    m_kl = train_1d_kl(x_tr, 0.15, 0.21, seed=42)
    m_kl_bind = train_1d_kl(x_tr, 0.002, 0.065, seed=42)

    xg = np.linspace(-2.6, 2.6, 261, dtype=np.float32)
    xt = torch.from_numpy(xg[:, None]).requires_grad_(True)

    def eval_1d_fn(mod: nn.Module, x_in: torch.Tensor = xt) -> tuple[np.ndarray, np.ndarray]:
        y = mod(x_in)
        dy = torch.autograd.grad(y.sum(), x_in)[0]
        yn = y.detach().squeeze(-1).numpy()
        dyn = np.maximum(np.abs(dy.detach().squeeze(-1).numpy()), 1e-6)
        return yn, np.log(dyn)

    f_lo, ls_lo = eval_1d_fn(m_sig_lo)
    f_hi, ls_hi = eval_1d_fn(m_sig_hi)
    f_bd, ls_bd = eval_1d_fn(m_sig_bind)
    f_fd, ls_fd = eval_1d_fn(m_fold_hi)
    f_fa, ls_fa = eval_1d_fn(m_fold_asym)
    f_fb, ls_fb = eval_1d_fn(m_fold_bind)
    with torch.no_grad():
        xg_t = torch.from_numpy(xg[:, None])
        z_kl_t, d_kl_t = m_kl.forward_and_deriv(xg_t)
        f_kl = z_kl_t.numpy()
        ls_kl = np.log(np.maximum(d_kl_t.numpy(), 1e-6))
        z_kl_b, d_kl_b = m_kl_bind.forward_and_deriv(xg_t)
        f_kl_bd = z_kl_b.numpy()
        ls_kl_bd = np.log(np.maximum(d_kl_b.numpy(), 1e-6))

    log_p = np.log(np.maximum(pdf_bimodal(xg, 0.60), 1e-30))
    rows: list[dict[str, object]] = []
    for i, xv in enumerate(xg):
        rows.append(
            {
                "x": round(float(xv), 4),
                "log_p": round(float(log_p[i]), 5),
                "f_sigreg_aligned": round(float(f_lo[i]), 5),
                "log_slope_sigreg_aligned": round(float(ls_lo[i]), 5),
                "f_sigreg_inverted": round(float(f_hi[i]), 5),
                "log_slope_sigreg_inverted": round(float(ls_hi[i]), 5),
                "f_sigreg_binding": round(float(f_bd[i]), 5),
                "log_slope_sigreg_binding": round(float(ls_bd[i]), 5),
                "f_kl_high_rho": round(float(f_kl[i]), 5),
                "log_slope_kl_high_rho": round(float(ls_kl[i]), 5),
                "f_kl_binding": round(float(f_kl_bd[i]), 5),
                "log_slope_kl_binding": round(float(ls_kl_bd[i]), 5),
                "f_sigreg_folded": round(float(f_fd[i]), 5),
                "log_slope_sigreg_folded": round(float(ls_fd[i]), 5),
                "f_sigreg_folded_asym": round(float(f_fa[i]), 5),
                "log_slope_sigreg_folded_asym": round(float(ls_fa[i]), 5),
                "f_sigreg_folded_binding": round(float(f_fb[i]), 5),
                "log_slope_sigreg_folded_binding": round(float(ls_fb[i]), 5),
            }
        )
    out = RESULTS_DIR / "variational_1d.tsv"
    write_tsv(out, rows)

    # 3-seed sample-based Spearman rho(log |f'(X)|, log p(X)) for X ~ p (N=4000)
    rng_te = np.random.default_rng(7777)
    c_te = rng_te.choice(2, size=4000, p=[0.60, 0.40])
    x_te_asym = (means[c_te] + rng_te.normal(0.0, sigma_m, size=4000)).astype(np.float32)
    lp_te_asym = np.log(np.maximum(pdf_bimodal(x_te_asym, 0.60), 1e-30))
    xt_te_asym = torch.from_numpy(x_te_asym[:, None]).requires_grad_(True)

    c_te_s = rng_te.choice(2, size=4000, p=[0.50, 0.50])
    x_te_sym = (means[c_te_s] + rng_te.normal(0.0, sigma_m, size=4000)).astype(np.float32)
    lp_te_sym = np.log(np.maximum(pdf_bimodal(x_te_sym, 0.50), 1e-30))
    xt_te_sym = torch.from_numpy(x_te_sym[:, None]).requires_grad_(True)
    lp_grid_sym = np.log(np.maximum(pdf_bimodal(xg, 0.50), 1e-30))

    # Multi-scale bimodal mixture p_ms(x) = 0.50 * N(-1.5, 0.12^2) + 0.50 * N(+1.5, 0.60^2).
    sigma_ms1, sigma_ms2 = 0.12, 0.60
    stds_ms = np.array([sigma_ms1, sigma_ms2], dtype=np.float64)

    def pdf_multiscale(xv: np.ndarray) -> np.ndarray:
        c1 = 0.50 / (math.sqrt(2.0 * math.pi) * sigma_ms1)
        c2 = 0.50 / (math.sqrt(2.0 * math.pi) * sigma_ms2)
        return c1 * np.exp(-0.5 * ((xv + 1.5) / sigma_ms1) ** 2) + c2 * np.exp(-0.5 * ((xv - 1.5) / sigma_ms2) ** 2)

    rng_ms = np.random.default_rng(2028)
    c_ms_tr = rng_ms.choice(2, size=n_tr, p=[0.50, 0.50])
    x_ms_tr = (means[c_ms_tr] + rng_ms.normal(0.0, 1.0, size=n_tr) * stds_ms[c_ms_tr]).astype(np.float32)[:, None]
    rng_ms_te = np.random.default_rng(7778)
    c_ms_te = rng_ms_te.choice(2, size=4000, p=[0.50, 0.50])
    x_ms_te = (means[c_ms_te] + rng_ms_te.normal(0.0, 1.0, size=4000) * stds_ms[c_ms_te]).astype(np.float32)
    lp_ms_te = np.log(np.maximum(pdf_multiscale(x_ms_te), 1e-30))
    xt_ms_te = torch.from_numpy(x_ms_te[:, None]).requires_grad_(True)
    lp_ms_grid = np.log(np.maximum(pdf_multiscale(xg), 1e-30))

    dist_map = {
        "asym": (x_tr, x_te_asym, xt_te_asym, lp_te_asym, log_p, sigma_m),
        "sym": (x_sym, x_te_sym, xt_te_sym, lp_te_sym, lp_grid_sym, sigma_m),
        "ms": (x_ms_tr, x_ms_te, xt_ms_te, lp_ms_te, lp_ms_grid, sigma_ms1),
    }

    sum_rows: list[dict[str, object]] = []
    for key_1d, lam_v, aug_v, fold_flag, dist_kind, is_kl in [
        ("sigreg_aligned", 0.85, 0.06, False, "asym", False),
        ("sigreg_inverted_rho4", 0.15, 0.21, False, "asym", False),
        ("sigreg_binding_rho34", 0.002, 0.065, False, "asym", False),
        ("kl_rho4", 0.15, 0.21, False, "asym", True),
        ("kl_binding_rho34", 0.002, 0.065, False, "asym", True),
        ("folded_sym_rho4", 0.15, 0.21, True, "sym", False),
        ("folded_asym_rho4", 0.15, 0.21, True, "asym", False),
        ("folded_asym_binding_rho34", 0.002, 0.065, True, "asym", False),
        ("multiscale_sigreg_rho8", 0.01, 0.035, False, "ms", False),
        ("multiscale_kl_rho8", 0.01, 0.035, False, "ms", True),
        ("multiscale_sigreg_binding", 0.005, 0.035, False, "ms", False),
        ("multiscale_kl_binding", 0.005, 0.035, False, "ms", True),
    ]:
        x_dat, x_eval_np, xt_eval, lp_s, lp_g, sigma_ref = dist_map[dist_kind]
        sp_sample_l, sp_grid_l, m1_l, m2_l, val_l, sep_l = [], [], [], [], [], []
        idx_val = int(np.argmin(np.abs(xg - 0.0)))
        idx_m1 = int(np.argmin(np.abs(xg + 1.5)))
        idx_m2 = int(np.argmin(np.abs(xg - 1.5)))
        for sd in (42, 43, 44):
            if is_kl:
                mk = train_1d_kl(x_dat, lam_v, aug_v, seed=sd)
                with torch.no_grad():
                    fg, dg = mk.forward_and_deriv(torch.from_numpy(xg[:, None]))
                    _, ds_te = mk.forward_and_deriv(torch.from_numpy(x_eval_np[:, None]))
                f_g = fg.numpy()
                ls_g = np.log(np.maximum(dg.numpy(), 1e-6))
                ls_s = np.log(np.maximum(ds_te.numpy(), 1e-6))
            else:
                md = train_1d_sigreg(x_dat, lam=lam_v, aug=aug_v, even_fold=fold_flag, seed=sd)
                f_g, ls_g = eval_1d_fn(md, xt)
                _, ls_s = eval_1d_fn(md, xt_eval)
            sp_sample_l.append(float(spearmanr(ls_s, lp_s).statistic))
            sp_grid_l.append(float(spearmanr(ls_g, lp_g).statistic))
            m1_l.append(float(ls_g[idx_m1]))
            m2_l.append(float(ls_g[idx_m2]))
            val_l.append(float(ls_g[idx_val]))
            sep_l.append(float(abs(f_g[idx_m2] - f_g[idx_m1])))
        rho_val = ((1.0 - lam_v) / lam_v) * ((aug_v / sigma_ref) ** 2)
        sum_rows.append(
            {
                "regime": key_1d,
                "lam": lam_v,
                "aug_sigma": aug_v,
                "aug_over_mode": round(aug_v / sigma_ref, 4),
                "rho_inv": round(rho_val, 4),
                "sp_sample_mean": round(float(np.mean(sp_sample_l)), 4),
                "sp_sample_sd": round(sample_sd(sp_sample_l), 4),
                "sp_grid_mean": round(float(np.mean(sp_grid_l)), 4),
                "sp_grid_sd": round(sample_sd(sp_grid_l), 4),
                "log_slope_m1_mean": round(float(np.mean(m1_l)), 3),
                "log_slope_m2_mean": round(float(np.mean(m2_l)), 3),
                "log_slope_valley_mean": round(float(np.mean(val_l)), 3),
                "mode_sep_delta_mean": round(float(np.mean(sep_l)), 4),
            }
        )
        print(
            f"  1D {key_1d:25s} | rho_inv={rho_val:6.2f} | sp(X~p)={sum_rows[-1]['sp_sample_mean']:+.3f}±{sum_rows[-1]['sp_sample_sd']:.3f} | "
            f"sp(grid)={sum_rows[-1]['sp_grid_mean']:+.3f} | m1={sum_rows[-1]['log_slope_m1_mean']:+.2f} m2={sum_rows[-1]['log_slope_m2_mean']:+.2f} "
            f"val={sum_rows[-1]['log_slope_valley_mean']:+.2f} Delta={sum_rows[-1]['mode_sep_delta_mean']:.3f}"
        )
    write_tsv(RESULTS_DIR / "variational_1d_summary.tsv", sum_rows)
    print(f"  Saved: {out} and variational_1d_summary.tsv")


def train_resmlp(
    ds: DensityDataset,
    lam: float,
    aug_sigma: float,
    emb_dim: int = 4,
    steps: int = 1000,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    num_knots: int = 33,
    input_scale_init: float = 1.0,
    seed: int = 42,
) -> SmoothResidualEncoder:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x_tr = ds.sample(10000, rng)
    model = SmoothResidualEncoder(in_dim=ds.ambient_dim, emb_dim=emb_dim, hidden_dim=128, num_layers=3)
    if input_scale_init != 1.0:
        with torch.no_grad():
            model.input_proj.weight.div_(input_scale_init)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), eps=1e-10, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)

    model.train()
    for _ in range(steps):
        idx = rng.integers(0, len(x_tr), size=256)
        views = ds.sample_views(x_tr[idx], num_views=2, aug_sigma=aug_sigma, rng=rng)
        vt = torch.from_numpy(views)
        zv = model(vt.reshape(512, ds.ambient_dim)).reshape(2, 256, emb_dim)
        loss, _ = lejepa_loss(zv, lam=lam, num_slices=96, num_knots=num_knots, pred_reduce="mean")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    model.eval()
    return model


def eval_resmlp(model: nn.Module, x_test: np.ndarray, lp_test: np.ndarray) -> dict[str, float]:
    ev = evaluate_exact_jacobians(model, x_test, device=torch.device("cpu"))
    z = ev.z
    s_pure = ev.jepa_score
    s_cov = ev.cov_score
    s_gauss = -0.5 * np.sum(z**2, axis=-1)
    cov = np.cov(z, rowvar=False)
    return {
        "sp_pure": float(spearmanr(s_pure, lp_test).statistic),
        "sp_cov": float(spearmanr(s_cov, lp_test).statistic),
        "sp_gauss": float(spearmanr(s_gauss, lp_test).statistic),
        "unsup_corr": float(spearmanr(s_pure, s_gauss).statistic),
        "rankme": rankme(z),
        "tr_cov_z": float(np.trace(cov)),
        "cov_err": covariance_error(z),
        "logdet_std": float(np.std(s_pure, ddof=1)),
    }


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _eval_phase_cell(task: tuple[str, float, bool, float, float, float]) -> dict[str, object]:
    mode_tag, wd, scale_init, sc, lam, a1 = task
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    base_ds = AnisotropicGMM(dim=4, seed=0)
    ds = ScaledDataset(base_ds, scale=sc)
    x_te = ds.sample(1000, np.random.default_rng(777))
    lp_te = ds.log_prob(x_te)
    aug = round(a1 * sc, 4)
    mets = [
        eval_resmlp(
            train_resmlp(
                ds,
                lam=lam,
                aug_sigma=aug,
                weight_decay=wd,
                input_scale_init=(sc if scale_init else 1.0),
                seed=sd,
            ),
            x_te,
            lp_te,
        )
        for sd in [42, 43, 44]
    ]
    rho_inv = ((1.0 - lam) / lam) * ((a1 / 0.22) ** 2)
    return {
        "mode": mode_tag,
        "weight_decay": wd,
        "scale_input_init": scale_init,
        "scale": sc,
        "lam": lam,
        "aug_sigma": aug,
        "rho_inv": round(rho_inv, 6),
        "sp_pure": round(float(np.mean([m["sp_pure"] for m in mets])), 4),
        "sp_pure_sd": round(sample_sd([m["sp_pure"] for m in mets]), 4),
        "sp_cov": round(float(np.mean([m["sp_cov"] for m in mets])), 4),
        "sp_cov_sd": round(sample_sd([m["sp_cov"] for m in mets]), 4),
        "sp_gauss": round(float(np.mean([m["sp_gauss"] for m in mets])), 4),
        "sp_gauss_sd": round(sample_sd([m["sp_gauss"] for m in mets]), 4),
        "unsup_corr": round(float(np.mean([m["unsup_corr"] for m in mets])), 4),
        "unsup_corr_sd": round(sample_sd([m["unsup_corr"] for m in mets]), 4),
        "rankme": round(float(np.mean([m["rankme"] for m in mets])), 3),
        "rankme_sd": round(sample_sd([m["rankme"] for m in mets]), 3),
        "tr_cov_z": round(float(np.mean([m["tr_cov_z"] for m in mets])), 3),
        "cov_err": round(float(np.mean([m["cov_err"] for m in mets])), 4),
    }


def run_phase_diagram(workers: int = 4) -> None:
    print(f"\n=== [1/5] 2x2 Scale-Invariance Ablation on 4D AnisotropicGMM (workers={workers}) ===")
    lams = [0.05, 0.15, 0.30, 0.50, 0.70, 0.85]
    augs_s1 = [0.02, 0.05, 0.09, 0.14, 0.22]

    modes = [
        ("raw_adamw", 1e-4, False),
        ("wd0_unscaled", 0.0, False),
        ("wd1e4_scaled", 1e-4, True),
        ("scale_equiv_wd0", 0.0, True),
    ]

    rows: list[dict[str, object]] = []
    with cf.ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        for mode_tag, wd, scale_init in modes:
            tasks = [
                (mode_tag, wd, scale_init, sc, lam, a1)
                for sc in [1.0, 2.0]
                for lam in lams
                for a1 in augs_s1
            ]
            rows.extend(ex.map(_eval_phase_cell, tasks))

            sub1 = {(r["lam"], round(float(r["aug_sigma"]), 4)): r for r in rows if r["mode"] == mode_tag and r["scale"] == 1.0}
            sub2 = {(r["lam"], round(float(r["aug_sigma"]) / 2.0, 4)): r for r in rows if r["mode"] == mode_tag and r["scale"] == 2.0}
            diffs = [abs(float(sub1[k]["sp_pure"]) - float(sub2[k]["sp_pure"])) for k in sub1]
            n_inv1 = sum(1 for r in sub1.values() if float(r["sp_pure"]) < 0)
            det1 = sum(1 for r in sub1.values() if (float(r["sp_pure"]) < 0) == (float(r["unsup_corr"]) < 0))
            det2 = sum(1 for r in sub2.values() if (float(r["sp_pure"]) < 0) == (float(r["unsup_corr"]) < 0))
            print(
                f"  {mode_tag:16s} | mean|Δρ(1x,2x)|={np.mean(diffs):.4f} (max {np.max(diffs):.4f}) | "
                f"1x sign-acc={det1}/30 ({n_inv1} inv), 2x={det2}/30"
            )

    out = RESULTS_DIR / "phase_diagram.tsv"
    write_tsv(out, rows)
    print(f"  Saved: {out}")


def run_kl_and_collapse() -> None:
    print("\n=== [2/5] 4D RealNVP (KL vs SIGReg) & ResMLP SIGReg Across rho_inv in [1e-3, 999] ===")
    ds = AnisotropicGMM(dim=4, seed=0)
    base_mode = 0.22
    x_te = ds.sample(1000, np.random.default_rng(777))
    lp_te = ds.log_prob(x_te)
    seeds = [42, 43, 44]

    grid = [
        (0.85, 0.02),
        (0.85, 0.05),
        (0.70, 0.09),
        (0.50, 0.09),
        (0.30, 0.09),
        (0.30, 0.14),
        (0.15, 0.14),
        (0.05, 0.14),
        (0.05, 0.22),
        (0.015, 0.22),
        (0.004, 0.22),
        (0.001, 0.22),
    ]

    rows: list[dict[str, object]] = []
    for lam, aug in grid:
        rho_inv = ((1.0 - lam) / lam) * ((aug / base_mode) ** 2)
        kl_sp, kl_cov, kl_std, kl_rm, kl_tr = [], [], [], [], []
        fsg_sp, fsg_cov, fsg_std, fsg_rm, fsg_tr = [], [], [], [], []
        sg_sp, sg_cov, sg_std, sg_rm, sg_tr = [], [], [], [], []

        for sd in seeds:
            torch.manual_seed(sd)
            rng = np.random.default_rng(sd)
            x_tr = ds.sample(10000, rng)
            flow_kl = RealNVP4D()
            opt = torch.optim.AdamW(flow_kl.parameters(), lr=2e-3, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1000, eta_min=1e-5)
            for _ in range(1000):
                idx = rng.integers(0, len(x_tr), size=256)
                xb = torch.from_numpy(x_tr[idx])
                v1 = xb + torch.randn_like(xb) * aug
                v2 = xb + torch.randn_like(xb) * aug
                z1, ld1 = flow_kl.forward_with_logdet(v1)
                z2, ld2 = flow_kl.forward_with_logdet(v2)
                zm = 0.5 * (z1 + z2)
                pred = 0.5 * ((z1 - zm).pow(2).mean() + (z2 - zm).pow(2).mean())
                kl = (0.25 * (z1.pow(2).sum(-1) + z2.pow(2).sum(-1)) - 0.5 * (ld1 + ld2)).mean() / 4.0
                loss = (1.0 - lam) * pred + lam * kl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(flow_kl.parameters(), 1.0)
                opt.step()
                sched.step()
            with torch.no_grad():
                zt, ldt = flow_kl.forward_with_logdet(torch.from_numpy(x_te))
                zn = zt.numpy()
                ldn = ldt.numpy()
                covn = ldn - 0.5 * np.sum(zn**2, axis=-1)
            kl_sp.append(float(spearmanr(ldn, lp_te).statistic))
            kl_cov.append(float(spearmanr(covn, lp_te).statistic))
            kl_std.append(float(np.std(ldn, ddof=1)))
            kl_rm.append(rankme(zn))
            kl_tr.append(float(np.trace(np.cov(zn, rowvar=False))))

            # Bijective RealNVP4D trained with the exact same SIGReg objective (eliminates architecture confound).
            torch.manual_seed(sd)
            rng_fs = np.random.default_rng(sd)
            x_tr_fs = ds.sample(10000, rng_fs)
            flow_sg = RealNVP4D()
            opt_fs = torch.optim.AdamW(flow_sg.parameters(), lr=2e-3, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0)
            sched_fs = torch.optim.lr_scheduler.CosineAnnealingLR(opt_fs, T_max=1000, eta_min=1e-5)
            for _ in range(1000):
                idx_fs = rng_fs.integers(0, len(x_tr_fs), size=256)
                views_fs = ds.sample_views(x_tr_fs[idx_fs], num_views=2, aug_sigma=aug, rng=rng_fs)
                zv_fs = flow_sg(torch.from_numpy(views_fs).reshape(512, 4)).reshape(2, 256, 4)
                loss_fs, _ = lejepa_loss(zv_fs, lam=lam, num_slices=96, num_knots=33, pred_reduce="mean")
                opt_fs.zero_grad(set_to_none=True)
                loss_fs.backward()
                torch.nn.utils.clip_grad_norm_(flow_sg.parameters(), 1.0)
                opt_fs.step()
                sched_fs.step()
            with torch.no_grad():
                zt_fs, ldt_fs = flow_sg.forward_with_logdet(torch.from_numpy(x_te))
                zn_fs = zt_fs.numpy()
                ldn_fs = ldt_fs.numpy()
                covn_fs = ldn_fs - 0.5 * np.sum(zn_fs**2, axis=-1)
            fsg_sp.append(float(spearmanr(ldn_fs, lp_te).statistic))
            fsg_cov.append(float(spearmanr(covn_fs, lp_te).statistic))
            fsg_std.append(float(np.std(ldn_fs, ddof=1)))
            fsg_rm.append(rankme(zn_fs))
            fsg_tr.append(float(np.trace(np.cov(zn_fs, rowvar=False))))

            enc = train_resmlp(ds, lam=lam, aug_sigma=aug, weight_decay=0.0, seed=sd)
            ev_m = eval_resmlp(enc, x_te, lp_te)
            sg_sp.append(ev_m["sp_pure"])
            sg_cov.append(ev_m["sp_cov"])
            sg_std.append(ev_m["logdet_std"])
            sg_rm.append(ev_m["rankme"])
            sg_tr.append(ev_m["tr_cov_z"])

        r: dict[str, object] = {
            "lam": lam,
            "aug_sigma": aug,
            "rho_inv": round(rho_inv, 6),
            "kl_sp_pure": round(float(np.mean(kl_sp)), 4),
            "kl_sp_pure_sd": round(sample_sd(kl_sp), 4),
            "kl_sp_cov": round(float(np.mean(kl_cov)), 4),
            "kl_logdet_std": round(float(np.mean(kl_std)), 4),
            "kl_logdet_std_sd": round(sample_sd(kl_std), 4),
            "kl_rankme": round(float(np.mean(kl_rm)), 3),
            "kl_tr_cov_z": round(float(np.mean(kl_tr)), 4),
            "kl_tr_cov_z_sd": round(sample_sd(kl_tr), 4),
            "flow_sigreg_sp_pure": round(float(np.mean(fsg_sp)), 4),
            "flow_sigreg_sp_pure_sd": round(sample_sd(fsg_sp), 4),
            "flow_sigreg_sp_cov": round(float(np.mean(fsg_cov)), 4),
            "flow_sigreg_logdet_std": round(float(np.mean(fsg_std)), 4),
            "flow_sigreg_rankme": round(float(np.mean(fsg_rm)), 3),
            "flow_sigreg_tr_cov_z": float(f"{float(np.mean(fsg_tr)):.5g}"),
            "flow_sigreg_tr_cov_z_sd": float(f"{sample_sd(fsg_tr):.5g}"),
            "sigreg_sp_pure": round(float(np.mean(sg_sp)), 4),
            "sigreg_sp_pure_sd": round(sample_sd(sg_sp), 4),
            "sigreg_sp_cov": round(float(np.mean(sg_cov)), 4),
            "sigreg_logdet_std": round(float(np.mean(sg_std)), 4),
            "sigreg_rankme": round(float(np.mean(sg_rm)), 3),
            "sigreg_rankme_sd": round(sample_sd(sg_rm), 3),
            "sigreg_tr_cov_z": float(f"{float(np.mean(sg_tr)):.5g}"),
            "sigreg_tr_cov_z_sd": float(f"{sample_sd(sg_tr):.5g}"),
        }
        rows.append(r)
        print(
            f"  rho={rho_inv:8.3f} | Flow-KL={r['kl_sp_pure']:+.4f}±{r['kl_sp_pure_sd']:.3f} | "
            f"Flow-SIGReg={r['flow_sigreg_sp_pure']:+.4f}±{r['flow_sigreg_sp_pure_sd']:.3f} | "
            f"MLP-SIGReg={r['sigreg_sp_pure']:+.4f}±{r['sigreg_sp_pure_sd']:.3f}"
        )

    out = RESULTS_DIR / "kl_and_collapse.tsv"
    write_tsv(out, rows)
    print(f"  Saved: {out}")


def run_spiral8() -> None:
    print("\n=== [3/5] Non-Invertible Manifold Sweep: spiral8 (D=8, d=4) ===")
    ds = NoisySpiralManifold(ambient_dim=8, noise_std=0.18, seed=0)
    x_te = ds.sample(1000, np.random.default_rng(777))
    lp_te = ds.log_prob(x_te)
    lams = [0.05, 0.15, 0.30, 0.50, 0.70, 0.85]
    seeds = [42, 43, 44]
    rows: list[dict[str, object]] = []
    for lam in lams:
        ms = [eval_resmlp(train_resmlp(ds, lam=lam, aug_sigma=0.10, emb_dim=4, steps=1200, seed=sd), x_te, lp_te) for sd in seeds]
        r: dict[str, object] = {
            "lam": lam,
            "sp_pure": round(float(np.mean([m["sp_pure"] for m in ms])), 4),
            "sp_pure_sd": round(sample_sd([m["sp_pure"] for m in ms]), 4),
            "sp_cov": round(float(np.mean([m["sp_cov"] for m in ms])), 4),
            "sp_cov_sd": round(sample_sd([m["sp_cov"] for m in ms]), 4),
            "sp_gauss": round(float(np.mean([m["sp_gauss"] for m in ms])), 4),
            "sp_gauss_sd": round(sample_sd([m["sp_gauss"] for m in ms]), 4),
            "unsup_corr": round(float(np.mean([m["unsup_corr"] for m in ms])), 4),
            "unsup_corr_sd": round(sample_sd([m["unsup_corr"] for m in ms]), 4),
            "rankme": round(float(np.mean([m["rankme"] for m in ms])), 3),
            "tr_cov_z": round(float(np.mean([m["tr_cov_z"] for m in ms])), 3),
        }
        rows.append(r)
        print(f"  lam={lam:.2f} | pure={r['sp_pure']:+.4f}±{r['sp_pure_sd']:.3f} cov={r['sp_cov']:+.4f} gauss={r['sp_gauss']:+.4f}")
    out = RESULTS_DIR / "spiral8.tsv"
    write_tsv(out, rows)
    print(f"  Saved: {out}")


def run_nyquist() -> None:
    print("\n=== [4/5] 10-Seed Epps-Pulley Nyquist Quadrature Ablation ===")
    ds = AnisotropicGMM(dim=4, seed=0)
    x_te = ds.sample(1000, np.random.default_rng(777))
    knots_list = [3, 9, 17, 33, 65]
    seeds = list(range(42, 52))
    rows: list[dict[str, object]] = []

    for t_max in [3.0, 5.0]:
        for m_knots in knots_list:
            dt = t_max / (m_knots - 1)
            nyq_half = math.pi / dt
            alias_per = 2.0 * math.pi / dt

            e1x_ce, e1x_max = [], []
            e8x_ce, e8x_max = [], []
            e16x_ce, e16x_esc = [], []
            dz_ce, dz_esc = [], []

            for sd in seeds:
                torch.manual_seed(sd)
                rng0 = np.random.default_rng(sd)
                x_tr0 = ds.sample(4000, rng0)
                m1x = SmoothResidualEncoder(in_dim=4, emb_dim=4, hidden_dim=128, num_layers=3)
                opt0 = torch.optim.AdamW(m1x.parameters(), lr=3e-3, weight_decay=0.0)
                for _ in range(500):
                    idx = rng0.integers(0, len(x_tr0), size=256)
                    views = ds.sample_views(x_tr0[idx], 2, 0.05, rng0)
                    zv = m1x(torch.from_numpy(views).reshape(512, 4)).reshape(2, 256, 4)
                    loss0, _ = lejepa_loss(zv, lam=0.80, num_slices=96, num_knots=m_knots, t_max=t_max, pred_reduce="mean")
                    opt0.zero_grad()
                    loss0.backward()
                    opt0.step()
                with torch.no_grad():
                    zt0 = m1x(torch.from_numpy(x_te)).numpy()
                e1x_max.append(float(np.max(np.abs(zt0))))
                e1x_ce.append(covariance_error(zt0))

                torch.manual_seed(sd)
                rng = np.random.default_rng(sd)
                x_tr = ds.sample(4000, rng)
                m80 = SmoothResidualEncoder(in_dim=4, emb_dim=4, hidden_dim=128, num_layers=3)
                with torch.no_grad():
                    m80.out_proj.weight.mul_(8.0)
                opt80 = torch.optim.AdamW(m80.parameters(), lr=3e-3, weight_decay=0.0)
                for _ in range(500):
                    idx = rng.integers(0, len(x_tr), size=256)
                    views = ds.sample_views(x_tr[idx], 2, 0.05, rng)
                    zv = m80(torch.from_numpy(views).reshape(512, 4)).reshape(2, 256, 4)
                    loss80, _ = lejepa_loss(zv, lam=0.80, num_slices=96, num_knots=m_knots, t_max=t_max, pred_reduce="mean")
                    opt80.zero_grad()
                    loss80.backward()
                    opt80.step()
                with torch.no_grad():
                    zt80 = m80(torch.from_numpy(x_te)).numpy()
                e8x_max.append(float(np.max(np.abs(zt80))))
                e8x_ce.append(covariance_error(zt80))

                torch.manual_seed(sd)
                rng1 = np.random.default_rng(sd)
                x_tr1 = ds.sample(4000, rng1)
                m100 = SmoothResidualEncoder(in_dim=4, emb_dim=4, hidden_dim=128, num_layers=3)
                with torch.no_grad():
                    m100.out_proj.weight.mul_(16.0)
                opt100 = torch.optim.AdamW(m100.parameters(), lr=3e-3, weight_decay=0.0)
                for _ in range(500):
                    idx = rng1.integers(0, len(x_tr1), size=256)
                    zb = m100(torch.from_numpy(x_tr1[idx]))
                    loss100 = sigreg_epps_pulley(zb, num_slices=96, num_knots=m_knots, t_max=t_max)
                    opt100.zero_grad()
                    loss100.backward()
                    opt100.step()
                with torch.no_grad():
                    zt100 = m100(torch.from_numpy(x_te)).numpy()
                e16x_esc.append(float(np.mean(np.max(np.abs(zt100), axis=1) > 6.0) * 100.0))
                e16x_ce.append(covariance_error(zt100))

                torch.manual_seed(sd)
                z = (torch.randn(512, 4) * 12.0).requires_grad_(True)
                optz = torch.optim.Adam([z], lr=0.2)
                for _ in range(400):
                    lossz = sigreg_epps_pulley(z, num_slices=128, num_knots=m_knots, t_max=t_max)
                    optz.zero_grad()
                    lossz.backward()
                    optz.step()
                zn = z.detach().numpy()
                dz_esc.append(float(np.mean(np.max(np.abs(zn), axis=1) > 6.0) * 100.0))
                dz_ce.append(covariance_error(zn))

            r: dict[str, object] = {
                "t_max": t_max,
                "num_knots": m_knots,
                "nyquist_half_period": round(nyq_half, 2),
                "alias_period": round(alias_per, 2),
                "n_seeds": len(seeds),
                "enc_std1x_max_z": round(float(np.mean(e1x_max)), 2),
                "enc_std1x_cov_err": round(float(np.mean(e1x_ce)), 4),
                "enc_std1x_cov_err_sd": round(sample_sd(e1x_ce), 4),
                "enc_std1x_cov_err_med": round(float(np.median(e1x_ce)), 4),
                "enc_std1x_seeds": ",".join(f"{v:.4f}" for v in e1x_ce),
                "enc_wide8x_max_z": round(float(np.mean(e8x_max)), 2),
                "enc_wide8x_cov_err": round(float(np.mean(e8x_ce)), 4),
                "enc_wide8x_cov_err_sd": round(sample_sd(e8x_ce), 4),
                "enc_wide8x_cov_err_med": round(float(np.median(e8x_ce)), 4),
                "enc_wide8x_aliased_seeds": sum(1 for v in e8x_ce if v > 1.0),
                "enc_wide8x_seeds": ",".join(f"{v:.4f}" for v in e8x_ce),
                "enc_wide16x_escaped_pct": round(float(np.mean(e16x_esc)), 2),
                "enc_wide16x_cov_err": round(float(np.mean(e16x_ce)), 4),
                "enc_wide16x_cov_err_sd": round(sample_sd(e16x_ce), 4),
                "enc_wide16x_cov_err_med": round(float(np.median(e16x_ce)), 4),
                "enc_wide16x_aliased_seeds": sum(1 for v in e16x_ce if v > 2.0),
                "enc_wide16x_seeds": ",".join(f"{v:.4f}" for v in e16x_ce),
                "direct_escaped_pct": round(float(np.mean(dz_esc)), 2),
                "direct_cov_err": round(float(np.mean(dz_ce)), 4),
                "direct_cov_err_sd": round(sample_sd(dz_ce), 4),
                "direct_cov_err_med": round(float(np.median(dz_ce)), 4),
                "direct_seeds": ",".join(f"{v:.4f}" for v in dz_ce),
            }
            rows.append(r)
            print(
                f"  t_max={t_max:3.1f} M={m_knots:2d} | 1x={r['enc_std1x_cov_err']:.3f} | "
                f"8x={r['enc_wide8x_cov_err']:.3f}±{r['enc_wide8x_cov_err_sd']:.3f} (med {r['enc_wide8x_cov_err_med']:.3f}) | "
                f"16x={r['enc_wide16x_cov_err']:.2f}±{r['enc_wide16x_cov_err_sd']:.2f} (med {r['enc_wide16x_cov_err_med']:.3f}, {r['enc_wide16x_aliased_seeds']}/10>2) | "
                f"DirectZ={r['direct_cov_err']:.2f}±{r['direct_cov_err_sd']:.2f}"
            )

    out = RESULTS_DIR / "ablation_nyquist.tsv"
    write_tsv(out, rows)
    print(f"  Saved: {out}")


def _koleo_gaussian_reg(z: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Kozachenko--Leonenko nearest-neighbor KL(q || N(0, I_d)) surrogate normalized by d."""
    bsz, dim = z.shape
    dists = torch.cdist(z, z, p=2) + torch.eye(bsz, device=z.device, dtype=z.dtype) * 1e6
    nn_dist = dists.min(dim=1).values.clamp_min(eps)
    radial = 0.5 * z.pow(2).mean()
    repulse = -torch.log(nn_dist).mean()
    return radial + repulse


def _vicreg_reg(z: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Variance-hinge + off-diagonal covariance penalty (Bardes et al., 2022)."""
    bsz, dim = z.shape
    zc = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0, unbiased=False) + eps)
    var_loss = F.relu(1.0 - std).mean()
    cov = (zc.T @ zc) / max(1, bsz - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = off_diag.pow(2).sum() / float(dim)
    return var_loss + (1.0 / 25.0) * cov_loss


def run_koleo_vicreg_control() -> None:
    """Compare bijective vs unconstrained (D=d=4) and rectangular (D=8, d=4) encoders under KL, KoLeo, VICReg, and SIGReg."""
    print("\n=== [5/5] Bijective vs Folding/Rectangular Control: KL, KoLeo, VICReg, SIGReg ===")
    ds4 = AnisotropicGMM(dim=4, seed=0)
    x4_te = ds4.sample(1000, np.random.default_rng(777))
    lp4_te = ds4.log_prob(x4_te)

    ds8 = NoisySpiralManifold(ambient_dim=8, noise_std=0.18, seed=0)
    x8_te = ds8.sample(1000, np.random.default_rng(777))
    lp8_te = ds8.log_prob(x8_te)

    seeds = [42, 43, 44]
    lam, aug4, aug8 = 0.15, 0.14, 0.10  # rho_inv = 2.30 on 4D AnisotropicGMM; matched spiral8 setting.
    specs = [
        ("RealNVP4D_KL", ds4, x4_te, lp4_te, aug4, 4, "flow", "kl"),
        ("RealNVP4D_KoLeo", ds4, x4_te, lp4_te, aug4, 4, "flow", "koleo"),
        ("RealNVP4D_SIGReg", ds4, x4_te, lp4_te, aug4, 4, "flow", "sigreg"),
        ("ResMLP4D_KoLeo", ds4, x4_te, lp4_te, aug4, 4, "mlp", "koleo"),
        ("ResMLP4D_VICReg", ds4, x4_te, lp4_te, aug4, 4, "mlp", "vicreg"),
        ("ResMLP4D_SIGReg", ds4, x4_te, lp4_te, aug4, 4, "mlp", "sigreg"),
        ("Spiral8to4_KoLeo", ds8, x8_te, lp8_te, aug8, 4, "mlp", "koleo"),
        ("Spiral8to4_VICReg", ds8, x8_te, lp8_te, aug8, 4, "mlp", "vicreg"),
        ("Spiral8to4_SIGReg", ds8, x8_te, lp8_te, aug8, 4, "mlp", "sigreg"),
    ]
    rows: list[dict[str, object]] = []
    for name, ds, x_te, lp_te, aug, emb_d, arch, reg_kind in specs:
        sp_l, cov_l, rm_l, tr_l, ce_l = [], [], [], [], []
        steps = 1000 if ds.ambient_dim == 4 else 1200
        for sd in seeds:
            torch.manual_seed(sd)
            rng = np.random.default_rng(sd)
            x_tr = ds.sample(10000, rng)
            model: nn.Module = (
                RealNVP4D()
                if arch == "flow"
                else SmoothResidualEncoder(in_dim=ds.ambient_dim, emb_dim=emb_d, hidden_dim=128, num_layers=3)
            )
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
            model.train()
            for _ in range(steps):
                idx = rng.integers(0, len(x_tr), size=256)
                views = ds.sample_views(x_tr[idx], num_views=2, aug_sigma=aug, rng=rng)
                v1 = torch.from_numpy(views[0])
                v2 = torch.from_numpy(views[1])
                if reg_kind == "kl":
                    assert isinstance(model, RealNVP4D)
                    z1, ld1 = model.forward_with_logdet(v1)
                    z2, ld2 = model.forward_with_logdet(v2)
                    zm = 0.5 * (z1 + z2)
                    pred = 0.5 * ((z1 - zm).pow(2).mean() + (z2 - zm).pow(2).mean())
                    reg = (0.25 * (z1.pow(2).sum(-1) + z2.pow(2).sum(-1)) - 0.5 * (ld1 + ld2)).mean() / 4.0
                    loss = (1.0 - lam) * pred + lam * reg
                elif reg_kind == "sigreg":
                    zv = model(torch.cat([v1, v2], dim=0)).reshape(2, 256, emb_d)
                    loss, _ = lejepa_loss(zv, lam=lam, num_slices=96, num_knots=33, pred_reduce="mean")
                else:
                    z1 = model(v1)
                    z2 = model(v2)
                    zm = 0.5 * (z1 + z2)
                    pred = 0.5 * ((z1 - zm).pow(2).mean() + (z2 - zm).pow(2).mean())
                    reg_fn = _koleo_gaussian_reg if reg_kind == "koleo" else _vicreg_reg
                    reg = 0.5 * (reg_fn(z1) + reg_fn(z2))
                    loss = (1.0 - lam) * pred + lam * reg
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            model.eval()
            ev = eval_resmlp(model, x_te, lp_te)
            sp_l.append(ev["sp_pure"])
            cov_l.append(ev["sp_cov"])
            rm_l.append(ev["rankme"])
            tr_l.append(ev["tr_cov_z"] / float(emb_d))
            ce_l.append(ev["cov_err"])
        r: dict[str, object] = {
            "setting": name,
            "ambient_dim": ds.ambient_dim,
            "emb_dim": emb_d,
            "arch": arch,
            "reg_kind": reg_kind,
            "lam": lam,
            "aug_sigma": aug,
            "sp_pure": round(float(np.mean(sp_l)), 4),
            "sp_pure_sd": round(sample_sd(sp_l), 4),
            "sp_cov": round(float(np.mean(cov_l)), 4),
            "sp_cov_sd": round(sample_sd(cov_l), 4),
            "rankme": round(float(np.mean(rm_l)), 3),
            "rankme_sd": round(sample_sd(rm_l), 3),
            "tr_cov_per_d": round(float(np.mean(tr_l)), 4),
            "cov_err": round(float(np.mean(ce_l)), 4),
        }
        rows.append(r)
        print(
            f"  {name:18s} | rho(s_vol, log p)={r['sp_pure']:+.4f}±{r['sp_pure_sd']:.3f} | "
            f"RankMe={r['rankme']:.2f}/{emb_d} | tr/d={r['tr_cov_per_d']:.2f} | CovErr={r['cov_err']:.2f}"
        )
    out = RESULTS_DIR / "koleo_vicreg_4d.tsv"
    write_tsv(out, rows)
    print(f"  Saved: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=["all", "1d", "phase", "kl", "spiral", "nyquist", "koleo_vicreg"], default="all")
    parser.add_argument("--workers", type=int, default=min(6, max(1, (os.cpu_count() or 4) // 2)))
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    t0 = time.perf_counter()
    if args.part in ("all", "1d"):
        run_variational_1d()
    if args.part in ("all", "phase"):
        run_phase_diagram(workers=args.workers)
    if args.part in ("all", "kl"):
        run_kl_and_collapse()
    if args.part in ("all", "spiral"):
        run_spiral8()
    if args.part in ("all", "nyquist"):
        run_nyquist()
    if args.part in ("all", "koleo_vicreg"):
        run_koleo_vicreg_control()
    print(f"\nSynthetic suite ({args.part}) finished in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
