#!/usr/bin/env python3
"""Vision benchmarks on FashionMNIST, CIFAR-10 ResNets, and frozen DINOv2 backbones."""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torchvision import datasets, transforms

from jepa_score.jacobian import (
    eval_vit_vjp_spectrum,
    evaluate_vjp_sketch,
    exact_sv_and_z,
    make_orthonormal_probes,
    select_id_eigengap_m,
)
from jepa_score.metrics import (
    bootstrap_auroc_se,
    bootstrap_spearman_se,
    covariance_error,
    fit_mahalanobis_scorer,
    fit_ssd_kmeans_mahalanobis_scorer,
    make_patch_shuffled,
    rankme,
    sample_sd,
    stratified_indices,
)
from jepa_score.models import ResidualConv6Encoder, SmoothCIFARResNet, SmoothConvEncoder
from jepa_score.sigreg import lejepa_loss

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def apply_affine_batch(
    x: torch.Tensor,
    angles_rad: torch.Tensor,
    tx: torch.Tensor,
    ty: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Apply per-sample differentiable 2D affine transforms to (B, C, H, W)."""
    bsz = x.shape[0]
    cos_a = torch.cos(angles_rad) / scale
    sin_a = torch.sin(angles_rad) / scale
    theta = torch.zeros(bsz, 2, 3, device=x.device, dtype=x.dtype)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, size=list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def ssl_gray_views(
    x: torch.Tensor,
    num_views: int = 2,
    max_angle_deg: float = 12.0,
    max_shift: float = 0.10,
    scale_jitter: float = 0.12,
    noise_std: float = 0.08,
    horiz_flip: bool = True,
) -> torch.Tensor:
    bsz, c, h, w = x.shape
    tot = num_views * bsz
    max_rad = math.radians(max_angle_deg)
    xr = x.repeat(num_views, 1, 1, 1)
    if horiz_flip:
        flip = torch.rand(tot, 1, 1, 1, device=x.device) < 0.5
        xr = torch.where(flip, xr.flip(-1), xr)
    ang = (torch.rand(tot, device=x.device, dtype=x.dtype) * 2.0 - 1.0) * max_rad
    tx = (torch.rand(tot, device=x.device, dtype=x.dtype) * 2.0 - 1.0) * max_shift
    ty = (torch.rand(tot, device=x.device, dtype=x.dtype) * 2.0 - 1.0) * max_shift
    sc = 1.0 + (torch.rand(tot, device=x.device, dtype=x.dtype) * 2.0 - 1.0) * scale_jitter
    aug = apply_affine_batch(xr, ang, tx, ty, sc)
    if noise_std > 0:
        aug = aug + torch.randn_like(aug) * noise_std
    return aug.reshape(num_views, bsz, c, h, w)


def ssl_rgb_views(x: torch.Tensor, num_views: int = 2, noise_std: float = 0.04) -> torch.Tensor:
    """Natural-image SSL views: RandomResizedCrop [0.45, 1.0], HFlip, ColorJitter, Grayscale."""
    bsz, c, h, w = x.shape
    tot = num_views * bsz
    xr = x.repeat(num_views, 1, 1, 1)
    flip = torch.rand(tot, 1, 1, 1, device=x.device) < 0.5
    xr = torch.where(flip, xr.flip(-1), xr)

    sc = 0.45 + 0.55 * torch.rand(tot, device=x.device, dtype=x.dtype)
    max_t = 1.0 - sc
    tx = (torch.rand(tot, device=x.device, dtype=x.dtype) * 2.0 - 1.0) * max_t
    ty = (torch.rand(tot, device=x.device, dtype=x.dtype) * 2.0 - 1.0) * max_t
    theta = torch.zeros(tot, 2, 3, device=x.device, dtype=x.dtype)
    theta[:, 0, 0] = sc
    theta[:, 1, 1] = sc
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, size=list(xr.shape), align_corners=False)
    aug = F.grid_sample(xr, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    cj_mask = (torch.rand(tot, 1, 1, 1, device=x.device, dtype=x.dtype) < 0.8).to(x.dtype)
    bright = (torch.rand(tot, 1, 1, 1, device=x.device, dtype=x.dtype) * 2.0 - 1.0) * 0.25 * cj_mask
    contr = 1.0 + (torch.rand(tot, 1, 1, 1, device=x.device, dtype=x.dtype) * 2.0 - 1.0) * 0.30 * cj_mask
    tint = 1.0 + (torch.rand(tot, 3, 1, 1, device=x.device, dtype=x.dtype) * 2.0 - 1.0) * 0.20 * cj_mask
    aug01 = (aug + 1.0) * 0.5
    mean_img = aug01.mean(dim=(-2, -1), keepdim=True)
    aug01 = ((aug01 - mean_img) * contr + mean_img + bright) * tint
    gray = aug01.mean(dim=1, keepdim=True).expand_as(aug01)
    gs_mask = torch.rand(tot, 1, 1, 1, device=x.device) < 0.2
    aug01 = torch.where(gs_mask, gray, aug01).clamp(0.0, 1.0)
    aug = aug01 * 2.0 - 1.0
    if noise_std > 0:
        aug = aug + torch.randn_like(aug) * noise_std
    return aug.reshape(num_views, bsz, c, h, w)


def cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float = 1e-5) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def fit_gpu_linear_probe(feat_tr: torch.Tensor, y_tr: torch.Tensor, feat_te: torch.Tensor, y_te: torch.Tensor, epochs: int = 25) -> float:
    """Fit L2-regularized multinomial logistic regression on standardized frozen features."""
    mu = feat_tr.mean(0, keepdim=True)
    sd = feat_tr.std(0, keepdim=True).clamp_min(1e-5)
    ftr = (feat_tr - mu) / sd
    fte = (feat_te - mu) / sd
    num_classes = int(y_tr.max().item()) + 1
    torch.manual_seed(0)
    gen = torch.Generator(device="cpu").manual_seed(0)
    clf = nn.Linear(ftr.shape[1], num_classes, device=ftr.device)
    opt = torch.optim.AdamW(clf.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    n = len(ftr)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen).to(ftr.device)
        for i in range(0, n, 512):
            ix = perm[i : i + 512]
            loss = F.cross_entropy(clf(ftr[ix]), y_tr[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    with torch.no_grad():
        return float((clf(fte).argmax(dim=-1) == y_te).float().mean().item())


def train_gray_lejepa(
    model: nn.Module,
    x_tr: torch.Tensor,
    lam: float,
    steps: int = 4500,
    bsz: int = 256,
    lr: float = 2e-3,
    noise_std: float = 0.08,
    seed: int = 42,
) -> nn.Module:
    dev = x_tr.device
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), eps=1e-10, weight_decay=1e-4)
    warmup = max(1, int(0.05 * steps))
    n_tr, c, h, w = x_tr.shape
    emb_d = int(model.emb_dim)

    model.train()
    for st in range(steps):
        opt.param_groups[0]["lr"] = cosine_warmup_lr(st, steps, warmup, lr)
        idx = torch.randint(0, n_tr, (bsz,), generator=gen).to(dev)
        views = ssl_gray_views(x_tr[idx], num_views=2, noise_std=noise_std, horiz_flip=True)
        zv = model(views.reshape(2 * bsz, c, h, w)).reshape(2, bsz, emb_d)
        loss, _ = lejepa_loss(zv, lam=lam, num_slices=256, num_knots=33, pred_reduce="mean")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    return model


def train_rgb_lejepa(
    model: nn.Module,
    x_tr: torch.Tensor,
    lam: float,
    steps: int = 8000,
    bsz: int = 256,
    num_views: int = 4,
    lr: float = 2.5e-3,
    scale_by_batch: bool = False,
    clip_norm: float = 1.0,
    adam_eps: float = 1e-10,
    use_bf16: bool = True,
    seed: int = 42,
) -> nn.Module:
    dev = x_tr.device
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), eps=adam_eps, weight_decay=1e-4)
    warmup = max(1, int(0.05 * steps))
    n_tr, c, h, w = x_tr.shape
    emb_d = int(model.emb_dim)
    amp_on = use_bf16 and dev.type == "cuda"

    model.train()
    for st in range(steps):
        opt.param_groups[0]["lr"] = cosine_warmup_lr(st, steps, warmup, lr)
        idx = torch.randint(0, n_tr, (bsz,), generator=gen).to(dev)
        views = ssl_rgb_views(x_tr[idx], num_views=num_views, noise_std=0.04)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
            zv = model(views.reshape(num_views * bsz, c, h, w)).float().reshape(num_views, bsz, emb_d)
        loss, _ = lejepa_loss(
            zv,
            lam=lam,
            num_slices=256,
            num_knots=33,
            pred_reduce="mean",
            scale_by_batch=scale_by_batch,
            return_stats=False,
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        opt.step()
    model.eval()
    return model


def run_fmnist_unified(device: torch.device) -> None:
    print("\n=== [1/4] 5-Seed FashionMNIST Sign-Inversion & Spectral Sweep ===")
    tfm = transforms.ToTensor()
    fm_tr = datasets.FashionMNIST(root=str(DATA_DIR), train=True, download=True, transform=tfm)
    fm_te = datasets.FashionMNIST(root=str(DATA_DIR), train=False, download=True, transform=tfm)
    mn_te = datasets.MNIST(root=str(DATA_DIR), train=False, download=True, transform=tfm)
    km_te = datasets.KMNIST(root=str(DATA_DIR), train=False, download=True, transform=tfm)

    x_all_tr = ((fm_tr.data.float().unsqueeze(1) / 255.0) * 2.0 - 1.0).to(device)
    y_all_tr = torch.tensor(fm_tr.targets.numpy(), device=device)
    # Hold out 500 stratified ID training images exclusively for m*_ID selection.
    val_idx = stratified_indices(fm_tr.targets.numpy(), 500, seed=2027)
    tr_mask = np.ones(len(fm_tr.targets), dtype=bool)
    tr_mask[val_idx] = False
    x_tr = x_all_tr[torch.from_numpy(np.flatnonzero(tr_mask)).to(device)]
    x_id_val = x_all_tr[torch.from_numpy(val_idx).to(device)]
    maha_fit_idx = stratified_indices(fm_tr.targets.numpy()[tr_mask], 2000, seed=2028)
    x_maha_fit = x_tr[torch.from_numpy(maha_fit_idx).to(device)]

    x_te_all = ((fm_te.data.float().unsqueeze(1) / 255.0) * 2.0 - 1.0).to(device)
    y_te_all = torch.tensor(fm_te.targets.numpy(), device=device)

    n_ev = 1000
    idx_id = stratified_indices(fm_te.targets.numpy(), n_ev, seed=2027)
    idx_mn = stratified_indices(mn_te.targets.numpy(), n_ev, seed=2027)
    idx_km = stratified_indices(km_te.targets.numpy(), n_ev, seed=2027)

    id_ev = x_te_all[torch.from_numpy(idx_id).to(device)]
    mn_ev = ((mn_te.data[idx_mn].float().unsqueeze(1) / 255.0) * 2.0 - 1.0).to(device)
    km_ev = ((km_te.data[idx_km].float().unsqueeze(1) / 255.0) * 2.0 - 1.0).to(device)
    shuf_ev = make_patch_shuffled(id_ev, grid=4, seed=777)
    y_bin = np.concatenate([np.ones(n_ev), np.zeros(n_ev)])

    def _au(a: np.ndarray, b: np.ndarray) -> float:
        return float(roc_auc_score(y_bin, np.concatenate([a, b])))

    lams = [0.10, 0.25, 0.50, 0.70, 0.85, 0.94, 0.98]
    seeds = [42, 43, 44, 45, 46]
    emb_dim = 32
    prefixes = [1, 2, 4, 8, 16, 24, 32]

    unified_rows: list[dict[str, object]] = []
    per_sv_rows: list[dict[str, object]] = []

    for lam in lams:
        t0 = time.perf_counter()
        mn_k = np.zeros((len(seeds), emb_dim))
        km_k = np.zeros((len(seeds), emb_dim))
        sh_k = np.zeros((len(seeds), emb_dim))

        acc_z32, acc_256, acc_2048 = [], [], []
        rmes, trcovs, cerrs, audits, m_stars = [], [], [], [], []
        mn_gauss, km_gauss, sh_gauss = [], [], []
        mn_maha_z, km_maha_z, sh_maha_z = [], [], []
        mn_maha_h, km_maha_h, sh_maha_h = [], [], []
        mn_vjp8, km_vjp8, sh_vjp8 = [], [], []
        mn_mstar, km_mstar, sh_mstar = [], [], []
        mn_pref = {m: [] for m in prefixes}
        km_pref = {m: [] for m in prefixes}
        sh_pref = {m: [] for m in prefixes}

        for si, sd in enumerate(seeds):
            torch.manual_seed(sd)
            enc = SmoothConvEncoder(in_channels=1, emb_dim=emb_dim, use_groupnorm=False, channels=(32, 64, 128), hidden_dim=256).to(device)
            train_gray_lejepa(enc, x_tr, lam=lam, steps=4500, lr=2e-3, noise_std=0.08, seed=sd)

            with torch.no_grad():
                c_tr = torch.cat([enc.backbone[:-2](x_all_tr[i : i + 2048]) for i in range(0, len(x_all_tr), 2048)])
                c_te = torch.cat([enc.backbone[:-2](x_te_all[i : i + 2048]) for i in range(0, len(x_te_all), 2048)])
                h_tr = torch.cat([enc.encode_features(x_all_tr[i : i + 2048]) for i in range(0, len(x_all_tr), 2048)])
                h_te = torch.cat([enc.encode_features(x_te_all[i : i + 2048]) for i in range(0, len(x_te_all), 2048)])
                z_tr_lp = enc.head(h_tr)
                z_te_lp = enc.head(h_te)

                h_fit = enc.encode_features(x_maha_fit).cpu().numpy()
                z_fit = enc.head(enc.encode_features(x_maha_fit)).cpu().numpy()
                h_id = enc.encode_features(id_ev).cpu().numpy()
                h_mn = enc.encode_features(mn_ev).cpu().numpy()
                h_km = enc.encode_features(km_ev).cpu().numpy()
                h_sh = enc.encode_features(shuf_ev).cpu().numpy()

            acc_2048.append(fit_gpu_linear_probe(c_tr, y_all_tr, c_te, y_te_all) * 100.0)
            acc_256.append(fit_gpu_linear_probe(h_tr, y_all_tr, h_te, y_te_all) * 100.0)
            acc_z32.append(fit_gpu_linear_probe(z_tr_lp, y_all_tr, z_te_lp, y_te_all) * 100.0)

            maha_h_fn = fit_mahalanobis_scorer(h_fit, reg=0.1)
            maha_z_fn = fit_mahalanobis_scorer(z_fit, reg=0.1)

            _, sv_val = exact_sv_and_z(enc, x_id_val)
            m_star = select_id_eigengap_m(sv_val, max_m=8)
            m_stars.append(m_star)

            z_id, sv_id = exact_sv_and_z(enc, id_ev)
            z_mn, sv_mn = exact_sv_and_z(enc, mn_ev)
            z_km, sv_km = exact_sv_and_z(enc, km_ev)
            z_sh, sv_sh = exact_sv_and_z(enc, shuf_ev)

            mn_maha_z.append(_au(maha_z_fn(z_id), maha_z_fn(z_mn)))
            km_maha_z.append(_au(maha_z_fn(z_id), maha_z_fn(z_km)))
            sh_maha_z.append(_au(maha_z_fn(z_id), maha_z_fn(z_sh)))

            mn_maha_h.append(_au(maha_h_fn(h_id), maha_h_fn(h_mn)))
            km_maha_h.append(_au(maha_h_fn(h_id), maha_h_fn(h_km)))
            sh_maha_h.append(_au(maha_h_fn(h_id), maha_h_fn(h_sh)))

            lsv_id, lsv_mn, lsv_km, lsv_sh = np.log(sv_id), np.log(sv_mn), np.log(sv_km), np.log(sv_sh)
            g_id = -0.5 * np.sum(z_id**2, axis=-1)
            g_mn = -0.5 * np.sum(z_mn**2, axis=-1)
            g_km = -0.5 * np.sum(z_km**2, axis=-1)
            g_sh = -0.5 * np.sum(z_sh**2, axis=-1)

            cov_z = np.cov(z_id, rowvar=False)
            rmes.append(rankme(z_id))
            trcovs.append(float(np.trace(cov_z)))
            cerrs.append(covariance_error(z_id))
            audits.append(float(spearmanr(lsv_id.sum(1), g_id).statistic))

            mn_gauss.append(_au(g_id, g_mn))
            km_gauss.append(_au(g_id, g_km))
            sh_gauss.append(_au(g_id, g_sh))

            mn_mstar.append(_au(lsv_id[:, :m_star].sum(1), lsv_mn[:, :m_star].sum(1)))
            km_mstar.append(_au(lsv_id[:, :m_star].sum(1), lsv_km[:, :m_star].sum(1)))
            sh_mstar.append(_au(lsv_id[:, :m_star].sum(1), lsv_sh[:, :m_star].sum(1)))

            for k in range(emb_dim):
                mn_k[si, k] = _au(lsv_id[:, k], lsv_mn[:, k])
                km_k[si, k] = _au(lsv_id[:, k], lsv_km[:, k])
                sh_k[si, k] = _au(lsv_id[:, k], lsv_sh[:, k])

            for m in prefixes:
                mn_pref[m].append(_au(lsv_id[:, :m].sum(1), lsv_mn[:, :m].sum(1)))
                km_pref[m].append(_au(lsv_id[:, :m].sum(1), lsv_km[:, :m].sum(1)))
                sh_pref[m].append(_au(lsv_id[:, :m].sum(1), lsv_sh[:, :m].sum(1)))

            vjp8_u = make_orthonormal_probes(emb_dim, 8, seed=sd)
            s_id8 = evaluate_vjp_sketch(enc, id_ev, num_probes=8, probes=vjp8_u).jepa_score
            s_mn8 = evaluate_vjp_sketch(enc, mn_ev, num_probes=8, probes=vjp8_u).jepa_score
            s_km8 = evaluate_vjp_sketch(enc, km_ev, num_probes=8, probes=vjp8_u).jepa_score
            s_sh8 = evaluate_vjp_sketch(enc, shuf_ev, num_probes=8, probes=vjp8_u).jepa_score
            mn_vjp8.append(_au(s_id8, s_mn8))
            km_vjp8.append(_au(s_id8, s_km8))
            sh_vjp8.append(_au(s_id8, s_sh8))

        for k in range(emb_dim):
            per_sv_rows.append(
                {
                    "lam": lam,
                    "sv_rank": k + 1,
                    "mn_auroc": f"{mn_k[:, k].mean():.5f}",
                    "mn_auroc_sd": f"{sample_sd(mn_k[:, k]):.5f}",
                    "km_auroc": f"{km_k[:, k].mean():.5f}",
                    "km_auroc_sd": f"{sample_sd(km_k[:, k]):.5f}",
                    "shuf_auroc": f"{sh_k[:, k].mean():.5f}",
                    "shuf_auroc_sd": f"{sample_sd(sh_k[:, k]):.5f}",
                }
            )

        row: dict[str, object] = {
            "lam": lam,
            "vjp_common_u": True,
            "m_id_star_mean": round(float(np.mean(m_stars)), 2),
            "m_id_star_sd": round(sample_sd(m_stars), 2),
            "m_id_star_seeds": ",".join(str(x) for x in m_stars),
            "lp_z32": round(float(np.mean(acc_z32)), 2),
            "lp_z32_sd": round(sample_sd(acc_z32), 2),
            "lp_256": round(float(np.mean(acc_256)), 2),
            "lp_256_sd": round(sample_sd(acc_256), 2),
            "lp_conv2048": round(float(np.mean(acc_2048)), 2),
            "lp_conv2048_sd": round(sample_sd(acc_2048), 2),
            "rankme": round(float(np.mean(rmes)), 2),
            "rankme_sd": round(sample_sd(rmes), 2),
            "tr_cov_z": round(float(np.mean(trcovs)), 2),
            "tr_cov_z_sd": round(sample_sd(trcovs), 2),
            "cov_err": round(float(np.mean(cerrs)), 3),
            "cov_err_sd": round(sample_sd(cerrs), 3),
            "tau_audit": round(float(np.mean(audits)), 3),
            "tau_audit_sd": round(sample_sd(audits), 3),
            "mn_gauss": round(float(np.mean(mn_gauss)), 4),
            "mn_gauss_sd": round(sample_sd(mn_gauss), 4),
            "km_gauss": round(float(np.mean(km_gauss)), 4),
            "km_gauss_sd": round(sample_sd(km_gauss), 4),
            "shuf_gauss": round(float(np.mean(sh_gauss)), 4),
            "shuf_gauss_sd": round(sample_sd(sh_gauss), 4),
            "mn_maha_z32": round(float(np.mean(mn_maha_z)), 4),
            "mn_maha_z32_sd": round(sample_sd(mn_maha_z), 4),
            "km_maha_z32": round(float(np.mean(km_maha_z)), 4),
            "km_maha_z32_sd": round(sample_sd(km_maha_z), 4),
            "shuf_maha_z32": round(float(np.mean(sh_maha_z)), 4),
            "shuf_maha_z32_sd": round(sample_sd(sh_maha_z), 4),
            "mn_maha_256": round(float(np.mean(mn_maha_h)), 4),
            "mn_maha_256_sd": round(sample_sd(mn_maha_h), 4),
            "km_maha_256": round(float(np.mean(km_maha_h)), 4),
            "km_maha_256_sd": round(sample_sd(km_maha_h), 4),
            "shuf_maha_256": round(float(np.mean(sh_maha_h)), 4),
            "shuf_maha_256_sd": round(sample_sd(sh_maha_h), 4),
            "mn_mstar": round(float(np.mean(mn_mstar)), 4),
            "mn_mstar_sd": round(sample_sd(mn_mstar), 4),
            "km_mstar": round(float(np.mean(km_mstar)), 4),
            "km_mstar_sd": round(sample_sd(km_mstar), 4),
            "shuf_mstar": round(float(np.mean(sh_mstar)), 4),
            "shuf_mstar_sd": round(sample_sd(sh_mstar), 4),
            "mn_vjp8": round(float(np.mean(mn_vjp8)), 4),
            "mn_vjp8_sd": round(sample_sd(mn_vjp8), 4),
            "km_vjp8": round(float(np.mean(km_vjp8)), 4),
            "km_vjp8_sd": round(sample_sd(km_vjp8), 4),
            "shuf_vjp8": round(float(np.mean(sh_vjp8)), 4),
            "shuf_vjp8_sd": round(sample_sd(sh_vjp8), 4),
        }
        for m in prefixes:
            row[f"mn_top{m}"] = round(float(np.mean(mn_pref[m])), 4)
            row[f"mn_top{m}_sd"] = round(sample_sd(mn_pref[m]), 4)
            row[f"km_top{m}"] = round(float(np.mean(km_pref[m])), 4)
            row[f"km_top{m}_sd"] = round(sample_sd(km_pref[m]), 4)
            row[f"shuf_top{m}"] = round(float(np.mean(sh_pref[m])), 4)
            row[f"shuf_top{m}_sd"] = round(sample_sd(sh_pref[m]), 4)

        unified_rows.append(row)
        print(
            f"  lam={lam:4.2f} | MN(f32={row['mn_top32']:.3f}, t1={row['mn_top1']:.3f}) "
            f"Shuf(f32={row['shuf_top32']:.3f}, t1={row['shuf_top1']:.3f}) | LP32={row['lp_z32']:.1f}% ({time.perf_counter()-t0:.1f}s)"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "fmnist_unified.tsv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(unified_rows[0].keys()), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(unified_rows)
    with (RESULTS_DIR / "fmnist_per_sv.tsv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_sv_rows[0].keys()), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(per_sv_rows)


def run_norm_and_contrast(device: torch.device) -> None:
    print("\n=== [2/4] Depth-Matched 2x2 Normalization & Contrast Audit ===")
    tfm = transforms.ToTensor()
    fm_tr = datasets.FashionMNIST(root=str(DATA_DIR), train=True, download=True, transform=tfm)
    fm_te = datasets.FashionMNIST(root=str(DATA_DIR), train=False, download=True, transform=tfm)
    mn_te = datasets.MNIST(root=str(DATA_DIR), train=False, download=True, transform=tfm)
    km_te = datasets.KMNIST(root=str(DATA_DIR), train=False, download=True, transform=tfm)

    x_tr = ((fm_tr.data.float().unsqueeze(1) / 255.0) * 2.0 - 1.0).to(device)
    y_tr = torch.tensor(fm_tr.targets.numpy(), device=device)
    x_te = ((fm_te.data.float().unsqueeze(1) / 255.0) * 2.0 - 1.0).to(device)
    y_te = torch.tensor(fm_te.targets.numpy(), device=device)

    n_ev = 1000
    idx_id = stratified_indices(fm_te.targets.numpy(), n_ev, seed=2027)
    idx_mn = stratified_indices(mn_te.targets.numpy(), n_ev, seed=2027)
    idx_km = stratified_indices(km_te.targets.numpy(), n_ev, seed=2027)

    id_ev = x_te[torch.from_numpy(idx_id).to(device)]
    mn_ev = ((mn_te.data[idx_mn].float().unsqueeze(1) / 255.0) * 2.0 - 1.0).to(device)
    km_ev = ((km_te.data[idx_km].float().unsqueeze(1) / 255.0) * 2.0 - 1.0).to(device)
    sh_ev = make_patch_shuffled(id_ev, grid=4, seed=777)
    log_pstd = torch.log(id_ev.flatten(1).std(dim=1).clamp_min(1e-6)).cpu().numpy()
    y_bin = np.concatenate([np.ones(n_ev), np.zeros(n_ev)])

    def _au(a: np.ndarray, b: np.ndarray) -> float:
        return float(roc_auc_score(y_bin, np.concatenate([a, b])))

    configs = [
        ("plain_conv3", 3, False, lambda: SmoothConvEncoder(1, 32, use_groupnorm=False, channels=(32, 64, 128), hidden_dim=256)),
        ("groupnorm_conv3", 3, True, lambda: SmoothConvEncoder(1, 32, use_groupnorm=True, channels=(32, 64, 128), hidden_dim=256)),
        ("plain_res_conv6", 6, False, lambda: ResidualConv6Encoder(1, 32, channels=(32, 64, 128), hidden_dim=256, use_preln=False)),
        ("preln_res_conv6", 6, True, lambda: ResidualConv6Encoder(1, 32, channels=(32, 64, 128), hidden_dim=256, use_preln=True)),
    ]

    class _PostLNHeadWrap(nn.Module):
        def __init__(self, base_enc: SmoothConvEncoder) -> None:
            super().__init__()
            self.base_enc = base_enc
            self.emb_dim = base_enc.emb_dim

        def forward(self, x_in: torch.Tensor) -> torch.Tensor:
            h_feat = self.base_enc.encode_features(x_in)
            return self.base_enc.head(F.layer_norm(h_feat, (h_feat.shape[-1],), eps=1e-6))

    sub_256 = id_ev[:256]
    sub_mean = sub_256.mean(dim=(-2, -1), keepdim=True)
    ctr_hi = sub_mean + 1.25 * (sub_256 - sub_mean)
    ctr_lo = sub_mean + 0.80 * (sub_256 - sub_mean)

    rows: list[dict[str, object]] = []
    frozen_ln_acc: dict[str, list[float]] = {
        k: [] for k in ("mn", "km", "shuf", "lp_z", "lp_c", "corr", "raw_sh", "ctr_sh")
    }
    for tag, depth, has_norm, builder in configs:
        mn_f32, km_f32, sh_f32, lp_z, lp_c, corrs, scale_shifts, ctr_shifts = [], [], [], [], [], [], [], []
        for sd in [42, 43, 44]:
            torch.manual_seed(sd)
            enc = builder().to(device)
            train_gray_lejepa(enc, x_tr, lam=0.94, steps=4500, lr=2e-3, noise_std=0.08, seed=sd)
            with torch.no_grad():
                if hasattr(enc, "encode_conv"):
                    ctr = torch.cat([enc.encode_conv(x_tr[i : i + 2048]) for i in range(0, len(x_tr), 2048)])
                    cte = torch.cat([enc.encode_conv(x_te[i : i + 2048]) for i in range(0, len(x_te), 2048)])
                else:
                    ctr = torch.cat([enc.backbone[:-2](x_tr[i : i + 2048]) for i in range(0, len(x_tr), 2048)])
                    cte = torch.cat([enc.backbone[:-2](x_te[i : i + 2048]) for i in range(0, len(x_te), 2048)])
                ztr = torch.cat([enc(x_tr[i : i + 2048]) for i in range(0, len(x_tr), 2048)])
                zte = torch.cat([enc(x_te[i : i + 2048]) for i in range(0, len(x_te), 2048)])
            c_acc = fit_gpu_linear_probe(ctr, y_tr, cte, y_te) * 100.0
            z_acc = fit_gpu_linear_probe(ztr, y_tr, zte, y_te) * 100.0
            lp_c.append(c_acc)
            lp_z.append(z_acc)

            _, sv_id = exact_sv_and_z(enc, id_ev)
            _, sv_mn = exact_sv_and_z(enc, mn_ev)
            _, sv_km = exact_sv_and_z(enc, km_ev)
            _, sv_sh = exact_sv_and_z(enc, sh_ev)
            s_id = np.log(sv_id).sum(1)
            mn_f32.append(_au(s_id, np.log(sv_mn).sum(1)))
            km_f32.append(_au(s_id, np.log(sv_km).sum(1)))
            sh_f32.append(_au(s_id, np.log(sv_sh).sum(1)))
            corrs.append(float(spearmanr(s_id, log_pstd).statistic))

            _, sv_hi = exact_sv_and_z(enc, sub_256 * 2.0)
            _, sv_lo = exact_sv_and_z(enc, sub_256 * 0.5)
            scale_shifts.append(float(np.mean(np.log(sv_hi).sum(1) - np.log(sv_lo).sum(1))))

            _, sv_chi = exact_sv_and_z(enc, ctr_hi)
            _, sv_clo = exact_sv_and_z(enc, ctr_lo)
            ctr_shifts.append(float(np.mean(np.log(sv_chi).sum(1) - np.log(sv_clo).sum(1))))

            if tag == "plain_conv3":
                assert isinstance(enc, SmoothConvEncoder)
                w_ln = _PostLNHeadWrap(enc).to(device).eval()
                with torch.no_grad():
                    ztr_ln = torch.cat([w_ln(x_tr[i : i + 2048]) for i in range(0, len(x_tr), 2048)])
                    zte_ln = torch.cat([w_ln(x_te[i : i + 2048]) for i in range(0, len(x_te), 2048)])
                frozen_ln_acc["lp_c"].append(c_acc)
                frozen_ln_acc["lp_z"].append(fit_gpu_linear_probe(ztr_ln, y_tr, zte_ln, y_te) * 100.0)
                _, sv_id_w = exact_sv_and_z(w_ln, id_ev)
                _, sv_mn_w = exact_sv_and_z(w_ln, mn_ev)
                _, sv_km_w = exact_sv_and_z(w_ln, km_ev)
                _, sv_sh_w = exact_sv_and_z(w_ln, sh_ev)
                s_id_w = np.log(sv_id_w).sum(1)
                frozen_ln_acc["mn"].append(_au(s_id_w, np.log(sv_mn_w).sum(1)))
                frozen_ln_acc["km"].append(_au(s_id_w, np.log(sv_km_w).sum(1)))
                frozen_ln_acc["shuf"].append(_au(s_id_w, np.log(sv_sh_w).sum(1)))
                frozen_ln_acc["corr"].append(float(spearmanr(s_id_w, log_pstd).statistic))
                _, sv_hi_w = exact_sv_and_z(w_ln, sub_256 * 2.0)
                _, sv_lo_w = exact_sv_and_z(w_ln, sub_256 * 0.5)
                frozen_ln_acc["raw_sh"].append(float(np.mean(np.log(sv_hi_w).sum(1) - np.log(sv_lo_w).sum(1))))
                _, sv_chi_w = exact_sv_and_z(w_ln, ctr_hi)
                _, sv_clo_w = exact_sv_and_z(w_ln, ctr_lo)
                frozen_ln_acc["ctr_sh"].append(float(np.mean(np.log(sv_chi_w).sum(1) - np.log(sv_clo_w).sum(1))))

        r: dict[str, object] = {
            "norm_mode": tag,
            "conv_depth": depth,
            "normalized": has_norm,
            "lam": 0.94,
            "mn_auroc": round(float(np.mean(mn_f32)), 4),
            "mn_auroc_sd": round(sample_sd(mn_f32), 4),
            "km_auroc": round(float(np.mean(km_f32)), 4),
            "km_auroc_sd": round(sample_sd(km_f32), 4),
            "shuf_auroc": round(float(np.mean(sh_f32)), 4),
            "shuf_auroc_sd": round(sample_sd(sh_f32), 4),
            "lp_z32": round(float(np.mean(lp_z)), 2),
            "lp_z32_sd": round(sample_sd(lp_z), 2),
            "lp_conv2048": round(float(np.mean(lp_c)), 2),
            "lp_conv2048_sd": round(sample_sd(lp_c), 2),
            "corr_score_log_pixstd": round(float(np.mean(corrs)), 4),
            "corr_score_log_pixstd_sd": round(sample_sd(corrs), 4),
            "contrast_shift_2x_vs_05x": round(float(np.mean(scale_shifts)), 2),
            "contrast_shift_sd": round(sample_sd(scale_shifts), 2),
            "centered_shift_125_vs_080": round(float(np.mean(ctr_shifts)), 2),
            "centered_shift_sd": round(sample_sd(ctr_shifts), 2),
        }
        rows.append(r)
        print(
            f"  {tag:16s} | MN={r['mn_auroc']:.3f}±{r['mn_auroc_sd']:.3f} "
            f"Shuf={r['shuf_auroc']:.3f}±{r['shuf_auroc_sd']:.3f} | LP32={r['lp_z32']:.1f}% | "
            f"Δs_ctr={r['centered_shift_125_vs_080']:+.2f} (raw2x={r['contrast_shift_2x_vs_05x']:+.2f})"
        )

    r_fln: dict[str, object] = {
        "norm_mode": "plain_conv3_frozen_ln",
        "conv_depth": 3,
        "normalized": True,
        "lam": 0.94,
        "mn_auroc": round(float(np.mean(frozen_ln_acc["mn"])), 4),
        "mn_auroc_sd": round(sample_sd(frozen_ln_acc["mn"]), 4),
        "km_auroc": round(float(np.mean(frozen_ln_acc["km"])), 4),
        "km_auroc_sd": round(sample_sd(frozen_ln_acc["km"]), 4),
        "shuf_auroc": round(float(np.mean(frozen_ln_acc["shuf"])), 4),
        "shuf_auroc_sd": round(sample_sd(frozen_ln_acc["shuf"]), 4),
        "lp_z32": round(float(np.mean(frozen_ln_acc["lp_z"])), 2),
        "lp_z32_sd": round(sample_sd(frozen_ln_acc["lp_z"]), 2),
        "lp_conv2048": round(float(np.mean(frozen_ln_acc["lp_c"])), 2),
        "lp_conv2048_sd": round(sample_sd(frozen_ln_acc["lp_c"]), 2),
        "corr_score_log_pixstd": round(float(np.mean(frozen_ln_acc["corr"])), 4),
        "corr_score_log_pixstd_sd": round(sample_sd(frozen_ln_acc["corr"]), 4),
        "contrast_shift_2x_vs_05x": round(float(np.mean(frozen_ln_acc["raw_sh"])), 2),
        "contrast_shift_sd": round(sample_sd(frozen_ln_acc["raw_sh"]), 2),
        "centered_shift_125_vs_080": round(float(np.mean(frozen_ln_acc["ctr_sh"])), 2),
        "centered_shift_sd": round(sample_sd(frozen_ln_acc["ctr_sh"]), 2),
    }
    rows.append(r_fln)
    print(
        f"  {'plain_conv3_fln':16s} | MN={r_fln['mn_auroc']:.3f}±{r_fln['mn_auroc_sd']:.3f} "
        f"Shuf={r_fln['shuf_auroc']:.3f}±{r_fln['shuf_auroc_sd']:.3f} | LP32={r_fln['lp_z32']:.1f}% | "
        f"Δs_ctr={r_fln['centered_shift_125_vs_080']:+.2f}"
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "ablation_norm_contrast.tsv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run_cifar10_resnet(device: torch.device) -> None:
    print("\n=== [3/4] CIFAR-10 SmoothCIFARResNet & Minibatch-B Scaling ===")
    tfm = transforms.ToTensor()
    c10_tr = datasets.CIFAR10(root=str(DATA_DIR), train=True, download=True, transform=tfm)
    c10_te = datasets.CIFAR10(root=str(DATA_DIR), train=False, download=True, transform=tfm)
    c100_te = datasets.CIFAR100(root=str(DATA_DIR), train=False, download=True, transform=tfm)
    svhn_te = datasets.SVHN(root=str(DATA_DIR), split="test", download=True, transform=tfm)
    mn_te = datasets.MNIST(root=str(DATA_DIR), train=False, download=True, transform=tfm)

    x_all_tr = (torch.from_numpy(c10_tr.data).permute(0, 3, 1, 2).float() / 255.0 * 2.0 - 1.0).to(device)
    y_all_tr = torch.tensor(c10_tr.targets, device=device)
    val_idx = stratified_indices(c10_tr.targets, 500, seed=2027)
    tr_mask = np.ones(len(c10_tr.targets), dtype=bool)
    tr_mask[val_idx] = False
    x_tr = x_all_tr[torch.from_numpy(np.flatnonzero(tr_mask)).to(device)]
    x_id_val = x_all_tr[torch.from_numpy(val_idx).to(device)]
    maha_idx = stratified_indices(np.asarray(c10_tr.targets)[tr_mask], 2000, seed=2028)
    x_maha_fit = x_tr[torch.from_numpy(maha_idx).to(device)]

    x_te_all = (torch.from_numpy(c10_te.data).permute(0, 3, 1, 2).float() / 255.0 * 2.0 - 1.0).to(device)
    y_te_all = torch.tensor(c10_te.targets, device=device)

    n_ev = 1000
    idx_id = stratified_indices(c10_te.targets, n_ev, seed=2027)
    idx_c100 = stratified_indices(c100_te.targets, n_ev, seed=2027)
    idx_svhn = stratified_indices(svhn_te.labels, n_ev, seed=2027)
    idx_mn = stratified_indices(mn_te.targets.numpy(), n_ev, seed=2027)

    id_ev = x_te_all[torch.from_numpy(idx_id).to(device)]
    c100_ev = (torch.from_numpy(c100_te.data[idx_c100]).permute(0, 3, 1, 2).float() / 255.0 * 2.0 - 1.0).to(device)
    svhn_ev = (torch.from_numpy(svhn_te.data[idx_svhn]).float() / 255.0 * 2.0 - 1.0).to(device)
    mn_ev = F.interpolate(
        ((mn_te.data[idx_mn].float().unsqueeze(1) / 255.0) * 2.0 - 1.0).repeat(1, 3, 1, 1),
        size=(32, 32),
        mode="bilinear",
        align_corners=False,
    ).to(device)
    shuf_ev = make_patch_shuffled(id_ev, grid=4, seed=888)
    y_bin = np.concatenate([np.ones(n_ev), np.zeros(n_ev)])

    gen_n = torch.Generator(device="cpu").manual_seed(321)
    n_id = torch.randn(id_ev.shape, generator=gen_n).to(device)
    n_sv = torch.randn(svhn_ev.shape, generator=gen_n).to(device)

    def _au(a: np.ndarray, b: np.ndarray) -> float:
        return float(roc_auc_score(y_bin, np.concatenate([a, b])))

    bsz = 256
    lam_ref = 0.05
    c_scale = (1.0 - lam_ref) + bsz * lam_ref
    lam_eff = (bsz * lam_ref) / c_scale

    settings = [
        ("unscaled_0.10", 0.10, False, False, 1.0, 1e-10),
        ("unscaled_0.30", 0.30, False, False, 1.0, 1e-10),
        ("unscaled_0.70", 0.70, False, False, 1.0, 1e-10),
        ("unscaled_0.931", lam_eff, False, False, 1.0, 1e-10),
        ("batchB_ref_0.05_matched", lam_ref, True, False, 1.0 * c_scale, 1e-10 * c_scale),
        ("batchB_ref_0.05_clip1", lam_ref, True, False, 1.0, 1e-10),
        ("groupnorm_0.931", lam_eff, False, True, 1.0, 1e-10),
    ]

    out = RESULTS_DIR / "cifar10_resnet.tsv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for tag, lam_val, scale_b, use_gn, clip_n, a_eps in settings:
        t0 = time.perf_counter()
        lp_bb, lp_z, ce_l, rm_l, mstar_l = [], [], [], [], []
        mets: dict[str, list[float]] = {
            f"{ds_k}_{sc_k}": []
            for ds_k in ("shuf", "svhn", "c100", "mn")
            for sc_k in ("f32", "top1", "top4", "mstar", "maha", "ssd10", "z_ssd10")
        }
        sv_noisy_f32 = []

        for sd in [42, 43, 44]:
            torch.manual_seed(sd)
            enc = SmoothCIFARResNet(emb_dim=32, use_gn=use_gn).to(device)
            train_rgb_lejepa(
                enc,
                x_tr,
                lam=lam_val,
                steps=6000,
                bsz=bsz,
                num_views=4,
                lr=2.5e-3,
                scale_by_batch=scale_b,
                clip_norm=clip_n,
                adam_eps=a_eps,
                use_bf16=True,
                seed=sd,
            )
            with torch.no_grad():
                btr = torch.cat([enc.encode_features(x_all_tr[i : i + 1024]) for i in range(0, len(x_all_tr), 1024)])
                bte = torch.cat([enc.encode_features(x_te_all[i : i + 1024]) for i in range(0, len(x_te_all), 1024)])
                ztr = torch.cat([enc(x_all_tr[i : i + 1024]) for i in range(0, len(x_all_tr), 1024)])
                zte = torch.cat([enc(x_te_all[i : i + 1024]) for i in range(0, len(x_te_all), 1024)])

                b_fit = enc.encode_features(x_maha_fit).cpu().numpy()
                z_fit = enc(x_maha_fit).cpu().numpy()
                b_id = enc.encode_features(id_ev).cpu().numpy()
                b_sh = enc.encode_features(shuf_ev).cpu().numpy()
                b_sv = enc.encode_features(svhn_ev).cpu().numpy()
                b_c1 = enc.encode_features(c100_ev).cpu().numpy()
                b_mn = enc.encode_features(mn_ev).cpu().numpy()

            lp_bb.append(fit_gpu_linear_probe(btr, y_all_tr, bte, y_te_all, epochs=40) * 100.0)
            lp_z.append(fit_gpu_linear_probe(ztr, y_all_tr, zte, y_te_all, epochs=40) * 100.0)

            maha_fn = fit_mahalanobis_scorer(b_fit, reg=0.1)
            ssd_fn = fit_ssd_kmeans_mahalanobis_scorer(b_fit, n_clusters=10, reg=0.1, l2_normalize=True, seed=sd)
            z_ssd_fn = fit_ssd_kmeans_mahalanobis_scorer(z_fit, n_clusters=10, reg=0.1, l2_normalize=True, seed=sd)
            _, sv_val = exact_sv_and_z(enc, x_id_val, chunk_size=16)
            m_star = select_id_eigengap_m(sv_val, max_m=8)
            mstar_l.append(m_star)

            z_id, sv_id = exact_sv_and_z(enc, id_ev, chunk_size=16)
            z_sh, sv_sh = exact_sv_and_z(enc, shuf_ev, chunk_size=16)
            z_sv, sv_sv = exact_sv_and_z(enc, svhn_ev, chunk_size=16)
            z_c1, sv_c1 = exact_sv_and_z(enc, c100_ev, chunk_size=16)
            z_mn, sv_mn = exact_sv_and_z(enc, mn_ev, chunk_size=16)

            _, sv_id_ny = exact_sv_and_z(enc, id_ev + 0.25 * n_id, chunk_size=16)
            _, sv_sv_ny = exact_sv_and_z(enc, svhn_ev + 0.25 * n_sv, chunk_size=16)
            sv_noisy_f32.append(_au(np.log(sv_id_ny).sum(1), np.log(sv_sv_ny).sum(1)))

            ce_l.append(covariance_error(z_id))
            rm_l.append(rankme(z_id))

            l_id = np.log(sv_id)
            for ds_k, sv_o, b_o, z_o in [
                ("shuf", sv_sh, b_sh, z_sh),
                ("svhn", sv_sv, b_sv, z_sv),
                ("c100", sv_c1, b_c1, z_c1),
                ("mn", sv_mn, b_mn, z_mn),
            ]:
                l_o = np.log(sv_o)
                mets[f"{ds_k}_f32"].append(_au(l_id.sum(1), l_o.sum(1)))
                mets[f"{ds_k}_top1"].append(_au(l_id[:, 0], l_o[:, 0]))
                mets[f"{ds_k}_top4"].append(_au(l_id[:, :4].sum(1), l_o[:, :4].sum(1)))
                mets[f"{ds_k}_mstar"].append(_au(l_id[:, :m_star].sum(1), l_o[:, :m_star].sum(1)))
                mets[f"{ds_k}_maha"].append(_au(maha_fn(b_id), maha_fn(b_o)))
                mets[f"{ds_k}_ssd10"].append(_au(ssd_fn(b_id), ssd_fn(b_o)))
                mets[f"{ds_k}_z_ssd10"].append(_au(z_ssd_fn(z_id), z_ssd_fn(z_o)))

        r: dict[str, object] = {
            "setting": tag,
            "lam": round(lam_val, 5),
            "scale_by_batch": scale_b,
            "use_gn": use_gn,
            "clip_norm": round(clip_n, 2),
            "lp_backbone": round(float(np.mean(lp_bb)), 2),
            "lp_backbone_sd": round(sample_sd(lp_bb), 2),
            "lp_z32": round(float(np.mean(lp_z)), 2),
            "lp_z32_sd": round(sample_sd(lp_z), 2),
            "rankme": round(float(np.mean(rm_l)), 2),
            "rankme_sd": round(sample_sd(rm_l), 2),
            "cov_err": round(float(np.mean(ce_l)), 3),
            "cov_err_sd": round(sample_sd(ce_l), 3),
            "m_id_star_mean": round(float(np.mean(mstar_l)), 2),
        }
        for k_m, v_m in mets.items():
            r[k_m] = round(float(np.mean(v_m)), 4)
            r[f"{k_m}_sd"] = round(sample_sd(v_m), 4)
        r["svhn_noisy_f32"] = round(float(np.mean(sv_noisy_f32)), 4)
        r["svhn_noisy_f32_sd"] = round(sample_sd(sv_noisy_f32), 4)
        rows.append(r)

        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

        print(
            f"  {tag:24s} | LPbb={r['lp_backbone']:5.1f}% | "
            f"Shuf(f32={r['shuf_f32']:.3f}, t1={r['shuf_top1']:.3f}) | "
            f"SVHN(f32={r['svhn_f32']:.3f}, t1={r['svhn_top1']:.3f}, maha={r['svhn_maha']:.3f}) ({time.perf_counter()-t0:.1f}s)"
        )


def prep_rgb_dinov2(imgs: torch.Tensor, img_size: int, device: torch.device) -> torch.Tensor:
    x = F.interpolate(imgs.to(device), size=(img_size, img_size), mode="bilinear", align_corners=False)
    if x.shape[1] == 1:
        x = x.repeat(1, 3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def run_dinov2_audit() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== [4/4] Frozen DINOv2 Additive-Noise & Sketched-Subspace Audit ({device}) ===")
    tfm = transforms.ToTensor()
    c10_tr = datasets.CIFAR10(root=str(DATA_DIR), train=True, download=True, transform=tfm)
    c10_te = datasets.CIFAR10(root=str(DATA_DIR), train=False, download=True, transform=tfm)
    c100_te = datasets.CIFAR100(root=str(DATA_DIR), train=False, download=True, transform=tfm)
    svhn_te = datasets.SVHN(root=str(DATA_DIR), split="test", download=True, transform=tfm)
    mn_te = datasets.MNIST(root=str(DATA_DIR), train=False, download=True, transform=tfm)

    img_size = 98
    n_eval = 500
    fit_idx = stratified_indices(c10_tr.targets, 1000, seed=2027)
    idx_id = stratified_indices(c10_te.targets, n_eval, seed=2027)
    idx_c100 = stratified_indices(c100_te.targets, n_eval, seed=2027)
    idx_svhn = stratified_indices(svhn_te.labels, n_eval, seed=2027)
    idx_mn = stratified_indices(mn_te.targets.numpy(), n_eval, seed=2027)

    id_fit = prep_rgb_dinov2(torch.stack([c10_tr[int(i)][0] for i in fit_idx]), img_size, device)
    id_raw01 = torch.stack([c10_te[int(i)][0] for i in idx_id])
    id_ev = prep_rgb_dinov2(id_raw01, img_size, device)
    shuf_ev = prep_rgb_dinov2(make_patch_shuffled(id_raw01, grid=4, seed=777), img_size, device)
    c100_ev = prep_rgb_dinov2(torch.stack([c100_te[int(i)][0] for i in idx_c100]), img_size, device)
    svhn_ev = prep_rgb_dinov2(torch.stack([svhn_te[int(i)][0] for i in idx_svhn]), img_size, device)
    mn_ev = prep_rgb_dinov2(torch.stack([mn_te[int(i)][0] for i in idx_mn]), img_size, device)

    sigmas = [0.00, 0.05, 0.10, 0.20, 0.30, 0.40]
    rows: list[dict[str, object]] = []

    for arch in ["dinov2_vits14", "dinov2_vitb14"]:
        t0 = time.perf_counter()
        model = torch.hub.load("facebookresearch/dinov2", arch, verbose=False).to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)

        with torch.no_grad():
            z_fit = torch.cat([model(id_fit[i : i + 64]).cpu() for i in range(0, len(id_fit), 64)]).numpy()
        emb_d = z_fit.shape[1]
        maha_fn = fit_mahalanobis_scorer(z_fit, reg=0.1)

        vjp16_u = make_orthonormal_probes(emb_d, 16, seed=77)
        _, sv_hi = eval_vit_vjp_spectrum(model, id_ev[:64] * 2.0, num_probes=16, batch_size=16, probes=vjp16_u)
        _, sv_lo = eval_vit_vjp_spectrum(model, id_ev[:64] * 0.5, num_probes=16, batch_size=16, probes=vjp16_u)
        contrast_shift = float(np.mean((np.log(sv_hi).sum(1) - np.log(sv_lo).sum(1)) * (emb_d / 16.0)))

        gen = torch.Generator(device="cpu").manual_seed(123)
        bn_id = torch.randn(id_ev.shape, generator=gen).to(device)
        bn_sh = torch.randn(shuf_ev.shape, generator=gen).to(device)
        bn_c100 = torch.randn(c100_ev.shape, generator=gen).to(device)
        bn_svhn = torch.randn(svhn_ev.shape, generator=gen).to(device)
        bn_mn = torch.randn(mn_ev.shape, generator=gen).to(device)

        for sig in sigmas:
            z_id, sv_id = eval_vit_vjp_spectrum(model, id_ev + sig * bn_id, num_probes=16, batch_size=32, probes=vjp16_u)
            z_sh, sv_sh = eval_vit_vjp_spectrum(model, shuf_ev + sig * bn_sh, num_probes=16, batch_size=32, probes=vjp16_u)
            z_c1, sv_c1 = eval_vit_vjp_spectrum(model, c100_ev + sig * bn_c100, num_probes=16, batch_size=32, probes=vjp16_u)
            z_sv, sv_sv = eval_vit_vjp_spectrum(model, svhn_ev + sig * bn_svhn, num_probes=16, batch_size=32, probes=vjp16_u)
            z_mn, sv_mn = eval_vit_vjp_spectrum(model, mn_ev + sig * bn_mn, num_probes=16, batch_size=32, probes=vjp16_u)

            scale = emb_d / 16.0
            s_id = np.log(sv_id).sum(1) * scale
            t1_id = np.log(sv_id[:, 0])
            g_id = -0.5 * np.sum(z_id**2, axis=-1)
            mh_id = maha_fn(z_id)
            unsup, unsup_se = bootstrap_spearman_se(s_id, g_id, seed=99)

            r: dict[str, object] = {
                "arch": arch,
                "emb_dim": emb_d,
                "obs_noise": sig,
                "obs_noise_pix01": round(sig * 0.225, 4),
                "vjp_common_u": True,
                "unsup_corr_id": round(unsup, 4),
                "unsup_corr_id_se": round(unsup_se, 4),
                "id_score_mean": round(float(s_id.mean()), 2),
                "svhn_score_mean": round(float((np.log(sv_sv).sum(1) * scale).mean()), 2),
                "contrast_shift_2x_vs_05x": round(contrast_shift, 2),
            }

            for bi, (ds_k, z_o, sv_o) in enumerate(
                [("c100", z_c1, sv_c1), ("svhn", z_sv, sv_sv), ("mn", z_mn, sv_mn), ("shuf", z_sh, sv_sh)]
            ):
                s_o = np.log(sv_o).sum(1) * scale
                t1_o = np.log(sv_o[:, 0])
                g_o = -0.5 * np.sum(z_o**2, axis=-1)
                mh_o = maha_fn(z_o)

                v16, v16_se = bootstrap_auroc_se(s_id, s_o, seed=10 * bi + 1)
                t1, t1_se = bootstrap_auroc_se(t1_id, t1_o, seed=10 * bi + 2)
                mh, mh_se = bootstrap_auroc_se(mh_id, mh_o, seed=10 * bi + 3)
                gs, gs_se = bootstrap_auroc_se(g_id, g_o, seed=10 * bi + 4)

                r[f"{ds_k}_vjp16"] = round(v16, 4)
                r[f"{ds_k}_vjp16_se"] = round(v16_se, 4)
                r[f"{ds_k}_vjp16_top1"] = round(t1, 4)
                r[f"{ds_k}_vjp16_top1_se"] = round(t1_se, 4)
                r[f"{ds_k}_maha"] = round(mh, 4)
                r[f"{ds_k}_maha_se"] = round(mh_se, 4)
                r[f"{ds_k}_gauss"] = round(gs, 4)
                r[f"{ds_k}_gauss_se"] = round(gs_se, 4)

            rows.append(r)
            print(
                f"  {arch} sig={sig:4.2f} | C100(v16={r['c100_vjp16']:.3f}, maha={r['c100_maha']:.3f}) | "
                f"SVHN(v16={r['svhn_vjp16']:.3f}, maha={r['svhn_maha']:.3f}) | tau={unsup:+.3f}"
            )
        print(f"  ({arch} finished in {time.perf_counter()-t0:.1f}s)")
        del model

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "vit_noise_confound.tsv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--part",
        choices=[
            "all",
            "fmnist",
            "fmnist_layers",
            "norm",
            "cifar10",
            "cifar10_200",
            "cifar10_vit",
            "dinov2",
            "foundation_vits",
            "foundation_grid7",
            "exact_cls384",
        ],
        default="all",
    )
    args = parser.parse_args()
    device = get_device()
    t0 = time.perf_counter()
    if args.part in ("all", "fmnist"):
        run_fmnist_unified(device)
    if args.part in ("all", "fmnist_layers"):
        from run_extended_vision import run_fmnist_same_layer

        run_fmnist_same_layer(device)
    if args.part in ("all", "norm"):
        run_norm_and_contrast(device)
    if args.part in ("all", "cifar10"):
        run_cifar10_resnet(device)
    if args.part in ("all", "cifar10_200"):
        from run_extended_vision import run_cifar10_200ep

        run_cifar10_200ep(device)
    if args.part in ("all", "cifar10_vit"):
        from run_extended_vision import run_cifar10_vit_clean

        run_cifar10_vit_clean(device)
    if args.part in ("all", "dinov2"):
        run_dinov2_audit()
    if args.part in ("all", "foundation_vits"):
        from run_extended_vision import run_foundation_jepa_vits

        run_foundation_jepa_vits()
    if args.part in ("all", "foundation_grid7"):
        from run_extended_vision import run_foundation_grid7_control

        run_foundation_grid7_control()
    if args.part in ("all", "exact_cls384"):
        from run_extended_vision import run_foundation_cls_exact384

        run_foundation_cls_exact384()
    print(f"\nVision suite ({args.part}) finished in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
