#!/usr/bin/env python3
"""Extended vision experiments: same-layer FashionMNIST, 200-epoch CIFAR-10 2x2 ablation, and 224px foundation JEPAs."""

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
    BackboneFeatureModule,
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
    fit_knn_scorer,
    fit_mahalanobis_scorer,
    fit_ssd_kmeans_mahalanobis_scorer,
    make_patch_shuffled,
    paired_bootstrap_auroc_diff,
    rankme,
    sample_sd,
    stratified_indices,
)
from jepa_score.models import CIFARResNet18, SmoothConvEncoder
from jepa_score.pretrained_vits import (
    CIFARViTTiny,
    FeatureTapModule,
    load_dino_vit_in1k,
    load_dinov2_vit,
    load_ijepa_vit_in1k,
    load_lejepa_vit_in1k,
)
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


def cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float = 1e-5) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def fit_normed_linear_probe(
    feat_tr: torch.Tensor,
    y_tr: torch.Tensor,
    feat_te: torch.Tensor,
    y_te: torch.Tensor,
    epochs: int = 80,
) -> float:
    """Fit LayerNorm + Linear probe following the official LeJEPA evaluation protocol."""
    dim = feat_tr.shape[1]
    torch.manual_seed(0)
    gen = torch.Generator(device="cpu").manual_seed(0)
    probe = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, int(y_tr.max().item()) + 1)).to(feat_tr.device)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-2, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    n = len(feat_tr)
    probe.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen).to(feat_tr.device)
        for i in range(0, n, 512):
            ix = perm[i : i + 512]
            loss = F.cross_entropy(probe(feat_tr[ix]), y_tr[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    probe.eval()
    with torch.no_grad():
        return float((probe(feat_te).argmax(dim=-1) == y_te).float().mean().item())


def knn20_accuracy(feat_tr: torch.Tensor, y_tr: torch.Tensor, feat_te: torch.Tensor, y_te: torch.Tensor) -> float:
    """Weighted 20-NN cosine classification accuracy on L2-normalized features."""
    ftr = F.normalize(feat_tr.float(), dim=-1).cpu()
    fte = F.normalize(feat_te.float(), dim=-1).cpu()
    ytr_c = y_tr.cpu()
    yte_c = y_te.cpu()
    preds = []
    for i in range(0, len(fte), 1000):
        sims = fte[i : i + 1000] @ ftr.T
        top_idx = sims.topk(20, dim=-1).indices
        preds.append(torch.mode(ytr_c[top_idx], dim=-1).values)
    return float((torch.cat(preds) == yte_c).float().mean().item())


def ssl_gray_views(x: torch.Tensor, noise_std: float = 0.08) -> torch.Tensor:
    bsz, c, h, w = x.shape
    tot = 2 * bsz
    max_rad = math.radians(12.0)
    xr = x.repeat(2, 1, 1, 1)
    flip = torch.rand(tot, 1, 1, 1, device=x.device) < 0.5
    xr = torch.where(flip, xr.flip(-1), xr)
    ang = (torch.rand(tot, device=x.device) * 2.0 - 1.0) * max_rad
    tx = (torch.rand(tot, device=x.device) * 2.0 - 1.0) * 0.10
    ty = (torch.rand(tot, device=x.device) * 2.0 - 1.0) * 0.10
    sc = 1.0 + (torch.rand(tot, device=x.device) * 2.0 - 1.0) * 0.12
    ca, sa = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.zeros(tot, 2, 3, device=x.device)
    theta[:, 0, 0] = ca
    theta[:, 0, 1] = -sa
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sa
    theta[:, 1, 1] = ca
    theta[:, 1, 2] = ty
    aug = F.grid_sample(xr, F.affine_grid(theta, list(xr.shape), align_corners=False), mode="bilinear", padding_mode="zeros", align_corners=False)
    if noise_std > 0:
        aug = aug + torch.randn_like(aug) * noise_std
    return aug.reshape(2, bsz, c, h, w)


def ssl_rgb_ablation_views(
    x: torch.Tensor,
    use_crop: bool,
    use_color: bool,
    num_views: int = 2,
    noise_std: float = 0.02,
    min_crop_scale: float = 0.35,
) -> torch.Tensor:
    """Configurable 2x2 CIFAR-10 views: {small affine vs ResizedCrop} x {clean color vs ColorJitter+Grayscale}."""
    bsz, c, h, w = x.shape
    tot = num_views * bsz
    dev = x.device
    xr = x.repeat(num_views, 1, 1, 1)
    xr = torch.where(torch.rand(tot, 1, 1, 1, device=dev) < 0.5, xr.flip(-1), xr)

    theta = torch.zeros(tot, 2, 3, device=dev)
    if use_crop:
        sc = min_crop_scale + (1.0 - min_crop_scale) * torch.rand(tot, device=dev)
        max_t = 1.0 - sc
        theta[:, 0, 0] = sc
        theta[:, 1, 1] = sc
        theta[:, 0, 2] = (torch.rand(tot, device=dev) * 2.0 - 1.0) * max_t
        theta[:, 1, 2] = (torch.rand(tot, device=dev) * 2.0 - 1.0) * max_t
    else:
        ang = (torch.rand(tot, device=dev) * 2.0 - 1.0) * math.radians(12.0)
        sc = 1.0 + (torch.rand(tot, device=dev) * 2.0 - 1.0) * 0.12
        ca, sa = torch.cos(ang) / sc, torch.sin(ang) / sc
        theta[:, 0, 0] = ca
        theta[:, 0, 1] = -sa
        theta[:, 0, 2] = (torch.rand(tot, device=dev) * 2.0 - 1.0) * 0.10
        theta[:, 1, 0] = sa
        theta[:, 1, 1] = ca
        theta[:, 1, 2] = (torch.rand(tot, device=dev) * 2.0 - 1.0) * 0.10

    aug = F.grid_sample(xr, F.affine_grid(theta, list(xr.shape), align_corners=False), mode="bilinear", padding_mode="border", align_corners=False)

    if use_color:
        cj = (torch.rand(tot, 1, 1, 1, device=dev) < 0.8).float()
        bright = (torch.rand(tot, 1, 1, 1, device=dev) * 2.0 - 1.0) * 0.35 * cj
        contr = 1.0 + (torch.rand(tot, 1, 1, 1, device=dev) * 2.0 - 1.0) * 0.35 * cj
        tint = 1.0 + (torch.rand(tot, 3, 1, 1, device=dev) * 2.0 - 1.0) * 0.20 * cj
        a01 = (aug + 1.0) * 0.5
        mn = a01.mean(dim=(-2, -1), keepdim=True)
        a01 = ((a01 - mn) * contr + mn + bright) * tint
        gs = torch.rand(tot, 1, 1, 1, device=dev) < 0.2
        aug = torch.where(gs, a01.mean(dim=1, keepdim=True).expand_as(a01), a01).clamp(0.0, 1.0) * 2.0 - 1.0

    if noise_std > 0:
        aug = aug + torch.randn_like(aug) * noise_std
    return aug


def run_fmnist_same_layer(device: torch.device) -> None:
    """Evaluate symmetric {32D head z vs 256D pre-head h} x {Jacobian, Maha, kNN} on FashionMNIST."""
    print("\n=== [Ext-1/3] FashionMNIST Same-Layer (32D Head z vs 256D Backbone h) + k-NN ===")
    tfm = transforms.ToTensor()
    fm_tr = datasets.FashionMNIST(root=str(DATA_DIR), train=True, download=True, transform=tfm)
    fm_te = datasets.FashionMNIST(root=str(DATA_DIR), train=False, download=True, transform=tfm)
    mn_te = datasets.MNIST(root=str(DATA_DIR), train=False, download=True, transform=tfm)
    km_te = datasets.KMNIST(root=str(DATA_DIR), train=False, download=True, transform=tfm)

    x_all_tr = ((fm_tr.data.float().unsqueeze(1) / 255.0) * 2.0 - 1.0).to(device)
    val_idx = stratified_indices(fm_tr.targets.numpy(), 500, seed=2027)
    tr_mask = np.ones(len(fm_tr.targets), dtype=bool)
    tr_mask[val_idx] = False
    x_tr = x_all_tr[torch.from_numpy(np.flatnonzero(tr_mask)).to(device)]
    maha_fit_idx = stratified_indices(fm_tr.targets.numpy()[tr_mask], 2000, seed=2028)
    x_fit = x_tr[torch.from_numpy(maha_fit_idx).to(device)]

    n_ev = 1000
    idx_id = stratified_indices(fm_te.targets.numpy(), n_ev, seed=2027)
    idx_mn = stratified_indices(mn_te.targets.numpy(), n_ev, seed=2027)
    idx_km = stratified_indices(km_te.targets.numpy(), n_ev, seed=2027)

    x_te_all = ((fm_te.data.float().unsqueeze(1) / 255.0) * 2.0 - 1.0).to(device)
    id_ev = x_te_all[torch.from_numpy(idx_id).to(device)]
    mn_ev = ((mn_te.data[idx_mn].float().unsqueeze(1) / 255.0) * 2.0 - 1.0).to(device)
    km_ev = ((km_te.data[idx_km].float().unsqueeze(1) / 255.0) * 2.0 - 1.0).to(device)
    shuf_ev = make_patch_shuffled(id_ev, grid=4, seed=777)
    y_bin = np.concatenate([np.ones(n_ev), np.zeros(n_ev)])

    def _au(a: np.ndarray, b: np.ndarray) -> float:
        return float(roc_auc_score(y_bin, np.concatenate([a, b])))

    lams = [0.10, 0.25, 0.50, 0.70, 0.85, 0.94, 0.98]
    seeds = [42, 43, 44, 45, 46]
    rows: list[dict[str, object]] = []

    for lam in lams:
        t0 = time.perf_counter()
        acc: dict[str, list[float]] = {
            f"{ds_k}_{m_k}": []
            for ds_k in ("mn", "km", "shuf")
            for m_k in (
                "z_full32",
                "z_top1",
                "z_maha",
                "z_ssd1",
                "z_ssd10",
                "z_ssd10_raw",
                "z_knn",
                "h_full256",
                "h_top1",
                "h_vjp16",
                "h_maha",
                "h_ssd1",
                "h_ssd10",
                "h_ssd10_raw",
                "h_knn",
            )
        }
        for sd in seeds:
            torch.manual_seed(sd)
            enc = SmoothConvEncoder(1, 32, use_groupnorm=False, channels=(32, 64, 128), hidden_dim=256).to(device)
            gen = torch.Generator(device="cpu").manual_seed(sd)
            opt = torch.optim.AdamW(enc.parameters(), lr=2e-3, betas=(0.9, 0.95), eps=1e-10, weight_decay=1e-4)
            enc.train()
            for st in range(4500):
                opt.param_groups[0]["lr"] = cosine_warmup_lr(st, 4500, 225, 2e-3)
                ix = torch.randint(0, len(x_tr), (256,), generator=gen).to(device)
                views = ssl_gray_views(x_tr[ix], noise_std=0.08)
                zv = enc(views.reshape(512, 1, 28, 28)).reshape(2, 256, 32)
                loss, _ = lejepa_loss(zv, lam=lam, num_slices=256, num_knots=33, pred_reduce="mean")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
                opt.step()
            enc.eval()

            with torch.no_grad():
                h_fit = enc.encode_features(x_fit).cpu().numpy()
                z_fit = enc.head(enc.encode_features(x_fit)).cpu().numpy()

            maha_z = fit_mahalanobis_scorer(z_fit, reg=0.1)
            ssd1_z = fit_ssd_kmeans_mahalanobis_scorer(z_fit, n_clusters=1, reg=0.1, l2_normalize=True, seed=sd)
            ssd_z = fit_ssd_kmeans_mahalanobis_scorer(z_fit, n_clusters=10, reg=0.1, l2_normalize=True, seed=sd)
            ssd_z_raw = fit_ssd_kmeans_mahalanobis_scorer(z_fit, n_clusters=10, reg=0.1, l2_normalize=False, seed=sd)
            knn_z = fit_knn_scorer(z_fit, k=50, l2_normalize=True)
            maha_h = fit_mahalanobis_scorer(h_fit, reg=0.1)
            ssd1_h = fit_ssd_kmeans_mahalanobis_scorer(h_fit, n_clusters=1, reg=0.1, l2_normalize=True, seed=sd)
            ssd_h = fit_ssd_kmeans_mahalanobis_scorer(h_fit, n_clusters=10, reg=0.1, l2_normalize=True, seed=sd)
            ssd_h_raw = fit_ssd_kmeans_mahalanobis_scorer(h_fit, n_clusters=10, reg=0.1, l2_normalize=False, seed=sd)
            knn_h = fit_knn_scorer(h_fit, k=50, l2_normalize=True)

            z_cs = 128 if device.type == "cuda" else 32
            h_cs = 128 if device.type == "cuda" else 16
            z_id, sv_z_id = exact_sv_and_z(enc, id_ev, chunk_size=z_cs)
            h_mod = BackboneFeatureModule(enc, 256)
            h_id, sv_h_id = exact_sv_and_z(h_mod, id_ev, chunk_size=h_cs)
            vjp_h_u = make_orthonormal_probes(256, 16, seed=sd)
            vjp_h_id = evaluate_vjp_sketch(h_mod, id_ev, num_probes=16, chunk_size=128, probes=vjp_h_u).jepa_score

            lz_id = np.log(sv_z_id)
            lh_id = np.log(sv_h_id)

            for ds_k, x_o in [("mn", mn_ev), ("km", km_ev), ("shuf", shuf_ev)]:
                z_o, sv_z_o = exact_sv_and_z(enc, x_o, chunk_size=z_cs)
                h_o, sv_h_o = exact_sv_and_z(h_mod, x_o, chunk_size=h_cs)
                vjp_h_o = evaluate_vjp_sketch(h_mod, x_o, num_probes=16, chunk_size=128, probes=vjp_h_u).jepa_score
                lz_o = np.log(sv_z_o)
                lh_o = np.log(sv_h_o)

                acc[f"{ds_k}_z_full32"].append(_au(lz_id.sum(1), lz_o.sum(1)))
                acc[f"{ds_k}_z_top1"].append(_au(lz_id[:, 0], lz_o[:, 0]))
                acc[f"{ds_k}_z_maha"].append(_au(maha_z(z_id), maha_z(z_o)))
                acc[f"{ds_k}_z_ssd1"].append(_au(ssd1_z(z_id), ssd1_z(z_o)))
                acc[f"{ds_k}_z_ssd10"].append(_au(ssd_z(z_id), ssd_z(z_o)))
                acc[f"{ds_k}_z_ssd10_raw"].append(_au(ssd_z_raw(z_id), ssd_z_raw(z_o)))
                acc[f"{ds_k}_z_knn"].append(_au(knn_z(z_id), knn_z(z_o)))

                acc[f"{ds_k}_h_full256"].append(_au(lh_id.sum(1), lh_o.sum(1)))
                acc[f"{ds_k}_h_top1"].append(_au(lh_id[:, 0], lh_o[:, 0]))
                acc[f"{ds_k}_h_vjp16"].append(_au(vjp_h_id, vjp_h_o))
                acc[f"{ds_k}_h_maha"].append(_au(maha_h(h_id), maha_h(h_o)))
                acc[f"{ds_k}_h_ssd1"].append(_au(ssd1_h(h_id), ssd1_h(h_o)))
                acc[f"{ds_k}_h_ssd10"].append(_au(ssd_h(h_id), ssd_h(h_o)))
                acc[f"{ds_k}_h_ssd10_raw"].append(_au(ssd_h_raw(h_id), ssd_h_raw(h_o)))
                acc[f"{ds_k}_h_knn"].append(_au(knn_h(h_id), knn_h(h_o)))

        r: dict[str, object] = {"lam": lam, "vjp_common_u": True}
        for k_m, vals in acc.items():
            r[k_m] = round(float(np.mean(vals)), 4)
            r[f"{k_m}_sd"] = round(sample_sd(vals), 4)
        rows.append(r)
        print(
            f"  lam={lam:4.2f} | z[f32={r['mn_z_full32']:.3f}, t1={r['mn_z_top1']:.3f}, m1={r['mn_z_maha']:.3f}, ssd={r['mn_z_ssd10']:.3f}, knn={r['mn_z_knn']:.3f}] "
            f"| h[f256={r['mn_h_full256']:.3f}, m1={r['mn_h_maha']:.3f}, ssd={r['mn_h_ssd10']:.3f}, knn={r['mn_h_knn']:.3f}] "
            f"({time.perf_counter()-t0:.1f}s)"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "fmnist_same_layer.tsv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"  Saved: {out}")


def run_cifar10_200ep(device: torch.device) -> None:
    """Train 200-epoch CIFARResNet18 across the 2x2 augmentation grid and lambda sweep."""
    print("\n=== [Ext-2/3] 200-Epoch CIFAR-10 ResNet: 2x2 Augmentation Ablation & Same-Layer Evaluation ===")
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
    fit_idx = stratified_indices(np.asarray(c10_tr.targets)[tr_mask], 2000, seed=2028)
    x_fit = x_tr[torch.from_numpy(fit_idx).to(device)]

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

    def _au(a: np.ndarray, b: np.ndarray) -> float:
        return float(roc_auc_score(y_bin, np.concatenate([a, b])))

    # Random-batch schedule: 200 * 49,500 / 1,024 = 9,677.7 steps,
    # rounded to the nearest 10 in the reported runs => 9,680 steps.
    bsz = 1024
    steps = 9680
    warmup = 480

    # 2x2 augmentation grid at lam_ref = 0.004 (lam_eff = 0.804) across 200 full epochs.
    configs = [
        ("geom_nocolor_0.80", False, False, 0.004),
        ("crop_nocolor_0.80", True, False, 0.004),
        ("geom_color_0.80", False, True, 0.004),
        ("crop_color_0.80", True, True, 0.004),
    ]
    seeds = [42, 43, 44]
    out = RESULTS_DIR / "cifar10_200ep.tsv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    for tag, use_crop, use_color, lam_ref in configs:
        t0 = time.perf_counter()
        c_scale = (1.0 - lam_ref) + bsz * lam_ref
        lam_eff = (bsz * lam_ref) / c_scale

        lp_h_l, lp_z_l, knn20_l, rm_l, ce_l, mstar_l = [], [], [], [], [], []
        mets: dict[str, list[float]] = {
            f"{ds_k}_{sc_k}": []
            for ds_k in ("svhn", "c100", "mn", "shuf")
            for sc_k in (
                "z_f32",
                "z_top1",
                "z_top4",
                "z_mstar",
                "z_gauss",
                "z_maha",
                "z_ssd10",
                "z_knn",
                "h_vjp16",
                "h_top1",
                "h_maha",
                "h_ssd10",
                "h_knn",
            )
        }

        for sd in seeds:
            torch.manual_seed(sd)
            net = CIFARResNet18(emb_dim=32, proj_hidden=512, channels=(32, 64, 128, 256)).to(device)
            opt = torch.optim.AdamW(
                net.parameters(),
                lr=4e-3,
                betas=(0.9, 0.95),
                eps=1e-10 * c_scale,
                weight_decay=5e-4,
            )
            use_bf16 = device.type == "cuda"

            net.train()
            for st in range(steps):
                opt.param_groups[0]["lr"] = cosine_warmup_lr(st, steps, warmup, 4e-3)
                ix = torch.randint(0, len(x_tr), (bsz,), device=device)
                views = ssl_rgb_ablation_views(x_tr[ix], use_crop=use_crop, use_color=use_color, num_views=2)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    zv = net(views).float().reshape(2, bsz, 32)
                loss, _ = lejepa_loss(
                zv, lam=lam_ref, num_slices=256, num_knots=33, pred_reduce="mean", scale_by_batch=True, return_stats=False
            )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0 * c_scale)
                opt.step()

            fused = net.fused_eval_copy().to(device)
            with torch.no_grad():
                htr = torch.cat([fused.encode_features(x_all_tr[i : i + 1024]) for i in range(0, len(x_all_tr), 1024)])
                hte = torch.cat([fused.encode_features(x_te_all[i : i + 1024]) for i in range(0, len(x_te_all), 1024)])
                ztr = torch.cat([fused(x_all_tr[i : i + 1024]) for i in range(0, len(x_all_tr), 1024)])
                zte = torch.cat([fused(x_te_all[i : i + 1024]) for i in range(0, len(x_te_all), 1024)])

                h_fit = fused.encode_features(x_fit).cpu().numpy()
                z_fit = fused(x_fit).cpu().numpy()

            lp_h_l.append(fit_normed_linear_probe(htr, y_all_tr, hte, y_te_all) * 100.0)
            lp_z_l.append(fit_normed_linear_probe(ztr, y_all_tr, zte, y_te_all) * 100.0)
            knn20_l.append(knn20_accuracy(htr, y_all_tr, hte, y_te_all) * 100.0)

            maha_z = fit_mahalanobis_scorer(z_fit, reg=0.1)
            ssd_z = fit_ssd_kmeans_mahalanobis_scorer(z_fit, n_clusters=10, reg=0.1, l2_normalize=True, seed=sd)
            knn_z = fit_knn_scorer(z_fit, k=50, l2_normalize=True)
            maha_h = fit_mahalanobis_scorer(h_fit, reg=0.1)
            ssd_h = fit_ssd_kmeans_mahalanobis_scorer(h_fit, n_clusters=10, reg=0.1, l2_normalize=True, seed=sd)
            knn_h = fit_knn_scorer(h_fit, k=50, l2_normalize=True)

            _, sv_val = exact_sv_and_z(fused, x_id_val, chunk_size=32)
            m_star = select_id_eigengap_m(sv_val, max_m=8)
            mstar_l.append(m_star)

            z_id, sv_z_id = exact_sv_and_z(fused, id_ev, chunk_size=32)
            rm_l.append(rankme(z_id))
            ce_l.append(covariance_error(z_id))
            lz_id = np.log(sv_z_id)
            gz_id = -0.5 * np.sum(z_id**2, axis=-1)

            h_mod = BackboneFeatureModule(fused, 256)
            vjp_h_u = make_orthonormal_probes(256, 16, seed=sd)
            h_id, sv_h_id = eval_vit_vjp_spectrum(h_mod, id_ev, num_probes=16, batch_size=64, probes=vjp_h_u)
            vh_id = np.log(sv_h_id).sum(1) * (256.0 / 16.0)
            th1_id = np.log(sv_h_id[:, 0])

            for ds_k, x_o in [("svhn", svhn_ev), ("c100", c100_ev), ("mn", mn_ev), ("shuf", shuf_ev)]:
                z_o, sv_z_o = exact_sv_and_z(fused, x_o, chunk_size=32)
                lz_o = np.log(sv_z_o)
                gz_o = -0.5 * np.sum(z_o**2, axis=-1)
                h_o, sv_h_o = eval_vit_vjp_spectrum(h_mod, x_o, num_probes=16, batch_size=64, probes=vjp_h_u)
                vh_o = np.log(sv_h_o).sum(1) * (256.0 / 16.0)
                th1_o = np.log(sv_h_o[:, 0])

                mets[f"{ds_k}_z_f32"].append(_au(lz_id.sum(1), lz_o.sum(1)))
                mets[f"{ds_k}_z_top1"].append(_au(lz_id[:, 0], lz_o[:, 0]))
                mets[f"{ds_k}_z_top4"].append(_au(lz_id[:, :4].sum(1), lz_o[:, :4].sum(1)))
                mets[f"{ds_k}_z_mstar"].append(_au(lz_id[:, :m_star].sum(1), lz_o[:, :m_star].sum(1)))
                mets[f"{ds_k}_z_gauss"].append(_au(gz_id, gz_o))
                mets[f"{ds_k}_z_maha"].append(_au(maha_z(z_id), maha_z(z_o)))
                mets[f"{ds_k}_z_ssd10"].append(_au(ssd_z(z_id), ssd_z(z_o)))
                mets[f"{ds_k}_z_knn"].append(_au(knn_z(z_id), knn_z(z_o)))

                mets[f"{ds_k}_h_vjp16"].append(_au(vh_id, vh_o))
                mets[f"{ds_k}_h_top1"].append(_au(th1_id, th1_o))
                mets[f"{ds_k}_h_maha"].append(_au(maha_h(h_id), maha_h(h_o)))
                mets[f"{ds_k}_h_ssd10"].append(_au(ssd_h(h_id), ssd_h(h_o)))
                mets[f"{ds_k}_h_knn"].append(_au(knn_h(h_id), knn_h(h_o)))

        r: dict[str, object] = {
            "setting": tag,
            "vjp_common_u": True,
            "use_crop": use_crop,
            "use_color": use_color,
            "lam_ref": lam_ref,
            "lam_eff": round(lam_eff, 4),
            "epochs": 200,
            "lp_h256": round(float(np.mean(lp_h_l)), 2),
            "lp_h256_sd": round(sample_sd(lp_h_l), 2),
            "lp_z32": round(float(np.mean(lp_z_l)), 2),
            "lp_z32_sd": round(sample_sd(lp_z_l), 2),
            "knn20_h256": round(float(np.mean(knn20_l)), 2),
            "rankme": round(float(np.mean(rm_l)), 2),
            "rankme_sd": round(sample_sd(rm_l), 2),
            "cov_err": round(float(np.mean(ce_l)), 3),
            "cov_err_sd": round(sample_sd(ce_l), 3),
            "m_id_star_mean": round(float(np.mean(mstar_l)), 2),
        }
        for k_m, vals in mets.items():
            r[k_m] = round(float(np.mean(vals)), 4)
            r[f"{k_m}_sd"] = round(sample_sd(vals), 4)
        rows.append(r)

        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

        print(
            f"  {tag:18s} | LP_h={r['lp_h256']:5.1f}% kNN20={r['knn20_h256']:5.1f}% | "
            f"SVHN[z_f32={r['svhn_z_f32']:.3f}, z_t1={r['svhn_z_top1']:.3f}, h_maha={r['svhn_h_maha']:.3f}, h_knn={r['svhn_h_knn']:.3f}] | "
            f"Shuf[z_f32={r['shuf_z_f32']:.3f}, z_t1={r['shuf_z_top1']:.3f}, h_v16={r['shuf_h_vjp16']:.3f}] "
            f"({(time.perf_counter()-t0)/60:.1f}m)"
        )


def _norm_imagenet(x01: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, dtype=x01.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=x01.dtype).view(1, 3, 1, 1)
    return (x01 - mean) / std


FOUNDATION_DISPLAY_SCORERS = {
    "radial": ("jepa", "gauss", "maha", "ssd10"),
    "spectral": ("jepa", "top1", "maha", "ssd10"),
}


def _score_draws_auroc(
    id_entry: np.ndarray | list[np.ndarray],
    ood_entry: np.ndarray | list[np.ndarray],
    idx_id: np.ndarray | None = None,
    idx_ood: np.ndarray | None = None,
) -> float:
    """Evaluate AUROC for either a single score vector or the mean AUROC across R probe draws."""
    id_list = id_entry if isinstance(id_entry, list) else [id_entry]
    ood_list = ood_entry if isinstance(ood_entry, list) else [ood_entry]
    n1 = len(id_list[0]) if idx_id is None else len(idx_id)
    n0 = len(ood_list[0]) if idx_ood is None else len(idx_ood)
    yb = np.concatenate([np.ones(n1), np.zeros(n0)])
    vals = []
    for s_id, s_ood in zip(id_list, ood_list):
        a = s_id if idx_id is None else s_id[idx_id]
        b = s_ood if idx_ood is None else s_ood[idx_ood]
        vals.append(float(roc_auc_score(yb, np.concatenate([a, b]))))
    return float(np.mean(vals))


def _paired_bold_flags(
    id_scores: dict[str, np.ndarray | list[np.ndarray]],
    ood_scores: dict[str, np.ndarray | list[np.ndarray]],
    seed: int = 0,
) -> dict[str, bool]:
    """Identify displayed scorers > 0.5 whose paired bootstrap 95% difference interval against the split winner includes 0."""
    if not id_scores or id_scores.keys() != ood_scores.keys():
        raise ValueError("Paired bolding requires the same non-empty displayed scorer set for ID and OOD")
    first_id = next(iter(id_scores.values()))
    first_ood = next(iter(ood_scores.values()))
    n1 = len(first_id[0] if isinstance(first_id, list) else first_id)
    n0 = len(first_ood[0] if isinstance(first_ood, list) else first_ood)
    ests = {k: _score_draws_auroc(id_scores[k], ood_scores[k]) for k in id_scores}
    best_k = max(ests, key=ests.__getitem__)
    if ests[best_k] <= 0.5:
        return {k: False for k in id_scores}
    out: dict[str, bool] = {}
    for k in id_scores:
        if ests[k] <= 0.5:
            out[k] = False
        elif k == best_k:
            out[k] = True
        else:
            if isinstance(id_scores[best_k], np.ndarray) and isinstance(id_scores[k], np.ndarray):
                _, _, ci_lo, ci_hi = paired_bootstrap_auroc_diff(
                    id_scores[best_k],
                    ood_scores[best_k],  # type: ignore[arg-type]
                    id_scores[k],
                    ood_scores[k],  # type: ignore[arg-type]
                    n_boot=1000,
                    seed=seed,
                )
            else:
                rng = np.random.default_rng(seed)
                diffs = np.empty(1000, dtype=np.float64)
                for b_idx in range(1000):
                    i1 = rng.integers(0, n1, size=n1)
                    i0 = rng.integers(0, n0, size=n0)
                    diffs[b_idx] = _score_draws_auroc(id_scores[best_k], ood_scores[best_k], i1, i0) - _score_draws_auroc(
                        id_scores[k], ood_scores[k], i1, i0
                    )
                ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
            out[k] = float(ci_lo) <= 0.0 <= float(ci_hi)
    return out


def _foundation_display_bold_flags(
    id_scores: dict[str, np.ndarray | list[np.ndarray]],
    ood_scores: dict[str, np.ndarray | list[np.ndarray]],
    seed: int,
) -> dict[str, dict[str, bool]]:
    """Compute independent winner sets for the exact columns shown by each table layout."""
    return {
        layout: _paired_bold_flags(
            {key: id_scores[key] for key in columns},
            {key: ood_scores[key] for key in columns},
            seed=seed + offset,
        )
        for offset, (layout, columns) in enumerate(FOUNDATION_DISPLAY_SCORERS.items())
    }


def _load_native_224_ood(img_tfm: transforms.Compose, n_ev: int) -> list[tuple[str, torch.Tensor]]:
    """Load native high-resolution 224x224 ImageNet-disjoint OOD benchmarks without upsampling 32x32 images."""
    splits: list[tuple[str, torch.Tensor]] = []
    ninco_root = DATA_DIR / "NINCO" / "NINCO_OOD_classes"
    if ninco_root.exists():
        ninco_ds = datasets.ImageFolder(root=str(ninco_root), transform=img_tfm)
        idx_ninco = stratified_indices(ninco_ds.targets, n_ev, seed=2027)
        splits.append(("ninco", torch.stack([ninco_ds[int(i)][0] for i in idx_ninco])))

    dtd_ds = datasets.DTD(root=str(DATA_DIR), split="test", download=not (DATA_DIR / "dtd").exists(), transform=img_tfm)
    idx_dtd = stratified_indices(dtd_ds._labels, n_ev, seed=2027)
    splits.append(("dtd", torch.stack([dtd_ds[int(i)][0] for i in idx_dtd])))

    inat_root = DATA_DIR / "NINCO" / "NINCO_popular_datasets_subsamples" / "iNaturalist"
    if not inat_root.exists():
        alt = list((DATA_DIR / "NINCO").rglob("*iNaturalist*")) if (DATA_DIR / "NINCO").exists() else []
        for cand in alt:
            if cand.is_dir():
                inat_root = cand
                break
    if inat_root.exists():
        img_paths = sorted(
            p for p in inat_root.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
        )
        if img_paths:
            from PIL import Image

            rng = np.random.default_rng(2027)
            chosen = rng.choice(len(img_paths), size=min(n_ev, len(img_paths)), replace=False)
            inat_imgs = [img_tfm(Image.open(img_paths[int(i)]).convert("RGB")) for i in chosen]
            splits.append(("inat", torch.stack(inat_imgs)))
    return splits


def run_foundation_jepa_vits() -> None:
    """Evaluate ImageNet-1K pretrained LeJEPA, I-JEPA, DINO, and DINOv2 ViTs at native 224x224 on Imagenette ID."""
    device = get_device()
    print(f"\n=== [Ext-3/4] Native 224x224 Foundation JEPA ViTs (n=500, R=5 multi-U, NINCO/DTD/iNat, SSD-10) ({device}) ===")
    img_tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    dl_inet = not (DATA_DIR / "imagenette2-320").exists()
    inet_tr = datasets.Imagenette(root=str(DATA_DIR), split="train", size="320px", download=dl_inet, transform=img_tfm)
    inet_val = datasets.Imagenette(root=str(DATA_DIR), split="val", size="320px", download=False, transform=img_tfm)

    tr_targets = [sample[1] for sample in inet_tr._samples]
    val_targets = [sample[1] for sample in inet_val._samples]

    n_fit = 1000
    n_ev = 500
    n_up = 250
    fit_idx = stratified_indices(tr_targets, n_fit, seed=2027)
    id_idx = stratified_indices(val_targets, n_ev, seed=2027)
    id_up_idx = stratified_indices(val_targets, n_up, seed=2027)

    id_fit_01 = torch.stack([inet_tr[int(i)][0] for i in fit_idx])
    id_ev_01 = torch.stack([inet_val[int(i)][0] for i in id_idx])
    id_up_01 = torch.stack([inet_val[int(i)][0] for i in id_up_idx])
    shuf_ev_01 = make_patch_shuffled(id_ev_01, grid=4, seed=777)
    native_ood_01 = _load_native_224_ood(img_tfm, n_ev=n_ev)

    raw_tfm = transforms.ToTensor()
    c100_te = datasets.CIFAR100(root=str(DATA_DIR), train=False, download=True, transform=raw_tfm)
    svhn_te = datasets.SVHN(root=str(DATA_DIR), split="test", download=True, transform=raw_tfm)
    mn_te = datasets.MNIST(root=str(DATA_DIR), train=False, download=True, transform=raw_tfm)

    idx_c100 = stratified_indices(c100_te.targets, n_up, seed=2027)
    idx_svhn = stratified_indices(svhn_te.labels, n_up, seed=2027)
    idx_mn = stratified_indices(mn_te.targets.numpy(), n_up, seed=2027)

    def _up224(t: torch.Tensor) -> torch.Tensor:
        if t.shape[1] == 1:
            t = t.repeat(1, 3, 1, 1)
        return F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)

    c100_ev_01 = _up224(torch.stack([c100_te[int(i)][0] for i in idx_c100]))
    svhn_ev_01 = _up224(torch.stack([svhn_te[int(i)][0] for i in idx_svhn]))
    mn_ev_01 = _up224(torch.stack([mn_te[int(i)][0] for i in idx_mn]))

    id_fit = _norm_imagenet(id_fit_01).to(device)
    id_ev = _norm_imagenet(id_ev_01).to(device)
    id_up_ev = _norm_imagenet(id_up_01).to(device)
    native_splits: list[tuple[str, torch.Tensor]] = [("shuf", _norm_imagenet(shuf_ev_01).to(device))]
    for ds_tag, t_01 in native_ood_01:
        native_splits.append((ds_tag, _norm_imagenet(t_01).to(device)))
    up_splits: list[tuple[str, torch.Tensor]] = [
        ("svhn", _norm_imagenet(svhn_ev_01).to(device)),
        ("c100", _norm_imagenet(c100_ev_01).to(device)),
        ("mn", _norm_imagenet(mn_ev_01).to(device)),
    ]

    gen_n = torch.Generator(device="cpu").manual_seed(123)
    noise_id = torch.randn(id_up_ev.shape, generator=gen_n).to(device)
    noise_sv = torch.randn(up_splits[0][1].shape, generator=gen_n).to(device)

    lejepa_s = load_lejepa_vit_in1k("s16")
    lejepa_b = load_lejepa_vit_in1k("b16")
    dino_s = load_dino_vit_in1k("s16")

    # Build model specs lazily so I-JEPA ViT-H/14 (~2.5 GB) only resides during its own pass.
    specs = [
        ("lejepa_vits16_head64", "LeJEPA ViT-S/16 (64D SIGReg Head)", 64, 64, 1, 25, lambda: FeatureTapModule(lejepa_s, "head")),
        ("lejepa_vits16_cls384", "LeJEPA ViT-S/16 (384D CLS)", 384, 16, 5, 25, lambda: FeatureTapModule(lejepa_s, "cls")),
        ("lejepa_vitb16_head64", "LeJEPA ViT-B/16 (64D SIGReg Head)", 64, 64, 1, 25, lambda: FeatureTapModule(lejepa_b, "head")),
        ("lejepa_vitb16_cls768", "LeJEPA ViT-B/16 (768D CLS)", 768, 16, 5, 25, lambda: FeatureTapModule(lejepa_b, "cls")),
        ("dino_vits16_cls384", "DINO ViT-S/16 (384D CLS)", 384, 16, 5, 25, lambda: FeatureTapModule(dino_s, "cls")),
        ("dinov2_vits14_cls384", "DINOv2 ViT-S/14 (384D CLS)", 384, 16, 5, 25, lambda: load_dinov2_vit("dinov2_vits14")),
        ("ijepa_vith14_patch1280", "I-JEPA ViT-H/14 (1280D Patch)", 1280, 16, 5, 10, lambda: load_ijepa_vit_in1k("facebook/ijepa_vith14_1k")),
        ("ijepa_vith14_vjp64", "I-JEPA ViT-H/14 (1280D Patch, VJP-64)", 1280, 64, 3, 8, lambda: load_ijepa_vit_in1k("facebook/ijepa_vith14_1k")),
    ]

    out = RESULTS_DIR / "foundation_jepa_vits.tsv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    for key_id, label, emb_d, n_probes, n_u_draws, bs_vjp, builder in specs:
        t0 = time.perf_counter()
        mod = builder().to(device).eval()
        u_list = [make_orthonormal_probes(emb_d, n_probes, seed=77 + r_i) for r_i in range(n_u_draws)]
        contrast_m = min(16, emb_d)
        contrast_u = make_orthonormal_probes(emb_d, contrast_m, seed=77)

        with torch.no_grad():
            z_fit = torch.cat([mod(id_fit[i : i + 50]).cpu() for i in range(0, len(id_fit), 50)]).numpy()

        maha_fn = fit_mahalanobis_scorer(z_fit, reg=0.1)
        ssd_fn = fit_ssd_kmeans_mahalanobis_scorer(z_fit, n_clusters=10, reg=0.1, l2_normalize=True, seed=0)
        knn_fn = fit_knn_scorer(z_fit, k=50, l2_normalize=True)

        _, sv_hi = eval_vit_vjp_spectrum(mod, id_ev[:32] * 2.0, num_probes=contrast_m, batch_size=16, probes=contrast_u)
        _, sv_lo = eval_vit_vjp_spectrum(mod, id_ev[:32] * 0.5, num_probes=contrast_m, batch_size=16, probes=contrast_u)
        c_shift = float(np.mean((np.log(sv_hi).sum(1) - np.log(sv_lo).sum(1)) * (emb_d / float(contrast_m))))

        scale = emb_d / float(n_probes)
        id_s_draws, id_t1_draws, id_t4_draws = [], [], []
        z_id = None
        for u_mat in u_list:
            z_cur, sv_cur = eval_vit_vjp_spectrum(mod, id_ev, num_probes=n_probes, batch_size=bs_vjp, probes=u_mat)
            if z_id is None:
                z_id = z_cur
            id_s_draws.append(np.log(sv_cur).sum(1) * scale)
            id_t1_draws.append(np.log(sv_cur[:, 0]))
            id_t4_draws.append(np.log(sv_cur[:, :4]).sum(1))
        assert z_id is not None

        g_id = -0.5 * np.sum(z_id**2, axis=-1)
        mh_id = maha_fn(z_id)
        ssd_id = ssd_fn(z_id)
        kn_id = knn_fn(z_id)

        s_id_mean = np.mean(np.stack(id_s_draws, axis=0), axis=0)
        t1_id_mean = np.mean(np.stack(id_t1_draws, axis=0), axis=0)
        tau, tau_se = bootstrap_spearman_se(id_s_draws[0], g_id, n_boot=500, seed=99)
        cov_z = np.cov(z_id, rowvar=False)

        id_up_s_draws, id_up_t1_draws, id_up_t4_draws = [], [], []
        z_id_up = None
        for u_mat in u_list:
            zu_cur, svu_cur = eval_vit_vjp_spectrum(mod, id_up_ev, num_probes=n_probes, batch_size=bs_vjp, probes=u_mat)
            if z_id_up is None:
                z_id_up = zu_cur
            id_up_s_draws.append(np.log(svu_cur).sum(1) * scale)
            id_up_t1_draws.append(np.log(svu_cur[:, 0]))
            id_up_t4_draws.append(np.log(svu_cur[:, :4]).sum(1))
        assert z_id_up is not None
        g_id_up = -0.5 * np.sum(z_id_up**2, axis=-1)
        mh_id_up = maha_fn(z_id_up)
        ssd_id_up = ssd_fn(z_id_up)
        kn_id_up = knn_fn(z_id_up)

        _, sv_id_ny = eval_vit_vjp_spectrum(mod, id_up_ev + 0.30 * noise_id, num_probes=contrast_m, batch_size=bs_vjp, probes=contrast_u)
        _, sv_sv_ny = eval_vit_vjp_spectrum(mod, up_splits[0][1] + 0.30 * noise_sv, num_probes=contrast_m, batch_size=bs_vjp, probes=contrast_u)
        sc_ny = emb_d / float(contrast_m)
        svhn_ny, svhn_ny_se = bootstrap_auroc_se(np.log(sv_id_ny).sum(1) * sc_ny, np.log(sv_sv_ny).sum(1) * sc_ny, n_boot=500, seed=55)

        r: dict[str, object] = {
            "model_key": key_id,
            "label": label,
            "emb_dim": emb_d,
            "num_probes": n_probes,
            "num_u_draws": n_u_draws,
            "n_eval_native": n_ev,
            "vjp_common_u": True,
            "exact_spectrum": (n_probes == emb_d),
            "rankme": round(rankme(z_id), 2),
            "tr_cov_z": round(float(np.trace(cov_z)), 2),
            "cov_err": round(covariance_error(z_id), 3),
            "tau_audit": round(tau, 4),
            "tau_audit_se": round(tau_se, 4),
            "contrast_shift_2x_vs_05x": round(c_shift, 2),
            "svhn_noisy030_jepa": round(svhn_ny, 4),
            "svhn_noisy030_jepa_se": round(svhn_ny_se, 4),
        }

        all_splits = [(k, x, True) for k, x in native_splits] + [(k, x, False) for k, x in up_splits]
        for bi, (ds_k, x_o, is_native) in enumerate(all_splits):
            o_s_draws, o_t1_draws, o_t4_draws = [], [], []
            z_o = None
            for u_mat in u_list:
                z_oc, sv_oc = eval_vit_vjp_spectrum(mod, x_o, num_probes=n_probes, batch_size=bs_vjp, probes=u_mat)
                if z_o is None:
                    z_o = z_oc
                o_s_draws.append(np.log(sv_oc).sum(1) * scale)
                o_t1_draws.append(np.log(sv_oc[:, 0]))
                o_t4_draws.append(np.log(sv_oc[:, :4]).sum(1))
            assert z_o is not None

            g_o = -0.5 * np.sum(z_o**2, axis=-1)
            mh_o = maha_fn(z_o)
            ssd_o = ssd_fn(z_o)
            kn_o = knn_fn(z_o)

            ref_s_draws = id_s_draws if is_native else id_up_s_draws
            ref_t1_draws = id_t1_draws if is_native else id_up_t1_draws
            ref_t4_draws = id_t4_draws if is_native else id_up_t4_draws
            ref_g = g_id if is_native else g_id_up
            ref_mh = mh_id if is_native else mh_id_up
            ref_ssd = ssd_id if is_native else ssd_id_up
            ref_kn = kn_id if is_native else kn_id_up

            js_per_u, js_se_u, t1_per_u, t1_se_u, t4_per_u, t4_se_u = [], [], [], [], [], []
            for r_i in range(n_u_draws):
                j_e, j_s = bootstrap_auroc_se(ref_s_draws[r_i], o_s_draws[r_i], n_boot=500, seed=100 * bi + r_i)
                t_e, t_s = bootstrap_auroc_se(ref_t1_draws[r_i], o_t1_draws[r_i], n_boot=500, seed=200 * bi + r_i)
                q_e, q_s = bootstrap_auroc_se(ref_t4_draws[r_i], o_t4_draws[r_i], n_boot=500, seed=300 * bi + r_i)
                js_per_u.append(j_e)
                js_se_u.append(j_s)
                t1_per_u.append(t_e)
                t1_se_u.append(t_s)
                t4_per_u.append(q_e)
                t4_se_u.append(q_s)

            js_sd_u = sample_sd(js_per_u)
            t1_sd_u = sample_sd(t1_sd_u_vals := t1_per_u)
            t4_sd_u = sample_sd(t4_per_u)
            u_se_scale = 1.0 / math.sqrt(n_u_draws) if n_u_draws > 1 else 0.0
            js = float(np.mean(js_per_u))
            js_se = math.hypot(float(np.mean(js_se_u)), js_sd_u * u_se_scale)
            t1 = float(np.mean(t1_sd_u_vals))
            t1_se = math.hypot(float(np.mean(t1_se_u)), t1_sd_u * u_se_scale)
            t4 = float(np.mean(t4_per_u))
            t4_se = math.hypot(float(np.mean(t4_se_u)), t4_sd_u * u_se_scale)

            gs, gs_se = bootstrap_auroc_se(ref_g, g_o, n_boot=500, seed=10 * bi + 4)
            mh, mh_se = bootstrap_auroc_se(ref_mh, mh_o, n_boot=500, seed=10 * bi + 5)
            ss, ss_se = bootstrap_auroc_se(ref_ssd, ssd_o, n_boot=500, seed=10 * bi + 6)
            kn, kn_se = bootstrap_auroc_se(ref_kn, kn_o, n_boot=500, seed=10 * bi + 7)

            all_id_scores: dict[str, np.ndarray | list[np.ndarray]] = {
                "jepa": ref_s_draws,
                "top1": ref_t1_draws,
                "gauss": ref_g,
                "maha": ref_mh,
                "ssd10": ref_ssd,
                "knn": ref_kn,
            }
            all_ood_scores: dict[str, np.ndarray | list[np.ndarray]] = {
                "jepa": o_s_draws,
                "top1": o_t1_draws,
                "gauss": g_o,
                "maha": mh_o,
                "ssd10": ssd_o,
                "knn": kn_o,
            }
            bold_maps = _foundation_display_bold_flags(all_id_scores, all_ood_scores, seed=50 * bi + 9)

            r[f"{ds_k}_jepa"] = round(js, 4)
            r[f"{ds_k}_jepa_se"] = round(js_se, 4)
            r[f"{ds_k}_jepa_sd_u"] = round(js_sd_u, 4)
            r[f"{ds_k}_top1"] = round(t1, 4)
            r[f"{ds_k}_top1_se"] = round(t1_se, 4)
            r[f"{ds_k}_top1_sd_u"] = round(t1_sd_u, 4)
            r[f"{ds_k}_top4"] = round(t4, 4)
            r[f"{ds_k}_top4_se"] = round(t4_se, 4)
            r[f"{ds_k}_gauss"] = round(gs, 4)
            r[f"{ds_k}_gauss_se"] = round(gs_se, 4)
            r[f"{ds_k}_maha"] = round(mh, 4)
            r[f"{ds_k}_maha_se"] = round(mh_se, 4)
            r[f"{ds_k}_ssd10"] = round(ss, 4)
            r[f"{ds_k}_ssd10_se"] = round(ss_se, 4)
            r[f"{ds_k}_knn"] = round(kn, 4)
            r[f"{ds_k}_knn_se"] = round(kn_se, 4)
            for layout, bold_map in bold_maps.items():
                r[f"{ds_k}_bold_winners_{layout}"] = ",".join(k for k, v in bold_map.items() if v)

        rows.append(r)
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

        ninco_str = f"NINCO[J={r.get('ninco_jepa', -1):.3f}, SSD={r.get('ninco_ssd10', -1):.3f}]" if "ninco_jepa" in r else ""
        dtd_str = f"DTD[J={r.get('dtd_jepa', -1):.3f}, SSD={r.get('dtd_ssd10', -1):.3f}]" if "dtd_jepa" in r else ""
        print(
            f"  {key_id:24s} | RM={r['rankme']:6.1f}/{emb_d:<4d} | "
            f"Shuf[J={r['shuf_jepa']:.3f}±{r['shuf_jepa_se']:.3f}(uSD={r['shuf_jepa_sd_u']:.3f}), SSD={r['shuf_ssd10']:.3f}] "
            f"{ninco_str} {dtd_str} ({time.perf_counter()-t0:.1f}s)"
        )
        mod.cpu()
        del mod
        if device.type == "cuda":
            torch.cuda.empty_cache()


def run_foundation_cls_exact384() -> None:
    """Compare exact 384-probe SVD against 16-probe VJP on stratified n=100 224x224 384D ViT CLS splits."""
    device = get_device()
    print(f"\n=== [Ext-4/4] Exact 384-Probe SVD vs 16-Probe VJP on 384D ViTs (n=100, {device}) ===")
    img_tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    dl_inet = not (DATA_DIR / "imagenette2-320").exists()
    inet_val = datasets.Imagenette(root=str(DATA_DIR), split="val", size="320px", download=dl_inet, transform=img_tfm)
    val_targets = [sample[1] for sample in inet_val._samples]

    n_ev = 100
    id_idx = stratified_indices(val_targets, n_ev, seed=2027)
    id_ev_01 = torch.stack([inet_val[int(i)][0] for i in id_idx])
    shuf_ev_01 = make_patch_shuffled(id_ev_01, grid=4, seed=777)
    native_ood_01 = {
        key: value
        for key, value in _load_native_224_ood(img_tfm, n_ev=n_ev)
        if key in {"ninco", "dtd"}
    }
    missing_native = {"ninco", "dtd"}.difference(native_ood_01)
    if missing_native:
        raise RuntimeError(f"Exact-384 native-OOD control requires splits: {sorted(missing_native)}")

    raw_tfm = transforms.ToTensor()
    c100_te = datasets.CIFAR100(root=str(DATA_DIR), train=False, download=True, transform=raw_tfm)
    svhn_te = datasets.SVHN(root=str(DATA_DIR), split="test", download=True, transform=raw_tfm)
    mn_te = datasets.MNIST(root=str(DATA_DIR), train=False, download=True, transform=raw_tfm)

    def _up224(t: torch.Tensor) -> torch.Tensor:
        if t.shape[1] == 1:
            t = t.repeat(1, 3, 1, 1)
        return F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)

    c100_ev_01 = _up224(torch.stack([c100_te[int(i)][0] for i in stratified_indices(c100_te.targets, n_ev, seed=2027)]))
    svhn_ev_01 = _up224(torch.stack([svhn_te[int(i)][0] for i in stratified_indices(svhn_te.labels, n_ev, seed=2027)]))
    mn_ev_01 = _up224(torch.stack([mn_te[int(i)][0] for i in stratified_indices(mn_te.targets.numpy(), n_ev, seed=2027)]))

    id_ev = _norm_imagenet(id_ev_01).to(device)
    splits = [
        ("shuf", _norm_imagenet(shuf_ev_01).to(device)),
        ("ninco", _norm_imagenet(native_ood_01["ninco"]).to(device)),
        ("dtd", _norm_imagenet(native_ood_01["dtd"]).to(device)),
        ("svhn", _norm_imagenet(svhn_ev_01).to(device)),
        ("c100", _norm_imagenet(c100_ev_01).to(device)),
        ("mn", _norm_imagenet(mn_ev_01).to(device)),
    ]

    specs = [
        ("lejepa_vits16_cls384", "LeJEPA ViT-S/16 (384D CLS)", lambda: FeatureTapModule(load_lejepa_vit_in1k("s16"), "cls")),
        ("dino_vits16_cls384", "DINO ViT-S/16 (384D CLS)", lambda: FeatureTapModule(load_dino_vit_in1k("s16"), "cls")),
        ("dinov2_vits14_cls384", "DINOv2 ViT-S/14 (384D CLS)", lambda: load_dinov2_vit("dinov2_vits14")),
    ]

    emb_d = 384
    u_full = make_orthonormal_probes(emb_d, emb_d, seed=77)
    u_16 = u_full[:, :16]
    out = RESULTS_DIR / "foundation_cls_exact384.tsv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if out.exists():
        with out.open(newline="") as handle:
            prior_by_key = {row["model_key"]: row for row in csv.DictReader(handle, delimiter="\t")}
    else:
        prior_by_key = {}
    rows: list[dict[str, object]] = []

    for key_id, label, builder in specs:
        prior = prior_by_key.get(key_id, {})
        required_metrics = [f"{split}_{metric}" for split, _ in splits for metric in ("exact384", "vjp16")]
        if prior and all(metric in prior for metric in required_metrics):
            rows.append(dict(prior))
            print(f"  {key_id:24s} | reusing complete Exact-384 ledger row")
            continue
        t0 = time.perf_counter()
        mod = builder().to(device).eval()
        _, sv_id_ex = eval_vit_vjp_spectrum(mod, id_ev, num_probes=emb_d, batch_size=5, probes=u_full)
        _, sv_id_16 = eval_vit_vjp_spectrum(mod, id_ev, num_probes=16, batch_size=25, probes=u_16)

        s_id_ex = np.log(sv_id_ex).sum(1)
        t1_id_ex = np.log(sv_id_ex[:, 0])
        s_id_16 = np.log(sv_id_16).sum(1) * (emb_d / 16.0)
        t1_id_16 = np.log(sv_id_16[:, 0])

        sp_id, sp_id_se = bootstrap_spearman_se(s_id_ex, s_id_16, seed=91)
        r: dict[str, object] = dict(prior)
        r.update({
            "model_key": key_id,
            "label": label,
            "emb_dim": emb_d,
            "n_eval": n_ev,
            "vjp_common_u": True,
            "id_exact_mean": round(float(s_id_ex.mean()), 2),
            "id_vjp16_mean": round(float(s_id_16.mean()), 2),
            "jensen_bias_id_nats": round(float((s_id_16 - s_id_ex).mean()), 2),
            "spearman_exact_vs_vjp16_id": round(sp_id, 4),
            "spearman_exact_vs_vjp16_id_se": round(sp_id_se, 4),
        })

        for bi, (ds_k, x_o) in enumerate(splits):
            if f"{ds_k}_exact384" in r and f"{ds_k}_vjp16" in r:
                continue
            _, sv_o_ex = eval_vit_vjp_spectrum(mod, x_o, num_probes=emb_d, batch_size=5, probes=u_full)
            _, sv_o_16 = eval_vit_vjp_spectrum(mod, x_o, num_probes=16, batch_size=25, probes=u_16)

            s_o_ex = np.log(sv_o_ex).sum(1)
            t1_o_ex = np.log(sv_o_ex[:, 0])
            s_o_16 = np.log(sv_o_16).sum(1) * (emb_d / 16.0)
            t1_o_16 = np.log(sv_o_16[:, 0])

            ex_au, ex_se = bootstrap_auroc_se(s_id_ex, s_o_ex, seed=10 * bi + 1)
            et1_au, et1_se = bootstrap_auroc_se(t1_id_ex, t1_o_ex, seed=10 * bi + 2)
            v16_au, v16_se = bootstrap_auroc_se(s_id_16, s_o_16, seed=10 * bi + 3)
            st1_au, st1_se = bootstrap_auroc_se(t1_id_16, t1_o_16, seed=10 * bi + 4)

            r[f"{ds_k}_exact384"] = round(ex_au, 4)
            r[f"{ds_k}_exact384_se"] = round(ex_se, 4)
            r[f"{ds_k}_exact_top1"] = round(et1_au, 4)
            r[f"{ds_k}_exact_top1_se"] = round(et1_se, 4)
            r[f"{ds_k}_vjp16"] = round(v16_au, 4)
            r[f"{ds_k}_vjp16_se"] = round(v16_se, 4)
            r[f"{ds_k}_sk_top1"] = round(st1_au, 4)
            r[f"{ds_k}_sk_top1_se"] = round(st1_se, 4)

        rows.append(r)
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

        print(
            f"  {key_id:24s} | bias=+{r['jensen_bias_id_nats']:6.1f} nats | "
            f"Shuf[ex={float(r['shuf_exact384']):.3f}, v16={float(r['shuf_vjp16']):.3f}] | "
            f"SVHN[ex={float(r['svhn_exact384']):.3f}, v16={float(r['svhn_vjp16']):.3f}] | "
            f"MN[ex={float(r['mn_exact384']):.3f}, v16={float(r['mn_vjp16']):.3f}] ({time.perf_counter()-t0:.1f}s)"
        )
        mod.cpu()
        del mod
        if device.type == "cuda":
            torch.cuda.empty_cache()


def run_cifar10_vit_clean(device: torch.device) -> None:
    """Train 400-epoch 3-seed CIFARViTTiny (bs=512, V=4, lam_ref=0.01, bf16, M=33, scaled clip/eps) to converged accuracy."""
    print("\n=== [Ext-5/6] Converged 400-Epoch CIFAR-10 ViT-Tiny/4 Control (3 seeds, V=4, bs=512, lam_eff=0.838, bf16, M=33) ===")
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
    fit_idx = stratified_indices(np.asarray(c10_tr.targets)[tr_mask], 2000, seed=2028)
    x_fit = x_tr[torch.from_numpy(fit_idx).to(device)]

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

    def _au(a: np.ndarray, b: np.ndarray) -> float:
        return float(roc_auc_score(y_bin, np.concatenate([a, b])))

    bsz = 512
    num_views = 4
    epochs = 400
    steps_per_ep = len(x_tr) // bsz
    steps = epochs * steps_per_ep
    warmup = 15 * steps_per_ep
    lam_ref = 0.01
    c_scale = (1.0 - lam_ref) + bsz * lam_ref
    lam_eff = (bsz * lam_ref) / c_scale
    seeds = [42, 43, 44]

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    use_bf16 = device.type == "cuda"

    t0 = time.perf_counter()
    lp_h_l, lp_z_l, knn20_l, rm_l, ce_l, tr_l, tau_l, csh_l = [], [], [], [], [], [], [], []
    mets: dict[str, list[float]] = {
        f"{ds_k}_{sc_k}": []
        for ds_k in ("svhn", "c100", "mn", "shuf")
        for sc_k in (
            "z_f32",
            "z_top1",
            "z_gauss",
            "z_maha",
            "z_ssd10",
            "z_knn",
            "h_vjp16",
            "h_top1",
            "h_gauss",
            "h_maha",
            "h_ssd10",
            "h_knn",
        )
    }

    u32 = make_orthonormal_probes(32, 32, seed=77)
    sub_128 = id_ev[:128]
    sub_128_mu = sub_128.mean(dim=(-2, -1), keepdim=True)
    ctr_hi = sub_128_mu + 1.25 * (sub_128 - sub_128_mu)
    ctr_lo = sub_128_mu + 0.80 * (sub_128 - sub_128_mu)

    for sd in seeds:
        ts = time.perf_counter()
        torch.manual_seed(sd)
        net = CIFARViTTiny(embed_dim=192, depth=6, num_heads=6, patch_size=4, img_size=32, proj_hidden=512, emb_dim=32).to(device)
        fwd_net: nn.Module = torch.compile(net) if device.type == "cuda" else net  # type: ignore[assignment]
        decay, nodecay = [], []
        for name, param in net.named_parameters():
            if param.ndim >= 2 and "pos_embed" not in name and "cls_token" not in name and "head" not in name:
                decay.append(param)
            else:
                nodecay.append(param)
        opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": 0.05}, {"params": nodecay, "weight_decay": 0.0}],
            lr=2.5e-3,
            betas=(0.9, 0.95),
            eps=1e-10 * c_scale,
            fused=(device.type == "cuda"),
        )

        net.train()
        for st in range(steps):
            lr_now = cosine_warmup_lr(st, steps, warmup, 2.5e-3, min_lr=1e-5)
            opt.param_groups[0]["lr"] = lr_now
            opt.param_groups[1]["lr"] = lr_now
            ix = torch.randint(0, len(x_tr), (bsz,), device=device)
            views = ssl_rgb_ablation_views(
                x_tr[ix], use_crop=True, use_color=True, num_views=num_views, noise_std=0.02, min_crop_scale=0.25
            )
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                zv = fwd_net(views).float().reshape(num_views, bsz, 32)
            loss, _ = lejepa_loss(
                zv, lam=lam_ref, num_slices=256, num_knots=33, pred_reduce="mean", scale_by_batch=True, return_stats=False
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0 * c_scale)
            opt.step()

        fused = net.fused_eval_copy().to(device)
        with torch.no_grad():
            htr = torch.cat([fused.encode_features(x_all_tr[i : i + 1024]) for i in range(0, len(x_all_tr), 1024)])
            hte = torch.cat([fused.encode_features(x_te_all[i : i + 1024]) for i in range(0, len(x_te_all), 1024)])
            ztr = torch.cat([fused(x_all_tr[i : i + 1024]) for i in range(0, len(x_all_tr), 1024)])
            zte = torch.cat([fused(x_te_all[i : i + 1024]) for i in range(0, len(x_te_all), 1024)])
            h_fit = fused.encode_features(x_fit).cpu().numpy()
            z_fit = fused(x_fit).cpu().numpy()

        lp_h_l.append(fit_normed_linear_probe(htr, y_all_tr, hte, y_te_all) * 100.0)
        lp_z_l.append(fit_normed_linear_probe(ztr, y_all_tr, zte, y_te_all) * 100.0)
        knn20_l.append(knn20_accuracy(htr, y_all_tr, hte, y_te_all) * 100.0)

        maha_z = fit_mahalanobis_scorer(z_fit, reg=0.1)
        ssd_z = fit_ssd_kmeans_mahalanobis_scorer(z_fit, n_clusters=10, reg=0.1, l2_normalize=True, seed=sd)
        knn_z = fit_knn_scorer(z_fit, k=50, l2_normalize=True)
        maha_h = fit_mahalanobis_scorer(h_fit, reg=0.1)
        ssd_h = fit_ssd_kmeans_mahalanobis_scorer(h_fit, n_clusters=10, reg=0.1, l2_normalize=True, seed=sd)
        knn_h = fit_knn_scorer(h_fit, k=50, l2_normalize=True)

        _, sv_hi = eval_vit_vjp_spectrum(fused, ctr_hi, num_probes=32, batch_size=64, probes=u32)
        _, sv_lo = eval_vit_vjp_spectrum(fused, ctr_lo, num_probes=32, batch_size=64, probes=u32)
        csh_l.append(float(np.mean(np.log(sv_hi).sum(1) - np.log(sv_lo).sum(1))))

        z_id, sv_z_id = eval_vit_vjp_spectrum(fused, id_ev, num_probes=32, batch_size=100, probes=u32)
        lz_id = np.log(sv_z_id)
        gz_id = -0.5 * np.sum(z_id**2, axis=-1)
        rm_l.append(rankme(z_id))
        ce_l.append(covariance_error(z_id))
        tr_l.append(float(np.trace(np.cov(z_id, rowvar=False))))
        tau_l.append(float(spearmanr(lz_id.sum(1), gz_id).statistic))

        h_mod = BackboneFeatureModule(fused, 192)
        vjp_h_u = make_orthonormal_probes(192, 16, seed=sd)
        h_id, sv_h_id = eval_vit_vjp_spectrum(h_mod, id_ev, num_probes=16, batch_size=100, probes=vjp_h_u)
        vh_id = np.log(sv_h_id).sum(1) * (192.0 / 16.0)
        th1_id = np.log(sv_h_id[:, 0])
        gh_id = -0.5 * np.sum(h_id**2, axis=-1)

        for ds_k, x_o in [("svhn", svhn_ev), ("c100", c100_ev), ("mn", mn_ev), ("shuf", shuf_ev)]:
            z_o, sv_z_o = eval_vit_vjp_spectrum(fused, x_o, num_probes=32, batch_size=100, probes=u32)
            lz_o = np.log(sv_z_o)
            gz_o = -0.5 * np.sum(z_o**2, axis=-1)

            h_o, sv_h_o = eval_vit_vjp_spectrum(h_mod, x_o, num_probes=16, batch_size=100, probes=vjp_h_u)
            vh_o = np.log(sv_h_o).sum(1) * (192.0 / 16.0)
            th1_o = np.log(sv_h_o[:, 0])
            gh_o = -0.5 * np.sum(h_o**2, axis=-1)

            mets[f"{ds_k}_z_f32"].append(_au(lz_id.sum(1), lz_o.sum(1)))
            mets[f"{ds_k}_z_top1"].append(_au(lz_id[:, 0], lz_o[:, 0]))
            mets[f"{ds_k}_z_gauss"].append(_au(gz_id, gz_o))
            mets[f"{ds_k}_z_maha"].append(_au(maha_z(z_id), maha_z(z_o)))
            mets[f"{ds_k}_z_ssd10"].append(_au(ssd_z(z_id), ssd_z(z_o)))
            mets[f"{ds_k}_z_knn"].append(_au(knn_z(z_id), knn_z(z_o)))

            mets[f"{ds_k}_h_vjp16"].append(_au(vh_id, vh_o))
            mets[f"{ds_k}_h_top1"].append(_au(th1_id, th1_o))
            mets[f"{ds_k}_h_gauss"].append(_au(gh_id, gh_o))
            mets[f"{ds_k}_h_maha"].append(_au(maha_h(h_id), maha_h(h_o)))
            mets[f"{ds_k}_h_ssd10"].append(_au(ssd_h(h_id), ssd_h(h_o)))
            mets[f"{ds_k}_h_knn"].append(_au(knn_h(h_id), knn_h(h_o)))

        print(
            f"  seed={sd} ({(time.perf_counter()-ts)/60:.1f}m) | RM={rm_l[-1]:.2f}/32 CE={ce_l[-1]:.3f} LP_h={lp_h_l[-1]:.1f}% LP_z={lp_z_l[-1]:.1f}% | "
            f"Shuf[z_f32={mets['shuf_z_f32'][-1]:.3f}, z_ssd={mets['shuf_z_ssd10'][-1]:.3f}, h_ssd={mets['shuf_h_ssd10'][-1]:.3f}] | "
            f"SVHN[z_f32={mets['svhn_z_f32'][-1]:.3f}, z_ssd={mets['svhn_z_ssd10'][-1]:.3f}, h_ssd={mets['svhn_h_ssd10'][-1]:.3f}]"
        )

    r: dict[str, object] = {
        "setting": "vit_tiny4_crop_color_0.84",
        "arch": "CIFARViTTiny_P4_L6_D192",
        "vjp_common_u": True,
        "lam_ref": lam_ref,
        "lam_eff": round(lam_eff, 4),
        "epochs": epochs,
        "num_views": num_views,
        "bsz": bsz,
        "lp_h192": round(float(np.mean(lp_h_l)), 2),
        "lp_h192_sd": round(sample_sd(lp_h_l), 2),
        "lp_z32": round(float(np.mean(lp_z_l)), 2),
        "lp_z32_sd": round(sample_sd(lp_z_l), 2),
        "knn20_h192": round(float(np.mean(knn20_l)), 2),
        "rankme": round(float(np.mean(rm_l)), 2),
        "rankme_sd": round(sample_sd(rm_l), 2),
        "cov_err": round(float(np.mean(ce_l)), 3),
        "cov_err_sd": round(sample_sd(ce_l), 3),
        "tr_cov_z": round(float(np.mean(tr_l)), 2),
        "tau_audit": round(float(np.mean(tau_l)), 4),
        "tau_audit_sd": round(sample_sd(tau_l), 4),
        "centered_shift_125_vs_080": round(float(np.mean(csh_l)), 2),
    }
    for k_m, vals in mets.items():
        r[k_m] = round(float(np.mean(vals)), 4)
        r[f"{k_m}_sd"] = round(sample_sd(vals), 4)

    out = RESULTS_DIR / "cifar10_vit.tsv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(r.keys()), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerow(r)
    print(f"  Saved {out} in {(time.perf_counter()-t0)/60:.1f}m")


def run_foundation_grid7_control() -> None:
    """Compare seam-straddling grid=4 (56x56) vs token-aligned grid=7 (32x32) PatchShuf on P=16 ViTs."""
    device = get_device()
    print(f"\n=== [Ext-6/6] Token-Aligned grid=7 (32x32 = (2x16)^2) PatchShuf Control on P=16 ViTs ({device}) ===")
    img_tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    dl_inet = not (DATA_DIR / "imagenette2-320").exists()
    inet_tr = datasets.Imagenette(root=str(DATA_DIR), split="train", size="320px", download=dl_inet, transform=img_tfm)
    inet_val = datasets.Imagenette(root=str(DATA_DIR), split="val", size="320px", download=False, transform=img_tfm)

    fit_idx = stratified_indices([s[1] for s in inet_tr._samples], 1000, seed=2027)
    id_idx = stratified_indices([s[1] for s in inet_val._samples], 500, seed=2027)

    id_fit = _norm_imagenet(torch.stack([inet_tr[int(i)][0] for i in fit_idx])).to(device)
    id_ev_01 = torch.stack([inet_val[int(i)][0] for i in id_idx])
    id_ev = _norm_imagenet(id_ev_01).to(device)
    shuf_g4 = _norm_imagenet(make_patch_shuffled(id_ev_01, grid=4, seed=777)).to(device)
    shuf_g7 = _norm_imagenet(make_patch_shuffled(id_ev_01, grid=7, seed=777)).to(device)

    lejepa_s = load_lejepa_vit_in1k("s16")
    lejepa_b = load_lejepa_vit_in1k("b16")
    dino_s = load_dino_vit_in1k("s16")

    specs = [
        ("lejepa_vits16_head64", 64, 64, 1, 25, lambda: FeatureTapModule(lejepa_s, "head")),
        ("lejepa_vits16_cls384", 384, 16, 5, 25, lambda: FeatureTapModule(lejepa_s, "cls")),
        ("lejepa_vitb16_head64", 64, 64, 1, 25, lambda: FeatureTapModule(lejepa_b, "head")),
        ("lejepa_vitb16_cls768", 768, 16, 5, 25, lambda: FeatureTapModule(lejepa_b, "cls")),
        ("dino_vits16_cls384", 384, 16, 5, 25, lambda: FeatureTapModule(dino_s, "cls")),
    ]

    rows: list[dict[str, object]] = []
    out = RESULTS_DIR / "foundation_grid7.tsv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for key_id, emb_d, n_probes, n_u_draws, bs_vjp, builder in specs:
        t0 = time.perf_counter()
        mod = builder().to(device).eval()
        u_list = [make_orthonormal_probes(emb_d, n_probes, seed=77 + r_i) for r_i in range(n_u_draws)]
        scale = emb_d / float(n_probes)

        with torch.no_grad():
            z_fit = torch.cat([mod(id_fit[i : i + 50]).cpu() for i in range(0, len(id_fit), 50)]).numpy()
        maha_fn = fit_mahalanobis_scorer(z_fit, reg=0.1)
        ssd_fn = fit_ssd_kmeans_mahalanobis_scorer(z_fit, n_clusters=10, reg=0.1, l2_normalize=True, seed=0)
        knn_fn = fit_knn_scorer(z_fit, k=50, l2_normalize=True)

        id_s_draws, id_t1_draws = [], []
        z_id = None
        for u_mat in u_list:
            z_c, sv_c = eval_vit_vjp_spectrum(mod, id_ev, num_probes=n_probes, batch_size=bs_vjp, probes=u_mat)
            if z_id is None:
                z_id = z_c
            id_s_draws.append(np.log(sv_c).sum(1) * scale)
            id_t1_draws.append(np.log(sv_c[:, 0]))
        assert z_id is not None
        g_id = -0.5 * np.sum(z_id**2, axis=-1)
        mh_id = maha_fn(z_id)
        ss_id = ssd_fn(z_id)
        kn_id = knn_fn(z_id)

        r: dict[str, object] = {"model_key": key_id, "emb_dim": emb_d, "num_probes": n_probes, "num_u_draws": n_u_draws, "n_eval": 500}
        for gtag, x_o in [("g4", shuf_g4), ("g7", shuf_g7)]:
            o_s_draws, o_t1_draws = [], []
            z_o = None
            for u_mat in u_list:
                z_oc, sv_oc = eval_vit_vjp_spectrum(mod, x_o, num_probes=n_probes, batch_size=bs_vjp, probes=u_mat)
                if z_o is None:
                    z_o = z_oc
                o_s_draws.append(np.log(sv_oc).sum(1) * scale)
                o_t1_draws.append(np.log(sv_oc[:, 0]))
            assert z_o is not None
            g_o = -0.5 * np.sum(z_o**2, axis=-1)
            mh_o = maha_fn(z_o)
            ss_o = ssd_fn(z_o)
            kn_o = knn_fn(z_o)

            js_u, js_se_u, t1_u, t1_se_u = [], [], [], []
            for r_i in range(n_u_draws):
                # Reproduce the main-ledger G4 bootstrap exactly; only G7 needs fresh draws.
                j_seed = r_i if gtag == "g4" else 1000 + r_i
                t1_seed = r_i if gtag == "g4" else 2000 + r_i
                j_e, j_s = bootstrap_auroc_se(id_s_draws[r_i], o_s_draws[r_i], n_boot=500, seed=j_seed)
                t_e, t_s = bootstrap_auroc_se(id_t1_draws[r_i], o_t1_draws[r_i], n_boot=500, seed=t1_seed)
                js_u.append(j_e)
                js_se_u.append(j_s)
                t1_u.append(t_e)
                t1_se_u.append(t_s)
            u_se_scale = 1.0 / math.sqrt(n_u_draws) if n_u_draws > 1 else 0.0
            js = float(np.mean(js_u))
            js_se = math.hypot(float(np.mean(js_se_u)), sample_sd(js_u) * u_se_scale)
            t1 = float(np.mean(t1_u))
            t1_se = math.hypot(float(np.mean(t1_se_u)), sample_sd(t1_u) * u_se_scale)
            gs, gs_se = bootstrap_auroc_se(g_id, g_o, n_boot=500, seed=4)
            mh, mh_se = bootstrap_auroc_se(mh_id, mh_o, n_boot=500, seed=5)
            ss, ss_se = bootstrap_auroc_se(ss_id, ss_o, n_boot=500, seed=6)
            kn, kn_se = bootstrap_auroc_se(kn_id, kn_o, n_boot=500, seed=7)

            r[f"shuf_{gtag}_jepa"] = round(js, 4)
            r[f"shuf_{gtag}_jepa_se"] = round(js_se, 4)
            r[f"shuf_{gtag}_top1"] = round(t1, 4)
            r[f"shuf_{gtag}_top1_se"] = round(t1_se, 4)
            r[f"shuf_{gtag}_gauss"] = round(gs, 4)
            r[f"shuf_{gtag}_gauss_se"] = round(gs_se, 4)
            r[f"shuf_{gtag}_maha"] = round(mh, 4)
            r[f"shuf_{gtag}_maha_se"] = round(mh_se, 4)
            r[f"shuf_{gtag}_ssd10"] = round(ss, 4)
            r[f"shuf_{gtag}_ssd10_se"] = round(ss_se, 4)
            r[f"shuf_{gtag}_knn"] = round(kn, 4)
            r[f"shuf_{gtag}_knn_se"] = round(kn_se, 4)

        rows.append(r)
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(
            f"  {key_id:24s} | g4[J={r['shuf_g4_jepa']:.3f}, M={r['shuf_g4_maha']:.3f}] "
            f"| g7[J={r['shuf_g7_jepa']:.3f}, T1={r['shuf_g7_top1']:.3f}, 0R={r['shuf_g7_gauss']:.3f}, M={r['shuf_g7_maha']:.3f}, K={r['shuf_g7_knn']:.3f}] "
            f"({time.perf_counter()-t0:.1f}s)"
        )
        mod.cpu()
        del mod
        if device.type == "cuda":
            torch.cuda.empty_cache()


def run_ijepa_exact1280(n_ev: int = 50) -> None:
    """Compare exact 1280-probe SVD against VJP-16 and VJP-64 on stratified 224x224 I-JEPA-H/14 splits."""
    device = get_device()
    print(f"\n=== [Ext-Exact1280] Exact 1280-Probe SVD vs VJP-16/64 on I-JEPA-H/14 (n={n_ev}, {device}) ===")
    img_tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    dl_inet = not (DATA_DIR / "imagenette2-320").exists()
    inet_val = datasets.Imagenette(root=str(DATA_DIR), split="val", size="320px", download=dl_inet, transform=img_tfm)
    val_targets = [sample[1] for sample in inet_val._samples]

    id_idx = stratified_indices(val_targets, n_ev, seed=2027)
    id_ev_01 = torch.stack([inet_val[int(i)][0] for i in id_idx])
    shuf_ev_01 = make_patch_shuffled(id_ev_01, grid=4, seed=777)
    native_ood_01 = {
        key: value
        for key, value in _load_native_224_ood(img_tfm, n_ev=n_ev)
        if key in {"ninco", "dtd"}
    }
    id_ev = _norm_imagenet(id_ev_01).to(device)
    splits = [
        ("shuf", _norm_imagenet(shuf_ev_01).to(device)),
        ("ninco", _norm_imagenet(native_ood_01["ninco"]).to(device)),
        ("dtd", _norm_imagenet(native_ood_01["dtd"]).to(device)),
    ]

    emb_d = 1280
    u_full = make_orthonormal_probes(emb_d, emb_d, seed=77)
    u_16 = u_full[:, :16]
    u_64 = u_full[:, :64]
    t0 = time.perf_counter()
    mod = load_ijepa_vit_in1k("facebook/ijepa_vith14_1k").to(device).eval()

    _, sv_id_ex = eval_vit_vjp_spectrum(mod, id_ev, num_probes=emb_d, batch_size=5, probes=u_full)
    _, sv_id_16 = eval_vit_vjp_spectrum(mod, id_ev, num_probes=16, batch_size=10, probes=u_16)
    _, sv_id_64 = eval_vit_vjp_spectrum(mod, id_ev, num_probes=64, batch_size=8, probes=u_64)

    s_id_ex = np.log(sv_id_ex).sum(1)
    t1_id_ex = np.log(sv_id_ex[:, 0])
    s_id_16 = np.log(sv_id_16).sum(1) * (emb_d / 16.0)
    s_id_64 = np.log(sv_id_64).sum(1) * (emb_d / 64.0)
    sp16, sp16_se = bootstrap_spearman_se(s_id_ex, s_id_16, seed=91)
    sp64, sp64_se = bootstrap_spearman_se(s_id_ex, s_id_64, seed=92)

    row: dict[str, object] = {
        "model_key": "ijepa_vith14_patch1280",
        "label": "I-JEPA ViT-H/14 (1280D Patch)",
        "emb_dim": emb_d,
        "n_eval": n_ev,
        "id_exact_mean": round(float(s_id_ex.mean()), 2),
        "id_vjp16_mean": round(float(s_id_16.mean()), 2),
        "id_vjp64_mean": round(float(s_id_64.mean()), 2),
        "jensen_bias_vjp16_nats": round(float((s_id_16 - s_id_ex).mean()), 2),
        "jensen_bias_vjp64_nats": round(float((s_id_64 - s_id_ex).mean()), 2),
        "spearman_exact_vs_vjp16_id": round(sp16, 4),
        "spearman_exact_vs_vjp16_id_se": round(sp16_se, 4),
        "spearman_exact_vs_vjp64_id": round(sp64, 4),
        "spearman_exact_vs_vjp64_id_se": round(sp64_se, 4),
    }

    for bi, (ds_k, x_o) in enumerate(splits):
        _, sv_o_ex = eval_vit_vjp_spectrum(mod, x_o, num_probes=emb_d, batch_size=5, probes=u_full)
        _, sv_o_16 = eval_vit_vjp_spectrum(mod, x_o, num_probes=16, batch_size=10, probes=u_16)
        _, sv_o_64 = eval_vit_vjp_spectrum(mod, x_o, num_probes=64, batch_size=8, probes=u_64)
        s_o_ex = np.log(sv_o_ex).sum(1)
        t1_o_ex = np.log(sv_o_ex[:, 0])
        s_o_16 = np.log(sv_o_16).sum(1) * (emb_d / 16.0)
        s_o_64 = np.log(sv_o_64).sum(1) * (emb_d / 64.0)

        ex_au, ex_se = bootstrap_auroc_se(s_id_ex, s_o_ex, n_boot=1000, seed=10 * bi + 1)
        et1_au, et1_se = bootstrap_auroc_se(t1_id_ex, t1_o_ex, n_boot=1000, seed=10 * bi + 2)
        v16_au, v16_se = bootstrap_auroc_se(s_id_16, s_o_16, n_boot=1000, seed=10 * bi + 3)
        v64_au, v64_se = bootstrap_auroc_se(s_id_64, s_o_64, n_boot=1000, seed=10 * bi + 4)

        row[f"{ds_k}_exact1280"] = round(ex_au, 4)
        row[f"{ds_k}_exact1280_se"] = round(ex_se, 4)
        row[f"{ds_k}_exact_top1"] = round(et1_au, 4)
        row[f"{ds_k}_exact_top1_se"] = round(et1_se, 4)
        row[f"{ds_k}_vjp16"] = round(v16_au, 4)
        row[f"{ds_k}_vjp16_se"] = round(v16_se, 4)
        row[f"{ds_k}_vjp64"] = round(v64_au, 4)
        row[f"{ds_k}_vjp64_se"] = round(v64_se, 4)

    out = RESULTS_DIR / "ijepa_exact1280.tsv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerow(row)
    print(
        f"  ijepa_vith14_patch1280 | bias16=+{row['jensen_bias_vjp16_nats']} bias64=+{row['jensen_bias_vjp64_nats']} | "
        f"Shuf[ex={row['shuf_exact1280']:.3f}, v64={row['shuf_vjp64']:.3f}, v16={row['shuf_vjp16']:.3f}] | "
        f"NINCO[ex={row['ninco_exact1280']:.3f}, v64={row['ninco_vjp64']:.3f}, v16={row['ninco_vjp16']:.3f}] | "
        f"DTD[ex={row['dtd_exact1280']:.3f}, v64={row['dtd_vjp64']:.3f}, v16={row['dtd_vjp16']:.3f}] ({time.perf_counter()-t0:.1f}s)"
    )
    del mod
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--part",
        choices=[
            "all",
            "fmnist_layers",
            "cifar10_200",
            "cifar10_vit",
            "foundation_vits",
            "foundation_grid7",
            "exact_cls384",
            "exact_ijepa1280",
        ],
        default="all",
    )
    parser.add_argument("--ijepa-n-eval", type=int, default=50)
    args = parser.parse_args()
    device = get_device()
    t0 = time.perf_counter()
    if args.part in ("all", "fmnist_layers"):
        run_fmnist_same_layer(device)
    if args.part in ("all", "cifar10_200"):
        run_cifar10_200ep(device)
    if args.part in ("all", "cifar10_vit"):
        run_cifar10_vit_clean(device)
    if args.part in ("all", "foundation_vits"):
        run_foundation_jepa_vits()
    if args.part in ("all", "foundation_grid7"):
        run_foundation_grid7_control()
    if args.part in ("all", "exact_cls384"):
        run_foundation_cls_exact384()
    if args.part in ("all", "exact_ijepa1280"):
        run_ijepa_exact1280(n_ev=args.ijepa_n_eval)
    print(f"\nExtended vision suite ({args.part}) finished in {(time.perf_counter() - t0)/60:.1f}m")


if __name__ == "__main__":
    main()
