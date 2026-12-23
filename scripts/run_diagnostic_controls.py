#!/usr/bin/env python3
"""Targeted empirical controls: full-val Wishart diagnostics, blur match, view-averaging, and spectra."""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from jepa_score.jacobian import eval_vit_vjp_spectrum, exact_sv_and_z, make_orthonormal_probes
from jepa_score.metrics import (
    bootstrap_auroc_se,
    covariance_error,
    make_patch_shuffled,
    rankme,
    sample_sd,
    stratified_indices,
)
from jepa_score.models import SmoothCIFARResNet, SmoothConvEncoder
from run_extended_vision import _load_native_224_ood, _norm_imagenet
from run_feature_space_controls import build_model
from run_vision import ssl_gray_views, ssl_rgb_views, train_gray_lejepa, train_rgb_lejepa

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def recompute_foundation_u_se() -> None:
    """Update multi-probe SE columns in foundation_jepa_vits.tsv to use SD_U / sqrt(R)."""
    path = RESULTS_DIR / "foundation_jepa_vits.tsv"
    with path.open("r", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    splits = ("shuf", "ninco", "dtd", "inat", "svhn", "c100", "mn")
    metrics = ("jepa", "top1")
    for row in rows:
        n_draws = int(row["num_u_draws"])
        if n_draws <= 1:
            continue
        for sp in splits:
            for met in metrics:
                se_key = f"{sp}_{met}_se"
                sd_key = f"{sp}_{met}_sd_u"
                if se_key in row and sd_key in row:
                    old_se = float(row[se_key])
                    sd_u = float(row[sd_key])
                    boot_sq = max(0.0, old_se**2 - sd_u**2)
                    new_se = math.hypot(math.sqrt(boot_sq), sd_u / math.sqrt(n_draws))
                    row[se_key] = f"{round(new_se, 4)}"
    write_tsv(path, rows)  # type: ignore[arg-type]
    print(f"Updated probe-mean SEs in {path}")


@torch.no_grad()
def run_fullval_diagnostics(device: torch.device) -> None:
    """Compute RankMe, tr(Cov)/d, CovErr, and Wishart floors on all N=3,925 Imagenette val images."""
    print(f"\n=== [Audit 1/4] Full-Val (N=3,925 >> d) Gaussianity & Rank Diagnostics ({device}) ===")
    img_tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    inet_val = datasets.Imagenette(root=str(DATA_DIR), split="val", size="320px", download=False, transform=img_tfm)
    loader = DataLoader(inet_val, batch_size=125, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"))
    all_imgs = torch.cat([_norm_imagenet(batch[0]) for batch in loader])
    n_samples = len(all_imgs)

    model_specs = [
        ("lejepa_s_head", 64),
        ("lejepa_b_head", 64),
        ("clean_h64", 64),
        ("lejepa_s_cls", 384),
        ("lejepa_b_cls", 768),
        ("ijepa_h_patch", 1280),
        ("dino_s_cls", 384),
        ("dinov2_s_cls", 384),
    ]
    rows: list[dict[str, object]] = []
    for key, dim in model_specs:
        t0 = time.perf_counter()
        mod = build_model(key).to(device).eval()
        chunks = [mod(all_imgs[i : i + 100].to(device)).float().cpu().numpy() for i in range(0, n_samples, 100)]
        z = np.concatenate(chunks, axis=0)
        cov = np.cov(z, rowvar=False)
        tr_per_d = float(np.trace(cov)) / float(dim)
        cov_e = covariance_error(z)
        z_unit = z / math.sqrt(max(tr_per_d, 1e-12))
        corr_e = covariance_error(z_unit)
        wishart_rms = math.sqrt((dim + 1.0) / float(n_samples - 1))
        rm = rankme(z)
        row = {
            "model_key": key,
            "emb_dim": dim,
            "n_samples": n_samples,
            "rankme": round(rm, 2),
            "tr_cov_per_d": round(tr_per_d, 4),
            "cov_err": round(cov_e, 4),
            "corr_err_unit_scale": round(corr_e, 4),
            "wishart_floor_rms": round(wishart_rms, 4),
        }
        rows.append(row)
        print(f"  {key:16s} | N={n_samples} d={dim:4d} | RMe={rm:6.1f} tr/d={tr_per_d:6.3f} CovErr={cov_e:6.3f} (Wishart={wishart_rms:.3f}) ({time.perf_counter()-t0:.1f}s)")
        del mod
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_tsv(RESULTS_DIR / "foundation_diagnostics_fullval.tsv", rows)


def _downsample_upsample_224(imgs_01: torch.Tensor) -> torch.Tensor:
    low = F.interpolate(imgs_01, size=(32, 32), mode="area")
    return F.interpolate(low, size=(224, 224), mode="bilinear", align_corners=False)


def run_upsampling_blur_control(device: torch.device) -> None:
    """Compare native sharp 224^2 ID vs resolution-matched 32^2->224^2 ID on upsampled SVHN and CIFAR-100."""
    print(f"\n=== [Audit 2/4] Resolution-Matched 32^2->224^2 Blur Control ({device}) ===")
    img_tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    inet_val = datasets.Imagenette(root=str(DATA_DIR), split="val", size="320px", download=False, transform=img_tfm)
    n_up = 250
    id_idx = stratified_indices([s[1] for s in inet_val._samples], n_up, seed=2027)
    id_sharp_01 = torch.stack([inet_val[int(i)][0] for i in id_idx])
    id_blur_01 = _downsample_upsample_224(id_sharp_01)

    raw_tfm = transforms.ToTensor()
    svhn_te = datasets.SVHN(root=str(DATA_DIR), split="test", download=False, transform=raw_tfm)
    c100_te = datasets.CIFAR100(root=str(DATA_DIR), train=False, download=False, transform=raw_tfm)
    svhn_idx = stratified_indices(svhn_te.labels, n_up, seed=2027)
    c100_idx = stratified_indices(c100_te.targets, n_up, seed=2027)
    svhn_up = _norm_imagenet(
        F.interpolate(torch.stack([svhn_te[int(i)][0] for i in svhn_idx]), size=(224, 224), mode="bilinear", align_corners=False)
    ).to(device)
    c100_up = _norm_imagenet(
        F.interpolate(torch.stack([c100_te[int(i)][0] for i in c100_idx]), size=(224, 224), mode="bilinear", align_corners=False)
    ).to(device)
    id_sharp = _norm_imagenet(id_sharp_01).to(device)
    id_blur = _norm_imagenet(id_blur_01).to(device)

    model_specs = [
        ("lejepa_s_head", 64),
        ("lejepa_b_head", 64),
        ("clean_h64", 64),
        ("lejepa_s_cls", 384),
        ("lejepa_b_cls", 768),
        ("ijepa_h_patch", 1280),
        ("dino_s_cls", 384),
        ("dinov2_s_cls", 384),
    ]
    rows: list[dict[str, object]] = []
    for key, dim in model_specs:
        t0 = time.perf_counter()
        mod = build_model(key).to(device).eval()
        n_probes = 64 if dim == 64 else 16
        n_draws = 1 if dim == 64 else 5
        bs_vjp = 20 if dim < 1000 else 10
        scale = dim / float(n_probes)
        sharp_svhn, blur_svhn, sharp_c100, blur_c100 = [], [], [], []
        sharp_svhn_se, blur_svhn_se, sharp_c100_se, blur_c100_se = [], [], [], []
        id_sharp_means, id_blur_means, svhn_means, c100_means = [], [], [], []
        for r_i in range(n_draws):
            u_mat = make_orthonormal_probes(dim, n_probes, seed=77 + r_i)
            _, sv_is = eval_vit_vjp_spectrum(mod, id_sharp, num_probes=n_probes, batch_size=bs_vjp, probes=u_mat)
            _, sv_ib = eval_vit_vjp_spectrum(mod, id_blur, num_probes=n_probes, batch_size=bs_vjp, probes=u_mat)
            _, sv_sv = eval_vit_vjp_spectrum(mod, svhn_up, num_probes=n_probes, batch_size=bs_vjp, probes=u_mat)
            _, sv_c1 = eval_vit_vjp_spectrum(mod, c100_up, num_probes=n_probes, batch_size=bs_vjp, probes=u_mat)
            sc_is = np.log(sv_is).sum(1) * scale
            sc_ib = np.log(sv_ib).sum(1) * scale
            sc_sv = np.log(sv_sv).sum(1) * scale
            sc_c1 = np.log(sv_c1).sum(1) * scale
            id_sharp_means.append(float(np.mean(sc_is)))
            id_blur_means.append(float(np.mean(sc_ib)))
            svhn_means.append(float(np.mean(sc_sv)))
            c100_means.append(float(np.mean(sc_c1)))
            e1, s1 = bootstrap_auroc_se(sc_is, sc_sv, n_boot=500, seed=500 + r_i)
            e2, s2 = bootstrap_auroc_se(sc_ib, sc_sv, n_boot=500, seed=600 + r_i)
            e3, s3 = bootstrap_auroc_se(sc_is, sc_c1, n_boot=500, seed=700 + r_i)
            e4, s4 = bootstrap_auroc_se(sc_ib, sc_c1, n_boot=500, seed=800 + r_i)
            sharp_svhn.append(e1)
            sharp_svhn_se.append(s1)
            blur_svhn.append(e2)
            blur_svhn_se.append(s2)
            sharp_c100.append(e3)
            sharp_c100_se.append(s3)
            blur_c100.append(e4)
            blur_c100_se.append(s4)

        def _agg(vals: list[float], ses: list[float]) -> tuple[float, float]:
            u_se = sample_sd(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
            return round(float(np.mean(vals)), 4), round(math.hypot(float(np.mean(ses)), u_se), 4)

        ss_a, ss_s = _agg(sharp_svhn, sharp_svhn_se)
        bs_a, bs_s = _agg(blur_svhn, blur_svhn_se)
        sc_a, sc_s = _agg(sharp_c100, sharp_c100_se)
        bc_a, bc_s = _agg(blur_c100, blur_c100_se)
        row = {
            "model_key": key,
            "n_eval": n_up,
            "id_sharp_mean_nats": round(float(np.mean(id_sharp_means)), 2),
            "id_blur32_mean_nats": round(float(np.mean(id_blur_means)), 2),
            "svhn_mean_nats": round(float(np.mean(svhn_means)), 2),
            "c100_mean_nats": round(float(np.mean(c100_means)), 2),
            "svhn_sharp_id_auroc": ss_a,
            "svhn_sharp_id_se": ss_s,
            "svhn_matched_blur_id_auroc": bs_a,
            "svhn_matched_blur_id_se": bs_s,
            "c100_sharp_id_auroc": sc_a,
            "c100_sharp_id_se": sc_s,
            "c100_matched_blur_id_auroc": bc_a,
            "c100_matched_blur_id_se": bc_s,
        }
        rows.append(row)
        print(
            f"  {key:16s} | SVHN sharp={ss_a:.3f} -> matched_blur={bs_a:.3f} | "
            f"C100 sharp={sc_a:.3f} -> matched_blur={bc_a:.3f} ({time.perf_counter()-t0:.1f}s)"
        )
        del mod
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_tsv(RESULTS_DIR / "upsampling_blur_control.tsv", rows)


def _mc_eq4_score(view_scores: np.ndarray) -> np.ndarray:
    """Compute -log((1/M) sum_m exp(-s_vol(g_m(x)))) stably across M views of shape (M, N)."""
    m_views = view_scores.shape[0]
    return (-logsumexp(-view_scores, axis=0) + math.log(m_views)).astype(np.float64)


def _imagenet_global_views_batch(imgs_01: torch.Tensor, num_views: int, seed: int) -> list[torch.Tensor]:
    """Generate deterministic stochastic 224x224 multi-crop training views on [0, 1] tensors."""
    torch.manual_seed(seed)
    tfm = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.40, 1.0), ratio=(3.0 / 4.0, 4.0 / 3.0), antialias=True),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
        ]
    )
    pil_to_t = transforms.ToTensor()
    to_pil = transforms.ToPILImage()
    views: list[torch.Tensor] = []
    for _ in range(num_views):
        batch = torch.stack([pil_to_t(tfm(to_pil(img.cpu()))) for img in imgs_01])
        views.append(_norm_imagenet(batch))
    return views


def run_view_averaged_jepa(device: torch.device) -> None:
    """Test plug-in vs M-view Monte Carlo JEPA-SCORE (Balestriero et al., 2025, Eq. 4)."""
    print(f"\n=== [Audit 3/4] Monte Carlo View-Averaged JEPA-SCORE Control ({device}) ===")
    rows: list[dict[str, object]] = []
    n_ev = 200

    # 1. FashionMNIST (lambda = 0.50, 3 seeds, M = 16 stochastic training views, exact tr_mask & seed=777).
    tfm_g = transforms.ToTensor()
    fm_tr = datasets.FashionMNIST(root=str(DATA_DIR), train=True, download=False, transform=tfm_g)
    fm_te = datasets.FashionMNIST(root=str(DATA_DIR), train=False, download=False, transform=tfm_g)
    mn_te = datasets.MNIST(root=str(DATA_DIR), train=False, download=False, transform=tfm_g)
    x_all_tr = ((fm_tr.data.float().unsqueeze(1) / 255.0) * 2.0 - 1.0).to(device)
    val_idx = stratified_indices(fm_tr.targets.numpy(), 500, seed=2027)
    tr_mask = np.ones(len(fm_tr.targets), dtype=bool)
    tr_mask[val_idx] = False
    x_fm_tr = x_all_tr[torch.from_numpy(np.flatnonzero(tr_mask)).to(device)]
    x_fm_te = ((fm_te.data.float().unsqueeze(1) / 255.0) * 2.0 - 1.0).to(device)
    id_idx = stratified_indices(fm_te.targets.numpy(), n_ev, seed=2027)
    mn_idx = stratified_indices(mn_te.targets.numpy(), n_ev, seed=2027)
    fm_id = x_fm_te[torch.from_numpy(id_idx).to(device)]
    mn_ood = ((mn_te.data[mn_idx].float().unsqueeze(1) / 255.0) * 2.0 - 1.0).to(device)
    shuf_fm = make_patch_shuffled(fm_id.cpu(), grid=4, seed=777).to(device)

    fm_plug_mn, fm_mean_mn, fm_eq4_mn = [], [], []
    fm_plug_sh, fm_mean_sh, fm_eq4_sh = [], [], []
    for sd in (42, 43, 44):
        enc = train_gray_lejepa(SmoothConvEncoder(emb_dim=32).to(device), x_fm_tr, lam=0.50, steps=4500, seed=sd)
        _, sv_id_clean = exact_sv_and_z(enc, fm_id, chunk_size=64)
        _, sv_mn_clean = exact_sv_and_z(enc, mn_ood, chunk_size=64)
        _, sv_sh_clean = exact_sv_and_z(enc, shuf_fm, chunk_size=64)
        s_id_c = np.log(sv_id_clean).sum(1)
        s_mn_c = np.log(sv_mn_clean).sum(1)
        s_sh_c = np.log(sv_sh_clean).sum(1)

        torch.manual_seed(1000 + sd)
        v_id = ssl_gray_views(fm_id, num_views=16)
        v_mn = ssl_gray_views(mn_ood, num_views=16)
        v_sh = ssl_gray_views(shuf_fm, num_views=16)
        s_id_v = np.stack([np.log(exact_sv_and_z(enc, v_id[v], chunk_size=64)[1]).sum(1) for v in range(16)], axis=0)
        s_mn_v = np.stack([np.log(exact_sv_and_z(enc, v_mn[v], chunk_size=64)[1]).sum(1) for v in range(16)], axis=0)
        s_sh_v = np.stack([np.log(exact_sv_and_z(enc, v_sh[v], chunk_size=64)[1]).sum(1) for v in range(16)], axis=0)

        y_bin = np.concatenate([np.ones(n_ev), np.zeros(n_ev)])
        fm_plug_mn.append(float(roc_auc_score(y_bin, np.concatenate([s_id_c, s_mn_c]))))
        fm_mean_mn.append(float(roc_auc_score(y_bin, np.concatenate([s_id_v.mean(0), s_mn_v.mean(0)]))))
        fm_eq4_mn.append(float(roc_auc_score(y_bin, np.concatenate([_mc_eq4_score(s_id_v), _mc_eq4_score(s_mn_v)]))))
        fm_plug_sh.append(float(roc_auc_score(y_bin, np.concatenate([s_id_c, s_sh_c]))))
        fm_mean_sh.append(float(roc_auc_score(y_bin, np.concatenate([s_id_v.mean(0), s_sh_v.mean(0)]))))
        fm_eq4_sh.append(float(roc_auc_score(y_bin, np.concatenate([_mc_eq4_score(s_id_v), _mc_eq4_score(s_sh_v)]))))
        del enc
    for sp_lbl, pl, mn_l, eq_l in [
        ("MNIST", fm_plug_mn, fm_mean_mn, fm_eq4_mn),
        ("PatchShuf", fm_plug_sh, fm_mean_sh, fm_eq4_sh),
    ]:
        rows.append(
            {
                "benchmark": "FashionMNIST_SmoothConv_lam0.50",
                "ood": sp_lbl,
                "num_views": 16,
                "n_eval": n_ev,
                "n_seeds": 3,
                "plugin_auroc": round(float(np.mean(pl)), 4),
                "plugin_uncertainty": round(sample_sd(pl), 4),
                "view_mean_auroc": round(float(np.mean(mn_l)), 4),
                "view_mean_uncertainty": round(sample_sd(mn_l), 4),
                "eq4_lse_auroc": round(float(np.mean(eq_l)), 4),
                "eq4_lse_uncertainty": round(sample_sd(eq_l), 4),
            }
        )
        print(f"  FMNIST ({sp_lbl:9s}) | plug-in={np.mean(pl):.3f} view-mean={np.mean(mn_l):.3f} Eq.4-MC={np.mean(eq_l):.3f}")

    # 2. CIFAR-10 Crop+Col ResNet (lam_eff = 0.931, 3 seeds, M = 16 stochastic training views).
    tfm_c = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    c10_tr = datasets.CIFAR10(root=str(DATA_DIR), train=True, download=False, transform=tfm_c)
    c10_te = datasets.CIFAR10(root=str(DATA_DIR), train=False, download=False, transform=tfm_c)
    svhn_te = datasets.SVHN(root=str(DATA_DIR), split="test", download=False, transform=tfm_c)
    x_c10_tr = torch.stack([c10_tr[i][0] for i in range(len(c10_tr))]).to(device)
    c10_id = torch.stack([c10_te[int(i)][0] for i in stratified_indices(c10_te.targets, n_ev, seed=2027)]).to(device)
    svhn_ood = torch.stack([svhn_te[int(i)][0] for i in stratified_indices(svhn_te.labels, n_ev, seed=2027)]).to(device)
    shuf_c10 = make_patch_shuffled(c10_id.cpu(), grid=4, seed=999).to(device)

    c_plug_sv, c_mean_sv, c_eq4_sv = [], [], []
    c_plug_sh, c_mean_sh, c_eq4_sh = [], [], []
    c_scale = 0.95 + 256.0 * 0.05
    for sd in (42, 43, 44):
        enc = train_rgb_lejepa(
            SmoothCIFARResNet(emb_dim=32).to(device),
            x_c10_tr,
            lam=0.05,
            steps=6000,
            bsz=256,
            num_views=4,
            scale_by_batch=True,
            clip_norm=c_scale,
            adam_eps=1e-10 * c_scale,
            seed=sd,
        )
        u32 = make_orthonormal_probes(32, 32, seed=77)
        _, sv_id_c = eval_vit_vjp_spectrum(enc, c10_id, num_probes=32, batch_size=100, probes=u32)
        _, sv_sv_c = eval_vit_vjp_spectrum(enc, svhn_ood, num_probes=32, batch_size=100, probes=u32)
        _, sv_sh_c = eval_vit_vjp_spectrum(enc, shuf_c10, num_probes=32, batch_size=100, probes=u32)
        s_id_c = np.log(sv_id_c).sum(1)
        s_sv_c = np.log(sv_sv_c).sum(1)
        s_sh_c = np.log(sv_sh_c).sum(1)

        torch.manual_seed(2000 + sd)
        v_id = ssl_rgb_views(c10_id, num_views=16)
        v_sv = ssl_rgb_views(svhn_ood, num_views=16)
        v_sh = ssl_rgb_views(shuf_c10, num_views=16)
        s_id_v = np.stack(
            [np.log(eval_vit_vjp_spectrum(enc, v_id[v], num_probes=32, batch_size=100, probes=u32)[1]).sum(1) for v in range(16)],
            axis=0,
        )
        s_sv_v = np.stack(
            [np.log(eval_vit_vjp_spectrum(enc, v_sv[v], num_probes=32, batch_size=100, probes=u32)[1]).sum(1) for v in range(16)],
            axis=0,
        )
        s_sh_v = np.stack(
            [np.log(eval_vit_vjp_spectrum(enc, v_sh[v], num_probes=32, batch_size=100, probes=u32)[1]).sum(1) for v in range(16)],
            axis=0,
        )
        y_bin = np.concatenate([np.ones(n_ev), np.zeros(n_ev)])
        c_plug_sv.append(float(roc_auc_score(y_bin, np.concatenate([s_id_c, s_sv_c]))))
        c_mean_sv.append(float(roc_auc_score(y_bin, np.concatenate([s_id_v.mean(0), s_sv_v.mean(0)]))))
        c_eq4_sv.append(float(roc_auc_score(y_bin, np.concatenate([_mc_eq4_score(s_id_v), _mc_eq4_score(s_sv_v)]))))
        c_plug_sh.append(float(roc_auc_score(y_bin, np.concatenate([s_id_c, s_sh_c]))))
        c_mean_sh.append(float(roc_auc_score(y_bin, np.concatenate([s_id_v.mean(0), s_sh_v.mean(0)]))))
        c_eq4_sh.append(float(roc_auc_score(y_bin, np.concatenate([_mc_eq4_score(s_id_v), _mc_eq4_score(s_sh_v)]))))
        del enc
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for sp_lbl, pl, mn_l, eq_l in [
        ("SVHN", c_plug_sv, c_mean_sv, c_eq4_sv),
        ("PatchShuf", c_plug_sh, c_mean_sh, c_eq4_sh),
    ]:
        rows.append(
            {
                "benchmark": "CIFAR10_CropCol_lamEff0.931",
                "ood": sp_lbl,
                "num_views": 16,
                "n_eval": n_ev,
                "n_seeds": 3,
                "plugin_auroc": round(float(np.mean(pl)), 4),
                "plugin_uncertainty": round(sample_sd(pl), 4),
                "view_mean_auroc": round(float(np.mean(mn_l)), 4),
                "view_mean_uncertainty": round(sample_sd(mn_l), 4),
                "eq4_lse_auroc": round(float(np.mean(eq_l)), 4),
                "eq4_lse_uncertainty": round(sample_sd(eq_l), 4),
            }
        )
        print(f"  CIFAR10 ({sp_lbl:9s}) | plug-in={np.mean(pl):.3f} view-mean={np.mean(mn_l):.3f} Eq.4-MC={np.mean(eq_l):.3f}")

    # 3. Native 224x224 LeJEPA H64 (LJ-S H64 and Clean H64, M = 8 global multi-crop views).
    img_tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    inet_val = datasets.Imagenette(root=str(DATA_DIR), split="val", size="320px", download=False, transform=img_tfm)
    id_01 = torch.stack([inet_val[int(i)][0] for i in stratified_indices([s[1] for s in inet_val._samples], n_ev, seed=2027)])
    shuf_01 = make_patch_shuffled(id_01, grid=4, seed=777)
    ninco_01 = dict(_load_native_224_ood(img_tfm, n_ev=n_ev))["ninco"]
    views_id = [v.to(device) for v in _imagenet_global_views_batch(id_01, num_views=8, seed=3001)]
    views_sh = [v.to(device) for v in _imagenet_global_views_batch(shuf_01, num_views=8, seed=3002)]
    views_ni = [v.to(device) for v in _imagenet_global_views_batch(ninco_01, num_views=8, seed=3003)]
    id_224 = _norm_imagenet(id_01).to(device)
    sh_224 = _norm_imagenet(shuf_01).to(device)
    ni_224 = _norm_imagenet(ninco_01).to(device)
    u64 = make_orthonormal_probes(64, 64, seed=77)

    for key in ("lejepa_s_head", "clean_h64"):
        mod = build_model(key).to(device).eval()
        s_id_c = np.log(eval_vit_vjp_spectrum(mod, id_224, num_probes=64, batch_size=25, probes=u64)[1]).sum(1)
        s_sh_c = np.log(eval_vit_vjp_spectrum(mod, sh_224, num_probes=64, batch_size=25, probes=u64)[1]).sum(1)
        s_ni_c = np.log(eval_vit_vjp_spectrum(mod, ni_224, num_probes=64, batch_size=25, probes=u64)[1]).sum(1)
        s_id_v = np.stack(
            [np.log(eval_vit_vjp_spectrum(mod, vw, num_probes=64, batch_size=25, probes=u64)[1]).sum(1) for vw in views_id],
            axis=0,
        )
        s_sh_v = np.stack(
            [np.log(eval_vit_vjp_spectrum(mod, vw, num_probes=64, batch_size=25, probes=u64)[1]).sum(1) for vw in views_sh],
            axis=0,
        )
        s_ni_v = np.stack(
            [np.log(eval_vit_vjp_spectrum(mod, vw, num_probes=64, batch_size=25, probes=u64)[1]).sum(1) for vw in views_ni],
            axis=0,
        )
        for sp_lbl, sc_o, sv_o in [("PatchShuf", s_sh_c, s_sh_v), ("NINCO", s_ni_c, s_ni_v)]:
            pl_e, pl_s = bootstrap_auroc_se(s_id_c, sc_o, n_boot=1000, seed=91)
            mn_e, mn_s = bootstrap_auroc_se(s_id_v.mean(0), sv_o.mean(0), n_boot=1000, seed=92)
            eq_e, eq_s = bootstrap_auroc_se(_mc_eq4_score(s_id_v), _mc_eq4_score(sv_o), n_boot=1000, seed=93)
            rows.append(
                {
                    "benchmark": key,
                    "ood": sp_lbl,
                    "num_views": 8,
                    "n_eval": n_ev,
                    "n_seeds": 1,
                    "plugin_auroc": round(pl_e, 4),
                    "plugin_uncertainty": round(pl_s, 4),
                    "view_mean_auroc": round(mn_e, 4),
                    "view_mean_uncertainty": round(mn_s, 4),
                    "eq4_lse_auroc": round(eq_e, 4),
                    "eq4_lse_uncertainty": round(eq_s, 4),
                }
            )
            print(f"  {key:15s} ({sp_lbl:9s}) | plug-in={pl_e:.3f} view-mean={mn_e:.3f} Eq.4-MC={eq_e:.3f}")
        del mod
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_tsv(RESULTS_DIR / "view_averaged_jepa_score.tsv", rows)


def run_singular_spectra_curves(device: torch.device) -> None:
    """Export exact singular-value spectra log sigma_k(J_f) vs k across 224^2 ViT heads and CLS taps."""
    print(f"\n=== [Audit 4/4] Exact Singular-Value Spectrum Curves ({device}) ===")
    img_tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    inet_val = datasets.Imagenette(root=str(DATA_DIR), split="val", size="320px", download=False, transform=img_tfm)
    val_targets = [s[1] for s in inet_val._samples]

    id500_01 = torch.stack([inet_val[int(i)][0] for i in stratified_indices(val_targets, 500, seed=2027)])
    sh500_01 = make_patch_shuffled(id500_01, grid=4, seed=777)
    ood500 = dict(_load_native_224_ood(img_tfm, n_ev=500))
    id500 = _norm_imagenet(id500_01).to(device)
    sh500 = _norm_imagenet(sh500_01).to(device)
    ni500 = _norm_imagenet(ood500["ninco"]).to(device)

    rows: list[dict[str, object]] = []
    u64 = make_orthonormal_probes(64, 64, seed=77)
    for key in ("lejepa_s_head", "clean_h64"):
        t0 = time.perf_counter()
        mod = build_model(key).to(device).eval()
        ls_id = np.log(eval_vit_vjp_spectrum(mod, id500, num_probes=64, batch_size=25, probes=u64)[1])
        ls_sh = np.log(eval_vit_vjp_spectrum(mod, sh500, num_probes=64, batch_size=25, probes=u64)[1])
        ls_ni = np.log(eval_vit_vjp_spectrum(mod, ni500, num_probes=64, batch_size=25, probes=u64)[1])
        y_bin = np.concatenate([np.ones(500), np.zeros(500)])
        for k_idx in range(64):
            rows.append(
                {
                    "model_key": key,
                    "emb_dim": 64,
                    "n_eval": 500,
                    "sv_rank": k_idx + 1,
                    "id_mean": round(float(ls_id[:, k_idx].mean()), 5),
                    "id_se": round(float(ls_id[:, k_idx].std(ddof=1) / math.sqrt(500)), 5),
                    "shuf_mean": round(float(ls_sh[:, k_idx].mean()), 5),
                    "shuf_se": round(float(ls_sh[:, k_idx].std(ddof=1) / math.sqrt(500)), 5),
                    "ninco_mean": round(float(ls_ni[:, k_idx].mean()), 5),
                    "ninco_se": round(float(ls_ni[:, k_idx].std(ddof=1) / math.sqrt(500)), 5),
                    "mn_mean": "",
                    "mn_se": "",
                    "gap_shuf_se": round(float((ls_id[:, k_idx] - ls_sh[:, k_idx]).std(ddof=1) / math.sqrt(500)), 5),
                    "gap_ninco_se": round(float(math.hypot(ls_id[:, k_idx].std(ddof=1), ls_ni[:, k_idx].std(ddof=1)) / math.sqrt(500)), 5),
                    "gap_mn_se": "",
                    "shuf_auroc": round(float(roc_auc_score(y_bin, np.concatenate([ls_id[:, k_idx], ls_sh[:, k_idx]]))), 5),
                    "shuf_auroc_sd": "",
                    "ninco_auroc": round(float(roc_auc_score(y_bin, np.concatenate([ls_id[:, k_idx], ls_ni[:, k_idx]]))), 5),
                    "ninco_auroc_sd": "",
                    "mn_auroc": "",
                }
            )
        print(f"  {key:16s} | k=1 AUROC(Shuf/NINCO)={rows[-64]['shuf_auroc']}/{rows[-64]['ninco_auroc']} ({time.perf_counter()-t0:.1f}s)")
        del mod
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Exact 384D CLS spectra on n=100 (Imagenette ID, PatchShuf, NINCO, and upsampled MNIST).
    id100_01 = torch.stack([inet_val[int(i)][0] for i in stratified_indices(val_targets, 100, seed=2027)])
    sh100_01 = make_patch_shuffled(id100_01, grid=4, seed=777)
    ood100 = dict(_load_native_224_ood(img_tfm, n_ev=100))
    mn_te = datasets.MNIST(root=str(DATA_DIR), train=False, download=False, transform=transforms.ToTensor())
    mn100_1c = torch.stack([mn_te[int(i)][0] for i in stratified_indices(mn_te.targets, 100, seed=2027)]).repeat(1, 3, 1, 1)
    mn100_up = _norm_imagenet(F.interpolate(mn100_1c, size=(224, 224), mode="bilinear", align_corners=False)).to(device)
    id100 = _norm_imagenet(id100_01).to(device)
    sh100 = _norm_imagenet(sh100_01).to(device)
    ni100 = _norm_imagenet(ood100["ninco"]).to(device)
    u384 = make_orthonormal_probes(384, 384, seed=77)

    for key in ("lejepa_s_cls", "dinov2_s_cls"):
        t0 = time.perf_counter()
        mod = build_model(key).to(device).eval()
        ls_id = np.log(eval_vit_vjp_spectrum(mod, id100, num_probes=384, batch_size=5, probes=u384)[1])
        ls_sh = np.log(eval_vit_vjp_spectrum(mod, sh100, num_probes=384, batch_size=5, probes=u384)[1])
        ls_ni = np.log(eval_vit_vjp_spectrum(mod, ni100, num_probes=384, batch_size=5, probes=u384)[1])
        ls_mn = np.log(eval_vit_vjp_spectrum(mod, mn100_up, num_probes=384, batch_size=5, probes=u384)[1])
        y_bin = np.concatenate([np.ones(100), np.zeros(100)])
        for k_idx in range(384):
            rows.append(
                {
                    "model_key": key,
                    "emb_dim": 384,
                    "n_eval": 100,
                    "sv_rank": k_idx + 1,
                    "id_mean": round(float(ls_id[:, k_idx].mean()), 5),
                    "id_se": round(float(ls_id[:, k_idx].std(ddof=1) / 10.0), 5),
                    "shuf_mean": round(float(ls_sh[:, k_idx].mean()), 5),
                    "shuf_se": round(float(ls_sh[:, k_idx].std(ddof=1) / 10.0), 5),
                    "ninco_mean": round(float(ls_ni[:, k_idx].mean()), 5),
                    "ninco_se": round(float(ls_ni[:, k_idx].std(ddof=1) / 10.0), 5),
                    "mn_mean": round(float(ls_mn[:, k_idx].mean()), 5),
                    "mn_se": round(float(ls_mn[:, k_idx].std(ddof=1) / 10.0), 5),
                    "gap_shuf_se": round(float((ls_id[:, k_idx] - ls_sh[:, k_idx]).std(ddof=1) / 10.0), 5),
                    "gap_ninco_se": round(float(math.hypot(ls_id[:, k_idx].std(ddof=1), ls_ni[:, k_idx].std(ddof=1)) / 10.0), 5),
                    "gap_mn_se": round(float(math.hypot(ls_id[:, k_idx].std(ddof=1), ls_mn[:, k_idx].std(ddof=1)) / 10.0), 5),
                    "shuf_auroc": round(float(roc_auc_score(y_bin, np.concatenate([ls_id[:, k_idx], ls_sh[:, k_idx]]))), 5),
                    "shuf_auroc_sd": "",
                    "ninco_auroc": round(float(roc_auc_score(y_bin, np.concatenate([ls_id[:, k_idx], ls_ni[:, k_idx]]))), 5),
                    "ninco_auroc_sd": "",
                    "mn_auroc": round(float(roc_auc_score(y_bin, np.concatenate([ls_id[:, k_idx], ls_mn[:, k_idx]]))), 5),
                }
            )
        print(f"  {key:16s} | Exact-384 spectrum saved ({time.perf_counter()-t0:.1f}s)")
        del mod
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_tsv(RESULTS_DIR / "singular_spectra_curves.tsv", rows)


def run_ref_h64_spectrum(device: torch.device) -> None:
    """Append 3-seed mean per-rank AUROCs for `native224_ref_s42..44` as `ref_h64` in `singular_spectra_curves.tsv`."""
    from jepa_score.pretrained_vits import FeatureTapModule, PretrainedLeJEPAViT

    ckpts = [RESULTS_DIR / "checkpoints" / f"native224_ref_s{sd}" / "epoch_200.pt" for sd in (42, 43, 44)]
    if not all(p.exists() for p in ckpts):
        return
    img_tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    inet_val = datasets.Imagenette(root=str(DATA_DIR), split="val", size="320px", download=False, transform=img_tfm)
    val_targets = [s[1] for s in inet_val._samples]
    id500_01 = torch.stack([inet_val[int(i)][0] for i in stratified_indices(val_targets, 500, seed=2027)])
    sh500_01 = make_patch_shuffled(id500_01, grid=4, seed=777)
    ood500 = dict(_load_native_224_ood(img_tfm, n_ev=500))
    id500 = _norm_imagenet(id500_01).to(device)
    sh500 = _norm_imagenet(sh500_01).to(device)
    ni500 = _norm_imagenet(ood500["ninco"]).to(device)
    u64 = make_orthonormal_probes(64, 64, seed=77)
    y_bin = np.concatenate([np.ones(500), np.zeros(500)])

    id_m_all, sh_m_all, ni_m_all, sh_au_all, ni_au_all = [], [], [], [], []
    for p in ckpts:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        raw_m = PretrainedLeJEPAViT(384, 12, 6, 16, 224, 64, projector_bn=True)
        raw_m.load_state_dict(ck["model"])
        mod = FeatureTapModule(raw_m.fused_eval_copy().to(device), "head")
        ls_id = np.log(eval_vit_vjp_spectrum(mod, id500, num_probes=64, batch_size=25, probes=u64)[1])
        ls_sh = np.log(eval_vit_vjp_spectrum(mod, sh500, num_probes=64, batch_size=25, probes=u64)[1])
        ls_ni = np.log(eval_vit_vjp_spectrum(mod, ni500, num_probes=64, batch_size=25, probes=u64)[1])
        id_m_all.append(ls_id.mean(0))
        sh_m_all.append(ls_sh.mean(0))
        ni_m_all.append(ls_ni.mean(0))
        sh_au_all.append([float(roc_auc_score(y_bin, np.concatenate([ls_id[:, k], ls_sh[:, k]]))) for k in range(64)])
        ni_au_all.append([float(roc_auc_score(y_bin, np.concatenate([ls_id[:, k], ls_ni[:, k]]))) for k in range(64)])
        del mod
    spec_path = RESULTS_DIR / "singular_spectra_curves.tsv"
    with spec_path.open("r", newline="") as f:
        existing = [r for r in csv.DictReader(f, delimiter="\t") if r["model_key"] != "ref_h64"]
    id_m = np.mean(id_m_all, axis=0)
    sh_m = np.mean(sh_m_all, axis=0)
    ni_m = np.mean(ni_m_all, axis=0)
    id_m_sd = np.std(id_m_all, axis=0, ddof=1)
    sh_m_sd = np.std(sh_m_all, axis=0, ddof=1)
    ni_m_sd = np.std(ni_m_all, axis=0, ddof=1)
    sh_au = np.mean(sh_au_all, axis=0)
    ni_au = np.mean(ni_au_all, axis=0)
    sh_au_sd = np.std(sh_au_all, axis=0, ddof=1)
    ni_au_sd = np.std(ni_au_all, axis=0, ddof=1)
    for row in existing:
        row.setdefault("shuf_auroc_sd", "")
        row.setdefault("ninco_auroc_sd", "")
    for k_idx in range(64):
        existing.append(
            {
                "model_key": "ref_h64",
                "emb_dim": "64",
                "n_eval": "500",
                "sv_rank": str(k_idx + 1),
                "id_mean": f"{round(float(id_m[k_idx]), 5)}",
                "id_se": f"{round(float(id_m_sd[k_idx]), 5)}",
                "shuf_mean": f"{round(float(sh_m[k_idx]), 5)}",
                "shuf_se": f"{round(float(sh_m_sd[k_idx]), 5)}",
                "ninco_mean": f"{round(float(ni_m[k_idx]), 5)}",
                "ninco_se": f"{round(float(ni_m_sd[k_idx]), 5)}",
                "mn_mean": "",
                "mn_se": "",
                "gap_shuf_se": "",
                "gap_ninco_se": "",
                "gap_mn_se": "",
                "shuf_auroc": f"{round(float(sh_au[k_idx]), 5)}",
                "shuf_auroc_sd": f"{round(float(sh_au_sd[k_idx]), 5)}",
                "ninco_auroc": f"{round(float(ni_au[k_idx]), 5)}",
                "ninco_auroc_sd": f"{round(float(ni_au_sd[k_idx]), 5)}",
                "mn_auroc": "",
            }
        )
    write_tsv(spec_path, existing)  # type: ignore[arg-type]
    print("Appended 3-seed ref_h64 spectrum to singular_spectra_curves.tsv")


def _multiseed_paired_auroc_diff(
    s1_id_l: list[np.ndarray],
    s1_o_l: list[np.ndarray],
    s10_id_l: list[np.ndarray],
    s10_o_l: list[np.ndarray],
    n_boot: int = 2000,
    seed: int = 2027,
) -> tuple[float, float, float, float]:
    """Bootstrap mean per-seed AUROC difference across shared image resamples plus cross-seed SD."""
    n_id, n_ood = len(s1_id_l[0]), len(s1_o_l[0])
    y_b = np.concatenate([np.ones(n_id), np.zeros(n_ood)])
    point_diffs = [
        float(roc_auc_score(y_b, np.concatenate([a, b])) - roc_auc_score(y_b, np.concatenate([c, d])))
        for a, b, c, d in zip(s1_id_l, s1_o_l, s10_id_l, s10_o_l)
    ]
    mean_diff = float(np.mean(point_diffs))
    seed_sd = sample_sd(point_diffs)
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b_idx in range(n_boot):
        ii = rng.integers(0, n_id, size=n_id)
        io = rng.integers(0, n_ood, size=n_ood)
        acc = 0.0
        for a, b, c, d in zip(s1_id_l, s1_o_l, s10_id_l, s10_o_l):
            acc += float(
                roc_auc_score(y_b, np.concatenate([a[ii], b[io]]))
                - roc_auc_score(y_b, np.concatenate([c[ii], d[io]]))
            )
        boot_means[b_idx] = acc / len(s1_id_l)
    boot_se = float(np.std(boot_means, ddof=1))
    tot_se = math.hypot(boot_se, seed_sd)
    centered = boot_means - float(np.mean(boot_means))
    scale = tot_se / boot_se if boot_se > 0 else 1.0
    ci_lo, ci_hi = np.percentile(mean_diff + centered * scale, [2.5, 97.5])
    return mean_diff, tot_se, float(ci_lo), float(ci_hi)


def run_ablation224_addons(device: torch.device, ties_only: bool = False) -> None:
    """Append 3-seed per-rank spectra, 8-view MC, zero-shot CLS, and SSD tie checks for 224^2 ablations."""
    from jepa_score.metrics import fit_ssd_kmeans_mahalanobis_scorer
    from jepa_score.pretrained_vits import FeatureTapModule, PretrainedLeJEPAViT
    from run_spectral_and_crop_controls import _winner_label, _zero_shot_token_metrics

    img_tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    inet_tr = datasets.Imagenette(root=str(DATA_DIR), split="train", size="320px", download=False, transform=img_tfm)
    inet_val = datasets.Imagenette(root=str(DATA_DIR), split="val", size="320px", download=False, transform=img_tfm)
    fit_idx = stratified_indices([s[1] for s in inet_tr._samples], 1000, seed=2027)
    ev500_idx = stratified_indices([s[1] for s in inet_val._samples], 500, seed=2027)
    ev200_idx = stratified_indices([s[1] for s in inet_val._samples], 200, seed=2027)

    id_fit = _norm_imagenet(torch.stack([inet_tr[int(i)][0] for i in fit_idx])).to(device)
    id500_01 = torch.stack([inet_val[int(i)][0] for i in ev500_idx])
    sh500_01 = make_patch_shuffled(id500_01, grid=4, seed=777)
    ood500 = dict(_load_native_224_ood(img_tfm, n_ev=500))
    id500 = _norm_imagenet(id500_01).to(device)
    sh500 = _norm_imagenet(sh500_01).to(device)
    ni500 = _norm_imagenet(ood500["ninco"]).to(device)
    dt500 = _norm_imagenet(ood500["dtd"]).to(device)
    in_ood = _norm_imagenet(ood500["inat"]).to(device)

    id200_01 = torch.stack([inet_val[int(i)][0] for i in ev200_idx])
    sh200_01 = make_patch_shuffled(id200_01, grid=4, seed=777)
    ni200_01 = dict(_load_native_224_ood(img_tfm, n_ev=200))["ninco"]
    vw_id = [v.to(device) for v in _imagenet_global_views_batch(id200_01, num_views=8, seed=3001)]
    vw_sh = [v.to(device) for v in _imagenet_global_views_batch(sh200_01, num_views=8, seed=3002)]
    vw_ni = [v.to(device) for v in _imagenet_global_views_batch(ni200_01, num_views=8, seed=3003)]
    id200, sh200, ni200 = _norm_imagenet(id200_01).to(device), _norm_imagenet(sh200_01).to(device), _norm_imagenet(ni200_01).to(device)
    u64 = make_orthonormal_probes(64, 64, seed=77)
    y_bin500 = np.concatenate([np.ones(500), np.zeros(500)])
    y_bin200 = np.concatenate([np.ones(200), np.zeros(200)])

    spec_path = RESULTS_DIR / "singular_spectra_curves.tsv"
    va_path = RESULTS_DIR / "view_averaged_jepa_score.tsv"
    zs_path = RESULTS_DIR / "zero_shot_baselines.tsv"
    tie_path = RESULTS_DIR / "table2_uniform_probes_and_ties.tsv"
    drop_spec = {"ref_lam931_h64", "ref_nobn_lam931_h64"}
    drop_va = {"ref_lam931_h64_3seed", "ref_nobn_lam931_h64_3seed"}
    drop_zs = {"ref_lam931_h64_cls_3seed"}
    drop_tie = {"ref_h64", "ref_lam931_h64", "ref_nobn_lam931_h64", "ref_nobn_h64", "ref_stopgrad_h64"}

    spec_rows = [r for r in csv.DictReader(spec_path.open(), delimiter="\t") if r["model_key"] not in drop_spec]
    va_rows = [r for r in csv.DictReader(va_path.open(), delimiter="\t") if r["benchmark"] not in drop_va]
    zs_rows = [r for r in csv.DictReader(zs_path.open(), delimiter="\t") if r["model_key"] not in drop_zs]
    tie_rows = [r for r in csv.DictReader(tie_path.open(), delimiter="\t") if r["model_key"] not in drop_tie]

    arms = [
        ("ref_h64", "native224_ref", True, False, False),
        ("ref_lam931_h64", "native224_lam931", True, not ties_only, not ties_only),
        ("ref_nobn_lam931_h64", "native224_nobn_lam931", False, not ties_only, False),
        ("ref_nobn_h64", "native224_nobn", False, False, False),
        ("ref_stopgrad_h64", "native224_stopgrad", True, False, False),
    ]
    for m_key, run_pref, proj_bn, do_spec_va, do_zs in arms:
        ckpts = [RESULTS_DIR / "checkpoints" / f"{run_pref}_s{sd}" / "epoch_200.pt" for sd in (42, 43, 44)]
        if not all(p.exists() for p in ckpts):
            continue
        seed_tsvs = [list(csv.DictReader((RESULTS_DIR / f"{run_pref}_s{sd}.tsv").open(), delimiter="\t"))[0] for sd in (42, 43, 44)]
        id_m_all, sh_m_all, ni_m_all, sh_au_all, ni_au_all = [], [], [], [], []
        va_acc: dict[str, list[float]] = {"sh_pl": [], "sh_mn": [], "sh_eq": [], "ni_pl": [], "ni_mn": [], "ni_eq": []}
        zs_acc: dict[str, list[float]] = {}
        s1_id_l, s10_id_l = [], []
        s1_o_l: dict[str, list[np.ndarray]] = {"shuf": [], "ninco": [], "dtd": []}
        s10_o_l: dict[str, list[np.ndarray]] = {"shuf": [], "ninco": [], "dtd": []}

        for p in ckpts:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            raw_m = PretrainedLeJEPAViT(384, 12, 6, 16, 224, 64, projector_bn=proj_bn)
            raw_m.load_state_dict(ck["model"])
            fm = raw_m.fused_eval_copy().to(device)
            hd = FeatureTapModule(fm, "head")
            with torch.no_grad():
                zf = torch.cat([hd(id_fit[i : i + 64]).cpu() for i in range(0, len(id_fit), 64)]).numpy()
                zi = torch.cat([hd(id500[i : i + 64]).cpu() for i in range(0, len(id500), 64)]).numpy()
                zo_map = {
                    "shuf": torch.cat([hd(sh500[i : i + 64]).cpu() for i in range(0, len(sh500), 64)]).numpy(),
                    "ninco": torch.cat([hd(ni500[i : i + 64]).cpu() for i in range(0, len(ni500), 64)]).numpy(),
                    "dtd": torch.cat([hd(dt500[i : i + 64]).cpu() for i in range(0, len(dt500), 64)]).numpy(),
                }
            s1f = fit_ssd_kmeans_mahalanobis_scorer(zf, n_clusters=1, reg=0.1, l2_normalize=True, seed=0)
            s10f = fit_ssd_kmeans_mahalanobis_scorer(zf, n_clusters=10, reg=0.1, l2_normalize=True, seed=0)
            s1_id_l.append(s1f(zi))
            s10_id_l.append(s10f(zi))
            for sp_k, ho in zo_map.items():
                s1_o_l[sp_k].append(s1f(ho))
                s10_o_l[sp_k].append(s10f(ho))

            if do_spec_va:
                ls_id = np.log(eval_vit_vjp_spectrum(hd, id500, num_probes=64, batch_size=25, probes=u64)[1])
                ls_sh = np.log(eval_vit_vjp_spectrum(hd, sh500, num_probes=64, batch_size=25, probes=u64)[1])
                ls_ni = np.log(eval_vit_vjp_spectrum(hd, ni500, num_probes=64, batch_size=25, probes=u64)[1])
                id_m_all.append(ls_id.mean(0))
                sh_m_all.append(ls_sh.mean(0))
                ni_m_all.append(ls_ni.mean(0))
                sh_au_all.append([float(roc_auc_score(y_bin500, np.concatenate([ls_id[:, k], ls_sh[:, k]]))) for k in range(64)])
                ni_au_all.append([float(roc_auc_score(y_bin500, np.concatenate([ls_id[:, k], ls_ni[:, k]]))) for k in range(64)])

                s_id_c = np.log(eval_vit_vjp_spectrum(hd, id200, num_probes=64, batch_size=25, probes=u64)[1]).sum(1)
                s_sh_c = np.log(eval_vit_vjp_spectrum(hd, sh200, num_probes=64, batch_size=25, probes=u64)[1]).sum(1)
                s_ni_c = np.log(eval_vit_vjp_spectrum(hd, ni200, num_probes=64, batch_size=25, probes=u64)[1]).sum(1)
                s_id_v = np.stack([np.log(eval_vit_vjp_spectrum(hd, vw, num_probes=64, batch_size=25, probes=u64)[1]).sum(1) for vw in vw_id], axis=0)
                s_sh_v = np.stack([np.log(eval_vit_vjp_spectrum(hd, vw, num_probes=64, batch_size=25, probes=u64)[1]).sum(1) for vw in vw_sh], axis=0)
                s_ni_v = np.stack([np.log(eval_vit_vjp_spectrum(hd, vw, num_probes=64, batch_size=25, probes=u64)[1]).sum(1) for vw in vw_ni], axis=0)
                for kp, sc_o, sv_o in [("sh", s_sh_c, s_sh_v), ("ni", s_ni_c, s_ni_v)]:
                    va_acc[f"{kp}_pl"].append(float(roc_auc_score(y_bin200, np.concatenate([s_id_c, sc_o]))))
                    va_acc[f"{kp}_mn"].append(float(roc_auc_score(y_bin200, np.concatenate([s_id_v.mean(0), sv_o.mean(0)]))))
                    va_acc[f"{kp}_eq"].append(float(roc_auc_score(y_bin200, np.concatenate([_mc_eq4_score(s_id_v), _mc_eq4_score(sv_o)]))))

            if do_zs:
                id_zs = _zero_shot_token_metrics(fm, id500)
                for sp_k, x_o in [("shuf", sh500), ("ninco", ni500), ("dtd", dt500), ("inat", in_ood)]:
                    oo_zs = _zero_shot_token_metrics(fm, x_o)
                    for sc_name in ("zero_rad", "preln_norm", "neg_preln_norm", "patch_coherence", "patch_dispersion"):
                        est, _ = bootstrap_auroc_se(id_zs[sc_name], oo_zs[sc_name], n_boot=500, seed=71)
                        zs_acc.setdefault(f"{sp_k}_{sc_name}", []).append(est)
            del fm, hd
            if device.type == "cuda":
                torch.cuda.empty_cache()

        r_tie: dict[str, object] = {
            "model_key": m_key,
            "n_seeds": 3,
            "emb_dim": 64,
            "lp_imagenette_cls": round(float(np.mean([float(x["lp_cls"]) for x in seed_tsvs])), 2),
            "lp_imagenette_cls_sd": round(sample_sd([float(x["lp_cls"]) for x in seed_tsvs]), 2),
            "lp_imagenette_tap": round(float(np.mean([float(x["lp_head"]) for x in seed_tsvs])), 2),
            "lp_imagenette_tap_sd": round(sample_sd([float(x["lp_head"]) for x in seed_tsvs]), 2),
        }
        for sp_k in ("shuf", "ninco", "dtd"):
            a1s = [float(x[f"{sp_k}_ssd1"]) for x in seed_tsvs]
            a10s = [float(x[f"{sp_k}_ssd10"]) for x in seed_tsvs]
            mdiff, dse, clo, chi = _multiseed_paired_auroc_diff(
                s1_id_l, s1_o_l[sp_k], s10_id_l, s10_o_l[sp_k], n_boot=2000, seed=2027,
            )
            r_tie.update({
                f"{sp_k}_ssd1": round(float(np.mean(a1s)), 4),
                f"{sp_k}_ssd1_se": round(sample_sd(a1s), 4),
                f"{sp_k}_ssd10": round(float(np.mean(a10s)), 4),
                f"{sp_k}_ssd10_se": round(sample_sd(a10s), 4),
                f"{sp_k}_diff_s1_minus_s10": round(mdiff, 4),
                f"{sp_k}_diff_se": round(dse, 4),
                f"{sp_k}_diff_ci_lo": round(clo, 4),
                f"{sp_k}_diff_ci_hi": round(chi, 4),
                f"{sp_k}_bold_winners": _winner_label(clo, chi),
            })
        tie_rows.append(r_tie)  # type: ignore[arg-type]

        if do_spec_va:
            id_m, sh_m, ni_m = np.mean(id_m_all, axis=0), np.mean(sh_m_all, axis=0), np.mean(ni_m_all, axis=0)
            id_sd, sh_sd, ni_sd = np.std(id_m_all, axis=0, ddof=1), np.std(sh_m_all, axis=0, ddof=1), np.std(ni_m_all, axis=0, ddof=1)
            sh_au, ni_au = np.mean(sh_au_all, axis=0), np.mean(ni_au_all, axis=0)
            sh_au_sd, ni_au_sd = np.std(sh_au_all, axis=0, ddof=1), np.std(ni_au_all, axis=0, ddof=1)
            for k_idx in range(64):
                spec_rows.append({
                    "model_key": m_key, "emb_dim": "64", "n_eval": "500", "sv_rank": str(k_idx + 1),
                    "id_mean": f"{round(float(id_m[k_idx]), 5)}", "id_se": f"{round(float(id_sd[k_idx]), 5)}",
                    "shuf_mean": f"{round(float(sh_m[k_idx]), 5)}", "shuf_se": f"{round(float(sh_sd[k_idx]), 5)}",
                    "ninco_mean": f"{round(float(ni_m[k_idx]), 5)}", "ninco_se": f"{round(float(ni_sd[k_idx]), 5)}",
                    "mn_mean": "", "mn_se": "", "gap_shuf_se": "", "gap_ninco_se": "", "gap_mn_se": "",
                    "shuf_auroc": f"{round(float(sh_au[k_idx]), 5)}", "shuf_auroc_sd": f"{round(float(sh_au_sd[k_idx]), 5)}",
                    "ninco_auroc": f"{round(float(ni_au[k_idx]), 5)}", "ninco_auroc_sd": f"{round(float(ni_au_sd[k_idx]), 5)}",
                    "mn_auroc": "",
                })
            for sp_lbl, kp in [("PatchShuf", "sh"), ("NINCO", "ni")]:
                va_rows.append({
                    "benchmark": f"{m_key}_3seed", "ood": sp_lbl, "num_views": "8", "n_eval": "200", "n_seeds": "3",
                    "plugin_auroc": f"{round(float(np.mean(va_acc[f'{kp}_pl'])), 4)}",
                    "plugin_uncertainty": f"{round(sample_sd(va_acc[f'{kp}_pl']), 4)}",
                    "view_mean_auroc": f"{round(float(np.mean(va_acc[f'{kp}_mn'])), 4)}",
                    "view_mean_uncertainty": f"{round(sample_sd(va_acc[f'{kp}_mn']), 4)}",
                    "eq4_lse_auroc": f"{round(float(np.mean(va_acc[f'{kp}_eq'])), 4)}",
                    "eq4_lse_uncertainty": f"{round(sample_sd(va_acc[f'{kp}_eq']), 4)}",
                })
        if do_zs:
            r_z: dict[str, object] = {"model_key": f"{m_key}_cls_3seed", "n_eval": 500}
            for k_s, vals in zs_acc.items():
                r_z[k_s] = round(float(np.mean(vals)), 4)
                r_z[f"{k_s}_se"] = round(sample_sd(vals), 4)
            zs_rows.append(r_z)  # type: ignore[arg-type]
        print(f"Completed 224^2 addons for {m_key}", flush=True)

    if not ties_only:
        write_tsv(spec_path, spec_rows)  # type: ignore[arg-type]
        write_tsv(va_path, va_rows)  # type: ignore[arg-type]
        write_tsv(zs_path, zs_rows)  # type: ignore[arg-type]
    write_tsv(tie_path, tie_rows)  # type: ignore[arg-type]


def run_cls_and_in1k_zeroshot(device: torch.device) -> None:
    """Compute 384D CLS full-val diagnostics across 5 3-seed arms and IN-1K N_fit=0 zero-shot baselines."""
    from jepa_score.pretrained_vits import (
        FeatureTapModule,
        PretrainedLeJEPAViT,
        load_dino_vit_in1k,
        load_dinov2_vit,
        load_ijepa_vit_in1k,
        load_lejepa_vit_in1k,
        load_official_dino_vit,
    )
    from run_spectral_and_crop_controls import _zero_shot_token_metrics

    img_tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    inet_val = datasets.Imagenette(root=str(DATA_DIR), split="val", size="320px", download=False, transform=img_tfm)
    val_all = _norm_imagenet(torch.stack([inet_val[i][0] for i in range(len(inet_val))])).to(device)

    cls_rows: list[dict[str, object]] = []
    for m_key, run_pref, proj_bn in [
        ("ref_h64", "native224_ref", True),
        ("ref_nobn_h64", "native224_nobn", False),
        ("ref_lam931_h64", "native224_lam931", True),
        ("ref_nobn_lam931_h64", "native224_nobn_lam931", False),
        ("ref_stopgrad_h64", "native224_stopgrad", True),
    ]:
        ckpts = [RESULTS_DIR / "checkpoints" / f"{run_pref}_s{sd}" / "epoch_200.pt" for sd in (42, 43, 44)]
        if not all(p.exists() for p in ckpts):
            continue
        rm_l, tr_l, ce_l = [], [], []
        for sd, p in zip((42, 43, 44), ckpts):
            ck = torch.load(p, map_location="cpu", weights_only=False)
            raw_m = PretrainedLeJEPAViT(384, 12, 6, 16, 224, 64, projector_bn=proj_bn)
            raw_m.load_state_dict(ck["model"])
            cls_mod = FeatureTapModule(raw_m.fused_eval_copy().to(device), "cls")
            with torch.no_grad():
                zc = torch.cat([cls_mod(val_all[i : i + 64]).float().cpu() for i in range(0, len(val_all), 64)]).numpy()
            rm_v = float(rankme(zc))
            tr_v = float(np.trace(np.cov(zc, rowvar=False))) / 384.0
            ce_v = float(covariance_error(zc))
            rm_l.append(rm_v)
            tr_l.append(tr_v)
            ce_l.append(ce_v)
            cls_rows.append({
                "model_key": f"{run_pref}_s{sd}", "seed": str(sd), "n_val": len(val_all), "emb_dim": 384,
                "cls_rankme_fullval": round(rm_v, 4), "cls_rankme_fullval_sd": "",
                "cls_tr_cov_per_d_fullval": round(tr_v, 4), "cls_tr_cov_per_d_fullval_sd": "",
                "cls_cov_err_fullval": round(ce_v, 4), "cls_cov_err_fullval_sd": "",
            })
            del cls_mod
        cls_rows.append({
            "model_key": m_key, "seed": "mean_sd", "n_val": len(val_all), "emb_dim": 384,
            "cls_rankme_fullval": round(float(np.mean(rm_l)), 4),
            "cls_rankme_fullval_sd": round(sample_sd(rm_l), 4),
            "cls_tr_cov_per_d_fullval": round(float(np.mean(tr_l)), 4),
            "cls_tr_cov_per_d_fullval_sd": round(sample_sd(tr_l), 4),
            "cls_cov_err_fullval": round(float(np.mean(ce_l)), 4),
            "cls_cov_err_fullval_sd": round(sample_sd(ce_l), 4),
        })
        print(f"CLS diag {m_key}: RankMe={np.mean(rm_l):.2f}+/-{sample_sd(rm_l):.2f} CovErr={np.mean(ce_l):.3f}", flush=True)
    del val_all
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if cls_rows:
        write_tsv(RESULTS_DIR / "native224_cls_diagnostics_3seed.tsv", cls_rows)

    in1k_val = DATA_DIR / "imagenet-1k" / "val"
    if not in1k_val.exists():
        return
    id_ds = datasets.ImageFolder(str(in1k_val), transform=img_tfm)
    fit_set = set(int(i) for i in stratified_indices(id_ds.targets, 45000, seed=2027))
    eval_idx = np.array([i for i in range(len(id_ds)) if i not in fit_set], dtype=np.int64)
    eval_targets = np.asarray(id_ds.targets, dtype=np.int64)[eval_idx]
    id1000_idx = eval_idx[stratified_indices(eval_targets, 1000, seed=2028)]
    id1000 = _norm_imagenet(torch.stack([id_ds[int(i)][0] for i in id1000_idx])).to(device)

    ninco_ds = datasets.ImageFolder(str(DATA_DIR / "NINCO" / "NINCO_OOD_classes"), transform=img_tfm)
    ni500_idx = stratified_indices(ninco_ds.targets, 500, seed=2027)
    ni500 = _norm_imagenet(torch.stack([ninco_ds[int(i)][0] for i in ni500_idx])).to(device)

    in1k_zs_rows: list[dict[str, object]] = []
    for m_key, b_fn in [
        ("lejepa_s_cls", lambda: load_lejepa_vit_in1k("s16")),
        ("lejepa_b_cls", lambda: load_lejepa_vit_in1k("b16")),
        ("dino1_s_cls", lambda: load_official_dino_vit("dino_vits16")),
        ("dino_s_cls", lambda: load_dino_vit_in1k("s16")),
        ("ijepa_h_patch", lambda: load_ijepa_vit_in1k("facebook/ijepa_vith14_1k")),
        ("dinov2_s_cls", lambda: load_dinov2_vit("dinov2_vits14")),
    ]:
        bk = b_fn().to(device).eval()
        id_m = _zero_shot_token_metrics(bk, id1000)
        oo_m = _zero_shot_token_metrics(bk, ni500)
        row: dict[str, object] = {"model_key": m_key, "n_id_eval": 1000, "n_ood_eval": 500, "ood": "NINCO"}
        for sc_name in ("zero_rad", "preln_norm", "patch_coherence", "patch_dispersion"):
            est, se = bootstrap_auroc_se(id_m[sc_name], oo_m[sc_name], n_boot=2000, seed=71)
            row[f"ninco_{sc_name}"] = round(est, 4)
            row[f"ninco_{sc_name}_se"] = round(se, 4)
        in1k_zs_rows.append(row)
        print(
            f"IN1K N_fit=0 {m_key:15s} | 0rad={row['ninco_zero_rad']:.3f} +||h_pre||={row['ninco_preln_norm']:.3f} disp={row['ninco_patch_dispersion']:.3f}",
            flush=True,
        )
        del bk
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_tsv(RESULTS_DIR / "zero_shot_imagenet1k.tsv", in1k_zs_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--part",
        choices=[
            "all", "u_se", "fullval", "blur", "views", "spectra",
            "ref_spectra", "ablation224_addons", "fix_ties_only", "cls_and_in1k_zeroshot",
        ],
        default="all",
    )
    args = parser.parse_args()
    if args.part in {"all", "u_se"}:
        recompute_foundation_u_se()
    device = get_device()
    if args.part in {"all", "fullval"}:
        run_fullval_diagnostics(device)
    if args.part in {"all", "blur"}:
        run_upsampling_blur_control(device)
    if args.part in {"all", "views"}:
        run_view_averaged_jepa(device)
    if args.part in {"all", "spectra"}:
        run_singular_spectra_curves(device)
    if args.part == "ref_spectra":
        run_ref_h64_spectrum(device)
    if args.part == "ablation224_addons":
        run_ablation224_addons(device)
    if args.part == "fix_ties_only":
        run_ablation224_addons(device, ties_only=True)
    if args.part == "cls_and_in1k_zeroshot":
        run_cls_and_in1k_zeroshot(device)


if __name__ == "__main__":
    main()
