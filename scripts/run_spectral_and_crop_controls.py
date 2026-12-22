#!/usr/bin/env python3
"""Spectral, LayerNorm-rank, zero-shot, and CIFAR-10 area-crop evaluations."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import Subset
from torchvision import datasets, transforms

from jepa_score.jacobian import (
    SV_FLOOR,
    BackboneFeatureModule,
    eval_vit_vjp_spectrum,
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
from jepa_score.models import CIFARResNet18
from jepa_score.pretrained_vits import (
    FeatureTapModule,
    PretrainedIJEPAViT,
    PretrainedLeJEPAViT,
    load_dino_vit_in1k,
    load_dinov2_vit,
    load_ijepa_vit_in1k,
    load_lejepa_vit_in1k,
    load_official_dino_vit,
)
from jepa_score.sigreg import lejepa_loss
from run_diagnostic_controls import _imagenet_global_views_batch, _mc_eq4_score
from run_extended_vision import (
    _load_native_224_ood,
    _norm_imagenet,
    cosine_warmup_lr,
    fit_normed_linear_probe,
    knn20_accuracy,
    run_fmnist_same_layer,
)
from run_feature_space_controls import (
    imagenet_protocol,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"  Saved {path} ({len(rows)} rows)", flush=True)


def ssl_rgb_area_crop_views(
    x: torch.Tensor,
    min_area_scale: float,
    use_color: bool,
    num_views: int = 2,
    noise_std: float = 0.02,
) -> torch.Tensor:
    """True area-fraction RandomResizedCrop (`sw = sh = sqrt(area_frac)`) on 32x32 CIFAR-10."""
    bsz, _, _, _ = x.shape
    tot = num_views * bsz
    dev = x.device
    xr = x.repeat(num_views, 1, 1, 1)
    xr = torch.where(torch.rand(tot, 1, 1, 1, device=dev) < 0.5, xr.flip(-1), xr)

    area_frac = min_area_scale + (1.0 - min_area_scale) * torch.rand(tot, device=dev)
    sc = torch.sqrt(area_frac)
    max_t = 1.0 - sc
    theta = torch.zeros(tot, 2, 3, device=dev)
    theta[:, 0, 0] = sc
    theta[:, 1, 1] = sc
    theta[:, 0, 2] = (torch.rand(tot, device=dev) * 2.0 - 1.0) * max_t
    theta[:, 1, 2] = (torch.rand(tot, device=dev) * 2.0 - 1.0) * max_t
    aug = F.grid_sample(
        xr, F.affine_grid(theta, list(xr.shape), align_corners=False), mode="bilinear", padding_mode="border", align_corners=False
    )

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


def run_cifar10_area_crop_and_views(device: torch.device) -> None:
    """Run 3-seed 200-ep CIFARResNet18 with true area-scale crops + converged MC view-averaging."""
    print("\n=== CIFAR-10 Area-Scale Crop Control + Converged View-Averaging ===", flush=True)
    tfm = transforms.ToTensor()
    c10_tr = datasets.CIFAR10(root=str(DATA_DIR), train=True, download=False, transform=tfm)
    c10_te = datasets.CIFAR10(root=str(DATA_DIR), train=False, download=False, transform=tfm)
    c100_te = datasets.CIFAR100(root=str(DATA_DIR), train=False, download=False, transform=tfm)
    svhn_te = datasets.SVHN(root=str(DATA_DIR), split="test", download=False, transform=tfm)
    mn_te = datasets.MNIST(root=str(DATA_DIR), train=False, download=False, transform=tfm)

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
    id_ev = x_te_all[torch.from_numpy(stratified_indices(c10_te.targets, n_ev, seed=2027)).to(device)]
    c100_ev = (
        torch.from_numpy(c100_te.data[stratified_indices(c100_te.targets, n_ev, seed=2027)]).permute(0, 3, 1, 2).float()
        / 255.0
        * 2.0
        - 1.0
    ).to(device)
    svhn_ev = (torch.from_numpy(svhn_te.data[stratified_indices(svhn_te.labels, n_ev, seed=2027)]).float() / 255.0 * 2.0 - 1.0).to(device)
    mn_ev = F.interpolate(
        ((mn_te.data[stratified_indices(mn_te.targets.numpy(), n_ev, seed=2027)].float().unsqueeze(1) / 255.0) * 2.0 - 1.0).repeat(1, 3, 1, 1),
        size=(32, 32),
        mode="bilinear",
        align_corners=False,
    ).to(device)
    shuf_ev = make_patch_shuffled(id_ev, grid=4, seed=888)
    y_bin = np.concatenate([np.ones(n_ev), np.zeros(n_ev)])
    y_bin_200 = np.concatenate([np.ones(200), np.zeros(200)])

    def _au(a: np.ndarray, b: np.ndarray) -> float:
        return float(roc_auc_score(y_bin, np.concatenate([a, b])))

    bsz, steps, warmup, lam_ref = 1024, 9680, 480, 0.004
    c_scale = (1.0 - lam_ref) + bsz * lam_ref
    lam_eff = (bsz * lam_ref) / c_scale
    configs = [
        ("area035_nocolor_0.80", 0.35, False),
        ("area035_color_0.80", 0.35, True),
    ]
    rows: list[dict[str, object]] = []
    view_acc: dict[str, dict[str, list[float]]] = {
        "CIFAR10_ResNet18_200ep_area035": {"sv_pl": [], "sv_mn": [], "sv_eq": [], "sh_pl": [], "sh_mn": [], "sh_eq": []},
    }
    for tag, min_area, use_color in configs:
        t0 = time.perf_counter()
        lp_h_l, lp_z_l, knn20_l, rm_l, ce_l, mstar_l = [], [], [], [], [], []
        mets: dict[str, list[float]] = {
            f"{ds_k}_{sc_k}": []
            for ds_k in ("svhn", "c100", "mn", "shuf")
            for sc_k in ("z_f32", "z_top1", "z_mstar", "z_gauss", "z_maha", "z_ssd10", "z_knn", "h_vjp16", "h_ssd10")
        }
        for sd in (42, 43, 44):
            torch.manual_seed(sd)
            net = CIFARResNet18(emb_dim=32, proj_hidden=512, channels=(32, 64, 128, 256)).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=4e-3, betas=(0.9, 0.95), eps=1e-10 * c_scale, weight_decay=5e-4, fused=(device.type == "cuda"))
            net.train()
            for st in range(steps):
                opt.param_groups[0]["lr"] = cosine_warmup_lr(st, steps, warmup, 4e-3)
                ix = torch.randint(0, len(x_tr), (bsz,), device=device)
                views = ssl_rgb_area_crop_views(x_tr[ix], min_area_scale=min_area, use_color=use_color, num_views=2)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    zv = net(views).float().reshape(2, bsz, 32)
                loss, _ = lejepa_loss(zv, lam=lam_ref, num_slices=256, num_knots=33, pred_reduce="mean", scale_by_batch=True, return_stats=False)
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
            ssd_h = fit_ssd_kmeans_mahalanobis_scorer(h_fit, n_clusters=10, reg=0.1, l2_normalize=True, seed=sd)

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

            for ds_k, x_o in [("svhn", svhn_ev), ("c100", c100_ev), ("mn", mn_ev), ("shuf", shuf_ev)]:
                z_o, sv_z_o = exact_sv_and_z(fused, x_o, chunk_size=32)
                lz_o = np.log(sv_z_o)
                gz_o = -0.5 * np.sum(z_o**2, axis=-1)
                h_o, sv_h_o = eval_vit_vjp_spectrum(h_mod, x_o, num_probes=16, batch_size=64, probes=vjp_h_u)
                vh_o = np.log(sv_h_o).sum(1) * (256.0 / 16.0)
                mets[f"{ds_k}_z_f32"].append(_au(lz_id.sum(1), lz_o.sum(1)))
                mets[f"{ds_k}_z_top1"].append(_au(lz_id[:, 0], lz_o[:, 0]))
                mets[f"{ds_k}_z_mstar"].append(_au(lz_id[:, :m_star].sum(1), lz_o[:, :m_star].sum(1)))
                mets[f"{ds_k}_z_gauss"].append(_au(gz_id, gz_o))
                mets[f"{ds_k}_z_maha"].append(_au(maha_z(z_id), maha_z(z_o)))
                mets[f"{ds_k}_z_ssd10"].append(_au(ssd_z(z_id), ssd_z(z_o)))
                mets[f"{ds_k}_z_knn"].append(_au(knn_z(z_id), knn_z(z_o)))
                mets[f"{ds_k}_h_vjp16"].append(_au(vh_id, vh_o))
                mets[f"{ds_k}_h_ssd10"].append(_au(ssd_h(h_id), ssd_h(h_o)))

            if tag == "area035_color_0.80":
                torch.manual_seed(7000 + sd)
                id200, sv200, sh200 = id_ev[:200], svhn_ev[:200], shuf_ev[:200]
                s_id_pl = lz_id[:200].sum(1)
                s_sv_pl = np.log(exact_sv_and_z(fused, sv200, chunk_size=32)[1]).sum(1)
                s_sh_pl = np.log(exact_sv_and_z(fused, sh200, chunk_size=32)[1]).sum(1)
                vw_id = ssl_rgb_area_crop_views(id200, 0.35, True, num_views=16).reshape(16, 200, 3, 32, 32)
                vw_sv = ssl_rgb_area_crop_views(sv200, 0.35, True, num_views=16).reshape(16, 200, 3, 32, 32)
                vw_sh = ssl_rgb_area_crop_views(sh200, 0.35, True, num_views=16).reshape(16, 200, 3, 32, 32)
                m_id = np.stack([np.log(exact_sv_and_z(fused, vw_id[v], chunk_size=32)[1]).sum(1) for v in range(16)], axis=0)
                m_sv = np.stack([np.log(exact_sv_and_z(fused, vw_sv[v], chunk_size=32)[1]).sum(1) for v in range(16)], axis=0)
                m_sh = np.stack([np.log(exact_sv_and_z(fused, vw_sh[v], chunk_size=32)[1]).sum(1) for v in range(16)], axis=0)
                va = view_acc["CIFAR10_ResNet18_200ep_area035"]
                va["sv_pl"].append(float(roc_auc_score(y_bin_200, np.concatenate([s_id_pl, s_sv_pl]))))
                va["sv_mn"].append(float(roc_auc_score(y_bin_200, np.concatenate([m_id.mean(0), m_sv.mean(0)]))))
                va["sv_eq"].append(float(roc_auc_score(y_bin_200, np.concatenate([_mc_eq4_score(m_id), _mc_eq4_score(m_sv)]))))
                va["sh_pl"].append(float(roc_auc_score(y_bin_200, np.concatenate([s_id_pl, s_sh_pl]))))
                va["sh_mn"].append(float(roc_auc_score(y_bin_200, np.concatenate([m_id.mean(0), m_sh.mean(0)]))))
                va["sh_eq"].append(float(roc_auc_score(y_bin_200, np.concatenate([_mc_eq4_score(m_id), _mc_eq4_score(m_sh)]))))

        r: dict[str, object] = {
            "setting": tag,
            "min_area_scale": min_area,
            "min_linear_scale": round(math.sqrt(min_area), 4),
            "use_color": use_color,
            "lam_eff": round(lam_eff, 4),
            "lp_h": round(float(np.mean(lp_h_l)), 2),
            "lp_h_sd": round(sample_sd(lp_h_l), 2),
            "lp_z": round(float(np.mean(lp_z_l)), 2),
            "lp_z_sd": round(sample_sd(lp_z_l), 2),
            "knn20": round(float(np.mean(knn20_l)), 2),
            "rankme_z": round(float(np.mean(rm_l)), 2),
            "rankme_z_sd": round(sample_sd(rm_l), 2),
            "cov_err_z": round(float(np.mean(ce_l)), 3),
            "cov_err_z_sd": round(sample_sd(ce_l), 3),
            "m_star_mean": round(float(np.mean(mstar_l)), 2),
        }
        for k_m, vals in mets.items():
            r[k_m] = round(float(np.mean(vals)), 4)
            r[f"{k_m}_sd"] = round(sample_sd(vals), 4)
        rows.append(r)
        print(
            f"  {tag:24s} | LP={r['lp_h']:.1f}% | RM={r['rankme_z']:.1f}/32 | "
            f"SVHN={r['svhn_z_f32']:.3f} | Shuf={r['shuf_z_f32']:.3f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
    write_tsv(RESULTS_DIR / "cifar10_crop_area_control.tsv", rows)

    # Also append converged CIFARResNet18 + 3-seed Ref-H64 view-averaging to view_averaged_jepa_score.tsv
    va_path = RESULTS_DIR / "view_averaged_jepa_score.tsv"
    prior_va = []
    if va_path.exists():
        with va_path.open() as f:
            prior_va = [
                r
                for r in csv.DictReader(f, delimiter="\t")
                if r["benchmark"] not in {"CIFAR10_ResNet18_200ep_area035", "ref_h64_3seed"}
            ]
    va = view_acc["CIFAR10_ResNet18_200ep_area035"]
    for sp_lbl, kp in [("SVHN", "sv"), ("PatchShuf", "sh")]:
        prior_va.append(
            {
                "benchmark": "CIFAR10_ResNet18_200ep_area035",
                "ood": sp_lbl,
                "num_views": 16,
                "n_eval": 200,
                "n_seeds": 3,
                "plugin_auroc": round(float(np.mean(va[f"{kp}_pl"])), 4),
                "plugin_uncertainty": round(sample_sd(va[f"{kp}_pl"]), 4),
                "view_mean_auroc": round(float(np.mean(va[f"{kp}_mn"])), 4),
                "view_mean_uncertainty": round(sample_sd(va[f"{kp}_mn"]), 4),
                "eq4_lse_auroc": round(float(np.mean(va[f"{kp}_eq"])), 4),
                "eq4_lse_uncertainty": round(sample_sd(va[f"{kp}_eq"]), 4),
            }
        )
    ckpts = [RESULTS_DIR / "checkpoints" / f"native224_ref_s{sd}" / "epoch_200.pt" for sd in (42, 43, 44)]
    if all(p.exists() for p in ckpts):
        img_tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
        inet_val = datasets.Imagenette(root=str(DATA_DIR), split="val", size="320px", download=False, transform=img_tfm)
        id_01 = torch.stack([inet_val[int(i)][0] for i in stratified_indices([s[1] for s in inet_val._samples], 200, seed=2027)])
        sh_01 = make_patch_shuffled(id_01, grid=4, seed=777)
        ni_01 = dict(_load_native_224_ood(img_tfm, n_ev=200))["ninco"]
        vw_id = [v.to(device) for v in _imagenet_global_views_batch(id_01, num_views=8, seed=3001)]
        vw_sh = [v.to(device) for v in _imagenet_global_views_batch(sh_01, num_views=8, seed=3002)]
        vw_ni = [v.to(device) for v in _imagenet_global_views_batch(ni_01, num_views=8, seed=3003)]
        id_224, sh_224, ni_224 = _norm_imagenet(id_01).to(device), _norm_imagenet(sh_01).to(device), _norm_imagenet(ni_01).to(device)
        u64 = make_orthonormal_probes(64, 64, seed=77)
        ref_va: dict[str, list[float]] = {"sh_pl": [], "sh_mn": [], "sh_eq": [], "ni_pl": [], "ni_mn": [], "ni_eq": []}
        for p in ckpts:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            raw_m = PretrainedLeJEPAViT(384, 12, 6, 16, 224, 64, projector_bn=True)
            raw_m.load_state_dict(ck["model"])
            mod = FeatureTapModule(raw_m.fused_eval_copy().to(device), "head")
            s_id_c = np.log(eval_vit_vjp_spectrum(mod, id_224, num_probes=64, batch_size=25, probes=u64)[1]).sum(1)
            s_sh_c = np.log(eval_vit_vjp_spectrum(mod, sh_224, num_probes=64, batch_size=25, probes=u64)[1]).sum(1)
            s_ni_c = np.log(eval_vit_vjp_spectrum(mod, ni_224, num_probes=64, batch_size=25, probes=u64)[1]).sum(1)
            s_id_v = np.stack([np.log(eval_vit_vjp_spectrum(mod, vw, num_probes=64, batch_size=25, probes=u64)[1]).sum(1) for vw in vw_id], axis=0)
            s_sh_v = np.stack([np.log(eval_vit_vjp_spectrum(mod, vw, num_probes=64, batch_size=25, probes=u64)[1]).sum(1) for vw in vw_sh], axis=0)
            s_ni_v = np.stack([np.log(eval_vit_vjp_spectrum(mod, vw, num_probes=64, batch_size=25, probes=u64)[1]).sum(1) for vw in vw_ni], axis=0)
            for kp, sc_o, sv_o in [("sh", s_sh_c, s_sh_v), ("ni", s_ni_c, s_ni_v)]:
                ref_va[f"{kp}_pl"].append(float(roc_auc_score(y_bin_200, np.concatenate([s_id_c, sc_o]))))
                ref_va[f"{kp}_mn"].append(float(roc_auc_score(y_bin_200, np.concatenate([s_id_v.mean(0), sv_o.mean(0)]))))
                ref_va[f"{kp}_eq"].append(float(roc_auc_score(y_bin_200, np.concatenate([_mc_eq4_score(s_id_v), _mc_eq4_score(sv_o)]))))
            del mod
        for sp_lbl, kp in [("PatchShuf", "sh"), ("NINCO", "ni")]:
            prior_va.append(
                {
                    "benchmark": "ref_h64_3seed",
                    "ood": sp_lbl,
                    "num_views": 8,
                    "n_eval": 200,
                    "n_seeds": 3,
                    "plugin_auroc": round(float(np.mean(ref_va[f"{kp}_pl"])), 4),
                    "plugin_uncertainty": round(sample_sd(ref_va[f"{kp}_pl"]), 4),
                    "view_mean_auroc": round(float(np.mean(ref_va[f"{kp}_mn"])), 4),
                    "view_mean_uncertainty": round(sample_sd(ref_va[f"{kp}_mn"]), 4),
                    "eq4_lse_auroc": round(float(np.mean(ref_va[f"{kp}_eq"])), 4),
                    "eq4_lse_uncertainty": round(sample_sd(ref_va[f"{kp}_eq"]), 4),
                }
            )
    write_tsv(va_path, prior_va)
def _make_preln_copy(model: nn.Module) -> nn.Module:
    """Return an eval copy with terminal LayerNorm replaced by Identity so A = J J^T > 0."""
    mc = copy.deepcopy(model).eval()
    if isinstance(mc, FeatureTapModule) and mc.tap == "cls":
        mc.base.norm = nn.Identity()  # type: ignore[assignment]
    elif isinstance(mc, PretrainedIJEPAViT):
        mc.hf_model.layernorm = nn.Identity()
    elif hasattr(mc, "norm") and isinstance(mc.norm, nn.LayerNorm):
        mc.norm = nn.Identity()
    else:
        raise ValueError(f"Unsupported model for pre-LN copy: {type(mc)}")
    return mc


class _IJEPAPostLN64(nn.Module):
    """Run frozen I-JEPA encoder in float32 and terminal LayerNorm + mean-pool in float64."""

    def __init__(self, base: PretrainedIJEPAViT) -> None:
        super().__init__()
        self.hf_model = base.hf_model
        self.emb_dim = base.emb_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        captured: list[torch.Tensor] = []
        ln = self.hf_model.layernorm
        handle = ln.register_forward_pre_hook(lambda _m, inp: captured.append(inp[0]))
        try:
            _ = self.hf_model(pixel_values=x)
        finally:
            handle.remove()
        seq_pre = captured[0].to(torch.float64)
        out64 = F.layer_norm(
            seq_pre,
            (self.emb_dim,),
            ln.weight.to(torch.float64),
            ln.bias.to(torch.float64),
            ln.eps,
        )
        return out64.mean(dim=1)


@torch.no_grad()
def _zero_shot_token_metrics(backbone: nn.Module, imgs: torch.Tensor, batch_size: int = 32) -> dict[str, np.ndarray]:
    """Compute N_fit = 0 single-image zero-shot OOD scores: post-LN radial, pre-LN norm, and patch dispersion."""
    dev = next(backbone.parameters()).device
    rad_l, pre_norm_l, patch_disp_l = [], [], []
    for i in range(0, len(imgs), batch_size):
        xb = imgs[i : i + batch_size].to(dev)
        if isinstance(backbone, PretrainedLeJEPAViT):
            bsz = xb.shape[0]
            seq = torch.cat([backbone.cls_token.expand(bsz, -1, -1), backbone.patch_embed(xb)], dim=1) + backbone.pos_embed
            for blk in backbone.blocks:
                seq = blk(seq)
            pre_vec = seq[:, 0]
            norm_seq = backbone.norm(seq)
            post_vec = norm_seq[:, 0]
            patches = norm_seq[:, 1:]
        elif isinstance(backbone, PretrainedIJEPAViT):
            captured: list[torch.Tensor] = []
            h = backbone.hf_model.layernorm.register_forward_pre_hook(lambda _m, inp: captured.append(inp[0]))
            out = backbone.hf_model(pixel_values=xb).last_hidden_state
            h.remove()
            pre_vec = captured[0].mean(dim=1)
            post_vec = out.mean(dim=1)
            patches = out
        elif hasattr(backbone, "forward_features"):
            fd = backbone.forward_features(xb)
            pre_vec = fd["x_prenorm"][:, 0]
            post_vec = fd["x_norm_clstoken"]
            patches = fd["x_norm_patchtokens"]
        elif hasattr(backbone, "prepare_tokens"):
            seq = backbone.prepare_tokens(xb)
            for blk in backbone.blocks:
                seq = blk(seq)
            pre_vec = seq[:, 0]
            norm_seq = backbone.norm(seq)
            post_vec = norm_seq[:, 0]
            patches = norm_seq[:, 1:]
        else:
            raise ValueError(f"Unsupported ViT backbone: {type(backbone)}")

        rad_l.append((-0.5 * post_vec.float().pow(2).sum(dim=-1)).cpu().numpy())
        pre_norm_l.append(pre_vec.float().norm(dim=-1).cpu().numpy())
        p_hat = F.normalize(patches.float(), dim=-1)
        mean_dir = F.normalize(p_hat.mean(dim=1, keepdim=True), dim=-1)
        # Concentration of spatial patch tokens around the image mean direction (higher = more coherent object)
        patch_conc = (p_hat * mean_dir).sum(dim=-1).mean(dim=-1)
        patch_disp_l.append(patch_conc.cpu().numpy())

    pre_n = np.concatenate(pre_norm_l)
    p_conc = np.concatenate(patch_disp_l)
    return {
        "zero_rad": np.concatenate(rad_l),
        "preln_norm": pre_n,
        "neg_preln_norm": -pre_n,
        "patch_coherence": p_conc,
        "patch_dispersion": -p_conc,
    }


def run_dino_and_zeroshot(device: torch.device) -> None:
    """Evaluate official Caron et al. (2021) DINO-S/16, I-JEPA on IN-1K, and N_fit=0 zero-shot baselines."""
    print("\n=== Official DINO-S/16 (Caron 2021) + I-JEPA IN-1K + N_fit=0 Baselines ===", flush=True)
    img_tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    inet_tr = datasets.Imagenette(root=str(DATA_DIR), split="train", size="320px", download=False, transform=img_tfm)
    inet_val = datasets.Imagenette(root=str(DATA_DIR), split="val", size="320px", download=False, transform=img_tfm)
    tr_targets = [s[1] for s in inet_tr._samples]
    val_targets = [s[1] for s in inet_val._samples]

    fit_idx = stratified_indices(tr_targets, 1000, seed=2027)
    ev_idx = stratified_indices(val_targets, 500, seed=2027)
    id_fit = _norm_imagenet(torch.stack([inet_tr[int(i)][0] for i in fit_idx])).to(device)
    id_ev_01 = torch.stack([inet_val[int(i)][0] for i in ev_idx])
    id_ev = _norm_imagenet(id_ev_01).to(device)
    shuf_ev = _norm_imagenet(make_patch_shuffled(id_ev_01, grid=4, seed=777)).to(device)
    native_ood = {k: _norm_imagenet(v).to(device) for k, v in _load_native_224_ood(img_tfm, n_ev=500)}

    # 1. Official Caron et al. (2021) DINO-S/16 fullval diagnostics + Imagenette probe + OOD
    dino1 = load_official_dino_vit("dino_vits16").to(device).eval()
    val_loader = torch.utils.data.DataLoader(inet_val, batch_size=64, shuffle=False, num_workers=4)
    z_fullval = np.concatenate([dino1(_norm_imagenet(b[0]).to(device)).float().cpu().numpy() for b in val_loader], axis=0)
    tr_loader = torch.utils.data.DataLoader(inet_tr, batch_size=64, shuffle=False, num_workers=4)
    z_fulltr = torch.cat([dino1(_norm_imagenet(b[0]).to(device)).float().cpu() for b in tr_loader], dim=0)
    lp_dino1 = fit_normed_linear_probe(
        z_fulltr.to(device),
        torch.tensor(tr_targets, device=device),
        torch.from_numpy(z_fullval).to(device),
        torch.tensor(val_targets, device=device),
    ) * 100.0
    print(f"  Official DINO-S/16 (Caron 2021): Imagenette LP={lp_dino1:.2f}%, RankMe={rankme(z_fullval):.2f}, CovErr={covariance_error(z_fullval):.4f}", flush=True)

    fv_path = RESULTS_DIR / "foundation_diagnostics_fullval.tsv"
    fv_rows = [r for r in csv.DictReader(fv_path.open(), delimiter="\t") if r["model_key"] != "dino1_s_cls"]
    cov_fv = np.cov(z_fullval, rowvar=False)
    d_fv = z_fullval.shape[1]
    tr_per_d = float(np.trace(cov_fv) / d_fv)
    fv_rows.append(
        {
            "model_key": "dino1_s_cls",
            "emb_dim": d_fv,
            "n_samples": len(z_fullval),
            "rankme": round(rankme(z_fullval), 2),
            "tr_cov_per_d": round(tr_per_d, 4),
            "cov_err": round(covariance_error(z_fullval), 4),
            "corr_err_unit_scale": round(float(np.linalg.norm(cov_fv / max(tr_per_d, 1e-12) - np.eye(d_fv), ord="fro") / math.sqrt(d_fv)), 4),
            "wishart_floor_rms": round(math.sqrt((d_fv + 1.0) / len(z_fullval)), 4),
        }
    )
    write_tsv(fv_path, fv_rows)

    # Evaluate official DINO-S/16 on Imagenette OOD (matching foundation_jepa_vits.tsv)
    u_list = [make_orthonormal_probes(384, 16, seed=77 + r_i) for r_i in range(5)]
    with torch.no_grad():
        z_fit_np = torch.cat([dino1(id_fit[i : i + 50]).cpu() for i in range(0, len(id_fit), 50)]).numpy()
    maha_fn = fit_mahalanobis_scorer(z_fit_np, reg=0.1)
    ssd_fn = fit_ssd_kmeans_mahalanobis_scorer(z_fit_np, n_clusters=10, reg=0.1, l2_normalize=True, seed=0)
    knn_fn = fit_knn_scorer(z_fit_np, k=50, l2_normalize=True)
    id_draws, id_t1_draws = [], []
    z_id_np = None
    for u_m in u_list:
        zc, svc = eval_vit_vjp_spectrum(dino1, id_ev, num_probes=16, batch_size=25, probes=u_m)
        if z_id_np is None:
            z_id_np = zc
        id_draws.append(np.log(svc).sum(1) * (384.0 / 16.0))
        id_t1_draws.append(np.log(svc[:, 0]))
    assert z_id_np is not None
    dino1_row: dict[str, object] = {
        "model_key": "dino1_vits16_cls384",
        "label": "Official DINO ViT-S/16 (Caron 2021, no KoLeo)",
        "emb_dim": 384,
        "lp_imagenette": round(lp_dino1, 2),
        "rankme_fullval": round(rankme(z_fullval), 2),
        "tr_cov_per_d_fullval": round(tr_per_d, 4),
        "cov_err_fullval": round(covariance_error(z_fullval), 4),
    }
    for bi, (sp_k, x_o) in enumerate([("shuf", shuf_ev), ("ninco", native_ood["ninco"]), ("dtd", native_ood["dtd"]), ("inat", native_ood["inat"])]):
        o_draws, o_t1_draws = [], []
        z_o_np = None
        for u_m in u_list:
            zoc, svoc = eval_vit_vjp_spectrum(dino1, x_o, num_probes=16, batch_size=25, probes=u_m)
            if z_o_np is None:
                z_o_np = zoc
            o_draws.append(np.log(svoc).sum(1) * (384.0 / 16.0))
            o_t1_draws.append(np.log(svoc[:, 0]))
        assert z_o_np is not None
        j_ests, j_ses, t_ests, t_ses = [], [], [], []
        for ri in range(5):
            je, js = bootstrap_auroc_se(id_draws[ri], o_draws[ri], n_boot=500, seed=100 * bi + ri)
            te, ts = bootstrap_auroc_se(id_t1_draws[ri], o_t1_draws[ri], n_boot=500, seed=200 * bi + ri)
            j_ests.append(je); j_ses.append(js); t_ests.append(te); t_ses.append(ts)
        dino1_row[f"{sp_k}_jepa"] = round(float(np.mean(j_ests)), 4)
        dino1_row[f"{sp_k}_jepa_se"] = round(math.hypot(float(np.mean(j_ses)), sample_sd(j_ests) / math.sqrt(5)), 4)
        dino1_row[f"{sp_k}_top1"] = round(float(np.mean(t_ests)), 4)
        dino1_row[f"{sp_k}_top1_se"] = round(math.hypot(float(np.mean(t_ses)), sample_sd(t_ests) / math.sqrt(5)), 4)
        for m_k, fn in [
            ("gauss", lambda z: -0.5 * np.sum(z**2, axis=-1)),
            ("maha", maha_fn),
            ("ssd10", ssd_fn),
            ("knn", knn_fn),
        ]:
            est, se = bootstrap_auroc_se(fn(z_id_np), fn(z_o_np), n_boot=500, seed=10 * bi + 4)
            dino1_row[f"{sp_k}_{m_k}"] = round(est, 4)
            dino1_row[f"{sp_k}_{m_k}_se"] = round(se, 4)
    write_tsv(RESULTS_DIR / "official_dino_vits16.tsv", [dino1_row])
    del dino1
    torch.cuda.empty_cache()

    # 2. N_fit = 0 zero-shot baselines across all ViT backbones on Imagenette (PatchShuf, NINCO, DTD)
    zs_rows: list[dict[str, object]] = []
    zs_specs = [
        ("lejepa_s_cls", lambda: load_lejepa_vit_in1k("s16")),
        ("lejepa_b_cls", lambda: load_lejepa_vit_in1k("b16")),
        ("dino1_s_cls", lambda: load_official_dino_vit("dino_vits16")),
        ("dino_s_cls", lambda: load_dino_vit_in1k("s16")),
        ("ijepa_h_patch", lambda: load_ijepa_vit_in1k("facebook/ijepa_vith14_1k")),
        ("dinov2_s_cls", lambda: load_dinov2_vit("dinov2_vits14")),
    ]
    for m_key, b_fn in zs_specs:
        bk = b_fn().to(device).eval()
        id_m = _zero_shot_token_metrics(bk, id_ev)
        r_zs: dict[str, object] = {"model_key": m_key, "n_eval": 500}
        for sp_k, x_o in [("shuf", shuf_ev), ("ninco", native_ood["ninco"]), ("dtd", native_ood["dtd"]), ("inat", native_ood["inat"])]:
            oo_m = _zero_shot_token_metrics(bk, x_o)
            for sc_name in ("zero_rad", "preln_norm", "neg_preln_norm", "patch_coherence", "patch_dispersion"):
                est, se = bootstrap_auroc_se(id_m[sc_name], oo_m[sc_name], n_boot=1000, seed=71)
                r_zs[f"{sp_k}_{sc_name}"] = round(est, 4)
                r_zs[f"{sp_k}_{sc_name}_se"] = round(se, 4)
        zs_rows.append(r_zs)
        print(
            f"  Zero-shot N_fit=0 {m_key:15s} | NINCO[0-Rad={r_zs['ninco_zero_rad']:.3f}, -||h_pre||={r_zs['ninco_neg_preln_norm']:.3f}, +||h_pre||={r_zs['ninco_preln_norm']:.3f}, PatchCoh={r_zs['ninco_patch_coherence']:.3f}]",
            flush=True,
        )
        del bk
        torch.cuda.empty_cache()

    # Also Ref-H64 3-seed zero-shot token metrics
    ckpts = [RESULTS_DIR / "checkpoints" / f"native224_ref_s{sd}" / "epoch_200.pt" for sd in (42, 43, 44)]
    if all(p.exists() for p in ckpts):
        ref_acc: dict[str, list[float]] = {}
        for p in ckpts:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            raw_m = PretrainedLeJEPAViT(384, 12, 6, 16, 224, 64, projector_bn=True)
            raw_m.load_state_dict(ck["model"])
            bk = raw_m.fused_eval_copy().to(device)
            id_m = _zero_shot_token_metrics(bk, id_ev)
            for sp_k, x_o in [("shuf", shuf_ev), ("ninco", native_ood["ninco"]), ("dtd", native_ood["dtd"]), ("inat", native_ood["inat"])]:
                oo_m = _zero_shot_token_metrics(bk, x_o)
                for sc_name in ("zero_rad", "preln_norm", "neg_preln_norm", "patch_coherence", "patch_dispersion"):
                    est, _ = bootstrap_auroc_se(id_m[sc_name], oo_m[sc_name], n_boot=500, seed=71)
                    ref_acc.setdefault(f"{sp_k}_{sc_name}", []).append(est)
            del bk
        r_ref: dict[str, object] = {"model_key": "ref_h64_cls_3seed", "n_eval": 500}
        for k_s, vals in ref_acc.items():
            r_ref[k_s] = round(float(np.mean(vals)), 4)
            r_ref[f"{k_s}_se"] = round(sample_sd(vals), 4)
        zs_rows.append(r_ref)
    write_tsv(RESULTS_DIR / "zero_shot_baselines.tsv", zs_rows)


def run_in1k_addons(device: torch.device) -> None:
    """Append official Caron DINO-S/16 and I-JEPA-H/14 to ImageNet-1K 1,000-class feature_space_controls_imagenet1k.tsv."""
    img_tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    inet_tr = datasets.Imagenette(root=str(DATA_DIR), split="train", size="320px", download=False, transform=img_tfm)
    inet_val = datasets.Imagenette(root=str(DATA_DIR), split="val", size="320px", download=False, transform=img_tfm)
    fit_idx = stratified_indices([s[1] for s in inet_tr._samples], 1000, seed=2027)
    ev_idx = stratified_indices([s[1] for s in inet_val._samples], 500, seed=2027)
    id_fit = _norm_imagenet(torch.stack([inet_tr[int(i)][0] for i in fit_idx])).to(device)
    id_ev_01 = torch.stack([inet_val[int(i)][0] for i in ev_idx])
    id_ev = _norm_imagenet(id_ev_01).to(device)
    shuf_ev = _norm_imagenet(make_patch_shuffled(id_ev_01, grid=4, seed=777)).to(device)
    native_ood = {k: _norm_imagenet(v).to(device) for k, v in _load_native_224_ood(img_tfm, n_ev=500)}
    dino1 = load_official_dino_vit("dino_vits16").to(device).eval()
    with torch.no_grad():
        zf = torch.cat([dino1(id_fit[i : i + 64]).cpu() for i in range(0, len(id_fit), 64)]).numpy()
        zi = torch.cat([dino1(id_ev[i : i + 64]).cpu() for i in range(0, len(id_ev), 64)]).numpy()
        zs = torch.cat([dino1(shuf_ev[i : i + 64]).cpu() for i in range(0, len(shuf_ev), 64)]).numpy()
        zn = torch.cat([dino1(native_ood["ninco"][i : i + 64]).cpu() for i in range(0, len(native_ood["ninco"]), 64)]).numpy()
        zd = torch.cat([dino1(native_ood["dtd"][i : i + 64]).cpu() for i in range(0, len(native_ood["dtd"]), 64)]).numpy()
    ssd1_fn = fit_ssd_kmeans_mahalanobis_scorer(zf, n_clusters=1, reg=0.1, l2_normalize=True, seed=0)
    ssd10_raw_fn = fit_ssd_kmeans_mahalanobis_scorer(zf, n_clusters=10, reg=0.1, l2_normalize=False, seed=0)
    sh_s1, sh_s1_se = bootstrap_auroc_se(ssd1_fn(zi), ssd1_fn(zs), n_boot=1000, seed=61)
    ni_s1, ni_s1_se = bootstrap_auroc_se(ssd1_fn(zi), ssd1_fn(zn), n_boot=1000, seed=62)
    dt_s1, dt_s1_se = bootstrap_auroc_se(ssd1_fn(zi), ssd1_fn(zd), n_boot=1000, seed=63)
    sh_r10, _ = bootstrap_auroc_se(ssd10_raw_fn(zi), ssd10_raw_fn(zs), n_boot=1000, seed=64)
    ni_r10, _ = bootstrap_auroc_se(ssd10_raw_fn(zi), ssd10_raw_fn(zn), n_boot=1000, seed=65)
    dt_r10, _ = bootstrap_auroc_se(ssd10_raw_fn(zi), ssd10_raw_fn(zd), n_boot=1000, seed=66)
    d1_path = RESULTS_DIR / "official_dino_vits16.tsv"
    if d1_path.exists():
        d1_rows = list(csv.DictReader(d1_path.open(), delimiter="\t"))
        d1_rows[0].update({
            "shuf_ssd1": round(sh_s1, 4), "shuf_ssd1_se": round(sh_s1_se, 4),
            "ninco_ssd1": round(ni_s1, 4), "ninco_ssd1_se": round(ni_s1_se, 4),
            "dtd_ssd1": round(dt_s1, 4), "dtd_ssd1_se": round(dt_s1_se, 4),
            "shuf_ssd10_raw": round(sh_r10, 4), "ninco_ssd10_raw": round(ni_r10, 4), "dtd_ssd10_raw": round(dt_r10, 4),
        })
        write_tsv(d1_path, d1_rows)
    print(f"  DINO-S/16 Imagenette SSD-1: Shuf={sh_s1:.4f}±{sh_s1_se:.4f}, NINCO={ni_s1:.4f}±{ni_s1_se:.4f}, DTD={dt_s1:.4f} | SSD10_raw={sh_r10:.3f}/{ni_r10:.3f}/{dt_r10:.3f}", flush=True)
    del dino1
    torch.cuda.empty_cache()

    in1k_root = DATA_DIR / "imagenet-1k" / "val"
    if not in1k_root.exists():
        return
    ns = argparse.Namespace(
        imagenet_val=in1k_root,
        n_fit=45000,
        batch_size=32,
        num_workers=4,
        overwrite=False,
        skip_jacobian=False,
    )
    imagenet_protocol(ns, device, ["dino1_s_cls", "ijepa_h_patch"])
def run_exact_spectra_and_ijepa(device: torch.device) -> None:
    """Evaluate float64 Exact-384 CLS spectra, Pre-LN Exact-384, 98x98 DINOv2 SVHN, and I-JEPA Exact-1280."""
    print("\n=== Float64 Exact CLS Spectra, Pre-LN Exact-384, 98x98 DINOv2, and I-JEPA Exact-1280 ===", flush=True)
    img_tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    inet_val = datasets.Imagenette(root=str(DATA_DIR), split="val", size="320px", download=False, transform=img_tfm)
    val_targets = [s[1] for s in inet_val._samples]
    n_ev = 100
    id100_01 = torch.stack([inet_val[int(i)][0] for i in stratified_indices(val_targets, n_ev, seed=2027)])
    sh100_01 = make_patch_shuffled(id100_01, grid=4, seed=777)
    ood100 = dict(_load_native_224_ood(img_tfm, n_ev=n_ev))
    mn_te = datasets.MNIST(root=str(DATA_DIR), train=False, download=False, transform=transforms.ToTensor())
    mn100_1c = torch.stack([mn_te[int(i)][0] for i in stratified_indices(mn_te.targets.numpy(), n_ev, seed=2027)]).repeat(1, 3, 1, 1)
    mn100_up = _norm_imagenet(F.interpolate(mn100_1c, size=(224, 224), mode="bilinear", align_corners=False)).to(device)
    id100 = _norm_imagenet(id100_01).to(device)
    sh100 = _norm_imagenet(sh100_01).to(device)
    ni100 = _norm_imagenet(ood100["ninco"]).to(device)
    dt100 = _norm_imagenet(ood100["dtd"]).to(device)

    u384 = make_orthonormal_probes(384, 384, seed=77)
    u16 = u384[:, :16]
    y_bin = np.concatenate([np.ones(n_ev), np.zeros(n_ev)])

    spec_path = RESULTS_DIR / "singular_spectra_curves.tsv"
    kept_spec = [
        r for r in csv.DictReader(spec_path.open(), delimiter="\t")
        if r["model_key"] not in {"lejepa_s_cls", "dinov2_s_cls", "dino1_s_cls"}
    ]
    ln_audit_rows: list[dict[str, object]] = []

    cls_models = [
        ("lejepa_s_cls", lambda: FeatureTapModule(load_lejepa_vit_in1k("s16"), "cls")),
        ("dino1_s_cls", lambda: load_official_dino_vit("dino_vits16")),
        ("dino_s_cls", lambda: FeatureTapModule(load_dino_vit_in1k("s16"), "cls")),
        ("dinov2_s_cls", lambda: load_dinov2_vit("dinov2_vits14")),
    ]
    for m_key, b_fn in cls_models:
        t0 = time.perf_counter()
        mod = b_fn().to(device).eval()
        # Post-LN float64 exact spectrum
        ls_id = np.log(eval_vit_vjp_spectrum(mod, id100, num_probes=384, batch_size=8, probes=u384, compute_dtype=torch.float64)[1])
        ls_sh = np.log(eval_vit_vjp_spectrum(mod, sh100, num_probes=384, batch_size=8, probes=u384, compute_dtype=torch.float64)[1])
        ls_ni = np.log(eval_vit_vjp_spectrum(mod, ni100, num_probes=384, batch_size=8, probes=u384, compute_dtype=torch.float64)[1])
        ls_dt = np.log(eval_vit_vjp_spectrum(mod, dt100, num_probes=384, batch_size=8, probes=u384, compute_dtype=torch.float64)[1])
        ls_mn = np.log(eval_vit_vjp_spectrum(mod, mn100_up, num_probes=384, batch_size=8, probes=u384, compute_dtype=torch.float64)[1])

        if m_key in {"lejepa_s_cls", "dinov2_s_cls", "dino1_s_cls"}:
            for k_idx in range(384):
                kept_spec.append(
                    {
                        "model_key": m_key,
                        "emb_dim": "384",
                        "n_eval": "100",
                        "sv_rank": str(k_idx + 1),
                        "id_mean": f"{round(float(ls_id[:, k_idx].mean()), 5)}",
                        "id_se": f"{round(float(ls_id[:, k_idx].std(ddof=1) / 10.0), 5)}",
                        "shuf_mean": f"{round(float(ls_sh[:, k_idx].mean()), 5)}",
                        "shuf_se": f"{round(float(ls_sh[:, k_idx].std(ddof=1) / 10.0), 5)}",
                        "ninco_mean": f"{round(float(ls_ni[:, k_idx].mean()), 5)}",
                        "ninco_se": f"{round(float(ls_ni[:, k_idx].std(ddof=1) / 10.0), 5)}",
                        "mn_mean": f"{round(float(ls_mn[:, k_idx].mean()), 5)}",
                        "mn_se": f"{round(float(ls_mn[:, k_idx].std(ddof=1) / 10.0), 5)}",
                        "gap_shuf_se": f"{round(float((ls_id[:, k_idx] - ls_sh[:, k_idx]).std(ddof=1) / 10.0), 5)}",
                        "gap_ninco_se": f"{round(float(math.hypot(ls_id[:, k_idx].std(ddof=1), ls_ni[:, k_idx].std(ddof=1)) / 10.0), 5)}",
                        "gap_mn_se": f"{round(float(math.hypot(ls_id[:, k_idx].std(ddof=1), ls_mn[:, k_idx].std(ddof=1)) / 10.0), 5)}",
                        "shuf_auroc": f"{round(float(roc_auc_score(y_bin, np.concatenate([ls_id[:, k_idx], ls_sh[:, k_idx]]))), 5)}",
                        "shuf_auroc_sd": "",
                        "ninco_auroc": f"{round(float(roc_auc_score(y_bin, np.concatenate([ls_id[:, k_idx], ls_ni[:, k_idx]]))), 5)}",
                        "ninco_auroc_sd": "",
                        "mn_auroc": f"{round(float(roc_auc_score(y_bin, np.concatenate([ls_id[:, k_idx], ls_mn[:, k_idx]]))), 5)}",
                    }
                )

        # Post-LN VJP-16
        v16_id = np.log(eval_vit_vjp_spectrum(mod, id100, num_probes=16, batch_size=25, probes=u16)[1]).sum(1) * (384.0 / 16.0)
        v16_sh = np.log(eval_vit_vjp_spectrum(mod, sh100, num_probes=16, batch_size=25, probes=u16)[1]).sum(1) * (384.0 / 16.0)
        v16_ni = np.log(eval_vit_vjp_spectrum(mod, ni100, num_probes=16, batch_size=25, probes=u16)[1]).sum(1) * (384.0 / 16.0)
        v16_dt = np.log(eval_vit_vjp_spectrum(mod, dt100, num_probes=16, batch_size=25, probes=u16)[1]).sum(1) * (384.0 / 16.0)
        v16_mn = np.log(eval_vit_vjp_spectrum(mod, mn100_up, num_probes=16, batch_size=25, probes=u16)[1]).sum(1) * (384.0 / 16.0)

        # Pre-LN full-rank Exact-384 and VJP-16 (A = J J^T strictly positive definite!)
        pre_mod = _make_preln_copy(mod)
        pls_id = np.log(eval_vit_vjp_spectrum(pre_mod, id100, num_probes=384, batch_size=10, probes=u384)[1])
        pls_sh = np.log(eval_vit_vjp_spectrum(pre_mod, sh100, num_probes=384, batch_size=10, probes=u384)[1])
        pls_ni = np.log(eval_vit_vjp_spectrum(pre_mod, ni100, num_probes=384, batch_size=10, probes=u384)[1])
        pls_dt = np.log(eval_vit_vjp_spectrum(pre_mod, dt100, num_probes=384, batch_size=10, probes=u384)[1])
        pls_mn = np.log(eval_vit_vjp_spectrum(pre_mod, mn100_up, num_probes=384, batch_size=10, probes=u384)[1])
        pv16_id = np.log(eval_vit_vjp_spectrum(pre_mod, id100, num_probes=16, batch_size=25, probes=u16)[1]).sum(1) * (384.0 / 16.0)
        pv16_sh = np.log(eval_vit_vjp_spectrum(pre_mod, sh100, num_probes=16, batch_size=25, probes=u16)[1]).sum(1) * (384.0 / 16.0)
        pv16_ni = np.log(eval_vit_vjp_spectrum(pre_mod, ni100, num_probes=16, batch_size=25, probes=u16)[1]).sum(1) * (384.0 / 16.0)
        pv16_dt = np.log(eval_vit_vjp_spectrum(pre_mod, dt100, num_probes=16, batch_size=25, probes=u16)[1]).sum(1) * (384.0 / 16.0)
        pv16_mn = np.log(eval_vit_vjp_spectrum(pre_mod, mn100_up, num_probes=16, batch_size=25, probes=u16)[1]).sum(1) * (384.0 / 16.0)

        row_ln: dict[str, object] = {
            "model_key": m_key,
            "n_eval": n_ev,
            "postln_sv382_id_mean": round(float(ls_id[:, 381].mean()), 4),
            "postln_sv383_id_mean": round(float(ls_id[:, 382].mean()), 4),
            "postln_sv384_id_mean": round(float(ls_id[:, 383].mean()), 4),
            "preln_sv384_id_mean": round(float(pls_id[:, 383].mean()), 4),
            "bias_vjp16_vs_s382_nats": round(float((v16_id * (382.0 / 384.0) - ls_id[:, :382].sum(1)).mean()), 2),
            "bias_vjp16_vs_s384_f64_nats": round(float((v16_id - ls_id.sum(1)).mean()), 2),
            "preln_jensen_bias_nats": round(float((pv16_id - pls_id.sum(1)).mean()), 2),
        }
        for sp_k, l_o, v_o, pl_o, pv_o in [
            ("shuf", ls_sh, v16_sh, pls_sh, pv16_sh),
            ("ninco", ls_ni, v16_ni, pls_ni, pv16_ni),
            ("dtd", ls_dt, v16_dt, pls_dt, pv16_dt),
            ("mn", ls_mn, v16_mn, pls_mn, pv16_mn),
        ]:
            for tag_s, sid, soo in [
                ("post_s382", ls_id[:, :382].sum(1), l_o[:, :382].sum(1)),
                ("post_s384_f64", ls_id.sum(1), l_o.sum(1)),
                ("post_vjp16", v16_id, v_o),
                ("pre_exact384", pls_id.sum(1), pl_o.sum(1)),
                ("pre_vjp16", pv16_id, pv_o),
            ]:
                au, se = bootstrap_auroc_se(sid, soo, n_boot=1000, seed=41)
                row_ln[f"{sp_k}_{tag_s}"] = round(au, 4)
                row_ln[f"{sp_k}_{tag_s}_se"] = round(se, 4)
        ln_audit_rows.append(row_ln)
        print(
            f"  CLS-Exact {m_key:14s} | sv383/384={row_ln['postln_sv383_id_mean']}/{row_ln['postln_sv384_id_mean']} | pre_sv384={row_ln['preln_sv384_id_mean']} | "
            f"NINCO[S382={row_ln['ninco_post_s382']}, Pre384={row_ln['ninco_pre_exact384']}, V16={row_ln['ninco_post_vjp16']}] ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        del mod, pre_mod
        torch.cuda.empty_cache()

    write_tsv(spec_path, kept_spec)  # type: ignore[arg-type]

    # Noise-free 98x98 DINOv2 CIFAR-10 vs SVHN control with Exact-382 & Pre-LN Exact-384
    raw_tfm = transforms.ToTensor()
    c10_te = datasets.CIFAR10(root=str(DATA_DIR), train=False, download=False, transform=raw_tfm)
    svhn_te = datasets.SVHN(root=str(DATA_DIR), split="test", download=False, transform=raw_tfm)
    c10_98 = _norm_imagenet(
        F.interpolate(torch.stack([c10_te[int(i)][0] for i in stratified_indices(c10_te.targets, 100, seed=2027)]), size=(98, 98), mode="bilinear", align_corners=False)
    ).to(device)
    sv_98 = _norm_imagenet(
        F.interpolate(torch.stack([svhn_te[int(i)][0] for i in stratified_indices(svhn_te.labels, 100, seed=2027)]), size=(98, 98), mode="bilinear", align_corners=False)
    ).to(device)
    sh_98 = _norm_imagenet(
        make_patch_shuffled(
            F.interpolate(torch.stack([c10_te[int(i)][0] for i in stratified_indices(c10_te.targets, 100, seed=2027)]), size=(98, 98), mode="bilinear", align_corners=False),
            grid=7,
            seed=777,
        )
    ).to(device)
    dv2 = load_dinov2_vit("dinov2_vits14").to(device).eval()
    dv2_pre = _make_preln_copy(dv2)
    ls_c10 = np.log(eval_vit_vjp_spectrum(dv2, c10_98, num_probes=384, batch_size=8, probes=u384, compute_dtype=torch.float64)[1])
    ls_sv98 = np.log(eval_vit_vjp_spectrum(dv2, sv_98, num_probes=384, batch_size=8, probes=u384, compute_dtype=torch.float64)[1])
    ls_sh98 = np.log(eval_vit_vjp_spectrum(dv2, sh_98, num_probes=384, batch_size=8, probes=u384, compute_dtype=torch.float64)[1])
    pls_c10 = np.log(eval_vit_vjp_spectrum(dv2_pre, c10_98, num_probes=384, batch_size=10, probes=u384)[1])
    pls_sv98 = np.log(eval_vit_vjp_spectrum(dv2_pre, sv_98, num_probes=384, batch_size=10, probes=u384)[1])
    v16_c10 = np.log(eval_vit_vjp_spectrum(dv2, c10_98, num_probes=16, batch_size=25, probes=u16)[1]).sum(1)
    v16_sv98 = np.log(eval_vit_vjp_spectrum(dv2, sv_98, num_probes=16, batch_size=25, probes=u16)[1]).sum(1)
    au_s382_sv, se_s382_sv = bootstrap_auroc_se(ls_c10[:, :382].sum(1), ls_sv98[:, :382].sum(1), n_boot=1000, seed=51)
    au_pre_sv, se_pre_sv = bootstrap_auroc_se(pls_c10.sum(1), pls_sv98.sum(1), n_boot=1000, seed=52)
    au_v16_sv, se_v16_sv = bootstrap_auroc_se(v16_c10, v16_sv98, n_boot=1000, seed=53)
    au_s382_sh, se_s382_sh = bootstrap_auroc_se(ls_c10[:, :382].sum(1), ls_sh98[:, :382].sum(1), n_boot=1000, seed=54)
    ln_audit_rows.append(
        {
            "model_key": "dinov2_98x98_c10_svhn",
            "n_eval": 100,
            "svhn_post_s382": round(au_s382_sv, 4),
            "svhn_post_s382_se": round(se_s382_sv, 4),
            "svhn_pre_exact384": round(au_pre_sv, 4),
            "svhn_pre_exact384_se": round(se_pre_sv, 4),
            "svhn_post_vjp16": round(au_v16_sv, 4),
            "svhn_post_vjp16_se": round(se_v16_sv, 4),
            "shuf_post_s382": round(au_s382_sh, 4),
            "shuf_post_s382_se": round(se_s382_sh, 4),
        }
    )
    write_tsv(RESULTS_DIR / "layernorm_rank_audit.tsv", ln_audit_rows)
    print(f"  98x98 DINOv2 (sigma=0): SVHN VJP16={au_v16_sv:.3f}, Post-S382={au_s382_sv:.3f}, Pre-Exact384={au_pre_sv:.3f}", flush=True)
    del dv2, dv2_pre
    torch.cuda.empty_cache()
    run_ijepa_codim1_exact1280(device, smoke_only=False)


def run_fix_fast_audits(device: torch.device) -> None:
    """Recompute pre-LN VJP-16 MNIST scores in layernorm_rank_audit.tsv and update DINO-S/16 seed=2027."""
    print("\n=== Fast Targeted Update: Pre-LN VJP-16 MNIST + Official DINO-S/16 (seed=2027) ===", flush=True)
    img_tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    inet_tr = datasets.Imagenette(root=str(DATA_DIR), split="train", size="320px", download=False, transform=img_tfm)
    inet_val = datasets.Imagenette(root=str(DATA_DIR), split="val", size="320px", download=False, transform=img_tfm)
    val_targets = [s[1] for s in inet_val._samples]
    n_ev = 100
    id100 = _norm_imagenet(torch.stack([inet_val[int(i)][0] for i in stratified_indices(val_targets, n_ev, seed=2027)])).to(device)
    mn_te = datasets.MNIST(root=str(DATA_DIR), train=False, download=False, transform=transforms.ToTensor())
    mn100_1c = torch.stack([mn_te[int(i)][0] for i in stratified_indices(mn_te.targets.numpy(), n_ev, seed=2027)]).repeat(1, 3, 1, 1)
    mn100_up = _norm_imagenet(F.interpolate(mn100_1c, size=(224, 224), mode="bilinear", align_corners=False)).to(device)
    u16 = make_orthonormal_probes(384, 384, seed=77)[:, :16]

    ln_path = RESULTS_DIR / "layernorm_rank_audit.tsv"
    ln_rows = list(csv.DictReader(ln_path.open(), delimiter="\t"))
    cls_builders = {
        "lejepa_s_cls": lambda: FeatureTapModule(load_lejepa_vit_in1k("s16"), "cls"),
        "dino1_s_cls": lambda: load_official_dino_vit("dino_vits16"),
        "dino_s_cls": lambda: FeatureTapModule(load_dino_vit_in1k("s16"), "cls"),
        "dinov2_s_cls": lambda: load_dinov2_vit("dinov2_vits14"),
    }
    for r in ln_rows:
        if r["model_key"].startswith("dinov2_98x98_c10_"):
            r["model_key"] = "dinov2_98x98_c10_svhn"
        if r["model_key"] in cls_builders:
            mk = r["model_key"]
            mod = cls_builders[mk]().to(device).eval()
            pre_mod = _make_preln_copy(mod)
            pv16_id = np.log(eval_vit_vjp_spectrum(pre_mod, id100, num_probes=16, batch_size=25, probes=u16)[1]).sum(1) * (384.0 / 16.0)
            pv16_mn = np.log(eval_vit_vjp_spectrum(pre_mod, mn100_up, num_probes=16, batch_size=25, probes=u16)[1]).sum(1) * (384.0 / 16.0)
            au, se = bootstrap_auroc_se(pv16_id, pv16_mn, n_boot=1000, seed=41)
            r["mn_pre_vjp16"] = f"{round(au, 4)}"
            r["mn_pre_vjp16_se"] = f"{round(se, 4)}"
            print(f"  Fixed {mk:14s} mn_pre_vjp16 = {au:.4f} ± {se:.4f}", flush=True)
            del mod, pre_mod
            torch.cuda.empty_cache()
    write_tsv(ln_path, ln_rows)  # type: ignore[arg-type]

    # Recompute DINO-S/16 feature-space metrics on Imagenette fit_idx with seed=2027
    fit_idx = stratified_indices([s[1] for s in inet_tr._samples], 1000, seed=2027)
    ev_idx = stratified_indices(val_targets, 500, seed=2027)
    id_fit = _norm_imagenet(torch.stack([inet_tr[int(i)][0] for i in fit_idx])).to(device)
    id_ev_01 = torch.stack([inet_val[int(i)][0] for i in ev_idx])
    id_ev = _norm_imagenet(id_ev_01).to(device)
    shuf_ev = _norm_imagenet(make_patch_shuffled(id_ev_01, grid=4, seed=777)).to(device)
    native_ood = {k: _norm_imagenet(v).to(device) for k, v in _load_native_224_ood(img_tfm, n_ev=500)}
    dino1 = load_official_dino_vit("dino_vits16").to(device).eval()
    with torch.no_grad():
        zf = torch.cat([dino1(id_fit[i : i + 64]).float().cpu() for i in range(0, len(id_fit), 64)]).numpy()
        zi = torch.cat([dino1(id_ev[i : i + 64]).float().cpu() for i in range(0, len(id_ev), 64)]).numpy()
        z_splits = {
            "shuf": torch.cat([dino1(shuf_ev[i : i + 64]).float().cpu() for i in range(0, len(shuf_ev), 64)]).numpy(),
            **{
                k: torch.cat([dino1(v[i : i + 64]).float().cpu() for i in range(0, len(v), 64)]).numpy()
                for k, v in native_ood.items()
            },
        }
    maha_fn = fit_mahalanobis_scorer(zf, reg=0.1)
    ssd1_fn = fit_ssd_kmeans_mahalanobis_scorer(zf, n_clusters=1, reg=0.1, l2_normalize=True, seed=0)
    ssd10_fn = fit_ssd_kmeans_mahalanobis_scorer(zf, n_clusters=10, reg=0.1, l2_normalize=True, seed=0)
    ssd10_raw_fn = fit_ssd_kmeans_mahalanobis_scorer(zf, n_clusters=10, reg=0.1, l2_normalize=False, seed=0)
    knn_fn = fit_knn_scorer(zf, k=50, l2_normalize=True)
    d1_path = RESULTS_DIR / "official_dino_vits16.tsv"
    d1_rows = list(csv.DictReader(d1_path.open(), delimiter="\t"))
    for bi, sp_k in enumerate(("shuf", "ninco", "dtd", "inat")):
        zo = z_splits[sp_k]
        for m_k, fn in [("maha", maha_fn), ("ssd10", ssd10_fn), ("knn", knn_fn)]:
            est, se = bootstrap_auroc_se(fn(zi), fn(zo), n_boot=500, seed=10 * bi + 4)
            d1_rows[0][f"{sp_k}_{m_k}"] = f"{round(est, 4)}"
            d1_rows[0][f"{sp_k}_{m_k}_se"] = f"{round(se, 4)}"
    for si, sp_k in enumerate(("shuf", "ninco", "dtd")):
        zo = z_splits[sp_k]
        s1_e, s1_se = bootstrap_auroc_se(ssd1_fn(zi), ssd1_fn(zo), n_boot=1000, seed=61 + si)
        r10_e, _ = bootstrap_auroc_se(ssd10_raw_fn(zi), ssd10_raw_fn(zo), n_boot=1000, seed=64 + si)
        d1_rows[0][f"{sp_k}_ssd1"] = f"{round(s1_e, 4)}"
        d1_rows[0][f"{sp_k}_ssd1_se"] = f"{round(s1_se, 4)}"
        d1_rows[0][f"{sp_k}_ssd10_raw"] = f"{round(r10_e, 4)}"
    write_tsv(d1_path, d1_rows)  # type: ignore[arg-type]
    del dino1
    torch.cuda.empty_cache()

def run_ijepa_codim1_exact1280(device: torch.device, smoke_only: bool = False) -> None:
    """Evaluate codimension-1 (r=1279) post-LN64 and full-rank (r=1280) pre-LN I-JEPA-H/14 spectra."""
    print(f"\n=== I-JEPA-H/14 Post-LN64 (r=1279) & Pre-LN (r=1280) Exact-1280 (smoke={smoke_only}) ===", flush=True)
    img_tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    inet_val = datasets.Imagenette(root=str(DATA_DIR), split="val", size="320px", download=False, transform=img_tfm)
    val_targets = [s[1] for s in inet_val._samples]
    n_ij = 100
    id150_01 = torch.stack([inet_val[int(i)][0] for i in stratified_indices(val_targets, n_ij, seed=2027)])
    id150 = _norm_imagenet(id150_01).to(device)
    u1280 = make_orthonormal_probes(1280, 1280, seed=77)
    u1280_64, _ = torch.linalg.qr(u1280.to(torch.float64), mode="reduced")
    ij = load_ijepa_vit_in1k("facebook/ijepa_vith14_1k").to(device).eval()
    ij_post64 = _IJEPAPostLN64(ij).eval()
    v_null = ij.hf_model.layernorm.weight.detach().to(device="cpu", dtype=torch.float64).reciprocal()
    v_null = v_null / v_null.norm()
    q_full, _ = torch.linalg.qr(torch.cat([v_null[:, None], u1280_64], dim=1), mode="reduced")
    q64_exact = torch.cat([q_full[:, 1:1280], q_full[:, 0:1]], dim=1)

    if smoke_only:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        ts = time.perf_counter()
        _, sv_sm = eval_vit_vjp_spectrum(ij_post64, id150[:4], num_probes=1280, batch_size=4, probes=q64_exact)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_b = time.perf_counter() - ts
        vram_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
        lsv = np.log(np.maximum(sv_sm[:2], SV_FLOOR))
        print(
            f"  SMOKE bs=4 time={dt_b:.2f}s peak_vram={vram_gb:.2f}GB | "
            f"img0..1 log_sv[1278]={lsv[:, 1278].round(4).tolist()} log_sv[1279]={lsv[:, 1279].round(4).tolist()}",
            flush=True,
        )
        return

    sh150 = _norm_imagenet(make_patch_shuffled(id150_01, grid=4, seed=777)).to(device)
    ood150 = {k: _norm_imagenet(v).to(device) for k, v in _load_native_224_ood(img_tfm, n_ev=n_ij) if k in {"ninco", "dtd"}}
    t0 = time.perf_counter()
    cache_p = RESULTS_DIR / ".ijepa_exact_cache.npz"
    u_sha = hashlib.sha256(u1280.numpy().tobytes()[:4096]).hexdigest()
    cfg_fp = f"n_ij={n_ij}|seed=2027|sv_floor={SV_FLOOR}|u1280_sha256={u_sha}"
    cache: dict[str, np.ndarray] = {"_cfg_fingerprint": np.array(cfg_fp)}
    if cache_p.exists():
        try:
            with np.load(cache_p, allow_pickle=False) as zf:
                fp_ok = "_cfg_fingerprint" in zf and zf["_cfg_fingerprint"].ndim == 0 and str(zf["_cfg_fingerprint"].item()) == cfg_fp
                shapes_ok = all(
                    len(k.split("_")) >= 3 and k.split("_")[1].isdigit() and zf[k].shape == (n_ij, int(k.split("_")[1]))
                    for k in zf.files
                    if k != "_cfg_fingerprint"
                )
                if fp_ok and shapes_ok:
                    for k in zf.files:
                        cache[k] = zf[k]
                else:
                    cache_p.unlink(missing_ok=True)
        except Exception:
            cache_p.unlink(missing_ok=True)

    def _cached_sv(ckey: str, m_eval: nn.Module, x_in: torch.Tensor, n_p: int, bsz_p: int, prb: torch.Tensor) -> np.ndarray:
        if ckey in cache and cache[ckey].shape == (n_ij, n_p):
            return cache[ckey]
        ts_c = time.perf_counter()
        _, sv_arr = eval_vit_vjp_spectrum(m_eval, x_in, num_probes=n_p, batch_size=bsz_p, probes=prb)
        cache[ckey] = sv_arr
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=RESULTS_DIR, prefix=".tmp_ijepa_", suffix=".npz", delete=False) as tf:
            tmp_path = Path(tf.name)
            try:
                np.savez(tf, **cache)
            except BaseException:
                tf.close()
                tmp_path.unlink(missing_ok=True)
                raise
        os.replace(tmp_path, cache_p)
        print(f"    [{ckey:18s}] done in {time.perf_counter()-ts_c:.1f}s", flush=True)
        return sv_arr

    sv_id_ij = _cached_sv("post_1280_id", ij_post64, id150, 1280, 4, q64_exact)
    sv16_id_ij = _cached_sv("post_16_id", ij_post64, id150, 16, 8, u1280_64[:, :16])
    sv64_id_ij = _cached_sv("post_64_id", ij_post64, id150, 64, 6, u1280_64[:, :64])
    post_splits: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for sp_k, x_o in [("shuf", sh150), ("ninco", ood150["ninco"]), ("dtd", ood150["dtd"])]:
        post_splits[sp_k] = (
            _cached_sv(f"post_1280_{sp_k}", ij_post64, x_o, 1280, 4, q64_exact),
            _cached_sv(f"post_16_{sp_k}", ij_post64, x_o, 16, 8, u1280_64[:, :16]),
            _cached_sv(f"post_64_{sp_k}", ij_post64, x_o, 64, 6, u1280_64[:, :64]),
        )
    ij.hf_model.layernorm = nn.Identity()
    del ij_post64
    torch.cuda.empty_cache()
    ij_pre = ij
    psv_id_ij = _cached_sv("pre_1280_id", ij_pre, id150, 1280, 4, u1280)
    psv16_id_ij = _cached_sv("pre_16_id", ij_pre, id150, 16, 8, u1280[:, :16])

    ls_id_ij = np.log(np.maximum(sv_id_ij, SV_FLOOR))
    pls_id_ij = np.log(np.maximum(psv_id_ij, SV_FLOOR))
    s_id_1278 = ls_id_ij[:, :1278].sum(1)
    s_id_1279 = ls_id_ij[:, :1279].sum(1)
    s_id_1280 = ls_id_ij.sum(1)
    ps_id_1280 = pls_id_ij.sum(1)
    s_id_16 = np.log(np.maximum(sv16_id_ij, SV_FLOOR)).sum(1) * (1280.0 / 16.0)
    ps_id_16 = np.log(np.maximum(psv16_id_ij, SV_FLOOR)).sum(1) * (1280.0 / 16.0)
    s_id_64 = np.log(np.maximum(sv64_id_ij, SV_FLOOR)).sum(1) * (1280.0 / 64.0)
    sp16, sp16_se = bootstrap_spearman_se(s_id_1279, s_id_16, seed=91)
    sp64, sp64_se = bootstrap_spearman_se(s_id_1279, s_id_64, seed=92)
    ij_row: dict[str, object] = {
        "model_key": "ijepa_vith14_patch1280",
        "label": "I-JEPA ViT-H/14 (1280D Patch)",
        "emb_dim": 1280,
        "n_eval": n_ij,
        "postln_sv1278_id_mean": round(float(ls_id_ij[:, 1277].mean()), 4),
        "postln_sv1279_id_mean": round(float(ls_id_ij[:, 1278].mean()), 4),
        "postln_sv1280_id_mean": round(float(ls_id_ij[:, 1279].mean()), 4),
        "preln_sv1280_id_mean": round(float(pls_id_ij[:, 1279].mean()), 4),
        "id_exact1278_mean": round(float(s_id_1278.mean()), 2),
        "id_exact1279_mean": round(float(s_id_1279.mean()), 2),
        "id_exact_mean": round(float(s_id_1280.mean()), 2),
        "id_pre_exact1280_mean": round(float(ps_id_1280.mean()), 2),
        "id_vjp16_mean": round(float(s_id_16.mean()), 2),
        "id_pre_vjp16_mean": round(float(ps_id_16.mean()), 2),
        "id_vjp64_mean": round(float(s_id_64.mean()), 2),
        "jensen_bias_vjp16_vs_s1278_nats": round(float((s_id_16 * (1278.0 / 1280.0) - s_id_1278).mean()), 2),
        "jensen_bias_vjp16_vs_s1279_nats": round(float((s_id_16 * (1279.0 / 1280.0) - s_id_1279).mean()), 2),
        "jensen_bias_vjp16_nats": round(float((s_id_16 - s_id_1280).mean()), 2),
        "preln_jensen_bias_vjp16_nats": round(float((ps_id_16 - ps_id_1280).mean()), 2),
        "jensen_bias_vjp64_vs_s1279_nats": round(float((s_id_64 * (1279.0 / 1280.0) - s_id_1279).mean()), 2),
        "jensen_bias_vjp64_nats": round(float((s_id_64 - s_id_1280).mean()), 2),
        "spearman_exact_vs_vjp16_id": round(sp16, 4),
        "spearman_exact_vs_vjp16_id_se": round(sp16_se, 4),
        "spearman_exact_vs_vjp64_id": round(sp64, 4),
        "spearman_exact_vs_vjp64_id_se": round(sp64_se, 4),
    }
    for bi, (sp_k, x_o) in enumerate([("shuf", sh150), ("ninco", ood150["ninco"]), ("dtd", ood150["dtd"])]):
        sv_o, sv16_o, sv64_o = post_splits[sp_k]
        psv_o = _cached_sv(f"pre_1280_{sp_k}", ij_pre, x_o, 1280, 4, u1280)
        psv16_o = _cached_sv(f"pre_16_{sp_k}", ij_pre, x_o, 16, 8, u1280[:, :16])
        ls_o = np.log(np.maximum(sv_o, SV_FLOOR))
        pls_o = np.log(np.maximum(psv_o, SV_FLOOR))
        for col_k, sid, soo, sd_b in [
            ("exact1279", s_id_1279, ls_o[:, :1279].sum(1), 0),
            ("exact1278", s_id_1278, ls_o[:, :1278].sum(1), 1),
            ("exact1280", s_id_1280, ls_o.sum(1), 2),
            ("pre_exact1280", ps_id_1280, pls_o.sum(1), 6),
            ("exact_top1", ls_id_ij[:, 0], ls_o[:, 0], 3),
            ("vjp16", s_id_16, np.log(np.maximum(sv16_o, SV_FLOOR)).sum(1) * (1280.0 / 16.0), 4),
            ("pre_vjp16", ps_id_16, np.log(np.maximum(psv16_o, SV_FLOOR)).sum(1) * (1280.0 / 16.0), 7),
            ("vjp64", s_id_64, np.log(np.maximum(sv64_o, SV_FLOOR)).sum(1) * (1280.0 / 64.0), 5),
        ]:
            au, se = bootstrap_auroc_se(sid, soo, n_boot=1000, seed=10 * bi + sd_b)
            ij_row[f"{sp_k}_{col_k}"] = round(au, 4)
            ij_row[f"{sp_k}_{col_k}_se"] = round(se, 4)
    write_tsv(RESULTS_DIR / "ijepa_exact1280.tsv", [ij_row])
    if cache_p.exists():
        cache_p.unlink()
    print(
        f"  I-JEPA Exact-1280 (n={n_ij}) in {time.perf_counter()-t0:.1f}s | "
        f"sv1279/1280={ij_row['postln_sv1279_id_mean']}/{ij_row['postln_sv1280_id_mean']} pre1280={ij_row['preln_sv1280_id_mean']} | "
        f"NINCO[S1279={ij_row['ninco_exact1279']}, Pre1280={ij_row['ninco_pre_exact1280']}, V16={ij_row['ninco_vjp16']}]",
        flush=True,
    )


@torch.no_grad()
def _batched_feats(mod: nn.Module, loader_or_tensor: object, device: torch.device, bsz: int = 64) -> torch.Tensor:
    if isinstance(loader_or_tensor, torch.Tensor):
        return torch.cat([mod(loader_or_tensor[i : i + bsz].to(device)).float().cpu() for i in range(0, len(loader_or_tensor), bsz)])
    return torch.cat([mod(_norm_imagenet(b[0]).to(device)).float().cpu() for b in loader_or_tensor])  # type: ignore[attr-defined]


def _winner_label(ci_lo: float, ci_hi: float) -> str:
    if ci_lo > 0.0:
        return "ssd1"
    if ci_hi < 0.0:
        return "ssd10"
    return "ssd1,ssd10"


def run_table2_uniform_probes_and_ties(device: torch.device) -> None:
    """Compute uniform 80-ep Imagenette CLS probes and paired-bootstrap SSD-1 vs SSD-10 bolding ties for Table 2."""
    print("\n=== Table 2 Uniform 80-ep Imagenette Probes & Paired-Bootstrap Bolding Ties ===", flush=True)
    img_tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    inet_tr = datasets.Imagenette(root=str(DATA_DIR), split="train", size="320px", download=False, transform=img_tfm)
    inet_val = datasets.Imagenette(root=str(DATA_DIR), split="val", size="320px", download=False, transform=img_tfm)
    tr_y = torch.tensor([s[1] for s in inet_tr._samples], device=device)
    val_y = torch.tensor([s[1] for s in inet_val._samples], device=device)
    fit_idx = stratified_indices([s[1] for s in inet_tr._samples], 1000, seed=2027)
    ev_idx = stratified_indices([s[1] for s in inet_val._samples], 500, seed=2027)
    id_ev_01 = torch.stack([inet_val[int(i)][0] for i in ev_idx])
    ood_t = {
        "shuf": _norm_imagenet(make_patch_shuffled(id_ev_01, grid=4, seed=777)),
        **{k: _norm_imagenet(v) for k, v in _load_native_224_ood(img_tfm, n_ev=500) if k in {"ninco", "dtd"}},
    }
    tr_ld = torch.utils.data.DataLoader(inet_tr, batch_size=64, shuffle=False, num_workers=4)
    val_ld = torch.utils.data.DataLoader(inet_val, batch_size=64, shuffle=False, num_workers=4)

    def _eval_single(m_key: str, mod_tap: nn.Module, lp_cls: float | None, bsz: int = 64) -> dict[str, object]:
        ftr = _batched_feats(mod_tap, tr_ld, device, bsz)
        fval = _batched_feats(mod_tap, val_ld, device, bsz)
        lp_tap = fit_normed_linear_probe(ftr.to(device), tr_y, fval.to(device), val_y, epochs=80) * 100.0
        cls_val = lp_tap if lp_cls is None else lp_cls
        zf, zi = ftr[fit_idx].numpy(), fval[ev_idx].numpy()
        s1_fn = fit_ssd_kmeans_mahalanobis_scorer(zf, n_clusters=1, reg=0.1, l2_normalize=True, seed=0)
        s10_fn = fit_ssd_kmeans_mahalanobis_scorer(zf, n_clusters=10, reg=0.1, l2_normalize=True, seed=0)
        row: dict[str, object] = {
            "model_key": m_key, "n_seeds": 1, "emb_dim": zf.shape[1],
            "lp_imagenette_cls": round(cls_val, 2), "lp_imagenette_cls_sd": "",
            "lp_imagenette_tap": round(lp_tap, 2), "lp_imagenette_tap_sd": "",
        }
        s1_id, s10_id = s1_fn(zi), s10_fn(zi)
        for sp_k in ("shuf", "ninco", "dtd"):
            zo = _batched_feats(mod_tap, ood_t[sp_k], device, bsz).numpy()
            s1_o, s10_o = s1_fn(zo), s10_fn(zo)
            a1, se1 = bootstrap_auroc_se(s1_id, s1_o, n_boot=2000, seed=2027)
            a10, se10 = bootstrap_auroc_se(s10_id, s10_o, n_boot=2000, seed=2027)
            df, dse, clo, chi = paired_bootstrap_auroc_diff(s1_id, s1_o, s10_id, s10_o, n_boot=2000, seed=2027)
            row.update({
                f"{sp_k}_ssd1": round(a1, 4), f"{sp_k}_ssd1_se": round(se1, 4),
                f"{sp_k}_ssd10": round(a10, 4), f"{sp_k}_ssd10_se": round(se10, 4),
                f"{sp_k}_diff_s1_minus_s10": round(df, 4), f"{sp_k}_diff_se": round(dse, 4),
                f"{sp_k}_diff_ci_lo": round(clo, 4), f"{sp_k}_diff_ci_hi": round(chi, 4),
                f"{sp_k}_bold_winners": _winner_label(clo, chi),
            })
        print(f"  T2 {m_key:14s} | LP_cls={row['lp_imagenette_cls']:6.2f}% LP_tap={row['lp_imagenette_tap']:6.2f}% | shuf={row['shuf_bold_winners']} ninco={row['ninco_bold_winners']}", flush=True)
        return row

    out_rows: list[dict[str, object]] = []
    lj_s = load_lejepa_vit_in1k("s16").to(device).eval()
    r_ljs_cls = _eval_single("lejepa_s_cls", FeatureTapModule(lj_s, "cls"), None)
    r_ljs_hd = _eval_single("lejepa_s_head", FeatureTapModule(lj_s, "head"), float(r_ljs_cls["lp_imagenette_cls"]))  # type: ignore[arg-type]
    del lj_s; torch.cuda.empty_cache()

    lj_b = load_lejepa_vit_in1k("b16").to(device).eval()
    r_ljb_cls = _eval_single("lejepa_b_cls", FeatureTapModule(lj_b, "cls"), None)
    r_ljb_hd = _eval_single("lejepa_b_head", FeatureTapModule(lj_b, "head"), float(r_ljb_cls["lp_imagenette_cls"]))  # type: ignore[arg-type]
    del lj_b; torch.cuda.empty_cache()

    # Ref-H64 (3 seeds) + Clean-H64
    ref_ckpts = [RESULTS_DIR / "checkpoints" / f"native224_ref_s{sd}" / "epoch_200.pt" for sd in (42, 43, 44)]
    ref_seed_rows, ref_s1_id, ref_s10_id = [], [], []
    ref_s1_o: dict[str, list[np.ndarray]] = {"shuf": [], "ninco": [], "dtd": []}
    ref_s10_o: dict[str, list[np.ndarray]] = {"shuf": [], "ninco": [], "dtd": []}
    for p in ref_ckpts:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        rm = PretrainedLeJEPAViT(384, 12, 6, 16, 224, 64, projector_bn=True)
        rm.load_state_dict(ck["model"])
        fm = rm.fused_eval_copy().to(device)
        c_tr, c_val = _batched_feats(FeatureTapModule(fm, "cls"), tr_ld, device), _batched_feats(FeatureTapModule(fm, "cls"), val_ld, device)
        lpc = fit_normed_linear_probe(c_tr.to(device), tr_y, c_val.to(device), val_y, epochs=80) * 100.0
        sr = _eval_single(p.parent.name, FeatureTapModule(fm, "head"), lpc)
        ref_seed_rows.append(sr)
        htr, hval = _batched_feats(FeatureTapModule(fm, "head"), tr_ld, device).numpy(), _batched_feats(FeatureTapModule(fm, "head"), val_ld, device).numpy()
        s1f = fit_ssd_kmeans_mahalanobis_scorer(htr[fit_idx], n_clusters=1, reg=0.1, l2_normalize=True, seed=0)
        s10f = fit_ssd_kmeans_mahalanobis_scorer(htr[fit_idx], n_clusters=10, reg=0.1, l2_normalize=True, seed=0)
        ref_s1_id.append(s1f(hval[ev_idx])); ref_s10_id.append(s10f(hval[ev_idx]))
        for sp_k in ("shuf", "ninco", "dtd"):
            ho = _batched_feats(FeatureTapModule(fm, "head"), ood_t[sp_k], device).numpy()
            ref_s1_o[sp_k].append(s1f(ho)); ref_s10_o[sp_k].append(s10f(ho))
        del fm; torch.cuda.empty_cache()
    r_ref: dict[str, object] = {
        "model_key": "ref_h64", "n_seeds": 3, "emb_dim": 64,
        "lp_imagenette_cls": round(float(np.mean([float(x["lp_imagenette_cls"]) for x in ref_seed_rows])), 2),  # type: ignore[arg-type]
        "lp_imagenette_cls_sd": round(sample_sd([float(x["lp_imagenette_cls"]) for x in ref_seed_rows]), 2),  # type: ignore[arg-type]
        "lp_imagenette_tap": round(float(np.mean([float(x["lp_imagenette_tap"]) for x in ref_seed_rows])), 2),  # type: ignore[arg-type]
        "lp_imagenette_tap_sd": round(sample_sd([float(x["lp_imagenette_tap"]) for x in ref_seed_rows]), 2),  # type: ignore[arg-type]
    }
    for sp_k in ("shuf", "ninco", "dtd"):
        a1s = [float(x[f"{sp_k}_ssd1"]) for x in ref_seed_rows]  # type: ignore[arg-type]
        a10s = [float(x[f"{sp_k}_ssd10"]) for x in ref_seed_rows]  # type: ignore[arg-type]
        dfs = [a1 - a10 for a1, a10 in zip(a1s, a10s)]
        _, dse, clo, chi = paired_bootstrap_auroc_diff(
            np.mean(ref_s1_id, axis=0), np.mean(ref_s1_o[sp_k], axis=0),
            np.mean(ref_s10_id, axis=0), np.mean(ref_s10_o[sp_k], axis=0), n_boot=2000, seed=2027,
        )
        r_ref.update({
            f"{sp_k}_ssd1": round(float(np.mean(a1s)), 4), f"{sp_k}_ssd1_se": round(sample_sd(a1s), 4),
            f"{sp_k}_ssd10": round(float(np.mean(a10s)), 4), f"{sp_k}_ssd10_se": round(sample_sd(a10s), 4),
            f"{sp_k}_diff_s1_minus_s10": round(float(np.mean(dfs)), 4), f"{sp_k}_diff_se": round(math.hypot(dse, sample_sd(dfs)), 4),
            f"{sp_k}_diff_ci_lo": round(clo, 4), f"{sp_k}_diff_ci_hi": round(chi, 4),
            f"{sp_k}_bold_winners": _winner_label(clo, chi),
        })

    ck_cl = torch.load(RESULTS_DIR / "checkpoints" / "native224_lejepa_lameff0931" / "epoch_300.pt", map_location="cpu", weights_only=False)
    cm = PretrainedLeJEPAViT(384, 12, 6, 16, 224, 64, projector_bn=False)
    cm.load_state_dict(ck_cl["model"])
    cfm = cm.fused_eval_copy().to(device)
    cl_ctr, cl_cval = _batched_feats(FeatureTapModule(cfm, "cls"), tr_ld, device), _batched_feats(FeatureTapModule(cfm, "cls"), val_ld, device)
    lp_cl_cls = fit_normed_linear_probe(cl_ctr.to(device), tr_y, cl_cval.to(device), val_y, epochs=80) * 100.0
    r_clean = _eval_single("clean_h64", FeatureTapModule(cfm, "head"), lp_cl_cls)
    del cfm; torch.cuda.empty_cache()

    out_rows.extend([r_ljs_hd, r_ljb_hd, r_ref, r_clean, r_ljs_cls, r_ljb_cls])
    for mk, fn_b, bsz_m in [
        ("ijepa_h_patch", lambda: load_ijepa_vit_in1k("facebook/ijepa_vith14_1k"), 32),
        ("dino1_s_cls", lambda: load_official_dino_vit("dino_vits16"), 64),
        ("dino_s_cls", lambda: FeatureTapModule(load_dino_vit_in1k("s16"), "cls"), 64),
        ("dinov2_s_cls", lambda: load_dinov2_vit("dinov2_vits14"), 64),
    ]:
        mm = fn_b().to(device).eval()
        out_rows.append(_eval_single(mk, mm, None, bsz=bsz_m))
        del mm; torch.cuda.empty_cache()
    write_tsv(RESULTS_DIR / "table2_uniform_probes_and_ties.tsv", out_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--part",
        choices=[
            "all", "fmnist5", "cifar_crop", "dino_zs", "in1k", "spectra", "in1k_and_spectra",
            "fix_fast_audits", "ijepa_smoke", "ijepa_exact", "table2_ties",
        ],
        default="all",
    )
    args = parser.parse_args()
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
        torch.cuda.set_per_process_memory_fraction(0.93)
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    if args.part in {"all", "fmnist5"}:
        run_fmnist_same_layer(device)
    if args.part in {"all", "cifar_crop"}:
        run_cifar10_area_crop_and_views(device)
    if args.part in {"all", "dino_zs"}:
        run_dino_and_zeroshot(device)
    if args.part in {"all", "in1k", "in1k_and_spectra"}:
        run_in1k_addons(device)
    if args.part in {"all", "spectra", "in1k_and_spectra"}:
        run_exact_spectra_and_ijepa(device)
    if args.part == "fix_fast_audits":
        run_fix_fast_audits(device)
    if args.part == "ijepa_smoke":
        run_ijepa_codim1_exact1280(device, smoke_only=True)
    if args.part == "ijepa_exact":
        run_ijepa_codim1_exact1280(device, smoke_only=False)
    if args.part == "table2_ties":
        run_table2_uniform_probes_and_ties(device)


if __name__ == "__main__":
    main()


