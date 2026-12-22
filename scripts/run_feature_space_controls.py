#!/usr/bin/env python3
"""Feature-space OOD controls: L2 normalization, K=1, and K != class count."""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from torchvision import datasets, transforms

from jepa_score.jacobian import eval_vit_vjp_spectrum, make_orthonormal_probes
from jepa_score.metrics import (
    bootstrap_auroc_se,
    fit_knn_scorer,
    fit_mahalanobis_scorer,
    fit_ssd_kmeans_mahalanobis_scorer,
    make_patch_shuffled,
    sample_sd,
    stratified_indices,
)
from jepa_score.pretrained_vits import (
    FeatureTapModule,
    PretrainedLeJEPAViT,
    load_dino_vit_in1k,
    load_dinov2_vit,
    load_ijepa_vit_in1k,
    load_lejepa_vit_in1k,
    load_official_dino_vit,
)
from run_extended_vision import _load_native_224_ood, _norm_imagenet

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(key: str) -> nn.Module:
    if key == "lejepa_s_head":
        return FeatureTapModule(load_lejepa_vit_in1k("s16"), "head")
    if key == "lejepa_s_cls":
        return FeatureTapModule(load_lejepa_vit_in1k("s16"), "cls")
    if key == "lejepa_b_head":
        return FeatureTapModule(load_lejepa_vit_in1k("b16"), "head")
    if key == "lejepa_b_cls":
        return FeatureTapModule(load_lejepa_vit_in1k("b16"), "cls")
    if key == "dino_s_cls":
        return FeatureTapModule(load_dino_vit_in1k("s16"), "cls")
    if key == "dino1_s_cls":
        return load_official_dino_vit("dino_vits16")
    if key == "dinov2_s_cls":
        return load_dinov2_vit("dinov2_vits14")
    if key == "ijepa_h_patch":
        return load_ijepa_vit_in1k("facebook/ijepa_vith14_1k")
    if key == "clean_h64":
        ckpt_path = RESULTS_DIR / "checkpoints" / "native224_lejepa_lameff0931" / "epoch_300.pt"
        model = PretrainedLeJEPAViT(embed_dim=384, depth=12, num_heads=6, patch_size=16, img_size=224, head_dim=64)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        return FeatureTapModule(model, "head")
    raise ValueError(f"Unknown model key: {key}")


@torch.no_grad()
def extract_features(
    model: nn.Module,
    dataset: Dataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> np.ndarray:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )
    chunks = []
    for batch in loader:
        images = batch[0].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(images)
        chunks.append(out.float().cpu().numpy())
    return np.concatenate(chunks).astype(np.float32)


@torch.no_grad()
def load_normalized_images(dataset: Dataset, batch_size: int, num_workers: int) -> torch.Tensor:
    """Materialize a small normalized image subset without retaining a DataLoader."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return torch.cat([_norm_imagenet(batch[0]) for batch in loader])


def evaluate_zero_shot_scores(
    model: nn.Module,
    id_dataset: Dataset,
    ood_dataset: Dataset,
    emb_dim: int,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, object]:
    """Evaluate radial and exact-64/VJP-16 scores on the same all-class ID subset."""
    id_images = load_normalized_images(id_dataset, args.batch_size, args.num_workers).to(device)
    ood_images = load_normalized_images(ood_dataset, args.batch_size, args.num_workers).to(device)
    n_probes = 64 if emb_dim == 64 else 16
    n_draws = 1 if emb_dim == 64 else 5
    scale = emb_dim / float(n_probes)
    auroc_draws: list[float] = []
    se_draws: list[float] = []
    bs_vjp = 8 if emb_dim >= 1024 else (20 if emb_dim == 64 else 25)
    for draw_idx in range(n_draws):
        probes = make_orthonormal_probes(emb_dim, n_probes, seed=77 + draw_idx)
        _, sv_id = eval_vit_vjp_spectrum(
            model, id_images, num_probes=n_probes, batch_size=bs_vjp, probes=probes
        )
        _, sv_ood = eval_vit_vjp_spectrum(
            model, ood_images, num_probes=n_probes, batch_size=bs_vjp, probes=probes
        )
        est, boot_se = bootstrap_auroc_se(
            np.log(sv_id).sum(1) * scale, np.log(sv_ood).sum(1) * scale, n_boot=2000, seed=8100 + draw_idx
        )
        auroc_draws.append(est)
        se_draws.append(boot_se)
    jepa = float(np.mean(auroc_draws))
    u_se = sample_sd(auroc_draws) / math.sqrt(n_draws) if n_draws > 1 else 0.0
    jepa_se = math.hypot(float(np.mean(se_draws)), u_se)
    z_id = _features_for_score(model, id_images)
    z_ood = _features_for_score(model, ood_images)
    rad, rad_se = bootstrap_auroc_se(
        -0.5 * np.sum(z_id**2, axis=1), -0.5 * np.sum(z_ood**2, axis=1), n_boot=2000, seed=8109
    )
    return {
        "jepa_method": "exact64" if emb_dim == 64 else "vjp16_r5",
        "jepa_n_id_eval": len(id_dataset),
        "jepa_auroc": round(jepa, 4),
        "jepa_se": round(jepa_se, 4),
        "zero_rad_auroc": round(rad, 4),
        "zero_rad_se": round(rad_se, 4),
    }


@torch.no_grad()
def _features_for_score(model: nn.Module, images: torch.Tensor, batch_size: int = 50) -> np.ndarray:
    device = next(model.parameters()).device
    return torch.cat([model(images[i : i + batch_size]).float().cpu() for i in range(0, len(images), batch_size)]).numpy()


def scorer_suite(z_fit: np.ndarray, clusters: list[int], include_tied: bool = False) -> dict[str, object]:
    scorers: dict[str, object] = {
        "maha1_raw": fit_mahalanobis_scorer(z_fit, reg=0.1, l2_normalize=False),
        "ssd10_raw": fit_ssd_kmeans_mahalanobis_scorer(
            z_fit, n_clusters=10, reg=0.1, l2_normalize=False, seed=0
        ),
        "knn50_l2": fit_knn_scorer(z_fit, k=50, l2_normalize=True),
    }
    for k in clusters:
        scorers[f"ssd{k}_l2"] = fit_ssd_kmeans_mahalanobis_scorer(
            z_fit, n_clusters=k, reg=0.1, l2_normalize=True, seed=0
        )
        if include_tied and k > 1:
            scorers[f"tied_ssd{k}_l2"] = fit_ssd_kmeans_mahalanobis_scorer(
                z_fit, n_clusters=k, reg=0.1, l2_normalize=True, tied_covariance=True, seed=0
            )
    return scorers


def evaluate_split(
    scorers: dict[str, object],
    z_id: np.ndarray,
    z_ood: np.ndarray,
    split_seed: int,
) -> dict[str, float]:
    row: dict[str, float] = {}
    for metric_idx, (name, scorer) in enumerate(scorers.items()):
        estimate, se = bootstrap_auroc_se(scorer(z_id), scorer(z_ood), n_boot=2000, seed=split_seed + metric_idx)
        row[f"{name}_auroc"] = round(estimate, 4)
        row[f"{name}_se"] = round(se, 4)
    return row


def existing_rows(out: Path) -> list[dict[str, str]]:
    if not out.exists():
        return []
    with out.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def imagenet_protocol(args: argparse.Namespace, device: torch.device, models: list[str]) -> Path:
    if args.imagenet_val is None:
        raise ValueError("--imagenet-val must point to an authorized ImageFolder with 1,000 class directories")
    img_tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    id_dataset = datasets.ImageFolder(str(args.imagenet_val), transform=img_tfm)
    if len(id_dataset.classes) != 1000 or len(id_dataset) != 50000:
        raise ValueError(f"Expected 50,000 images/1,000 classes, found {len(id_dataset)}/{len(id_dataset.classes)}")
    fit_idx = stratified_indices(id_dataset.targets, args.n_fit, seed=2027)
    fit_set = set(int(i) for i in fit_idx)
    eval_idx = np.array([i for i in range(len(id_dataset)) if i not in fit_set], dtype=np.int64)
    fit_dataset = Subset(id_dataset, fit_idx)
    eval_dataset = Subset(id_dataset, eval_idx)
    eval_targets = np.asarray(id_dataset.targets, dtype=np.int64)[eval_idx]
    jac_local_idx = stratified_indices(eval_targets, min(1000, len(eval_idx)), seed=2028)
    jac_dataset = Subset(id_dataset, eval_idx[jac_local_idx])

    ninco_root = DATA_DIR / "NINCO" / "NINCO_OOD_classes"
    ninco_dataset = datasets.ImageFolder(str(ninco_root), transform=img_tfm)
    ninco_idx = stratified_indices(ninco_dataset.targets, 500, seed=2027)
    ninco_dataset = Subset(ninco_dataset, ninco_idx)
    clusters = [1, 10, 50, 100]
    out = RESULTS_DIR / "feature_space_controls_imagenet1k.tsv"
    prior_map = {str(r["model_key"]): r for r in existing_rows(out)}
    rows: list[dict[str, object]] = [] if args.overwrite else list(existing_rows(out))
    completed = {str(row["model_key"]) for row in rows}
    fit_per_class = args.n_fit // 1000
    for model_key in models:
        if model_key in completed:
            print(f"Skipping completed {model_key}")
            continue
        t0 = time.perf_counter()
        model = build_model(model_key).to(device).eval()
        z_fit = extract_features(model, fit_dataset, device, args.batch_size, args.num_workers)
        z_id = extract_features(model, jac_dataset, device, args.batch_size, args.num_workers)
        z_ninco = extract_features(model, ninco_dataset, device, args.batch_size, args.num_workers)
        scorers = scorer_suite(z_fit, clusters, include_tied=True)
        row: dict[str, object] = {
            "model_key": model_key,
            "protocol": f"ImageNet-1K val: {fit_per_class}/class fit, matched 1/class (n=1000) held-out eval",
            "n_fit": len(fit_idx),
            "n_id_eval": len(jac_dataset),
            "n_ood_eval": len(ninco_idx),
            "n_classes": 1000,
            "ood": "NINCO",
            **evaluate_split(scorers, z_id, z_ninco, split_seed=7000),
        }
        if not args.skip_jacobian:
            row.update(evaluate_zero_shot_scores(model, jac_dataset, ninco_dataset, z_fit.shape[1], device, args))
        elif model_key in prior_map:
            for k_keep in (
                "jepa_method",
                "jepa_n_id_eval",
                "jepa_auroc",
                "jepa_se",
                "zero_rad_auroc",
                "zero_rad_se",
            ):
                if k_keep in prior_map[model_key]:
                    row[k_keep] = prior_map[model_key][k_keep]
        rows.append(row)
        with out.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"IMAGENET_CONTROL {model_key} ({time.perf_counter() - t0:.1f}s): {row}", flush=True)
        del model, z_fit, z_id, z_ninco, scorers
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def imagenette_protocol(args: argparse.Namespace, device: torch.device, models: list[str]) -> Path:
    img_tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    inet_tr = datasets.Imagenette(root=str(DATA_DIR), split="train", size="320px", download=False, transform=img_tfm)
    inet_val = datasets.Imagenette(root=str(DATA_DIR), split="val", size="320px", download=False, transform=img_tfm)
    fit_idx = stratified_indices([s[1] for s in inet_tr._samples], 1000, seed=2027)
    id_idx = stratified_indices([s[1] for s in inet_val._samples], 500, seed=2027)
    id_fit_01 = torch.stack([inet_tr[int(i)][0] for i in fit_idx])
    id_ev_01 = torch.stack([inet_val[int(i)][0] for i in id_idx])
    fit_dataset = TensorDataset(_norm_imagenet(id_fit_01))
    id_dataset = TensorDataset(_norm_imagenet(id_ev_01))
    shuf_dataset = TensorDataset(_norm_imagenet(make_patch_shuffled(id_ev_01, grid=4, seed=777)))
    ood_datasets: dict[str, Dataset] = {"shuf": shuf_dataset}
    for key, images in _load_native_224_ood(img_tfm, n_ev=500):
        if key in {"ninco", "dtd"}:
            ood_datasets[key] = TensorDataset(_norm_imagenet(images))

    out = RESULTS_DIR / "feature_space_controls_imagenette.tsv"
    rows: list[dict[str, object]] = [] if args.overwrite else list(existing_rows(out))
    completed = {str(row["model_key"]) for row in rows}
    for model_key in models:
        if model_key in completed:
            print(f"Skipping completed {model_key}")
            continue
        t0 = time.perf_counter()
        model = build_model(model_key).to(device).eval()
        z_fit = extract_features(model, fit_dataset, device, args.batch_size, args.num_workers)
        z_id = extract_features(model, id_dataset, device, args.batch_size, args.num_workers)
        scorers = scorer_suite(z_fit, clusters=[1, 10])
        for split_idx, (split, ood_dataset) in enumerate(ood_datasets.items()):
            z_ood = extract_features(model, ood_dataset, device, args.batch_size, args.num_workers)
            row: dict[str, object] = {
                "model_key": model_key,
                "protocol": "Imagenette train fit / val eval",
                "n_fit": 1000,
                "n_id_eval": 500,
                "n_ood_eval": len(ood_dataset),
                "n_classes": 10,
                "ood": split,
                **evaluate_split(scorers, z_id, z_ood, split_seed=1000 * split_idx),
            }
            rows.append(row)
        with out.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"IMAGENETTE_CONTROL {model_key} ({time.perf_counter() - t0:.1f}s)", flush=True)
        del model, z_fit, z_id, scorers
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=["imagenette", "imagenet"], default="imagenette")
    parser.add_argument("--imagenet-val", type=Path)
    parser.add_argument("--n-fit", type=int, default=45000)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-jacobian", action="store_true")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--models",
        default="lejepa_s_head,lejepa_s_cls,lejepa_b_head,lejepa_b_cls,dino_s_cls,dinov2_s_cls,ijepa_h_patch",
    )
    args = parser.parse_args()
    models = [key.strip() for key in args.models.split(",") if key.strip()]
    if args.protocol == "imagenet" and "ijepa_h_patch" in models:
        models.remove("ijepa_h_patch")
        print("Skipping I-JEPA-H/14 for the K=100 ImageNet control to bound per-cluster covariance cost")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    out = imagenet_protocol(args, device, models) if args.protocol == "imagenet" else imagenette_protocol(args, device, models)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
