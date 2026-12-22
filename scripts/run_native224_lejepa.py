#!/usr/bin/env python3
"""Train and evaluate a clean native-224px LeJEPA ViT-S/16 on Imagenette.

The objective explicitly includes global-to-global and local-to-global alignment,
and applies alias-free Epps--Pulley SIGReg (33 knots on [0, 3]) to every view.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import datasets, transforms

from jepa_score.jacobian import eval_vit_vjp_spectrum, make_orthonormal_probes
from jepa_score.metrics import (
    bootstrap_auroc_se,
    covariance_error,
    fit_knn_scorer,
    fit_mahalanobis_scorer,
    fit_ssd_kmeans_mahalanobis_scorer,
    make_patch_shuffled,
    rankme,
    sample_sd,
    stratified_indices,
)
from jepa_score.pretrained_vits import PretrainedLeJEPAViT
from run_extended_vision import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    _load_native_224_ood,
    _norm_imagenet,
    fit_normed_linear_probe,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
# Checkpoint and result paths are namespaced by --run-name.

class EpochRandomSampler(Sampler[int]):
    """Deterministic epoch-wise shuffling that supports exact epoch resume."""

    def __init__(self, n_items: int, seed: int) -> None:
        self.n_items = n_items
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        gen = torch.Generator().manual_seed(self.seed + self.epoch)
        yield from torch.randperm(self.n_items, generator=gen).tolist()

    def __len__(self) -> int:
        return self.n_items


class MultiCropImagenette(Dataset):
    """Two global 224px views and six local 96px views of each Imagenette image."""

    def __init__(self, train: bool, cache_in_ram: bool = False) -> None:
        self.base = datasets.Imagenette(
            root=str(DATA_DIR),
            split="train" if train else "val",
            size="320px",
            download=not (DATA_DIR / "imagenette2-320").exists(),
        )
        self.cached_samples: list[tuple[object, int]] | None = None
        if cache_in_ram:
            from PIL import Image

            self.cached_samples = []
            for path, target in self.base._samples:
                with Image.open(path) as im:
                    self.cached_samples.append((im.convert("RGB").copy(), int(target)))
        color = transforms.RandomApply(
            [transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)], p=0.8
        )
        self.global_tfm = transforms.Compose(
            [
                transforms.RandomResizedCrop(224, scale=(0.40, 1.0), ratio=(3.0 / 4.0, 4.0 / 3.0)),
                transforms.RandomHorizontalFlip(),
                color,
                transforms.RandomGrayscale(p=0.2),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
        self.local_tfm = transforms.Compose(
            [
                transforms.RandomResizedCrop(96, scale=(0.10, 0.40), ratio=(3.0 / 4.0, 4.0 / 3.0)),
                transforms.RandomHorizontalFlip(),
                color,
                transforms.RandomGrayscale(p=0.2),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> tuple[list[torch.Tensor], int]:
        if self.cached_samples is not None:
            image, target = self.cached_samples[index]
        else:
            image, target = self.base[index]
        views = [self.global_tfm(image) for _ in range(2)] + [self.local_tfm(image) for _ in range(6)]
        return views, target


def cosine_lr(step: int, total_steps: int, warmup_steps: int, peak: float, minimum: float = 1e-5) -> float:
    if step < warmup_steps:
        return peak * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return minimum + 0.5 * (peak - minimum) * (1.0 + math.cos(math.pi * progress))


def initialize_vit(model: PretrainedLeJEPAViT) -> None:
    """Standard ViT initialization for training from scratch (loaders overwrite it later)."""
    nn.init.trunc_normal_(model.cls_token, std=0.02)
    nn.init.trunc_normal_(model.pos_embed, std=0.02)
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)


def _sigreg_views_batched(
    all_z: torch.Tensor,
    num_slices: int,
    num_knots: int = 33,
    t_max: float = 3.0,
) -> torch.Tensor:
    """Vectorized per-view Epps-Pulley SIGReg across `all_z` of shape `(V, B, d)`."""
    n_views, bsz, dim = all_z.shape
    device, dtype = all_z.device, all_z.dtype
    dirs = torch.randn(n_views, dim, num_slices, device=device, dtype=dtype)
    dirs = dirs / dirs.norm(dim=1, keepdim=True).clamp_min(1e-12)
    proj = torch.bmm(all_z, dirs)  # (V, B, S)
    t = torch.linspace(0.0, t_max, num_knots, device=device, dtype=dtype)
    dt = t_max / float(num_knots - 1)
    trap_w = torch.full((num_knots,), 2.0 * dt, device=device, dtype=dtype)
    trap_w[0] = dt
    trap_w[-1] = dt
    phi0 = torch.exp(-0.5 * t.pow(2))
    gauss_w = phi0 * trap_w
    angles = proj.unsqueeze(-1) * t  # (V, B, S, M)
    ecf_re = torch.cos(angles).mean(dim=1)
    ecf_im = torch.sin(angles).mean(dim=1)
    sq_err = (ecf_re - phi0).pow(2) + ecf_im.pow(2)
    return (sq_err * gauss_w).sum(dim=-1).mean() * float(bsz)


def _gpu_crop_and_photometric(
    imgs_01: torch.Tensor,
    out_size: int,
    scale_range: tuple[float, float],
    num_views: int,
) -> list[torch.Tensor]:
    """Sample `num_views` independent multi-crop + photometric views per image on GPU."""
    bsz, channels, _, _ = imgs_01.shape
    tot = num_views * bsz
    dev = imgs_01.device
    xr = imgs_01.repeat(num_views, 1, 1, 1)
    xr = torch.where(torch.rand(tot, 1, 1, 1, device=dev) < 0.5, xr.flip(-1), xr)

    area_frac = scale_range[0] + (scale_range[1] - scale_range[0]) * torch.rand(tot, device=dev)
    log_ratio = math.log(0.75) + (math.log(4.0 / 3.0) - math.log(0.75)) * torch.rand(tot, device=dev)
    aspect = torch.exp(log_ratio)
    sw = (area_frac * aspect).sqrt().clamp(0.05, 1.0)
    sh = (area_frac / aspect).sqrt().clamp(0.05, 1.0)
    tx = (torch.rand(tot, device=dev) * 2.0 - 1.0) * (1.0 - sw)
    ty = (torch.rand(tot, device=dev) * 2.0 - 1.0) * (1.0 - sh)
    theta = torch.zeros(tot, 2, 3, device=dev, dtype=xr.dtype)
    theta[:, 0, 0] = sw
    theta[:, 1, 1] = sh
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, [tot, channels, out_size, out_size], align_corners=False)
    aug = F.grid_sample(xr, grid, mode="bilinear", padding_mode="border", align_corners=False)

    # Photometric transforms matching galilai-group/lejepa (ColorJitter, Grayscale, Blur, Solarize).
    cj = (torch.rand(tot, 1, 1, 1, device=dev) < 0.8).to(aug.dtype)
    bright = 1.0 + (torch.rand(tot, 1, 1, 1, device=dev) * 2.0 - 1.0) * 0.40 * cj
    aug = (aug * bright).clamp(0.0, 1.0)
    mean_c = aug.mean(dim=(-2, -1), keepdim=True)
    contr = 1.0 + (torch.rand(tot, 1, 1, 1, device=dev) * 2.0 - 1.0) * 0.40 * cj
    aug = ((aug - mean_c) * contr + mean_c).clamp(0.0, 1.0)
    luma = 0.2989 * aug[:, 0:1] + 0.5870 * aug[:, 1:2] + 0.1140 * aug[:, 2:3]
    sat = 1.0 + (torch.rand(tot, 1, 1, 1, device=dev) * 2.0 - 1.0) * 0.20 * cj
    aug = ((aug - luma) * sat + luma).clamp(0.0, 1.0)
    tint = 1.0 + (torch.rand(tot, 3, 1, 1, device=dev) * 2.0 - 1.0) * 0.10 * cj
    aug = (aug * tint).clamp(0.0, 1.0)

    gs = torch.rand(tot, 1, 1, 1, device=dev) < 0.2
    aug = torch.where(gs, luma.expand_as(aug), aug)

    blur_mask = torch.rand(tot, 1, 1, 1, device=dev) < 0.5
    if bool(blur_mask.any()):
        k1d = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=dev, dtype=aug.dtype) / 16.0
        k2d = (k1d[:, None] * k1d[None, :]).view(1, 1, 5, 5).expand(channels, 1, 5, 5)
        blurred = F.conv2d(F.pad(aug, (2, 2, 2, 2), mode="reflect"), k2d, groups=channels)
        aug = torch.where(blur_mask, blurred, aug)

    sol_mask = (torch.rand(tot, 1, 1, 1, device=dev) < 0.2) & (aug >= 0.5)
    aug = torch.where(sol_mask, 1.0 - aug, aug)

    mean_t = torch.tensor(IMAGENET_MEAN, device=dev, dtype=aug.dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=dev, dtype=aug.dtype).view(1, 3, 1, 1)
    normed = (aug - mean_t) / std_t
    return list(normed.reshape(num_views, bsz, channels, out_size, out_size).unbind(0))


def multicrop_lejepa_loss(
    model: PretrainedLeJEPAViT,
    views: list[torch.Tensor],
    lam_ref: float,
    num_slices: int,
    detach_center: bool = False,
    symmetric_views: bool = False,
    num_knots: int = 33,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Global-centered multi-crop prediction and per-view SIGReg.

    When `symmetric_views=True`, matches `galilai-group/lejepa` (`MINIMAL.md` and
    `LeJEPA._compute_loss`) by averaging `(all_z - center)^2` uniformly across all
    8 views (`2:6` weighting) rather than `0.5 * (pred_global + pred_local)`.
    """
    global_x = torch.cat(views[:2], dim=0)
    local_x = torch.cat(views[2:], dim=0)
    global_z = model(global_x).float().reshape(2, len(views[0]), -1)
    local_z = model(local_x).float().reshape(6, len(views[0]), -1)
    center = global_z.mean(dim=0, keepdim=True)
    if detach_center:
        center = center.detach()
    pred_global = (global_z - center).pow(2).mean()
    pred_local = (local_z - center).pow(2).mean()
    all_z = torch.cat([global_z, local_z], dim=0)
    pred = (all_z - center).pow(2).mean() if symmetric_views else 0.5 * (pred_global + pred_local)
    reg = _sigreg_views_batched(all_z, num_slices=num_slices, num_knots=num_knots, t_max=3.0)
    loss = (1.0 - lam_ref) * pred + lam_ref * reg
    return loss, {
        "loss": float(loss.detach()),
        "pred_global": float(pred_global.detach()),
        "pred_local": float(pred_local.detach()),
        "sigreg_scaled": float(reg.detach()),
    }


def _load_uint8_ram_bank() -> torch.Tensor:
    """Decode Imagenette train split once into a pinned `(N, 3, 320, 320)` uint8 tensor for 0-worker GPU multi-crop."""
    prep = transforms.Compose([transforms.Resize(320), transforms.CenterCrop(320), transforms.PILToTensor()])
    base = datasets.Imagenette(
        root=str(DATA_DIR), split="train", size="320px", download=not (DATA_DIR / "imagenette2-320").exists()
    )
    tensors = [prep(base[i][0].convert("RGB")) for i in range(len(base))]
    return torch.stack(tensors, dim=0).contiguous()


def train(args: argparse.Namespace) -> Path:
    if not torch.cuda.is_available():
        raise RuntimeError("Native-224px LeJEPA training requires CUDA")
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    ckpt_dir = RESULTS_DIR / "checkpoints" / args.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    ram_bank: torch.Tensor | None = None
    loader: DataLoader | None = None
    if args.gpu_aug:
        t_bank = time.perf_counter()
        ram_bank = _load_uint8_ram_bank()
        n_items = len(ram_bank)
        steps_per_epoch = n_items // args.batch_size
        sampler = EpochRandomSampler(n_items, args.seed)
        print(f"Loaded uint8 RAM bank {tuple(ram_bank.shape)} in {time.perf_counter() - t_bank:.1f}s", flush=True)
    else:
        dataset = MultiCropImagenette(train=True, cache_in_ram=True)
        sampler = EpochRandomSampler(len(dataset), args.seed)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=args.num_workers > 0,
            drop_last=True,
            prefetch_factor=2 if args.num_workers > 0 else None,
        )
        steps_per_epoch = len(loader)

    model = PretrainedLeJEPAViT(
        embed_dim=384,
        depth=12,
        num_heads=6,
        patch_size=16,
        img_size=224,
        head_dim=64,
        projector_bn=args.projector_bn,
        drop_path_rate=args.drop_path,
    )
    initialize_vit(model)
    model.to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    train_model = torch.compile(model, dynamic=False) if args.compile else model

    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        is_final_head = name.endswith(("cva_module_proj.mlp.4.weight", "cva_module_proj.head.weight"))
        if (
            parameter.ndim >= 2
            and "pos_embed" not in name
            and "cls_token" not in name
            and not (args.no_head_wd and is_final_head)
        ):
            decay.append(parameter)
        else:
            no_decay.append(parameter)
    c_scale = (1.0 - args.lam_ref) + args.batch_size * args.lam_ref
    betas = (0.9, 0.999) if args.official_recipe else (0.9, 0.95)
    min_lr = args.lr / 1000.0 if args.official_recipe else 1e-5
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.05}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=betas,
        eps=1e-10 * c_scale,
        fused=True,
    )
    total_steps = args.epochs * steps_per_epoch
    warmup_epochs = 10 if args.official_recipe else min(20, args.epochs // 10)
    warmup_steps = warmup_epochs * steps_per_epoch
    start_epoch = 0
    global_step = 0
    extension_start_step = 0
    extension_total_steps = 0
    extension_start_lr = args.lr
    if args.resume and (ckpt_dir / "latest.pt").exists():
        checkpoint = torch.load(ckpt_dir / "latest.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        opt.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint["epoch"])
        global_step = int(checkpoint["global_step"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if "cuda_rng_state_all" in checkpoint:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
        print(f"Resumed epoch={start_epoch} step={global_step} from {ckpt_dir / 'latest.pt'}", flush=True)
    if args.smooth_extension:
        if start_epoch == 0 or args.epochs <= start_epoch:
            raise ValueError("--smooth-extension requires a resumable checkpoint and a larger --epochs target")
        previous_epochs = int(checkpoint["args"]["epochs"])
        previous_total_steps = previous_epochs * steps_per_epoch
        previous_warmup_steps = min(20, previous_epochs // 10) * steps_per_epoch
        previous_peak_lr = float(checkpoint["args"].get("lr", args.lr))
        extension_start_step = global_step
        extension_total_steps = (args.epochs - start_epoch) * steps_per_epoch
        extension_start_lr = cosine_lr(
            max(0, global_step - 1), previous_total_steps, previous_warmup_steps, previous_peak_lr
        )
        print(
            f"Smooth extension: {start_epoch}->{args.epochs} epochs, "
            f"LR {extension_start_lr:.2e} -> {args.extension_min_lr:.2e}",
            flush=True,
        )

    training_log = RESULTS_DIR / f"{args.run_name}_training.tsv"
    write_header = not training_log.exists() or start_epoch == 0
    with training_log.open("a", newline="") as log_file:
        writer = csv.DictWriter(
            log_file,
            fieldnames=["epoch", "global_step", "lr", "loss", "pred_global", "pred_local", "sigreg_scaled", "minutes"],
            delimiter="\t",
        )
        if write_header:
            writer.writeheader()
        for epoch in range(start_epoch, args.epochs):
            sampler.set_epoch(epoch)
            model.train()
            t0 = time.perf_counter()
            sums = {"loss": 0.0, "pred_global": 0.0, "pred_local": 0.0, "sigreg_scaled": 0.0}
            if ram_bank is not None:
                order = list(sampler)
                batch_iter = (
                    (si, ram_bank[order[si * args.batch_size : (si + 1) * args.batch_size]])
                    for si in range(steps_per_epoch)
                )
            else:
                assert loader is not None
                batch_iter = ((si, v_batch[0]) for si, v_batch in enumerate(loader))

            for step_in_epoch, raw_batch in batch_iter:
                if ram_bank is not None:
                    assert isinstance(raw_batch, torch.Tensor)
                    imgs_01 = raw_batch.to(device, non_blocking=True).float().div_(255.0)
                    views = _gpu_crop_and_photometric(imgs_01, 224, (0.30, 1.0), 2) + _gpu_crop_and_photometric(
                        imgs_01, 96, (0.05, 0.30), 6
                    )
                else:
                    views = [v.to(device, non_blocking=True) for v in raw_batch]
                if extension_total_steps > 0:
                    extension_progress = (global_step - extension_start_step) / float(extension_total_steps)
                    lr_now = args.extension_min_lr + 0.5 * (extension_start_lr - args.extension_min_lr) * (
                        1.0 + math.cos(math.pi * extension_progress)
                    )
                else:
                    lr_now = cosine_lr(global_step, total_steps, warmup_steps, args.lr, minimum=min_lr)
                for group in opt.param_groups:
                    group["lr"] = lr_now
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss, stats = multicrop_lejepa_loss(
                        train_model,
                        views,
                        args.lam_ref,
                        args.num_slices,
                        detach_center=args.detach_center,
                        symmetric_views=args.symmetric_views,
                        num_knots=args.num_knots,
                    )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0 * c_scale)
                opt.step()
                if not torch.isfinite(loss.detach()):
                    raise RuntimeError(f"Non-finite loss at epoch={epoch} step={global_step}")
                for key in sums:
                    sums[key] += stats[key]
                global_step += 1
                if args.smoke_steps and global_step >= args.smoke_steps:
                    args.epochs = epoch + 1
                    break
                if step_in_epoch % args.log_every == 0:
                    print(
                        f"epoch={epoch + 1:03d}/{args.epochs} step={step_in_epoch + 1:03d}/{steps_per_epoch} "
                        f"lr={lr_now:.2e} loss={stats['loss']:.4f} pg={stats['pred_global']:.4f} "
                        f"pl={stats['pred_local']:.4f} reg={stats['sigreg_scaled']:.4f}",
                        flush=True,
                    )
            minutes = (time.perf_counter() - t0) / 60.0
            row = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "lr": f"{lr_now:.8g}",
                **{key: f"{value / max(1, step_in_epoch + 1):.6f}" for key, value in sums.items()},
                "minutes": f"{minutes:.3f}",
            }
            writer.writerow(row)
            log_file.flush()
            print(f"EPOCH_DONE {json.dumps(row)}", flush=True)
            latest = {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "epoch": epoch + 1,
                "global_step": global_step,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state_all": torch.cuda.get_rng_state_all(),
                "args": vars(args),
            }
            torch.save(latest, ckpt_dir / "latest.pt")
            if (epoch + 1) % args.save_every == 0 or epoch + 1 == args.epochs:
                torch.save(latest, ckpt_dir / f"epoch_{epoch + 1:03d}.pt")
            if args.smoke_steps:
                break
    return ckpt_dir / "latest.pt"


def _features(model: nn.Module, images: torch.Tensor, batch_size: int = 50) -> np.ndarray:
    with torch.no_grad():
        return torch.cat([model(images[i : i + batch_size]).float().cpu() for i in range(0, len(images), batch_size)]).numpy()


@torch.no_grad()
def _probe_features(model: PretrainedLeJEPAViT, images: torch.Tensor, tap: str) -> torch.Tensor:
    outputs = []
    for i in range(0, len(images), 100):
        xb = images[i : i + 100]
        outputs.append((model.encode_cls(xb) if tap == "cls" else model.encode_head(xb)).float())
    return torch.cat(outputs)


def evaluate(checkpoint_path: Path, seed: int = 42, save_tsv: bool = True) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    train_args = checkpoint.get("args", {})
    has_bn = bool(train_args.get("projector_bn", False)) or any(
        "cva_module_proj.bn1." in k for k in checkpoint["model"]
    )
    raw_model = PretrainedLeJEPAViT(
        embed_dim=384, depth=12, num_heads=6, patch_size=16, img_size=224, head_dim=64, projector_bn=has_bn
    )
    raw_model.load_state_dict(checkpoint["model"])
    model = raw_model.fused_eval_copy().to(device)

    img_tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    inet_tr = datasets.Imagenette(root=str(DATA_DIR), split="train", size="320px", download=False, transform=img_tfm)
    inet_val = datasets.Imagenette(root=str(DATA_DIR), split="val", size="320px", download=False, transform=img_tfm)
    fit_idx = stratified_indices([s[1] for s in inet_tr._samples], 1000, seed=2027)
    id_idx = stratified_indices([s[1] for s in inet_val._samples], 500, seed=2027)
    id_fit_01 = torch.stack([inet_tr[int(i)][0] for i in fit_idx])
    id_ev_01 = torch.stack([inet_val[int(i)][0] for i in id_idx])
    native_ood = dict(_load_native_224_ood(img_tfm, n_ev=500))
    id_fit = _norm_imagenet(id_fit_01).to(device)
    id_ev = _norm_imagenet(id_ev_01).to(device)
    splits: list[tuple[str, torch.Tensor]] = [
        ("shuf", _norm_imagenet(make_patch_shuffled(id_ev_01, grid=4, seed=777)).to(device)),
        ("shuf_g7", _norm_imagenet(make_patch_shuffled(id_ev_01, grid=7, seed=777)).to(device)),
    ]
    for key in ("ninco", "dtd", "inat"):
        if key in native_ood:
            splits.append((key, _norm_imagenet(native_ood[key]).to(device)))

    z_fit = _features(model, id_fit)
    maha = fit_mahalanobis_scorer(z_fit, reg=0.1, l2_normalize=False)
    ssd1 = fit_ssd_kmeans_mahalanobis_scorer(z_fit, n_clusters=1, reg=0.1, l2_normalize=True, seed=0)
    ssd10 = fit_ssd_kmeans_mahalanobis_scorer(z_fit, n_clusters=10, reg=0.1, l2_normalize=True, seed=0)
    ssd10_raw = fit_ssd_kmeans_mahalanobis_scorer(z_fit, n_clusters=10, reg=0.1, l2_normalize=False, seed=0)
    knn50 = fit_knn_scorer(z_fit, k=50, l2_normalize=True)
    u64 = make_orthonormal_probes(64, 64, seed=77)
    _, sv_id = eval_vit_vjp_spectrum(model, id_ev, num_probes=64, batch_size=25, probes=u64)
    z_id = _features(model, id_ev)
    s_id = np.log(sv_id).sum(1)
    t1_id = np.log(sv_id[:, 0])
    rad_id = -0.5 * np.sum(z_id**2, axis=1)
    scores_id = {
        "maha": maha(z_id),
        "ssd1": ssd1(z_id),
        "ssd10": ssd10(z_id),
        "ssd10_raw": ssd10_raw(z_id),
        "knn": knn50(z_id),
    }

    train_eval = _norm_imagenet(torch.stack([inet_tr[i][0] for i in range(len(inet_tr))])).to(device)
    val_eval = _norm_imagenet(torch.stack([inet_val[i][0] for i in range(len(inet_val))])).to(device)
    y_train = torch.tensor([s[1] for s in inet_tr._samples], device=device)
    y_val = torch.tensor([s[1] for s in inet_val._samples], device=device)
    lp_cls = fit_normed_linear_probe(
        _probe_features(model, train_eval, "cls"), y_train, _probe_features(model, val_eval, "cls"), y_val
    )
    lp_head = fit_normed_linear_probe(
        _probe_features(model, train_eval, "head"), y_train, _probe_features(model, val_eval, "head"), y_val
    )
    z_fullval = _features(model, val_eval)
    cov_fullval = np.cov(z_fullval, rowvar=False)

    batch_size = int(train_args.get("batch_size", 64))
    lam_ref = float(train_args.get("lam_ref", 0.05))
    c_scale = (1.0 - lam_ref) + batch_size * lam_ref
    actual_seed = int(train_args.get("seed", seed))
    row: dict[str, object] = {
        "model_key": str(train_args.get("run_name", checkpoint_path.parent.name)),
        "epochs": int(checkpoint["epoch"]),
        "seed": actual_seed,
        "batch_size": batch_size,
        "lam_ref": lam_ref,
        "lam_eff": round(batch_size * lam_ref / c_scale, 6),
        "num_knots": int(train_args.get("num_knots", 33)),
        "t_max": 3.0,
        "global_views": 2,
        "local_views": 6,
        "projector_bn": has_bn,
        "no_head_wd": bool(train_args.get("no_head_wd", False)),
        "prediction_objective": (
            "global_centered_symmetric_8view"
            if bool(train_args.get("symmetric_views", False))
            else "global_centered_equal_group_weight"
        ),
        "center_detached": bool(train_args.get("detach_center", False)),
        "lp_cls": round(100.0 * lp_cls, 3),
        "lp_head": round(100.0 * lp_head, 3),
        "rankme": round(rankme(z_id), 4),
        "cov_err": round(covariance_error(z_id), 4),
        "rankme_fullval": round(rankme(z_fullval), 4),
        "tr_cov_per_d_fullval": round(float(np.trace(cov_fullval)) / 64.0, 4),
        "cov_err_fullval": round(covariance_error(z_fullval), 4),
    }
    for bi, (key, ood) in enumerate(splits):
        _, sv_ood = eval_vit_vjp_spectrum(model, ood, num_probes=64, batch_size=25, probes=u64)
        z_ood = _features(model, ood)
        score_map = {
            "exact64": (s_id, np.log(sv_ood).sum(1)),
            "top1": (t1_id, np.log(sv_ood[:, 0])),
            "0rad": (rad_id, -0.5 * np.sum(z_ood**2, axis=1)),
            "maha": (scores_id["maha"], maha(z_ood)),
            "ssd1": (scores_id["ssd1"], ssd1(z_ood)),
            "ssd10": (scores_id["ssd10"], ssd10(z_ood)),
            "ssd10_raw": (scores_id["ssd10_raw"], ssd10_raw(z_ood)),
            "knn": (scores_id["knn"], knn50(z_ood)),
        }
        for metric, (id_scores, ood_scores) in score_map.items():
            estimate, se = bootstrap_auroc_se(id_scores, ood_scores, n_boot=2000, seed=100 * bi + 7)
            row[f"{key}_{metric}"] = round(estimate, 4)
            row[f"{key}_{metric}_se"] = round(se, 4)
        print(f"EVAL {key} exact64={row[f'{key}_exact64']} SSD10={row[f'{key}_ssd10']}", flush=True)

    # Upsampled 32^2 -> 224^2 SVHN and CIFAR-100 controls (n = 250, matching Table 11 Parts C-D).
    n_up = 250
    id_up_idx = stratified_indices([s[1] for s in inet_val._samples], n_up, seed=2027)
    id_sharp250_01 = torch.stack([inet_val[int(i)][0] for i in id_up_idx])
    id_blur250_01 = F.interpolate(
        F.interpolate(id_sharp250_01, size=(32, 32), mode="area"),
        size=(224, 224),
        mode="bilinear",
        align_corners=False,
    )
    id_sharp250 = _norm_imagenet(id_sharp250_01).to(device)
    id_blur250 = _norm_imagenet(id_blur250_01).to(device)
    _, sv_is250 = eval_vit_vjp_spectrum(model, id_sharp250, num_probes=64, batch_size=25, probes=u64)
    _, sv_ib250 = eval_vit_vjp_spectrum(model, id_blur250, num_probes=64, batch_size=25, probes=u64)
    s_is250 = np.log(sv_is250).sum(1)
    s_ib250 = np.log(sv_ib250).sum(1)
    z_is250 = _features(model, id_sharp250)
    mh_is250 = maha(z_is250)
    ss_is250 = ssd10(z_is250)

    raw_tfm = transforms.ToTensor()
    svhn_te = datasets.SVHN(root=str(DATA_DIR), split="test", download=False, transform=raw_tfm)
    c100_te = datasets.CIFAR100(root=str(DATA_DIR), train=False, download=False, transform=raw_tfm)
    up_ood = [
        (
            "svhn",
            _norm_imagenet(
                F.interpolate(
                    torch.stack([svhn_te[int(i)][0] for i in stratified_indices(svhn_te.labels, n_up, seed=2027)]),
                    size=(224, 224),
                    mode="bilinear",
                    align_corners=False,
                )
            ).to(device),
        ),
        (
            "c100",
            _norm_imagenet(
                F.interpolate(
                    torch.stack([c100_te[int(i)][0] for i in stratified_indices(c100_te.targets, n_up, seed=2027)]),
                    size=(224, 224),
                    mode="bilinear",
                    align_corners=False,
                )
            ).to(device),
        ),
    ]
    for ui, (ukey, u_imgs) in enumerate(up_ood):
        _, sv_u = eval_vit_vjp_spectrum(model, u_imgs, num_probes=64, batch_size=25, probes=u64)
        s_u = np.log(sv_u).sum(1)
        z_u = _features(model, u_imgs)
        for m_name, (a_sc, b_sc), b_seed in [
            ("sharp_exact64", (s_is250, s_u), 500 + ui),
            ("blur_exact64", (s_ib250, s_u), 600 + ui),
            ("maha", (mh_is250, maha(z_u)), 700 + ui),
            ("ssd10", (ss_is250, ssd10(z_u)), 800 + ui),
        ]:
            est, se = bootstrap_auroc_se(a_sc, b_sc, n_boot=500, seed=b_seed)
            row[f"{ukey}_up_{m_name}"] = round(est, 4)
            row[f"{ukey}_up_{m_name}_se"] = round(se, 4)
        print(
            f"EVAL {ukey}_up sharp={row[f'{ukey}_up_sharp_exact64']} blur={row[f'{ukey}_up_blur_exact64']} "
            f"maha={row[f'{ukey}_up_maha']} ssd10={row[f'{ukey}_up_ssd10']}",
            flush=True,
        )

    if save_tsv:
        out = RESULTS_DIR / f"{row['model_key']}.tsv"
        with out.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerow(row)
        print(f"Saved {out}: {json.dumps(row)}", flush=True)
    return row


def aggregate_checkpoints(ckpt_paths: list[Path], out_tsv: Path, summary_key: str) -> None:
    """Evaluate multiple independent training seeds and write per-seed rows plus a mean/SD summary row."""
    seed_rows = [evaluate(p, save_tsv=True) for p in ckpt_paths]
    summary: dict[str, object] = {
        "model_key": summary_key,
        "epochs": seed_rows[0]["epochs"],
        "seed": "mean_sd",
        "batch_size": seed_rows[0]["batch_size"],
        "lam_ref": seed_rows[0]["lam_ref"],
        "lam_eff": seed_rows[0]["lam_eff"],
        "num_knots": seed_rows[0]["num_knots"],
        "t_max": seed_rows[0]["t_max"],
        "global_views": seed_rows[0]["global_views"],
        "local_views": seed_rows[0]["local_views"],
        "projector_bn": seed_rows[0]["projector_bn"],
        "no_head_wd": seed_rows[0]["no_head_wd"],
        "prediction_objective": seed_rows[0]["prediction_objective"],
        "center_detached": seed_rows[0]["center_detached"],
    }
    skip_keys = set(summary.keys())
    for key in seed_rows[0]:
        if key in skip_keys or key.endswith("_se"):
            continue
        vals = [float(r[key]) for r in seed_rows]
        summary[key] = round(float(np.mean(vals)), 4)
        summary[f"{key}_sd"] = round(sample_sd(vals), 4)
    all_rows = seed_rows + [summary]
    fieldnames = list(dict.fromkeys(k for r in all_rows for k in r))
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with out_tsv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Saved multi-seed ledger {out_tsv}: {json.dumps(summary)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--run-name", default="native224_lejepa")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--num-slices", type=int, default=128)
    parser.add_argument("--num-knots", type=int, default=33)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--lam-ref", type=float, default=0.05)
    parser.add_argument("--projector-bn", action="store_true", help="Use official 3-layer BatchNorm1d projector folded at eval")
    parser.add_argument("--no-projector-bn", action="store_true", help="Override --official-recipe to disable projector BatchNorm1d")
    parser.add_argument("--lam-ref-override", type=float, default=None, help="Override --official-recipe lam_ref for single-knob ablations")
    parser.add_argument("--no-head-wd", action="store_true", help="Exclude final 64D linear SIGReg head from weight decay")
    parser.add_argument("--symmetric-views", action="store_true", help="Use official symmetric 2:6 MSE across all 8 views")
    parser.add_argument("--drop-path", type=float, default=0.0, help="Stochastic depth rate during training")
    parser.add_argument("--gpu-aug", action="store_true", help="Run zero-worker GPU multi-crop + blur + solarize from RAM bank")
    parser.add_argument(
        "--official-recipe",
        action="store_true",
        help="Preset matching galilai-group/stable-pretraining imagenet10 ViT-S/16 LeJEPA benchmark",
    )
    parser.add_argument(
        "--detach-center",
        action="store_true",
        help="For new controls, stop local-view gradients through the global mean (reported H64 run leaves it attached)",
    )
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smooth-extension", action="store_true")
    parser.add_argument("--extension-min-lr", type=float, default=1e-6)
    parser.add_argument("--smoke-steps", type=int, default=0)
    parser.add_argument("--eval-only", type=Path)
    parser.add_argument("--aggregate-ckpts", type=str, help="Comma-separated checkpoint paths for multi-seed summary")
    parser.add_argument("--out-tsv", type=Path, default=RESULTS_DIR / "native224_lejepa_multiseed.tsv")
    args = parser.parse_args()
    if args.official_recipe:
        args.projector_bn = not args.no_projector_bn
        args.no_head_wd = True
        args.symmetric_views = True
        args.gpu_aug = True
        args.compile = True
        args.drop_path = 0.1
        args.num_slices = 1024
        args.num_knots = 17
        args.batch_size = 128
        args.lam_ref = 0.02 if args.lam_ref_override is None else args.lam_ref_override
        args.lr = 5e-4
    if args.aggregate_ckpts:
        ckpts = [Path(p.strip()) for p in args.aggregate_ckpts.split(",") if p.strip()]
        aggregate_checkpoints(ckpts, args.out_tsv, summary_key=args.run_name)
        return
    checkpoint = args.eval_only if args.eval_only is not None else train(args)
    if args.smoke_steps and args.eval_only is None:
        print(f"Smoke training passed: {checkpoint}")
    else:
        evaluate(checkpoint, seed=args.seed)


if __name__ == "__main__":
    main()
