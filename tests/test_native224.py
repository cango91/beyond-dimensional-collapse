"""Behavioral tests for the clean native-224px multi-crop LeJEPA objective."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from jepa_score.pretrained_vits import PretrainedLeJEPAViT  # noqa: E402
from run_extended_vision import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from run_native224_lejepa import EpochRandomSampler, MultiCropImagenette, multicrop_lejepa_loss  # noqa: E402


@pytest.mark.parametrize("detach_center", [False, True])
def test_multicrop_objective_has_global_and_local_alignment_gradients(detach_center: bool) -> None:
    """Both center conventions include both alignment terms and finite gradients."""
    torch.manual_seed(3)
    model = PretrainedLeJEPAViT(embed_dim=8, depth=1, num_heads=2, patch_size=16, img_size=224, head_dim=4)
    views = [torch.randn(2, 3, 224, 224) for _ in range(2)] + [torch.randn(2, 3, 96, 96) for _ in range(6)]
    loss, stats = multicrop_lejepa_loss(
        model, views, lam_ref=0.05, num_slices=4, detach_center=detach_center
    )
    assert stats["pred_global"] > 0.0
    assert stats["pred_local"] > 0.0
    assert stats["sigreg_scaled"] > 0.0
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)


def test_multicrop_views_match_imagenet_evaluation_normalization() -> None:
    """Training views end with the same ImageNet normalization used at evaluation."""
    dataset = MultiCropImagenette(train=True)
    for transform in (dataset.global_tfm, dataset.local_tfm):
        final = transform.transforms[-1]
        assert isinstance(final, transforms.Normalize)
        assert tuple(final.mean) == IMAGENET_MEAN
        assert tuple(final.std) == IMAGENET_STD


def test_epoch_sampler_replays_exact_epoch_order() -> None:
    """Epoch-local sampler state gives deterministic order after resume."""
    sampler = EpochRandomSampler(20, seed=42)
    sampler.set_epoch(7)
    first = list(sampler)
    sampler.set_epoch(8)
    assert list(sampler) != first
    sampler.set_epoch(7)
    assert list(sampler) == first


def test_projector_bn_fused_eval_copy_matches_forward_exactly() -> None:
    """Fused BatchNorm1d projector preserves eval forward outputs to floating-point precision."""
    torch.manual_seed(11)
    model = PretrainedLeJEPAViT(
        embed_dim=16, depth=1, num_heads=2, patch_size=16, img_size=32, head_dim=8, projector_bn=True
    )
    model.train()
    for _ in range(4):
        _ = model(torch.randn(6, 3, 32, 32))
    model.eval()
    fused = model.fused_eval_copy()
    x = torch.randn(5, 3, 32, 32)
    with torch.no_grad():
        assert torch.allclose(model(x), fused(x), atol=1e-5)


def test_gpu_multicrop_and_symmetric_objective_shapes_and_finiteness() -> None:
    """GPU multi-crop and symmetric 8-view loss yield finite outputs and gradients."""
    from run_native224_lejepa import _gpu_crop_and_photometric

    torch.manual_seed(7)
    imgs_01 = torch.rand(3, 3, 64, 64)
    g_views = _gpu_crop_and_photometric(imgs_01, 32, (0.30, 1.0), 2)
    l_views = _gpu_crop_and_photometric(imgs_01, 16, (0.05, 0.30), 6)
    assert len(g_views) == 2 and g_views[0].shape == (3, 3, 32, 32)
    assert len(l_views) == 6 and l_views[0].shape == (3, 3, 16, 16)
    model = PretrainedLeJEPAViT(
        embed_dim=16, depth=1, num_heads=2, patch_size=16, img_size=32, head_dim=8, projector_bn=True, drop_path_rate=0.1
    )
    loss, stats = multicrop_lejepa_loss(
        model, g_views + l_views, lam_ref=0.02, num_slices=8, symmetric_views=True, num_knots=17
    )
    loss.backward()
    assert stats["loss"] > 0.0 and torch.isfinite(loss)


