"""Regression tests for artifact synchronization and table-specific bolding."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_paper  # noqa: E402
import run_diagnostic_controls  # noqa: E402
import run_extended_vision  # noqa: E402


def test_default_build_synchronizes_existing_preprint(tmp_path: Path, monkeypatch) -> None:
    """Verify default build refreshes an existing preprint PDF copy."""
    paper_dir = tmp_path / "paper"
    paper_dir.mkdir()
    (paper_dir / "preprint.pdf").write_bytes(b"stale")
    calls: list[tuple[bool, Path]] = []

    def fake_build_pdf(preprint: bool, out_pdf: Path) -> None:
        calls.append((preprint, out_pdf))
        out_pdf.write_bytes(b"current")

    monkeypatch.setattr(build_paper, "PAPER_DIR", paper_dir)
    monkeypatch.setattr(build_paper, "build_pdf", fake_build_pdf)
    monkeypatch.setattr(sys, "argv", ["build_paper.py"])

    build_paper.main()

    assert calls == [(True, paper_dir / "main.pdf")]
    assert (paper_dir / "main.pdf").read_bytes() == b"current"
    assert (paper_dir / "preprint.pdf").read_bytes() == b"current"


def test_preprint_flag_creates_missing_copy_without_recompiling(tmp_path: Path, monkeypatch) -> None:
    """Verify --preprint copies main.pdf without invoking a second compile pass."""
    paper_dir = tmp_path / "paper"
    paper_dir.mkdir()
    calls: list[tuple[bool, Path]] = []

    def fake_build_pdf(preprint: bool, out_pdf: Path) -> None:
        calls.append((preprint, out_pdf))
        out_pdf.write_bytes(b"current")

    monkeypatch.setattr(build_paper, "PAPER_DIR", paper_dir)
    monkeypatch.setattr(build_paper, "build_pdf", fake_build_pdf)
    monkeypatch.setattr(sys, "argv", ["build_paper.py", "--preprint"])

    build_paper.main()

    assert len(calls) == 1
    assert (paper_dir / "preprint.pdf").read_bytes() == b"current"


def test_foundation_bolding_uses_only_each_tables_displayed_columns(monkeypatch) -> None:
    """Verify row bolding compares only the columns displayed in each table layout."""
    keys = ("jepa", "top1", "gauss", "maha", "ssd10", "knn")
    id_scores = {key: np.array([float(i)]) for i, key in enumerate(keys)}
    ood_scores = {key: np.array([float(i + 1)]) for i, key in enumerate(keys)}
    calls: list[tuple[str, ...]] = []

    def fake_paired(id_part, ood_part, seed=0):
        assert id_part.keys() == ood_part.keys()
        calls.append(tuple(id_part))
        return {key: True for key in id_part}

    monkeypatch.setattr(run_extended_vision, "_paired_bold_flags", fake_paired)
    maps = run_extended_vision._foundation_display_bold_flags(id_scores, ood_scores, seed=7)

    assert calls == [("jepa", "gauss", "maha", "ssd10"), ("jepa", "top1", "maha", "ssd10")]
    assert "knn" not in maps["radial"] and "knn" not in maps["spectral"]
    assert "top1" not in maps["radial"] and "gauss" not in maps["spectral"]


def test_paired_bolding_requires_zero_inside_both_ci_bounds(monkeypatch) -> None:
    """Verify paired bootstrap bolding requires zero to lie within the 95% CI."""
    id_scores = {"best": np.array([2.0, 3.0]), "other": np.array([1.0, 2.0])}
    ood_scores = {"best": np.array([0.0, 1.0]), "other": np.array([0.0, 1.0])}
    monkeypatch.setattr(
        run_extended_vision,
        "paired_bootstrap_auroc_diff",
        lambda *args, **kwargs: (-0.15, 0.05, -0.25, -0.05),
    )

    flags = run_extended_vision._paired_bold_flags(id_scores, ood_scores)

    assert flags == {"best": True, "other": False}


def test_mc_eq4_score_matches_exact_harmonic_jacobian_estimator() -> None:
    """Verify Monte Carlo Eq. 4 estimator equals -log((1/M) sum_m exp(-s_m))."""
    views = np.array([[10.0, -5.0], [12.0, -3.0]], dtype=np.float64)
    got = run_diagnostic_controls._mc_eq4_score(views)
    expected = -np.log(0.5 * (np.exp(-views[0]) + np.exp(-views[1])))
    assert np.allclose(got, expected, atol=1e-12)


def test_tied_ssd_eliminates_small_cluster_rank_deficiency() -> None:
    """Verify tied-covariance multi-cluster SSD outperforms rank-deficient untied SSD when n_c < d."""
    from sklearn.metrics import roc_auc_score
    from jepa_score.metrics import fit_ssd_kmeans_mahalanobis_scorer

    rng = np.random.default_rng(123)
    d, k_true, n_per_c = 32, 10, 8  # n_c = 8 < d = 32, but N_fit = 80 > d = 32
    centers = rng.normal(0.0, 4.0, size=(k_true, d)).astype(np.float32)
    scales = np.ones(d, dtype=np.float32)
    scales[-4:] = 0.05  # Low-variance off-manifold directions shared across clusters
    fit_parts = [c[None, :] + rng.normal(0.0, 1.0, size=(n_per_c, d)).astype(np.float32) * scales for c in centers]
    x_fit = np.concatenate(fit_parts, axis=0)
    x_id = np.concatenate(
        [c[None, :] + rng.normal(0.0, 1.0, size=(10, d)).astype(np.float32) * scales for c in centers], axis=0
    )
    # OOD perturbs the shared low-variance off-manifold subspace
    x_ood = x_id.copy()
    x_ood[:, -4:] += rng.normal(0.0, 1.2, size=(len(x_ood), 4)).astype(np.float32)

    untied = fit_ssd_kmeans_mahalanobis_scorer(x_fit, n_clusters=k_true, reg=0.1, l2_normalize=False, tied_covariance=False, seed=0)
    tied = fit_ssd_kmeans_mahalanobis_scorer(x_fit, n_clusters=k_true, reg=0.1, l2_normalize=False, tied_covariance=True, seed=0)
    yb = np.concatenate([np.ones(len(x_id)), np.zeros(len(x_ood))])
    au_untied = roc_auc_score(yb, np.concatenate([untied(x_id), untied(x_ood)]))
    au_tied = roc_auc_score(yb, np.concatenate([tied(x_id), tied(x_ood)]))
    assert au_tied > au_untied + 0.05


def test_singular_spectra_ledger_separates_nats_se_from_auroc_sd() -> None:
    """Verify ref_h64 rows store 3-seed AUROC SDs in dedicated columns rather than nats SE columns."""
    import make_figures

    rows = make_figures.read_tsv(REPO_ROOT / "results" / "singular_spectra_curves.tsv")
    ref_rows = [r for r in rows if r["model_key"] == "ref_h64"]
    assert len(ref_rows) == 64
    for r in ref_rows:
        assert float(r["shuf_auroc_sd"]) > 0.0
        assert float(r["ninco_auroc_sd"]) > 0.0
        assert r["id_se"] == "" or r["id_se"] != r["shuf_auroc_sd"]


def test_terminal_layernorm_codimension_two_jacobian_collapse() -> None:
    """Verify float64 VJP spectrum captures LayerNorm's exact zero mode and O(eps) radial mode."""
    import torch
    import torch.nn as nn
    from jepa_score.jacobian import eval_vit_vjp_spectrum, make_orthonormal_probes

    torch.manual_seed(7)
    net = nn.Sequential(nn.Flatten(), nn.Linear(48, 8), nn.LayerNorm(8, eps=1e-6)).eval()
    imgs = torch.randn(4, 3, 4, 4)
    u8 = make_orthonormal_probes(8, 8, seed=3)
    _, sv = eval_vit_vjp_spectrum(net, imgs, num_probes=8, batch_size=4, sv_floor=1e-15, probes=u8, compute_dtype=torch.float64)
    assert np.all(sv[:, :6] > 1e-2)
    assert np.all(sv[:, 6] < 1e-4) and np.all(sv[:, 6] > 1e-9)
    assert np.all(sv[:, 7] < 1e-7)




