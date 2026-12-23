#!/usr/bin/env python3
"""Render native 5.5-inch vector PDF figures (`paper/figures/fig0..fig5.pdf`) with grayscale-safe styling."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.special import ndtr

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
OUT_DIR = REPO_ROOT / "paper" / "figures"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.0,
        "axes.labelsize": 9.3,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.fontsize": 8.5,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

NAVY = "#0B3C5D"
BLUE = "#0072B2"
VERM = "#C44601"
GREEN = "#00856A"
PURPLE = "#9E5A8F"
AMBER = "#D98200"
SKY = "#6EB5E5"
SAND = "#F2CA52"
DARK = "#222222"
GRAY = "#666666"

GRAYSCALE_SAFE_DIV = mcolors.LinearSegmentedColormap.from_list(
    "gs_div",
    ["#F4A582", "#FDDBC7", "#FFFFFF", "#67A9CF", "#084594"],
)

PDF_META: dict[str, None] = {"CreationDate": None, "ModDate": None}


def _draw_category_dividers(ax: plt.Axes, n_cats: int) -> None:
    """Draw subtle vertical separators between categorical x-groups."""
    for idx in range(n_cats - 1):
        ax.axvline(idx + 0.5, color="#CBD5E1", lw=0.60, ls="-", zorder=1)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _mid_edges(coords: np.ndarray) -> np.ndarray:
    edges = np.empty(len(coords) + 1, dtype=float)
    edges[1:-1] = 0.5 * (coords[:-1] + coords[1:])
    edges[0] = coords[0] - 0.5 * (coords[1] - coords[0])
    edges[-1] = coords[-1] + 0.5 * (coords[-1] - coords[-2])
    return edges


def _hatch_and_outline_cells(
    ax: plt.Axes,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    mask: np.ndarray,
    *,
    x_log: bool = False,
    y_inverted: bool = False,
    spacing: float = 0.062,
) -> None:
    """Draw viewer-proof vector hatching in axes coordinates and exact cell-boundary dashes."""
    fx = np.log(x_edges) if x_log else x_edges.astype(float)
    u_edges = (fx - fx[0]) / (fx[-1] - fx[0])
    if y_inverted:
        v_edges = (y_edges[-1] - y_edges) / (y_edges[-1] - y_edges[0])
    else:
        v_edges = (y_edges - y_edges[0]) / (y_edges[-1] - y_edges[0])

    nrows, ncols = mask.shape
    c_offsets = np.arange(-1.5, 1.5 + spacing, spacing)
    hatch_segs: list[list[tuple[float, float]]] = []
    for r_idx in range(nrows):
        v0 = float(min(v_edges[r_idx], v_edges[r_idx + 1]))
        v1 = float(max(v_edges[r_idx], v_edges[r_idx + 1]))
        for c_idx in range(ncols):
            if not mask[r_idx, c_idx]:
                continue
            u0 = float(min(u_edges[c_idx], u_edges[c_idx + 1]))
            u1 = float(max(u_edges[c_idx], u_edges[c_idx + 1]))
            for c_val in c_offsets:
                t_lo = max(u0, v0 - float(c_val))
                t_hi = min(u1, v1 - float(c_val))
                if t_hi > t_lo + 1e-6:
                    hatch_segs.append([(t_lo, t_lo + float(c_val)), (t_hi, t_hi + float(c_val))])

    if hatch_segs:
        lc = LineCollection(
            hatch_segs,
            colors="#552200",
            linewidths=0.58,
            alpha=0.45,
            transform=ax.transAxes,
            zorder=3,
        )
        ax.add_collection(lc)

    # Merge contiguous vertical and horizontal boundary edges between True and False cells.
    b_segs: list[list[tuple[float, float]]] = []
    for c_idx in range(1, ncols):
        diff_rows = [r_idx for r_idx in range(nrows) if bool(mask[r_idx, c_idx - 1]) != bool(mask[r_idx, c_idx])]
        if not diff_rows:
            continue
        x_val = float(x_edges[c_idx])
        run_start = diff_rows[0]
        prev = diff_rows[0]
        for r_idx in diff_rows[1:]:
            if r_idx == prev + 1:
                prev = r_idx
            else:
                b_segs.append([(x_val, float(y_edges[run_start])), (x_val, float(y_edges[prev + 1]))])
                run_start = prev = r_idx
        b_segs.append([(x_val, float(y_edges[run_start])), (x_val, float(y_edges[prev + 1]))])

    for r_idx in range(1, nrows):
        diff_cols = [c_idx for c_idx in range(ncols) if bool(mask[r_idx - 1, c_idx]) != bool(mask[r_idx, c_idx])]
        if not diff_cols:
            continue
        y_val = float(y_edges[r_idx])
        run_start = diff_cols[0]
        prev = diff_cols[0]
        for c_idx in diff_cols[1:]:
            if c_idx == prev + 1:
                prev = c_idx
            else:
                b_segs.append([(float(x_edges[run_start]), y_val), (float(x_edges[prev + 1]), y_val)])
                run_start = prev = c_idx
        b_segs.append([(float(x_edges[run_start]), y_val), (float(x_edges[prev + 1]), y_val)])

    if b_segs:
        bc = LineCollection(
            b_segs,
            colors=DARK,
            linewidths=1.25,
            linestyles=(0, (3.2, 2.0)),
            zorder=5,
        )
        ax.add_collection(bc)


def make_fig0() -> None:
    """Conceptual 1x2 vector schematic of square-dimension slope ceiling vs rectangular fiber contraction."""
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.35), gridspec_kw={"width_ratios": [1.0, 1.08]})

    # Panel (a): Square (d = D) — Conceptual plot with bimodal p(x) separated by a thin baseline.
    ax = axes[0]
    xg = np.linspace(-2.5, 2.5, 320)
    p1 = 0.58 * np.exp(-0.5 * ((xg + 1.35) / 0.35) ** 2) + 0.42 * np.exp(-0.5 * ((xg - 1.35) / 0.35) ** 2)
    p1_n = p1 / p1.max()
    ax.fill_between(xg, 0.015, 0.015 + 0.175 * p1_n, color="#E2E8F0", edgecolor="#94A3B8", lw=0.65, zorder=1)
    ax.axhline(0.225, color="#CBD5E1", lw=0.65, ls="-", zorder=2)
    ax.text(-1.35, 0.088, r"$p(x)$", ha="center", va="center", fontsize=8.6, color="#334155")

    y_kl = 0.44 + 0.44 * p1_n
    y_cliff = 0.40 + 0.62 * np.exp(-0.5 * (xg / 0.40) ** 2) - 0.03 * p1_n
    y_fold = 0.34 - 0.08 * np.exp(-0.5 * (xg / 0.34) ** 2) + 0.02 * p1_n

    ax.plot(xg, y_kl, color=GREEN, lw=1.60, ls="-.", label="Exact / KL: valley barrier", zorder=3)
    ax.plot(xg, y_cliff, color=VERM, lw=1.70, ls="-", label=r"SIGReg ($\Delta > 0$): mode cap + cliff", zorder=4)
    ax.plot(xg, y_fold, color=PURPLE, lw=1.55, ls=":", label=r"SIGReg ($\Delta = 0$): mode fold", zorder=3)

    for mx, cap_y in [(-1.35, 0.56), (1.35, 0.61)]:
        ax.plot([mx - 0.38, mx + 0.38], [cap_y, cap_y], color=DARK, lw=1.15, ls="--", zorder=5)
    ax.annotate(
        r"$1/p(x)$ cap",
        xy=(-1.35, 0.57),
        xytext=(-2.36, 0.98),
        fontsize=8.5,
        color=DARK,
        arrowprops={"arrowstyle": "->", "color": DARK, "lw": 0.70},
    )

    ax.set_xlim(-2.55, 2.55)
    ax.set_ylim(0.0, 1.72)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel(r"Input $x$", fontsize=9.0, labelpad=4)
    ax.set_ylabel(r"Local log-slope $\log|f'(x)|$", fontsize=9.0, labelpad=4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#64748B")
    ax.spines["bottom"].set_color("#64748B")
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(-0.03, 1.03),
        ncol=1,
        frameon=False,
        fontsize=8.5,
        handlelength=1.35,
        handletextpad=0.35,
        labelspacing=0.18,
    )
    ax.text(-0.15, 1.06, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=9.8)
    ax.set_title(r"Square ($d = D$)", fontsize=9.5, fontweight="bold", pad=6)

    # Panel (b): Rectangular (d < D) — Same fiber f^{-1}(z) spans contracted ID orbit and off-orbit inputs.
    ax = axes[1]
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.13, 1.0)
    ax.axis("off")

    in_box = FancyBboxPatch((0.012, 0.02), 0.575, 0.94, boxstyle="round,pad=0.018,rounding_size=0.04", fc="#F8FAFC", ec="#CBD5E1", lw=0.80)
    lat_box = FancyBboxPatch((0.688, 0.02), 0.298, 0.94, boxstyle="round,pad=0.018,rounding_size=0.04", fc="#F8FAFC", ec="#CBD5E1", lw=0.80)
    ax.add_patch(in_box)
    ax.add_patch(lat_box)
    ax.text(0.300, 0.902, r"Input $\mathbb{R}^D$", ha="center", va="center", fontsize=9.0, fontweight="bold", color=DARK)
    ax.text(0.837, 0.902, r"Latent $\mathbb{R}^d$", ha="center", va="center", fontsize=9.0, fontweight="bold", color=DARK)

    off_card = FancyBboxPatch((0.032, 0.055), 0.535, 0.780, boxstyle="round,pad=0.010,rounding_size=0.04", fc="#FFF7ED", ec="#D97706", lw=0.85)
    id_card = FancyBboxPatch((0.048, 0.505), 0.503, 0.305, boxstyle="round,pad=0.010,rounding_size=0.04", fc="#EFF6FF", ec=BLUE, lw=1.05, ls="--")
    ax.add_patch(off_card)
    ax.add_patch(id_card)
    ax.text(0.222, 0.658, "ID view orbit\n" + r"contracted $\sigma_k(J_f)$", ha="center", va="center", fontsize=8.5, color=NAVY, linespacing=1.16)
    ax.text(0.218, 0.235, "Off-orbit / Shuf\n" + r"larger $\sigma_k(J_f)$", ha="center", va="center", fontsize=8.5, color=VERM, linespacing=1.16)

    y_fib = np.linspace(0.255, 0.755, 80)
    x_fib = 0.482 + 0.026 * np.sin(np.pi * (y_fib - 0.255) / 0.500)
    ax.plot(x_fib, y_fib, color=NAVY, lw=1.30, zorder=3)
    x_id = float(0.482 + 0.026 * np.sin(np.pi * (0.665 - 0.255) / 0.500))
    x_off = float(0.482 + 0.026 * np.sin(np.pi * (0.325 - 0.255) / 0.500))
    ax.scatter([x_id], [0.665], color=BLUE, s=22, zorder=5)
    ax.scatter([x_off], [0.325], facecolors="white", edgecolors=AMBER, linewidths=1.35, s=24, zorder=5)
    ax.scatter([0.492], [0.120], color=VERM, s=24, marker="^", zorder=5)
    ax.text(0.418, 0.432, r"$f^{-1}(z)$", ha="center", va="center", fontsize=8.5, color=NAVY)

    th = np.linspace(0, 2 * np.pi, 120)
    ax.plot(0.837 + 0.095 * np.cos(th), 0.485 + 0.170 * np.sin(th), color="#94A3B8", lw=0.95, ls=":")
    ax.scatter([0.812], [0.555], color=BLUE, s=25, zorder=5)
    ax.text(0.858, 0.562, r"$z$", ha="center", va="center", fontsize=8.6, fontweight="bold", color=NAVY)
    ax.scatter([0.822], [0.375], color=VERM, s=25, marker="^", zorder=5)
    ax.text(0.863, 0.378, r"$z'$", ha="center", va="center", fontsize=9.4, color=VERM)
    ax.text(0.837, 0.755, r"$\mathcal{N}(0, I_d)$", ha="center", va="center", fontsize=8.6, color="#334155")
    ax.text(0.837, 0.155, r"Full rank ($\!\approx\! d$)", ha="center", va="center", fontsize=8.5, color="#334155")
    ax.text(0.500, -0.095, r"$s_{\mathrm{vol}}(\mathrm{ID}) < s_{\mathrm{vol}}(\mathrm{OOD})$", ha="center", va="center", fontsize=8.6, color=VERM, fontweight="bold")

    arr_id = FancyArrowPatch((x_id + 0.012, 0.665), (0.792, 0.566), arrowstyle="->", mutation_scale=8.0, color=BLUE, lw=1.05, connectionstyle="arc3,rad=-0.06")
    arr_off = FancyArrowPatch((x_off + 0.012, 0.325), (0.792, 0.544), arrowstyle="->", mutation_scale=8.0, color=AMBER, lw=1.05, ls="--", connectionstyle="arc3,rad=0.07")
    arr_ood = FancyArrowPatch((0.506, 0.120), (0.802, 0.368), arrowstyle="->", mutation_scale=8.2, color=VERM, lw=1.05, connectionstyle="arc3,rad=-0.05")
    ax.add_patch(arr_id)
    ax.add_patch(arr_off)
    ax.add_patch(arr_ood)
    ax.text(-0.04, 1.06, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=9.8)
    ax.set_title(r"Rectangular ($d < D$)", fontsize=9.5, fontweight="bold", pad=6)

    fig.subplots_adjust(left=0.088, right=0.990, bottom=0.165, top=0.855, wspace=0.13)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig0_mechanism.pdf", metadata=PDF_META)
    plt.close(fig)


def make_fig1() -> None:
    v1d = read_tsv(RESULTS_DIR / "variational_1d.tsv")
    rows = read_tsv(RESULTS_DIR / "phase_diagram.tsv")
    kl_rows = read_tsv(RESULTS_DIR / "kl_and_collapse.tsv")
    eq_rows = [r for r in rows if r["mode"] == "scale_equiv_wd0"]

    fig, axes = plt.subplots(2, 2, figsize=(5.5, 4.65))

    # (a) 1D variational solutions on matched 0.6/0.4 mixture in binding local-Dirichlet regime (rho_inv = 33.7 > c_1 = 27.9).
    ax = axes[0, 0]
    xg = np.array([float(r["x"]) for r in v1d])
    log_p = np.array([float(r["log_p"]) for r in v1d])
    display_floor = -9.0
    ls_inv = np.clip(np.array([float(r["log_slope_sigreg_binding"]) for r in v1d]), display_floor, None)
    ls_fold = np.clip(np.array([float(r["log_slope_sigreg_folded_binding"]) for r in v1d]), display_floor, None)
    ls_kl = np.clip(np.array([float(r["log_slope_kl_binding"]) for r in v1d]), display_floor, None)
    ls_aln = np.clip(np.array([float(r["log_slope_sigreg_aligned"]) for r in v1d]), display_floor, None)

    p_norm = np.exp(log_p - np.max(log_p))
    ax.fill_between(xg, -9.2, -9.2 + 2.0 * p_norm, color="#E2E6EC", alpha=0.88, zorder=1)
    ax.annotate(
        r"$p(x)$",
        xy=(1.50, -7.82),
        xytext=(1.52, -4.40),
        ha="center",
        va="center",
        fontsize=8.5,
        color="#334155",
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.65},
        zorder=4,
    )
    ax.axhline(display_floor, color="#999999", ls=":", lw=0.55, zorder=1)
    ax.plot(xg, ls_inv, color=VERM, lw=1.50, ls="-", label=r"SIGReg ($\Delta\!>\!0$)", zorder=3)
    ax.plot(xg, ls_fold, color=PURPLE, lw=1.45, ls=":", label=r"Folded ($\Delta\!=\!0$)", zorder=4)
    ax.plot(xg, ls_kl, color=GREEN, lw=1.50, ls="-.", label="Bijective KL", zorder=3)
    ax.plot(xg, ls_aln, color=BLUE, lw=1.25, ls="--", label=r"SIGReg ($\rho_{\mathrm{inv}}\!=\!0.01$)", zorder=3)

    mode_idx = int(np.argmin(np.abs(xg + 1.5)))
    ceiling_x = float(xg[mode_idx])
    sigma_mode, sigma_aug, lam, batch_size = 0.25, 0.065, 0.002, 512
    q_sd = np.hypot(sigma_mode, sigma_aug)
    f_q = 0.60 * ndtr((ceiling_x + 1.5) / q_sd) + 0.40 * ndtr((ceiling_x - 1.5) / q_sd)
    slope_ceiling = (
        8.0 * lam * (1.0 - 1.0 / (2.0 * batch_size)) * min(f_q, 1.0 - f_q) / ((1.0 - lam) * sigma_aug**2 * np.exp(log_p[mode_idx]))
    )
    log_ceiling = float(np.log(slope_ceiling))
    log_f0 = float(np.log(np.sqrt(2.0 * np.pi) * np.exp(log_p[mode_idx])))
    ax.plot([ceiling_x - 0.26, ceiling_x + 0.18], [log_f0, log_f0], color="white", lw=2.2, zorder=4)
    ax.plot([ceiling_x - 0.26, ceiling_x + 0.18], [log_f0, log_f0], color=BLUE, lw=1.20, ls="--", zorder=5)
    ax.plot([ceiling_x - 0.26, ceiling_x + 0.28], [log_ceiling, log_ceiling], color="white", lw=2.4, zorder=5)
    ax.plot([ceiling_x - 0.26, ceiling_x + 0.28], [log_ceiling, log_ceiling], color=DARK, lw=1.40, zorder=6)
    ax.annotate(
        rf"$f_0'\,({log_f0:+.2f})$",
        xy=(ceiling_x - 0.16, log_f0 + 0.12),
        xytext=(-2.34, 3.65),
        fontsize=8.5,
        color=BLUE,
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.70},
    )
    ax.annotate(
        rf"cap ${log_ceiling:+.2f}$",
        xy=(ceiling_x + 0.22, log_ceiling + 0.10),
        xytext=(-1.08, 2.05),
        fontsize=8.5,
        color=DARK,
        arrowprops={"arrowstyle": "->", "color": DARK, "lw": 0.70},
    )
    val_idx = int(np.argmin(np.abs(xg - 0.0)))
    cliff_v = float(ls_inv[val_idx])
    ax.annotate(
        rf"cliff ${cliff_v:+.2f}$",
        xy=(0.06, cliff_v + 0.05),
        xytext=(0.72, 3.35),
        fontsize=8.5,
        color=VERM,
        arrowprops={"arrowstyle": "->", "color": VERM, "lw": 0.75},
    )
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-9.2, 5.15)
    ax.set_yticks([-8, -4, 0, 4])
    ax.set_xlabel(r"Input $x$ (modes at $\pm 1.5$)", labelpad=2.5)
    ax.set_ylabel(r"Log-slope $\log|f_\theta'(x)|$", labelpad=2.5)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.48, 1.02),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        columnspacing=0.45,
        handlelength=1.10,
        handletextpad=0.20,
        labelspacing=0.18,
    )
    ax.grid(alpha=0.20, lw=0.45)
    ax.text(-0.27, 1.08, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=9.8)

    # (b) 4D phase diagram on logit-lambda vs log-sigma_aug with theoretical linear boundary.
    ax = axes[0, 1]
    s1 = [r for r in eq_rows if float(r["scale"]) == 1.0]
    lams = np.array(sorted({float(r["lam"]) for r in s1}))
    augs = np.array(sorted({float(r["aug_sigma"]) for r in s1}))
    grid = np.zeros((len(lams), len(augs)))
    for r in s1:
        grid[np.searchsorted(lams, float(r["lam"])), np.searchsorted(augs, float(r["aug_sigma"]))] = float(r["sp_pure"])

    logit_lams = np.log(lams / (1.0 - lams))
    row_edges = _mid_edges(logit_lams)
    aug_edges = np.exp(_mid_edges(np.log(augs)))

    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    div_norm = mcolors.TwoSlopeNorm(vmin=-0.95, vcenter=0.0, vmax=0.95)
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlim(aug_edges[0], aug_edges[-1])
    ax.set_ylim(row_edges[0], row_edges[-1])
    im = ax.pcolormesh(aug_edges, row_edges, grid, cmap=GRAYSCALE_SAFE_DIV, norm=div_norm, shading="flat")
    _hatch_and_outline_cells(ax, aug_edges, row_edges, grid < 0.0, x_log=True, y_inverted=False)

    augs_line = np.geomspace(aug_edges[0], aug_edges[-1], 200)
    logit_crit = 2.0 * np.log(augs_line / 0.22) - np.log(0.64)
    ax.plot(augs_line, logit_crit, color="#FFF8E7", lw=1.9, ls="-", zorder=5)
    ax.plot(augs_line, logit_crit, color=VERM, lw=1.10, ls="-.", zorder=6)
    ax.annotate(
        r"$\rho_{\mathrm{inv}}\!=\!0.64$",
        xy=(0.145, 2.0 * np.log(0.145 / 0.22) - np.log(0.64)),
        xytext=(0.064, 0.42),
        ha="center",
        va="center",
        fontsize=8.5,
        color=VERM,
        bbox={"boxstyle": "round,pad=0.10", "fc": "white", "ec": "none", "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": VERM, "lw": 0.70},
        zorder=7,
    )

    ax.text(
        0.05,
        0.84,
        "Aligned (+)",
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        color="#08306B",
        bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.90},
        zorder=7,
    )
    ax.text(
        0.31,
        0.09,
        "Inverted (-)",
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        color="#662200",
        bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.90},
        zorder=7,
    )

    ax.set_xticks(augs, [f"{a:.2f}".lstrip("0") for a in augs])
    ax.set_yticks(logit_lams, [f"{l:.2f}" for l in lams])
    ax.set_xlabel(r"View noise $\sigma_{\mathrm{aug}}$", labelpad=2.5)
    ax.set_ylabel(r"SIGReg $\lambda$ (logit)", labelpad=2.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=8.6, pad=1.8)
    cbar.set_ticks([-0.8, 0.0, 0.8])
    cbar.set_label(r"$\rho(s_{\mathrm{vol}}, \log p)$", fontsize=8.6, labelpad=3)
    ax.set_title(r"Spearman $\rho(s_{\mathrm{vol}}, \log p)$", fontsize=9.2, pad=6)
    ax.text(-0.31, 1.08, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=9.8)

    # (c) Bijective RealNVP (KL vs SIGReg) and ResMLP across rho_inv in [1e-3, 999] with 3-seed SDs on all series.
    ax = axes[1, 0]
    kl_x = np.array([float(r["rho_inv"]) for r in kl_rows])
    kl_y = np.array([float(r["kl_sp_pure"]) for r in kl_rows])
    kl_sd = np.array([float(r["kl_sp_pure_sd"]) for r in kl_rows])
    fsg_y = np.array([float(r["flow_sigreg_sp_pure"]) for r in kl_rows])
    fsg_sd = np.array([float(r["flow_sigreg_sp_pure_sd"]) for r in kl_rows])
    sg_y = np.array([float(r["sigreg_sp_pure"]) for r in kl_rows])
    sg_sd = np.array([float(r["sigreg_sp_pure_sd"]) for r in kl_rows])

    ax.errorbar(kl_x, kl_y, yerr=kl_sd, color=GREEN, marker="D", ls="-", lw=1.40, ms=3.5, capsize=1.4, label="RealNVP KL")
    ax.errorbar(
        kl_x,
        fsg_y,
        yerr=fsg_sd,
        color=PURPLE,
        marker="s",
        mfc="none",
        mec=PURPLE,
        mew=1.0,
        ls="--",
        lw=1.30,
        ms=3.5,
        capsize=1.4,
        label="RealNVP SIGReg",
    )
    ax.errorbar(kl_x, sg_y, yerr=sg_sd, color=BLUE, marker="o", ls="-", lw=1.45, ms=3.5, capsize=1.4, label=r"ResMLP ($s\!=\!1$)", zorder=4)
    kl_s2_pairs = {(round(float(r["lam"]), 4), round(2.0 * float(r["aug_sigma"]), 4)) for r in kl_rows}
    sub_eq2 = sorted(
        [r for r in eq_rows if float(r["scale"]) == 2.0 and (round(float(r["lam"]), 4), round(float(r["aug_sigma"]), 4)) in kl_s2_pairs],
        key=lambda r: float(r["rho_inv"]),
    )
    s2_x = np.array([float(r["rho_inv"]) for r in sub_eq2]) * 1.15
    ax.errorbar(
        s2_x,
        [float(r["sp_pure"]) for r in sub_eq2],
        yerr=[float(r["sp_pure_sd"]) for r in sub_eq2],
        color=VERM,
        marker="^",
        mfc="white",
        mec=VERM,
        mew=0.95,
        ls=":",
        lw=1.25,
        ms=4.1,
        capsize=1.3,
        elinewidth=0.85,
        label=r"ResMLP ($s\!=\!2$)",
        zorder=5,
    )
    ax.set_xscale("log")
    ax.set_xlim(7e-4, 2.0e3)
    ax.axhline(0.0, color=DARK, ls="--", lw=0.75)
    ax.axvline(0.64, color=GRAY, ls=":", lw=0.85)
    ax.text(
        0.44,
        -0.32,
        "flip",
        ha="right",
        va="center",
        fontsize=8.5,
        color=GRAY,
        bbox={"boxstyle": "round,pad=0.08", "fc": "white", "ec": "none", "alpha": 0.90},
    )
    ax.set_xlabel(r"Invariance ratio $\rho_{\mathrm{inv}}$", labelpad=2.5)
    ax.set_ylabel(r"Spearman $\rho(s_{\mathrm{vol}}, \log p)$", labelpad=2.5)
    ax.set_ylim(-1.05, 1.06)
    ax.set_xticks([1e-3, 1e-1, 1e1, 1e3])
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.48, 1.02),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        columnspacing=0.45,
        handlelength=1.15,
        handletextpad=0.20,
        labelspacing=0.18,
    )
    ax.grid(alpha=0.20, lw=0.45)
    ax.text(-0.27, 1.08, "(c)", transform=ax.transAxes, fontweight="bold", fontsize=9.8)

    # (d) Amplitude collapse vs 0-homogeneous RankMe across rho_inv with 3-seed SDs on all series.
    ax = axes[1, 1]
    rm_norm = np.array([float(r["sigreg_rankme"]) / 4.0 for r in kl_rows])
    rm_sd = np.array([float(r["sigreg_rankme_sd"]) / 4.0 for r in kl_rows])
    tr_norm = np.array([float(r["sigreg_tr_cov_z"]) / 4.0 for r in kl_rows])
    tr_sd = np.array([float(r["sigreg_tr_cov_z_sd"]) / 4.0 for r in kl_rows])
    fsg_tr = np.array([float(r["flow_sigreg_tr_cov_z"]) / 4.0 for r in kl_rows])
    fsg_tr_sd = (
        np.array([float(r["flow_sigreg_tr_cov_z_sd"]) / 4.0 for r in kl_rows])
        if "flow_sigreg_tr_cov_z_sd" in kl_rows[0]
        else np.zeros_like(fsg_tr)
    )
    kl_tr = np.array([float(r["kl_tr_cov_z"]) / 4.0 for r in kl_rows])
    kl_tr_sd = (
        np.array([float(r["kl_tr_cov_z_sd"]) / 4.0 for r in kl_rows])
        if "kl_tr_cov_z_sd" in kl_rows[0]
        else np.zeros_like(kl_tr)
    )

    ax.errorbar(kl_x * 0.92, rm_norm, yerr=rm_sd, color=AMBER, marker="s", ls="-", lw=1.40, ms=3.4, capsize=1.4, label=r"ResMLP RankMe$/d$", zorder=3)
    ax.errorbar(kl_x * 0.97, tr_norm, yerr=tr_sd, color=BLUE, marker="o", ls="-", lw=1.40, ms=3.3, capsize=1.4, label=r"ResMLP $\mathrm{tr}/d$", zorder=4)
    ax.errorbar(kl_x * 1.03, kl_tr, yerr=kl_tr_sd, color=GREEN, marker="D", ls="-.", lw=1.30, ms=3.2, capsize=1.3, label=r"RealNVP KL ($\mathrm{tr}/d$)", zorder=4)
    ax.errorbar(
        kl_x * 1.08,
        fsg_tr,
        yerr=fsg_tr_sd,
        color=PURPLE,
        marker="^",
        mfc="white",
        mec=PURPLE,
        mew=0.95,
        ls=":",
        lw=1.40,
        ms=3.8,
        capsize=1.3,
        label=r"RealNVP SIGReg ($\mathrm{tr}/d$)",
        zorder=6,
    )
    ax.set_xscale("log")
    ax.set_xlim(7e-4, 2.0e3)
    ax.set_xticks([1e-3, 1e-1, 1e1, 1e3])
    ax.set_ylim(-0.05, 1.15)
    ax.set_xlabel(r"Invariance ratio $\rho_{\mathrm{inv}}$", labelpad=2.5)
    ax.set_ylabel(r"$\mathrm{tr}\,\widehat{\mathrm{Cov}}/d$ or RankMe$/d$", labelpad=2.5)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.03),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        columnspacing=0.22,
        handlelength=0.86,
        handletextpad=0.12,
        labelspacing=0.18,
    )
    ax.grid(alpha=0.20, lw=0.45)
    ax.text(-0.28, 1.08, "(d)", transform=ax.transAxes, fontweight="bold", fontsize=9.8)

    fig.subplots_adjust(left=0.106, right=0.912, bottom=0.105, top=0.885, wspace=0.39, hspace=0.88)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig1_phase_diagram.pdf", metadata=PDF_META)
    plt.close(fig)


def make_fig2() -> None:
    sv_rows = read_tsv(RESULTS_DIR / "fmnist_per_sv.tsv")
    uni_rows = read_tsv(RESULTS_DIR / "fmnist_unified.tsv")
    sl_rows = read_tsv(RESULTS_DIR / "fmnist_same_layer.tsv")

    fig, axes = plt.subplots(2, 2, figsize=(5.5, 4.75))

    # (a) Per-rank MNIST AUROC across logit-lambda with viewer-proof vector hatching and cell boundary.
    lams = np.array(sorted({float(r["lam"]) for r in sv_rows}))
    ranks = np.array(sorted({int(r["sv_rank"]) for r in sv_rows}))
    mat = np.zeros((len(ranks), len(lams)))
    for r in sv_rows:
        mat[np.searchsorted(ranks, int(r["sv_rank"])), np.searchsorted(lams, float(r["lam"]))] = float(r["mn_auroc"])

    logit_lams = np.log(lams / (1.0 - lams))
    lam_edges = _mid_edges(logit_lams)
    rank_edges = np.arange(0.5, len(ranks) + 1.5, 1.0)
    t_lams = np.array([0.10, 0.25, 0.50, 0.70, 0.85, 0.94, 0.98])
    t_logits = np.log(t_lams / (1.0 - t_lams))
    t_labels = [".10", ".25", ".50", ".70", ".85", ".94", ".98"]

    ax = axes[0, 0]
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    div50 = mcolors.TwoSlopeNorm(vmin=0.05, vcenter=0.50, vmax=0.95)
    ax.set_xlim(lam_edges[0], lam_edges[-1])
    ax.set_ylim(rank_edges[-1], rank_edges[0])
    im = ax.pcolormesh(lam_edges, rank_edges, mat, cmap=GRAYSCALE_SAFE_DIV, norm=div50, shading="flat")
    _hatch_and_outline_cells(ax, lam_edges, rank_edges, mat < 0.50, x_log=False, y_inverted=True)

    ax.annotate(
        "Aligned",
        xy=(-1.10, 1.50),
        xytext=(-1.10, 10.5),
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color="#08306B",
        bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "#084594", "lw": 0.45, "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": "#08306B", "lw": 0.75},
        zorder=7,
    )
    ax.text(
        0.25,
        24.5,
        "Inverted (<0.5)",
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color="#662200",
        bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.92},
        zorder=6,
    )
    ax.set_xticks(t_logits, t_labels)
    ax.set_yticks([1, 8, 16, 24, 32])
    ax.set_xlabel(r"SIGReg weight $\lambda$ (logit)", labelpad=2.5)
    ax.set_ylabel(r"Singular rank $k$", labelpad=2.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=8.6, pad=1.8)
    cbar.set_ticks([0.1, 0.5, 0.9])
    cbar.ax.set_title("AUROC", fontsize=8.5, pad=4.0)
    ax.set_title(r"MNIST $\log\sigma_k(J_f)$", fontsize=9.2, pad=6)
    ax.text(-0.26, 1.09, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=9.8)

    # (b) Same-layer comparison at lambda = 0.50 (5 seeds) via dodged point-interval markers.
    ax = axes[0, 1]
    r50 = [r for r in sl_rows if abs(float(r["lam"]) - 0.50) < 1e-6][0]
    cats = ["Full", "Top-1", "Maha-1", "SSD-10", r"$k$-NN"]
    z_keys = ["mn_z_full32", "mn_z_top1", "mn_z_maha", "mn_z_ssd10", "mn_z_knn"]
    h_keys = ["mn_h_full256", "mn_h_top1", "mn_h_maha", "mn_h_ssd10", "mn_h_knn"]
    zs_keys = ["shuf_z_full32", "shuf_z_top1", "shuf_z_maha", "shuf_z_ssd10", "shuf_z_knn"]
    hs_keys = ["shuf_h_full256", "shuf_h_top1", "shuf_h_maha", "shuf_h_ssd10", "shuf_h_knn"]

    xp = np.arange(len(cats))
    _draw_category_dividers(ax, len(cats))
    for off, ks, col, mk, hollow, lbl in [
        (-0.24, z_keys, NAVY, "o", False, r"$z_{32}$ MN"),
        (-0.08, h_keys, BLUE, "s", True, r"$h_{256}$ MN"),
        (+0.08, zs_keys, VERM, "D", False, r"$z_{32}$ Shuf"),
        (+0.24, hs_keys, AMBER, "^", True, r"$h_{256}$ Shuf"),
    ]:
        vals = [float(r50[k]) for k in ks]
        errs = [float(r50[f"{k}_sd"]) for k in ks]
        ax.errorbar(
            xp + off,
            vals,
            yerr=errs,
            ls="none",
            color=col,
            marker=mk,
            mfc=("white" if hollow else col),
            mec=col,
            mew=0.95,
            ms=(3.9 if mk == "^" else 3.5),
            elinewidth=0.85,
            capsize=1.4,
            label=lbl,
            zorder=4,
        )

    ax.axhline(0.5, color=GRAY, ls=":", lw=0.75, zorder=2)
    ax.set_xlim(-0.46, len(cats) - 0.54)
    ax.set_xticks(xp, cats)
    ax.set_ylim(-0.02, 1.05)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xlabel(r"Scorer on $z_{32}$ vs. $h_{256}$ ($\lambda=0.50$)", labelpad=2.5)
    ax.set_ylabel("OOD AUROC", labelpad=2.5)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.02),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        columnspacing=0.55,
        handlelength=1.1,
        handletextpad=0.24,
        labelspacing=0.18,
    )
    ax.grid(axis="y", alpha=0.20, lw=0.45)
    ax.text(-0.26, 1.09, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=9.8)

    # (c) MNIST and (d) PatchShuf across logit-lambda (5 seeds), with shared legend cleanly BELOW row 2.
    p_lam = np.array([float(r["lam"]) for r in uni_rows], dtype=float)
    p_x = np.log(p_lam / (1.0 - p_lam))
    series_spec = [
        (BLUE, "o", "-", "top1", r"Top-1 ($\log\sigma_1$)", False, -0.095),
        (SKY, "^", "--", "mstar", r"$S_{1{:}m_{\mathrm{ID}}^*}$", True, +0.095),
        (GREEN, "D", "-.", "maha_256", r"Maha-1 ($h_{256}$)", True, 0.0),
        (AMBER, "P", ":", "vjp8", r"VJP-8 ($z_{32}$)", False, 0.0),
        (VERM, "v", "-", "top32", r"Full-32 ($S_{1{:}32}$)", False, 0.0),
    ]

    for ax_t, pref_k, ylabel, p_tag in [
        (axes[1, 0], "mn", "MNIST AUROC", "(c)"),
        (axes[1, 1], "shuf", "PatchShuf AUROC", "(d)"),
    ]:
        for col, mk, ls, suf, lbl, hollow, x_off in series_spec:
            key = f"{pref_k}_{suf}"
            ys = np.array([float(r[key]) for r in uni_rows])
            sd = np.array([float(r[f"{key}_sd"]) for r in uni_rows])
            ax_t.errorbar(
                p_x + x_off,
                ys,
                yerr=sd,
                color=col,
                marker=mk,
                mfc=("none" if hollow else col),
                mec=col,
                mew=0.95,
                ls=ls,
                lw=1.35,
                ms=3.7,
                capsize=1.5,
                label=lbl,
            )
        ax_t.axhline(0.5, color=GRAY, ls=":", lw=0.75)
        ax_t.set_xlim(lam_edges[0], lam_edges[-1])
        ax_t.set_xticks(t_logits, t_labels)
        ax_t.set_ylim(0.03, 1.03)
        ax_t.set_yticks([0.25, 0.50, 0.75, 1.00])
        ax_t.set_xlabel(r"SIGReg weight $\lambda$ (logit)", labelpad=2.5)
        ax_t.set_ylabel(ylabel, labelpad=2.5)
        ax_t.grid(alpha=0.20, lw=0.45)
        ax_t.text(-0.26, 1.07, p_tag, transform=ax_t.transAxes, fontweight="bold", fontsize=9.8)

    h_shared, l_shared = axes[1, 0].get_legend_handles_labels()
    fig.legend(
        h_shared,
        l_shared,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.008),
        ncol=3,
        frameon=False,
        fontsize=8.5,
        columnspacing=1.10,
        handlelength=1.45,
        handletextpad=0.35,
        labelspacing=0.28,
    )

    fig.subplots_adjust(left=0.112, right=0.952, bottom=0.175, top=0.885, wspace=0.39, hspace=0.58)
    fig.savefig(OUT_DIR / "fig2_spectral_inversion.pdf", metadata=PDF_META)
    plt.close(fig)


def make_fig3() -> None:
    """Spacious 1x2 main-body figure: 200-ep CIFAR-10 view ablation & converged CIFAR-10 ViT/ResNet."""
    c200 = {r["setting"]: r for r in read_tsv(RESULTS_DIR / "cifar10_200ep.tsv")}
    c_area = {r["setting"]: r for r in read_tsv(RESULTS_DIR / "cifar10_crop_area_control.tsv")}
    vit_r = read_tsv(RESULTS_DIR / "cifar10_vit.tsv")[0]

    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.55), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # (a) 200-epoch CIFAR-10 augmentation causal ablation across all 6 arms on SVHN.
    ax = axes[0]
    order = [
        (c200["geom_nocolor_0.80"], "Geom"),
        (c_area["area035_nocolor_0.80"], "A-Crop"),
        (c200["crop_nocolor_0.80"], "Crop"),
        (c200["geom_color_0.80"], "G+Col"),
        (c_area["area035_color_0.80"], "A-C\n+Col"),
        (c200["crop_color_0.80"], "C+Col"),
    ]
    xp = np.arange(len(order))
    _draw_category_dividers(ax, len(order))
    for off, key, col, mk, hollow, lbl in [
        (-0.24, "svhn_z_f32", VERM, "o", False, r"$z_{32}$ Full"),
        (-0.08, "svhn_z_top1", AMBER, "^", True, r"$z_{32}$ Top-1"),
        (+0.08, "svhn_h_vjp16", NAVY, "D", False, r"$h_{256}$ VJP-16"),
        (+0.24, "svhn_h_ssd10", BLUE, "s", True, r"$h_{256}$ SSD-10"),
    ]:
        vals = [float(row_d[key]) for row_d, _ in order]
        errs = [float(row_d[f"{key}_sd"]) for row_d, _ in order]
        ax.errorbar(
            xp + off,
            vals,
            yerr=errs,
            ls="none",
            color=col,
            marker=mk,
            mfc=("white" if hollow else col),
            mec=col,
            mew=0.95,
            ms=(4.0 if mk == "^" else 3.6),
            elinewidth=0.85,
            capsize=1.4,
            label=lbl,
            zorder=4,
        )
    ax.set_xlim(-0.50, len(order) - 0.50)
    ax.set_xticks(xp, [lbl for _, lbl in order])
    ax.axhline(0.5, color=GRAY, ls=":", lw=0.75, zorder=2)
    ax.set_ylim(-0.03, 1.05)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xlabel("CIFAR-10 ResNet-10 views (200 ep)", labelpad=2.5)
    ax.set_ylabel("SVHN OOD AUROC", labelpad=2.5)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.02),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        columnspacing=0.45,
        handlelength=1.10,
        handletextpad=0.22,
        labelspacing=0.18,
    )
    ax.grid(axis="y", alpha=0.20, lw=0.45)
    ax.text(-0.25, 1.08, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=9.8)

    # (b) Converged CIFAR-10 ViT-Tiny/4 & ResNet-10 across native 32x32 SVHN & PatchShuf.
    ax = axes[1]
    res_cc = c200["crop_color_0.80"]
    groups = [
        ("ResNet\nSVHN", res_cc, "svhn"),
        ("ViT\nSVHN", vit_r, "svhn"),
        ("ResNet\nShuf", res_cc, "shuf"),
        ("ViT\nShuf", vit_r, "shuf"),
    ]
    xp2 = np.arange(len(groups))
    _draw_category_dividers(ax, len(groups))
    for off, sk, col, mk, hollow, lbl in [
        (-0.32, "z_f32", VERM, "o", False, r"$z_{32}$ Full"),
        (-0.16, "z_top1", AMBER, "^", True, r"$z_{32}$ Top-1"),
        (0.00, "h_vjp16", PURPLE, "P", False, r"$h/\mathrm{CLS}$ VJP-16"),
        (+0.16, "z_ssd10", NAVY, "D", False, r"$z_{32}$ SSD-10"),
        (+0.32, "h_ssd10", GREEN, "s", True, r"$h/\mathrm{CLS}$ SSD-10"),
    ]:
        vals = [float(row_d[f"{sp_k}_{sk}"]) for _, row_d, sp_k in groups]
        errs = [float(row_d[f"{sp_k}_{sk}_sd"]) for _, row_d, sp_k in groups]
        ax.errorbar(
            xp2 + off,
            vals,
            yerr=errs,
            ls="none",
            color=col,
            marker=mk,
            mfc=("white" if hollow else col),
            mec=col,
            mew=0.95,
            ms=(4.0 if mk in ("^", "P") else 3.5),
            elinewidth=0.85,
            capsize=1.3,
            label=lbl,
            zorder=4,
        )
    ax.axhline(0.5, color=GRAY, ls=":", lw=0.75, zorder=2)
    ax.set_xlim(-0.52, len(groups) - 0.48)
    ax.set_xticks(xp2, [g[0] for g in groups])
    ax.set_ylim(-0.03, 1.05)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xlabel(r"Native $32 \times 32$ Crop+Col models", labelpad=2.5)
    ax.set_ylabel("OOD AUROC", labelpad=2.5)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.48, 1.02),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        columnspacing=0.38,
        handlelength=0.95,
        handletextpad=0.18,
        labelspacing=0.16,
    )
    ax.grid(axis="y", alpha=0.20, lw=0.45)
    ax.text(-0.25, 1.08, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=9.8)

    fig.subplots_adjust(left=0.112, right=0.985, bottom=0.215, top=0.740, wspace=0.38)
    fig.savefig(OUT_DIR / "fig3_confounders_and_audit.pdf", metadata=PDF_META)
    plt.close(fig)


def make_fig4() -> None:
    """Plot native-224^2 singular-value spectra and per-rank OOD AUROC across k."""
    spec_path = RESULTS_DIR / "singular_spectra_curves.tsv"
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.45))

    if spec_path.exists():
        rows = read_tsv(spec_path)
        ljs_h64 = [r for r in rows if r["model_key"] == "lejepa_s_head"]
        lam931_h64 = [r for r in rows if r["model_key"] == "ref_lam931_h64"]
        ref_h64 = [r for r in rows if r["model_key"] == "ref_h64"]
        clean_h64 = lam931_h64 or ref_h64 or [r for r in rows if r["model_key"] == "clean_h64"]
        ljs_cls = [r for r in rows if r["model_key"] == "lejepa_s_cls"]
        dv2_cls = [r for r in rows if r["model_key"] == "dinov2_s_cls"]

        # (a) Exact 64D LeJEPA head per-rank OOD AUROC across k = 1..64 with total SE bands on all series.
        ax = axes[0]
        k64 = np.array([int(r["sv_rank"]) for r in ljs_h64])

        def _hm_se(au: np.ndarray, n_pos: int = 500, n_neg: int = 500) -> np.ndarray:
            q1 = au / (2.0 - au)
            q2 = (2.0 * au**2) / (1.0 + au)
            var = (au * (1.0 - au) + (n_pos - 1) * (q1 - au**2) + (n_neg - 1) * (q2 - au**2)) / (n_pos * n_neg)
            return np.sqrt(np.maximum(var, 0.0))

        ljs_sh = np.array([float(r["shuf_auroc"]) for r in ljs_h64])
        ljs_ni = np.array([float(r["ninco_auroc"]) for r in ljs_h64])
        ax.plot(k64, ljs_sh, color=VERM, lw=1.40, ls="-", label="LJ-S H64 Shuf")
        ax.fill_between(k64, ljs_sh - _hm_se(ljs_sh), ljs_sh + _hm_se(ljs_sh), color=VERM, alpha=0.18, linewidth=0)
        ax.plot(k64, ljs_ni, color=NAVY, lw=1.40, ls="--", label="LJ-S H64 NINCO")
        ax.fill_between(k64, ljs_ni - _hm_se(ljs_ni), ljs_ni + _hm_se(ljs_ni), color=NAVY, alpha=0.18, linewidth=0)
        has_multiseed = bool(lam931_h64 or ref_h64)
        clean_lbl = r"Ref-$\lambda_{.\!931}$" if lam931_h64 else ("Ref-H64" if ref_h64 else "NormFree-H64")
        sh_ref_y = np.array([float(r["shuf_auroc"]) for r in clean_h64])
        ni_ref_y = np.array([float(r["ninco_auroc"]) for r in clean_h64])
        ax.plot(k64, sh_ref_y, color=AMBER, lw=1.35, ls="-.", label=f"{clean_lbl} Shuf")
        ax.plot(k64, ni_ref_y, color=GREEN, lw=1.35, ls=":", label=f"{clean_lbl} NINCO")
        if has_multiseed:
            sh_sd_key = "shuf_auroc_sd" if "shuf_auroc_sd" in clean_h64[0] and clean_h64[0]["shuf_auroc_sd"] else "shuf_se"
            ni_sd_key = "ninco_auroc_sd" if "ninco_auroc_sd" in clean_h64[0] and clean_h64[0]["ninco_auroc_sd"] else "ninco_se"
            sh_ref_sd = np.array([float(r[sh_sd_key]) for r in clean_h64])
            ni_ref_sd = np.array([float(r[ni_sd_key]) for r in clean_h64])
            sh_tot_se = np.hypot(sh_ref_sd, _hm_se(sh_ref_y))
            ni_tot_se = np.hypot(ni_ref_sd, _hm_se(ni_ref_y))
            ax.fill_between(k64, sh_ref_y - sh_tot_se, sh_ref_y + sh_tot_se, color=AMBER, alpha=0.22, linewidth=0)
            ax.fill_between(k64, ni_ref_y - ni_tot_se, ni_ref_y + ni_tot_se, color=GREEN, alpha=0.22, linewidth=0)
        ax.axhline(0.50, color=DARK, ls=":", lw=0.80)
        ax.set_xlim(1, 64)
        ax.set_xticks([1, 16, 32, 48, 64])
        ax.set_ylim(0.15, 0.72)
        ax.set_yticks([0.25, 0.50, 0.70])
        ax.set_xlabel(r"Head singular rank $k$ ($d=64$)", labelpad=2.5)
        ax.set_ylabel(r"AUROC of $\log\sigma_k$", labelpad=2.5)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.48, 1.02),
            ncol=2,
            frameon=False,
            fontsize=8.5,
            columnspacing=0.42,
            handlelength=1.15,
            handletextpad=0.20,
            labelspacing=0.18,
        )
        ax.grid(alpha=0.20, lw=0.45)
        ax.text(-0.26, 1.08, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=9.8)

        # (b) Non-degenerate CLS manifold spectrum k = 1..382 (excluding codim-2 LayerNorm null modes k = 383, 384).
        ax = axes[1]
        dv2_sub = dv2_cls[:382]
        ljs_sub = ljs_cls[:382] if ljs_cls else []
        k382 = np.array([int(r["sv_rank"]) for r in dv2_sub])

        def _plot_cls_gap(
            cls_rows: list[dict[str, str]],
            mean_k: str,
            se_k: str,
            gap_se_k: str,
            col: str,
            ls: str | tuple[int, tuple[int, ...]],
            lbl: str,
        ) -> None:
            mu_id = np.array([float(r["id_mean"]) for r in cls_rows])
            gap = mu_id - np.array([float(r[mean_k]) for r in cls_rows])
            if gap_se_k in cls_rows[0] and cls_rows[0][gap_se_k]:
                se_gap = np.array([float(r[gap_se_k]) for r in cls_rows])
            else:
                se_id = np.array([float(r["id_se"]) for r in cls_rows])
                se_gap = np.hypot(se_id, np.array([float(r[se_k]) for r in cls_rows]))
            ax.plot(k382, gap, color=col, ls=ls, lw=1.35, label=lbl)
            ax.fill_between(k382, gap - se_gap, gap + se_gap, color=col, alpha=0.22, linewidth=0)

        if ljs_sub:
            _plot_cls_gap(ljs_sub, "shuf_mean", "shuf_se", "gap_shuf_se", PURPLE, ":", "LJ-S Shuf")
            _plot_cls_gap(ljs_sub, "ninco_mean", "ninco_se", "gap_ninco_se", AMBER, (0, (3, 1, 1, 1)), "LJ-S NINCO")
        _plot_cls_gap(dv2_sub, "ninco_mean", "ninco_se", "gap_ninco_se", NAVY, "--", r"Dv2$^{\S}$ NINCO")
        _plot_cls_gap(dv2_sub, "shuf_mean", "shuf_se", "gap_shuf_se", VERM, "-.", r"Dv2$^{\S}$ Shuf")
        _plot_cls_gap(dv2_sub, "mn_mean", "mn_se", "gap_mn_se", GREEN, "-", r"Dv2$^{\S}$ MNIST")

        ax.axhline(0.0, color=DARK, ls=":", lw=0.80)
        ax.axvspan(1, 16, color="#dddddd", alpha=0.60, zorder=0)
        ax.text(24, 0.29, r"Leading $k \leq 16$", fontsize=8.5, color=DARK)
        ax.set_xlim(1, 382)
        ax.set_ylim(-1.50, 0.50)
        ax.set_xticks([1, 96, 192, 288, 382])
        ax.set_yticks([-1.2, -0.6, 0.0, 0.4])
        ax.set_xlabel(r"Non-degenerate CLS rank $k \leq 382$", labelpad=2.5)
        ax.set_ylabel(r"Shift $\Delta\overline{\log\sigma_k}$ (nats)", labelpad=2.5)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.48, 1.02),
            ncol=2,
            frameon=False,
            fontsize=8.5,
            columnspacing=0.45,
            handlelength=1.10,
            handletextpad=0.20,
            labelspacing=0.16,
        )
        ax.grid(alpha=0.20, lw=0.45)
        ax.text(-0.26, 1.08, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=9.8)
    else:
        for ax in axes:
            ax.text(0.5, 0.5, "Pending singular_spectra_curves.tsv", ha="center", va="center")

    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.195, top=0.740, wspace=0.38)
    fig.savefig(OUT_DIR / "fig4_foundation_vits.pdf", metadata=PDF_META)
    plt.close(fig)


def make_fig5_appendix() -> None:
    """Dedicated 2x2 Appendix figure for B-scaling, Nyquist (incl. M=3), normalization, and DINOv2 noise."""
    c10_rows = read_tsv(RESULTS_DIR / "cifar10_resnet.tsv")
    nyq_rows = read_tsv(RESULTS_DIR / "ablation_nyquist.tsv")
    norm_rows = read_tsv(RESULTS_DIR / "ablation_norm_contrast.tsv")
    d_rows = read_tsv(RESULTS_DIR / "vit_noise_confound.tsv")
    s14 = [r for r in d_rows if r["arch"] == "dinov2_vits14"]
    b14 = [r for r in d_rows if r["arch"] == "dinov2_vitb14"]

    fig = plt.figure(figsize=(5.5, 4.80))
    gs = fig.add_gridspec(2, 2, left=0.115, right=0.985, bottom=0.105, top=0.840, wspace=0.42, hspace=0.95)

    # (a) CIFAR-10 lambda sweep + B-scaled stars at lam_eff = 0.931.
    ax = fig.add_subplot(gs[0, 0])
    unsc = [r for r in c10_rows if r["setting"].startswith("unscaled_")]
    b_match = [r for r in c10_rows if r["setting"] == "batchB_ref_0.05_matched"][0]
    lams = np.array([float(r["lam"]) for r in unsc])
    for col, mk, ls, hollow, key, lbl in [
        (GREEN, "D", "-.", True, "svhn_maha", "SVHN Maha-1"),
        (VERM, "o", "-", False, "svhn_f32", "SVHN Full"),
        (AMBER, "^", "--", True, "svhn_top1", "SVHN Top-1"),
        (BLUE, "s", "-", False, "shuf_f32", "Shuf Full"),
    ]:
        ys = [float(r[key]) for r in unsc]
        sd = [float(r[f"{key}_sd"]) for r in unsc]
        ax.errorbar(
            lams,
            ys,
            yerr=sd,
            color=col,
            marker=mk,
            mfc=("none" if hollow else col),
            mec=col,
            mew=0.95,
            ls=ls,
            lw=1.30,
            ms=3.5,
            capsize=1.4,
            label=lbl,
        )
    lam_ref = float(b_match["lam"])
    lam_eff = (256.0 * lam_ref) / ((1.0 - lam_ref) + 256.0 * lam_ref)
    ax.axvline(lam_eff, color=GRAY, ls=":", lw=0.75)
    star_series = [
        ("svhn_maha", GREEN, -0.036),
        ("svhn_f32", VERM, +0.033),
        ("svhn_top1", AMBER, -0.039),
        ("shuf_f32", BLUE, +0.041),
    ]
    for k_b, col_b, x_offset in star_series:
        ax.scatter(
            [lam_eff + x_offset],
            [float(b_match[k_b])],
            marker="*",
            s=46,
            facecolors="white",
            edgecolors=col_b,
            linewidths=1.0,
            zorder=7,
        )
    ax.axhline(0.5, color=GRAY, ls=":", lw=0.75)
    ax.set_xlim(0.04, 1.02)
    ax.set_ylim(0.00, 1.04)
    ax.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax.set_xlabel(r"Effective SIGReg $\lambda_{\mathrm{eff}}$", labelpad=2.5)
    ax.set_ylabel("OOD AUROC", labelpad=2.5)
    h_b, l_b = ax.get_legend_handles_labels()
    h_b.append(Line2D([0], [0], marker="*", ls="none", mfc="none", mec=DARK, mew=0.95, ms=6.5))
    l_b.append(r"$B{\times}$ ($\lambda_{\mathrm{eff}}\!=\!0.931$)")
    ax.legend(
        h_b,
        l_b,
        loc="lower center",
        bbox_to_anchor=(0.48, 1.02),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        columnspacing=0.40,
        handlelength=1.05,
        handletextpad=0.18,
        labelspacing=0.16,
    )
    ax.grid(alpha=0.20, lw=0.45)
    ax.text(-0.26, 1.09, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=9.8)

    # (b) Two-tier broken y-axis Nyquist audit at t_max = 3 across M in {3, 9, 17, 33, 65}.
    gs_b = gs[0, 1].subgridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.14)
    ax_top = fig.add_subplot(gs_b[0])
    ax_bot = fig.add_subplot(gs_b[1], sharex=ax_top)
    t3 = [r for r in nyq_rows if float(r["t_max"]) == 3.0]
    knots = [int(r["num_knots"]) for r in t3]
    xp = np.arange(len(knots))
    rng_j = np.random.default_rng(0)
    cap_y = 30000.0
    ax_top.axhline(cap_y, color=GRAY, ls=":", lw=0.75, zorder=2)
    ax_top.text(4.02, 4.4e4, r"censored $\geq 3{\times}10^4$", ha="right", va="bottom", fontsize=8.5, color=GRAY)
    leg_h: list[Line2D] = []
    leg_l: list[str] = []
    for col, mk, ls, k_med, k_seeds, lbl, m3_dx in [
        (VERM, "o", "-", "direct_cov_err_med", "direct_seeds", r"Direct $Z$ ($\sigma_0{=}12$)", 0.0),
        (AMBER, "s", "-", "enc_wide16x_cov_err_med", "enc_wide16x_seeds", r"Out $16{\times}$ ($\lambda{=}1$)", 0.0),
        (BLUE, "^", "--", "enc_wide8x_cov_err_med", "enc_wide8x_seeds", r"Out $8{\times}$ ($\lambda{=}0.8$)", -0.08),
        (GREEN, "D", "-.", "enc_std1x_cov_err_med", "enc_std1x_seeds", r"Std $1{\times}$ ($\lambda{=}0.8$)", +0.08),
    ]:
        meds = np.clip(np.array([float(r[k_med]) for r in t3]), 0.075, cap_y)
        if k_med == "direct_cov_err_med":
            ax_top.plot(xp, meds, color=col, marker=mk, ls=ls, lw=1.35, ms=3.6, zorder=4)
        else:
            ax_top.plot(xp[:1] + m3_dx, meds[:1], color=col, marker=mk, ls="none", ms=3.8, zorder=4)
            ax_bot.plot(xp[1:], meds[1:], color=col, marker=mk, ls=ls, lw=1.35, ms=3.6, zorder=4)
        leg_h.append(Line2D([0], [0], color=col, marker=mk, ls=ls, lw=1.35, ms=3.6))
        leg_l.append(lbl)
        if k_seeds in t3[0] and t3[0][k_seeds]:
            for xi, r in enumerate(t3):
                pts = np.clip([float(v) for v in r[k_seeds].split(",") if v], 0.075, cap_y)
                jit = rng_j.uniform(-0.10, 0.10, size=len(pts))
                xs_j = np.full(len(pts), xi) + jit
                hi_m = pts >= 2.2
                if np.any(hi_m):
                    ax_top.scatter(xs_j[hi_m], pts[hi_m], color=col, s=7.0, alpha=0.42, linewidths=0, zorder=3)
                if np.any(~hi_m):
                    ax_bot.scatter(xs_j[~hi_m], pts[~hi_m], color=col, s=7.0, alpha=0.42, linewidths=0, zorder=3)

    ax_top.set_yscale("log")
    ax_bot.set_yscale("log")
    ax_top.set_xlim(-0.32, len(knots) - 0.68)
    ax_top.set_ylim(2.2, 4.5e5)
    ax_top.set_yticks([10.0, 1000.0, 30000.0], ["10", r"$10^3$", r"$3{\times}10^4$"])
    ax_top.yaxis.set_minor_locator(mticker.NullLocator())
    ax_top.spines["bottom"].set_visible(False)
    ax_top.tick_params(bottom=False, labelbottom=False)
    ax_top.grid(alpha=0.20, lw=0.45)

    ax_bot.set_ylim(0.075, 1.45)
    ax_bot.set_yticks([0.1, 0.3, 1.0], ["0.1", "0.3", "1.0"])
    ax_bot.yaxis.set_minor_locator(mticker.NullLocator())
    ax_bot.spines["top"].set_visible(False)
    ax_bot.set_xticks(xp, [f"{k}\n({float(r['nyquist_half_period']):.1f})" for k, r in zip(knots, t3)])
    ax_bot.set_xlabel(r"Knots $M$ (half-period $\pi/\Delta t$)", labelpad=2.5)
    ax_bot.grid(alpha=0.20, lw=0.45)

    brk_dx, brk_dy = 0.018, 0.045
    ax_top.plot((-brk_dx, +brk_dx), (-brk_dy, +brk_dy), transform=ax_top.transAxes, color=DARK, lw=0.85, clip_on=False)
    ax_bot.plot((-brk_dx, +brk_dx), (1.0 - brk_dy, 1.0 + brk_dy), transform=ax_bot.transAxes, color=DARK, lw=0.85, clip_on=False)
    ax_bot.text(-0.26, 1.08, "CovErr (10 seeds)", transform=ax_bot.transAxes, rotation=90, ha="center", va="center", fontsize=9.3)

    ax_top.legend(
        leg_h,
        leg_l,
        loc="lower center",
        bbox_to_anchor=(0.46, 1.04),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        columnspacing=0.30,
        handlelength=0.98,
        handletextpad=0.16,
        labelspacing=0.18,
    )
    ax_top.text(-0.28, 1.18, "(b)", transform=ax_top.transAxes, fontweight="bold", fontsize=9.8)

    # (c) FashionMNIST normalization & centered contrast shift control.
    ax = fig.add_subplot(gs[1, 0])
    by_mode = {r["norm_mode"]: r for r in norm_rows}
    cats = ["MNIST", "KMNIST", "PatchShuf"]
    cat_keys = [("mn_auroc", "mn_auroc_sd"), ("km_auroc", "km_auroc_sd"), ("shuf_auroc", "shuf_auroc_sd")]
    xp2 = np.arange(len(cats))
    _draw_category_dividers(ax, len(cats))
    sh_col = "centered_shift_125_vs_080"
    pt_specs = [
        (-0.28, "plain_conv3", NAVY, "o", False, "Plain-3"),
        (-0.14, "plain_conv3_frozen_ln", PURPLE, "s", True, "Plain-3+LN"),
        (0.00, "groupnorm_conv3", VERM, "D", False, "GN-3"),
        (+0.14, "plain_res_conv6", BLUE, "^", True, "PlainRes-6"),
        (+0.28, "preln_res_conv6", AMBER, "P", False, "LNRes-6"),
    ]
    for off, mkey, col, mk, hollow, base_lbl in pt_specs:
        row = by_mode[mkey]
        ds_shift = round(float(row[sh_col]))
        ds_lbl = f"{ds_shift:+d}".replace("-", "\u2212")
        vals = [float(row[k]) for k, _ in cat_keys]
        errs = [float(row[ek]) for _, ek in cat_keys]
        ax.errorbar(
            xp2 + off,
            vals,
            yerr=errs,
            ls="none",
            color=col,
            marker=mk,
            mfc=("white" if hollow else col),
            mec=col,
            mew=0.95,
            ms=(4.0 if mk in ("^", "P") else 3.5),
            elinewidth=0.85,
            capsize=1.4,
            label=f"{base_lbl} ({ds_lbl})",
            zorder=4,
        )
    ax.axhline(0.5, color=GRAY, ls=":", lw=0.75, zorder=2)
    ax.set_xlim(-0.50, len(cats) - 0.50)
    ax.set_xticks(xp2, cats)
    ax.set_ylim(0.0, 0.80)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75])
    ax.set_xlabel(r"FashionMNIST split ($\lambda=0.94$)", labelpad=2.5)
    ax.set_ylabel("OOD AUROC", labelpad=2.5)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.48, 1.02),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        columnspacing=0.38,
        handlelength=0.92,
        handletextpad=0.16,
        labelspacing=0.16,
    )
    ax.grid(axis="y", alpha=0.20, lw=0.45)
    ax.text(-0.26, 1.09, "(c)", transform=ax.transAxes, fontweight="bold", fontsize=9.8)

    # (d) Frozen Pre-LN DINOv2 observation-noise sweep.
    ax = fig.add_subplot(gs[1, 1])
    sigs = np.array([float(r["obs_noise"]) for r in s14])
    for sub, col_v, col_m, mk_v, mk_m, tag_m in [
        (s14, VERM, BLUE, "o", "^", "S/14"),
        (b14, AMBER, GREEN, "s", "D", "B/14"),
    ]:
        ax.errorbar(
            sigs,
            [float(r["svhn_vjp16"]) for r in sub],
            yerr=[float(r["svhn_vjp16_se"]) for r in sub],
            color=col_v,
            marker=mk_v,
            ls="-",
            lw=1.35,
            ms=3.5,
            capsize=1.3,
            label=f"{tag_m} VJP-16",
        )
        ax.errorbar(
            sigs,
            [float(r["svhn_maha"]) for r in sub],
            yerr=[float(r["svhn_maha_se"]) for r in sub],
            color=col_m,
            marker=mk_m,
            mfc="none",
            mec=col_m,
            ls="--",
            lw=1.25,
            ms=3.5,
            capsize=1.3,
            label=f"{tag_m} Maha-1",
        )
    ax.axhline(0.5, color=GRAY, ls=":", lw=0.75)
    ax.set_ylim(0.38, 1.02)
    ax.set_xlabel(r"Normalized noise $\sigma_{\mathrm{obs}}$", labelpad=2.5)
    ax.set_ylabel("SVHN AUROC", labelpad=2.5)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.02),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        columnspacing=0.50,
        handlelength=1.20,
        handletextpad=0.22,
        labelspacing=0.18,
    )
    ax.grid(alpha=0.20, lw=0.45)
    ax.text(-0.26, 1.09, "(d)", transform=ax.transAxes, fontweight="bold", fontsize=9.8)

    fig.savefig(OUT_DIR / "fig5_confounders.pdf", metadata=PDF_META)
    plt.close(fig)


def main() -> None:
    make_fig0()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5_appendix()
    pdfs = sorted(OUT_DIR.glob("*.pdf"))
    print(f"Generated {len(pdfs)} vector PDF figures in {OUT_DIR}:")
    for p in pdfs:
        print(f"  - {p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
