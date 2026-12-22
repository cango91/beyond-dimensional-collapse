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
        "font.size": 8.2,
        "axes.labelsize": 8.6,
        "axes.titlesize": 8.8,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.6,
        "axes.linewidth": 0.7,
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
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.95))

    # Panel (a): Square dimension (d = D) — Bounded CF gradient ceiling -> valley cliff vs folding vs KL barrier
    ax = axes[0]
    xg = np.linspace(-2.5, 2.5, 300)
    p1 = 0.58 * np.exp(-0.5 * ((xg + 1.35) / 0.34) ** 2) + 0.42 * np.exp(-0.5 * ((xg - 1.35) / 0.34) ** 2)
    p1_n = p1 / p1.max()
    ax.fill_between(xg, 0.04, 0.04 + 0.23 * p1_n, color="#E2E6EC", edgecolor="#9AA5B4", lw=0.6, zorder=1)
    ax.text(-1.35, 0.135, r"mode $m_1$", ha="center", va="center", fontsize=7.4, color="#334155")
    ax.text(1.35, 0.11, r"mode $m_2$", ha="center", va="center", fontsize=7.4, color="#334155")

    y_kl = 0.43 + 0.39 * p1_n
    y_cliff = 0.43 + 0.48 * np.exp(-0.5 * (xg / 0.46) ** 2) - 0.03 * p1_n
    y_fold = 0.31 + 0.04 * p1_n - 0.17 * np.exp(-0.5 * (xg / 0.30) ** 2)

    ax.plot(xg, y_kl, color=GREEN, lw=1.45, ls="-.", label=r"KL ($f' \propto p$)")
    ax.plot(xg, y_cliff, color=VERM, lw=1.55, ls="-", label=r"SIGReg ($\Delta > 0$: cliff)")
    ax.plot(xg, y_fold, color=PURPLE, lw=1.40, ls=":", label=r"Folded ($\Delta = 0$)")

    for idx, (mx, cap_y) in enumerate([(-1.35, 0.50), (1.35, 0.54)]):
        ax.plot(
            [mx - 0.36, mx + 0.36],
            [cap_y, cap_y],
            color=DARK,
            lw=1.05,
            ls="--",
            label=(r"$1/p$ cap" if idx == 0 else None),
        )
    ax.annotate(
        r"$|f'| \lesssim 1/p$",
        xy=(-1.35, 0.51),
        xytext=(-2.38, 0.89),
        fontsize=7.4,
        color=DARK,
        arrowprops={"arrowstyle": "->", "color": DARK, "lw": 0.65},
    )
    ax.annotate(
        "valley cliff",
        xy=(0.0, 0.91),
        xytext=(0.74, 0.90),
        fontsize=7.5,
        color=VERM,
        fontweight="bold",
        va="center",
        arrowprops={"arrowstyle": "->", "color": VERM, "lw": 0.75},
    )
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(0.02, 1.05)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_ylabel(r"Log-slope $\log|f'(x)|$", fontsize=8.0, labelpad=3)
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#CBD5E1")
    ax.set_title(r"(a) Square $d = D$: $1/p(x)$ Slope Ceiling", fontsize=8.2, fontweight="bold", pad=28.5)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.00),
        ncol=2,
        frameon=False,
        fontsize=7.4,
        columnspacing=0.65,
        handlelength=1.15,
        handletextpad=0.22,
        labelspacing=0.16,
    )

    # Panel (b): Rectangular (d < D) — View-orbit fiber contraction inside dense ID orbits vs OOD
    ax = axes[1]
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#CBD5E1")

    in_box = FancyBboxPatch((0.025, 0.05), 0.440, 0.88, boxstyle="round,pad=0.018", fc="#F8FAFC", ec="#94A3B8", lw=0.75)
    lat_box = FancyBboxPatch((0.605, 0.05), 0.370, 0.88, boxstyle="round,pad=0.018", fc="#F8FAFC", ec="#94A3B8", lw=0.75)
    ax.add_patch(in_box)
    ax.add_patch(lat_box)
    ax.text(0.245, 0.865, r"Input $\mathbb{R}^D$ (crops / color)", ha="center", va="center", fontsize=7.5, fontweight="bold", color=DARK)
    ax.text(0.790, 0.865, r"$z \in \mathbb{R}^d \sim \mathcal{N}(0, I_d)$", ha="center", va="center", fontsize=7.5, fontweight="bold", color=DARK)

    # Spacious rounded capsules with explicit level-set fiber arcs inside the ID orbit
    id_card = FancyBboxPatch((0.052, 0.39), 0.380, 0.36, boxstyle="round,pad=0.012,rounding_size=0.06", fc="#DBEAFE", ec=BLUE, lw=1.0, ls="--")
    ood_card = FancyBboxPatch((0.052, 0.09), 0.380, 0.23, boxstyle="round,pad=0.012,rounding_size=0.06", fc="#FEE2E2", ec=VERM, lw=1.0)
    ax.add_patch(id_card)
    ax.add_patch(ood_card)
    ax.text(0.180, 0.585, "ID view orbit\n" + r"$\sigma_k(J_f) \ll 1$", ha="center", va="center", fontsize=7.4, color=NAVY, linespacing=1.15)
    ax.text(0.242, 0.205, "OOD / Shuf\n" + r"larger $\sigma_k(J_f)$", ha="center", va="center", fontsize=7.4, color=VERM, linespacing=1.15)

    s_fib = np.linspace(-1.0, 1.0, 50)
    ax.plot(0.338 + 0.016 * (1.0 - s_fib**2), 0.630 + 0.072 * s_fib, color=BLUE, lw=0.82, alpha=0.60, zorder=3)
    ax.plot(0.374 + 0.016 * (1.0 - s_fib**2), 0.630 + 0.080 * s_fib, color=NAVY, lw=0.98, alpha=0.85, zorder=3)
    ax.scatter([0.382, 0.382], [0.684, 0.576], color=BLUE, s=8, zorder=4)
    ax.text(0.364, 0.468, r"$f^{-1}(z)$", ha="center", va="center", fontsize=7.4, color=NAVY)

    th = np.linspace(0, 2 * np.pi, 120)
    ax.plot(0.790 + 0.090 * np.cos(th), 0.465 + 0.145 * np.sin(th), color="#94A3B8", lw=0.85, ls=":")
    ax.scatter([0.770], [0.525], color=BLUE, s=20, zorder=5)
    ax.scatter([0.810], [0.395], color=VERM, s=20, marker="^", zorder=5)
    ax.text(0.790, 0.695, r"RankMe $\approx d$", ha="center", va="center", fontsize=7.4, color="#334155")
    ax.text(0.790, 0.150, r"$s_{\mathrm{vol}}(\mathrm{ID}) < s_{\mathrm{vol}}(\mathrm{OOD})$", ha="center", va="center", fontsize=7.4, color=VERM, fontweight="bold")

    arr1_hi = FancyArrowPatch((0.394, 0.680), (0.748, 0.536), arrowstyle="->", mutation_scale=7.0, color=BLUE, lw=0.92, connectionstyle="arc3,rad=-0.05")
    arr1_lo = FancyArrowPatch((0.394, 0.572), (0.748, 0.518), arrowstyle="->", mutation_scale=7.0, color=BLUE, lw=0.92, connectionstyle="arc3,rad=0.05")
    arr2 = FancyArrowPatch((0.446, 0.205), (0.780, 0.388), arrowstyle="->", mutation_scale=8, color=VERM, lw=1.05, connectionstyle="arc3,rad=-0.05")
    ax.add_patch(arr1_hi)
    ax.add_patch(arr1_lo)
    ax.add_patch(arr2)
    ax.text(
        0.535,
        0.700,
        "contracts",
        ha="center",
        va="center",
        fontsize=7.4,
        color=BLUE,
    )
    ax.set_title(r"(b) Rectangular $d < D$: Orbit Fiber Contraction", fontsize=8.2, fontweight="bold", pad=28.5)

    fig.subplots_adjust(left=0.048, right=0.988, bottom=0.035, top=0.705, wspace=0.075)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig0_mechanism.pdf", metadata=PDF_META)
    plt.close(fig)


def make_fig1() -> None:
    v1d = read_tsv(RESULTS_DIR / "variational_1d.tsv")
    rows = read_tsv(RESULTS_DIR / "phase_diagram.tsv")
    kl_rows = read_tsv(RESULTS_DIR / "kl_and_collapse.tsv")
    eq_rows = [r for r in rows if r["mode"] == "scale_equiv_wd0"]

    fig, axes = plt.subplots(2, 2, figsize=(5.5, 3.92))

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
    ax.fill_between(xg, -9.2, -9.2 + 2.0 * p_norm, color="#E2E6EC", alpha=0.85, zorder=1)
    ax.annotate(
        r"$p(x)$",
        xy=(-1.54, -7.30),
        xytext=(-1.54, -3.50),
        ha="center",
        va="center",
        fontsize=7.4,
        color="#475569",
        arrowprops={"arrowstyle": "->", "color": "#64748B", "lw": 0.55},
        zorder=4,
    )
    ax.axhline(display_floor, color="#999999", ls=":", lw=0.55, zorder=1)
    ax.plot(xg, ls_inv, color=VERM, lw=1.45, ls="-", label=r"SIGReg ($\Delta\!>\!0, \rho_{\mathrm{inv}}\!=\!33.7$)", zorder=3)
    ax.plot(xg, ls_fold, color=PURPLE, lw=1.40, ls=":", label=r"Folded ($\Delta\!=\!0, \rho_{\mathrm{inv}}\!=\!33.7$)", zorder=4)
    ax.plot(xg, ls_kl, color=GREEN, lw=1.45, ls="-.", label=r"Bijective KL ($\rho_{\mathrm{inv}}\!=\!33.7$)", zorder=3)
    ax.plot(xg, ls_aln, color=BLUE, lw=1.20, ls="--", label=r"SIGReg ($\rho_{\mathrm{inv}}\!=\!0.01$)", zorder=3)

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
    ax.plot([ceiling_x - 0.26, ceiling_x + 0.18], [log_f0, log_f0], color=BLUE, lw=1.15, ls="--", zorder=5)
    ax.plot([ceiling_x - 0.26, ceiling_x + 0.28], [log_ceiling, log_ceiling], color="white", lw=2.4, zorder=5)
    ax.plot([ceiling_x - 0.26, ceiling_x + 0.28], [log_ceiling, log_ceiling], color=DARK, lw=1.35, zorder=6)
    ax.annotate(
        rf"$f_0'\,({log_f0:+.2f})$",
        xy=(ceiling_x - 0.14, log_f0 + 0.08),
        xytext=(-2.30, 3.05),
        fontsize=7.4,
        color=BLUE,
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.65},
    )
    ax.annotate(
        rf"cap ${log_ceiling:+.2f}$",
        xy=(ceiling_x + 0.24, log_ceiling + 0.08),
        xytext=(-0.92, 2.25),
        fontsize=7.4,
        color=DARK,
        arrowprops={"arrowstyle": "->", "color": DARK, "lw": 0.65},
    )
    val_idx = int(np.argmin(np.abs(xg - 0.0)))
    cliff_v = float(ls_inv[val_idx])
    ax.annotate(
        rf"cliff ${cliff_v:+.2f}$",
        xy=(0.05, cliff_v),
        xytext=(0.76, 2.75),
        fontsize=7.5,
        color=VERM,
        arrowprops={"arrowstyle": "->", "color": VERM, "lw": 0.7},
    )
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-9.2, 4.35)
    ax.set_yticks([-8, -4, 0, 3])
    ax.set_xlabel(r"Input $x$ (0.6/0.4 modes at $\pm 1.5$)", labelpad=2)
    ax.set_ylabel(r"Log-slope $\log|f_\theta'(x)|$", labelpad=2)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.48, 1.02),
        ncol=2,
        frameon=False,
        fontsize=7.4,
        columnspacing=0.34,
        handlelength=1.06,
        handletextpad=0.16,
    )
    ax.grid(alpha=0.20, lw=0.45)
    ax.text(-0.27, 1.08, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=8.8)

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
        xytext=(0.068, 0.42),
        ha="center",
        va="center",
        fontsize=7.4,
        color=VERM,
        bbox={"boxstyle": "round,pad=0.10", "fc": "white", "ec": "none", "alpha": 0.90},
        arrowprops={"arrowstyle": "->", "color": VERM, "lw": 0.65},
        zorder=7,
    )

    ax.text(
        0.06,
        0.84,
        "Aligned (+)",
        transform=ax.transAxes,
        fontsize=7.5,
        fontweight="bold",
        color="#08306B",
        bbox={"boxstyle": "round,pad=0.13", "fc": "white", "ec": "none", "alpha": 0.90},
        zorder=7,
    )
    ax.text(
        0.34,
        0.09,
        "Inverted (-)",
        transform=ax.transAxes,
        fontsize=7.5,
        fontweight="bold",
        color="#662200",
        bbox={"boxstyle": "round,pad=0.13", "fc": "white", "ec": "none", "alpha": 0.90},
        zorder=7,
    )

    ax.set_xticks(augs, [f"{a:.2f}" for a in augs])
    ax.set_yticks(logit_lams, [f"{l:.2f}" for l in lams])
    ax.set_xlabel(r"View noise $\sigma_{\mathrm{aug}}$", labelpad=2)
    ax.set_ylabel(r"SIGReg $\lambda$ (logit)", labelpad=2.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=7.6, pad=1.5)
    cbar.set_ticks([-0.8, 0.0, 0.8])
    ax.set_title(r"Spearman $\rho(s_{\mathrm{vol}}, \log p)$", fontsize=8.4, pad=5)
    ax.text(-0.31, 1.07, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=8.8)

    # (c) Bijective RealNVP (KL vs SIGReg) and ResMLP across rho_inv in [1e-3, 999] with 3-seed SDs on all series.
    ax = axes[1, 0]
    kl_x = np.array([float(r["rho_inv"]) for r in kl_rows])
    kl_y = np.array([float(r["kl_sp_pure"]) for r in kl_rows])
    kl_sd = np.array([float(r["kl_sp_pure_sd"]) for r in kl_rows])
    fsg_y = np.array([float(r["flow_sigreg_sp_pure"]) for r in kl_rows])
    fsg_sd = np.array([float(r["flow_sigreg_sp_pure_sd"]) for r in kl_rows])
    sg_y = np.array([float(r["sigreg_sp_pure"]) for r in kl_rows])
    sg_sd = np.array([float(r["sigreg_sp_pure_sd"]) for r in kl_rows])

    ax.errorbar(kl_x, kl_y, yerr=kl_sd, color=GREEN, marker="D", ls="-", lw=1.35, ms=3.3, capsize=1.4, label="RealNVP KL")
    ax.errorbar(
        kl_x,
        fsg_y,
        yerr=fsg_sd,
        color=PURPLE,
        marker="s",
        mfc="none",
        mec=PURPLE,
        mew=0.95,
        ls="--",
        lw=1.25,
        ms=3.3,
        capsize=1.4,
        label="RealNVP SIGReg",
    )
    ax.errorbar(kl_x, sg_y, yerr=sg_sd, color=BLUE, marker="o", ls="-", lw=1.35, ms=3.2, capsize=1.4, label=r"ResMLP ($s\!=\!1$) SIGReg")
    sub_eq2 = [r for r in eq_rows if float(r["scale"]) == 2.0]
    ax.errorbar(
        [float(r["rho_inv"]) for r in sub_eq2],
        [float(r["sp_pure"]) for r in sub_eq2],
        yerr=[float(r["sp_pure_sd"]) for r in sub_eq2],
        color=VERM,
        marker="^",
        mfc="none",
        mec=VERM,
        mew=0.85,
        ls="none",
        ms=3.9,
        capsize=1.2,
        elinewidth=0.75,
        label=r"ResMLP ($s\!=\!2$) SIGReg",
        zorder=5,
    )
    ax.set_xscale("log")
    ax.set_xlim(7e-4, 2.0e3)
    ax.axhline(0.0, color=DARK, ls="--", lw=0.75)
    ax.axvline(0.64, color=GRAY, ls=":", lw=0.85)
    ax.text(0.50, -0.58, "flip", ha="right", va="center", fontsize=7.5, color=GRAY)
    ax.set_xlabel(r"Invariance ratio $\rho_{\mathrm{inv}}$", labelpad=2)
    ax.set_ylabel(r"Spearman $\rho(s_{\mathrm{vol}}, \log p)$", labelpad=2)
    ax.set_ylim(-1.05, 1.06)
    ax.set_xticks([1e-3, 1e-1, 1e1, 1e3])
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.46, 1.02),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        columnspacing=0.38,
        handlelength=1.25,
        handletextpad=0.22,
    )
    ax.grid(alpha=0.20, lw=0.45)
    ax.text(-0.27, 1.08, "(c)", transform=ax.transAxes, fontweight="bold", fontsize=8.8)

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

    ax.errorbar(kl_x * 0.92, rm_norm, yerr=rm_sd, color=AMBER, marker="s", ls="-", lw=1.35, ms=3.2, capsize=1.4, label=r"RankMe$/d$ (ResMLP)", zorder=3)
    ax.errorbar(kl_x * 0.97, tr_norm, yerr=tr_sd, color=BLUE, marker="o", ls="-", lw=1.35, ms=3.1, capsize=1.4, label=r"$\mathrm{tr}\,\widehat{\mathrm{Cov}}/d$ (ResMLP)", zorder=4)
    ax.errorbar(kl_x * 1.03, kl_tr, yerr=kl_tr_sd, color=GREEN, marker="D", ls="-.", lw=1.25, ms=3.0, capsize=1.3, label=r"$\mathrm{tr}\,\widehat{\mathrm{Cov}}/d$ (RealNVP KL)", zorder=4)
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
        lw=1.35,
        ms=3.6,
        capsize=1.3,
        label=r"$\mathrm{tr}\,\widehat{\mathrm{Cov}}/d$ (RealNVP SIGReg)",
        zorder=6,
    )
    ax.set_xscale("log")
    ax.set_xlim(7e-4, 2.0e3)
    ax.set_xticks([1e-3, 1e-1, 1e1, 1e3])
    ax.set_ylim(-0.05, 1.15)
    ax.set_xlabel(r"Invariance ratio $\rho_{\mathrm{inv}}$", labelpad=2)
    ax.set_ylabel("Normalized scale / rank", labelpad=2)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.46, 1.02),
        ncol=2,
        frameon=False,
        fontsize=7.4,
        columnspacing=0.32,
        handlelength=1.04,
        handletextpad=0.16,
        labelspacing=0.16,
    )
    ax.grid(alpha=0.20, lw=0.45)
    ax.text(-0.29, 1.08, "(d)", transform=ax.transAxes, fontweight="bold", fontsize=8.8)

    fig.subplots_adjust(left=0.118, right=0.95, bottom=0.12, top=0.875, wspace=0.45, hspace=0.98)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig1_phase_diagram.pdf", metadata=PDF_META)
    plt.close(fig)


def make_fig2() -> None:
    sv_rows = read_tsv(RESULTS_DIR / "fmnist_per_sv.tsv")
    uni_rows = read_tsv(RESULTS_DIR / "fmnist_unified.tsv")
    sl_rows = read_tsv(RESULTS_DIR / "fmnist_same_layer.tsv")

    fig, axes = plt.subplots(2, 2, figsize=(5.5, 3.28))

    # (a) Per-rank MNIST AUROC across logit-lambda with viewer-proof vector hatching and cell boundary.
    lams = np.array(sorted({float(r["lam"]) for r in sv_rows}))
    ranks = np.array(sorted({int(r["sv_rank"]) for r in sv_rows}))
    mat = np.zeros((len(ranks), len(lams)))
    for r in sv_rows:
        mat[np.searchsorted(ranks, int(r["sv_rank"])), np.searchsorted(lams, float(r["lam"]))] = float(r["mn_auroc"])

    logit_lams = np.log(lams / (1.0 - lams))
    lam_edges = _mid_edges(logit_lams)
    rank_edges = np.arange(0.5, len(ranks) + 1.5, 1.0)
    t_lams = np.array([0.10, 0.25, 0.50, 0.85, 0.98])
    t_logits = np.log(t_lams / (1.0 - t_lams))
    t_labels = ["0.10", "0.25", "0.50", "0.85", "0.98"]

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
        xytext=(-1.10, 10.2),
        ha="center",
        va="center",
        fontsize=7.4,
        fontweight="bold",
        color="#08306B",
        bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "#084594", "lw": 0.45, "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": "#08306B", "lw": 0.75},
        zorder=7,
    )
    ax.text(
        0.20,
        24.5,
        "Inverted (<0.5)",
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color="#662200",
        bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.92},
        zorder=6,
    )
    ax.set_xticks(t_logits, t_labels)
    ax.set_yticks([1, 8, 16, 24, 32])
    ax.set_xlabel(r"SIGReg weight $\lambda$ (logit)", labelpad=2)
    ax.set_ylabel(r"Singular rank $k$", labelpad=2)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=7.6, pad=1.5)
    cbar.set_ticks([0.1, 0.5, 0.9])
    cbar.ax.set_title("AUROC", fontsize=7.5, pad=3.5)
    ax.set_title(r"MNIST $\log\sigma_k(J_f)$", fontsize=8.4, pad=5)
    ax.text(-0.26, 1.10, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=8.8)

    # (b) Same-layer comparison at lambda = 0.50 (5 seeds) via dodged point-interval markers.
    ax = axes[0, 1]
    r50 = [r for r in sl_rows if abs(float(r["lam"]) - 0.50) < 1e-6][0]
    cats = ["Full", "Top-1", "Maha-1", "SSD-10", "k-NN"]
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
    ax.set_xlim(-0.50, len(cats) - 0.50)
    ax.set_xticks(xp, cats)
    ax.set_ylim(-0.02, 1.05)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xlabel(r"Scorer on $z_{32}$ vs. $h_{256}$ ($\lambda=0.50$, 5 seeds)", labelpad=2)
    ax.set_ylabel("OOD AUROC", labelpad=2)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.02),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        columnspacing=0.55,
        handlelength=1.1,
        handletextpad=0.25,
    )
    ax.grid(axis="y", alpha=0.20, lw=0.45)
    ax.text(-0.26, 1.10, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=8.8)

    # (c) MNIST and (d) PatchShuf across logit-lambda (5 seeds), with shared legend cleanly BELOW row 2.
    p_lam = np.array([float(r["lam"]) for r in uni_rows], dtype=float)
    p_x = np.log(p_lam / (1.0 - p_lam))
    series_spec = [
        (BLUE, "o", "-", "top1", r"Top-1 ($\log\sigma_1$)", False),
        (SKY, "^", "--", "mstar", r"$S_{1{:}m_{\mathrm{ID}}^*}$", True),
        (GREEN, "D", "-.", "maha_256", r"Maha-1 ($h_{256}$)", True),
        (AMBER, "P", ":", "vjp8", r"VJP-8 ($z_{32}$)", False),
        (VERM, "v", "-", "top32", r"Full-32 ($S_{1{:}32}$)", False),
    ]

    for ax_t, pref_k, ylabel, p_tag in [
        (axes[1, 0], "mn", "MNIST AUROC", "(c)"),
        (axes[1, 1], "shuf", "PatchShuf AUROC", "(d)"),
    ]:
        for col, mk, ls, suf, lbl, hollow in series_spec:
            key = f"{pref_k}_{suf}"
            ys = np.array([float(r[key]) for r in uni_rows])
            sd = np.array([float(r[f"{key}_sd"]) for r in uni_rows])
            ax_t.errorbar(
                p_x,
                ys,
                yerr=sd,
                color=col,
                marker=mk,
                mfc=("none" if hollow else col),
                mec=col,
                mew=0.95,
                ls=ls,
                lw=1.3,
                ms=3.5,
                capsize=1.5,
                label=lbl,
            )
        ax_t.axhline(0.5, color=GRAY, ls=":", lw=0.75)
        ax_t.set_xlim(lam_edges[0], lam_edges[-1])
        ax_t.set_xticks(t_logits, t_labels)
        ax_t.set_ylim(0.03, 1.03)
        ax_t.set_yticks([0.25, 0.50, 0.75, 1.00])
        ax_t.set_xlabel(r"SIGReg weight $\lambda$ (logit)", labelpad=2)
        ax_t.set_ylabel(ylabel, labelpad=2)
        ax_t.grid(alpha=0.20, lw=0.45)
        ax_t.text(-0.26, 1.08, p_tag, transform=ax_t.transAxes, fontweight="bold", fontsize=8.8)

    h_shared, l_shared = axes[1, 0].get_legend_handles_labels()
    fig.legend(
        h_shared,
        l_shared,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.005),
        ncol=5,
        frameon=False,
        fontsize=7.5,
        columnspacing=0.55,
        handlelength=1.15,
        handletextpad=0.22,
    )

    fig.subplots_adjust(left=0.115, right=0.95, bottom=0.205, top=0.86, wspace=0.40, hspace=0.64)
    fig.savefig(OUT_DIR / "fig2_spectral_inversion.pdf", metadata=PDF_META)
    plt.close(fig)


def make_fig3() -> None:
    """Spacious 1x2 main-body figure: 200-ep CIFAR-10 2x2 view ablation & converged CIFAR-10 ViT/ResNet."""
    c200 = {r["setting"]: r for r in read_tsv(RESULTS_DIR / "cifar10_200ep.tsv")}
    vit_r = read_tsv(RESULTS_DIR / "cifar10_vit.tsv")[0]

    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.06))

    # (a) 200-epoch CIFAR-10 2x2 augmentation causal ablation on SVHN.
    ax = axes[0]
    order = [
        ("geom_nocolor_0.80", "Geom"),
        ("crop_nocolor_0.80", "Crop"),
        ("geom_color_0.80", "Geom+Col"),
        ("crop_color_0.80", "Crop+Col"),
    ]
    xp = np.arange(len(order))
    _draw_category_dividers(ax, len(order))
    for off, key, col, mk, hollow, lbl in [
        (-0.24, "svhn_z_f32", VERM, "o", False, r"$z_{32}$ Full"),
        (-0.08, "svhn_z_top1", AMBER, "^", True, r"$z_{32}$ Top-1"),
        (+0.08, "svhn_h_vjp16", NAVY, "D", False, r"$h_{256}$ VJP-16"),
        (+0.24, "svhn_h_ssd10", BLUE, "s", True, r"$h_{256}$ SSD-10"),
    ]:
        vals = [float(c200[tag][key]) for tag, _ in order]
        errs = [float(c200[tag][f"{key}_sd"]) for tag, _ in order]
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
    ax.set_xlim(-0.50, len(order) - 0.50)
    ax.set_xticks(xp, [lbl for _, lbl in order])
    ax.axhline(0.5, color=GRAY, ls=":", lw=0.75, zorder=2)
    ax.set_ylim(-0.03, 1.05)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xlabel("CIFAR-10 ResNet-18 views (200 ep)", labelpad=2)
    ax.set_ylabel("SVHN OOD AUROC", labelpad=2)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.02),
        ncol=2,
        frameon=False,
        fontsize=7.6,
        columnspacing=0.55,
        handlelength=1.2,
        handletextpad=0.28,
    )
    ax.grid(axis="y", alpha=0.20, lw=0.45)
    ax.text(-0.25, 1.08, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=8.8)

    # (b) Converged CIFAR-10 ViT-Tiny/4 & ResNet-18 across native 32x32 SVHN & PatchShuf.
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
        (-0.28, "z_f32", VERM, "o", False, r"$z_{32}$ Full"),
        (-0.14, "z_top1", AMBER, "^", True, r"$z_{32}$ Top-1"),
        (0.00, "h_vjp16", PURPLE, "P", False, r"$h/\mathrm{CLS}$ VJP-16"),
        (+0.14, "z_ssd10", NAVY, "D", False, r"$z_{32}$ SSD-10"),
        (+0.28, "h_ssd10", GREEN, "s", True, r"$h/\mathrm{CLS}$ SSD-10"),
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
            ms=(3.9 if mk in ("^", "P") else 3.4),
            elinewidth=0.85,
            capsize=1.3,
            label=lbl,
            zorder=4,
        )
    ax.axhline(0.5, color=GRAY, ls=":", lw=0.75, zorder=2)
    ax.set_xlim(-0.50, len(groups) - 0.50)
    ax.set_xticks(xp2, [g[0] for g in groups])
    ax.set_ylim(-0.03, 1.05)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xlabel(r"Native $32 \times 32$ Crop+Col models", labelpad=2)
    ax.set_ylabel("OOD AUROC", labelpad=2)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.47, 1.02),
        ncol=3,
        frameon=False,
        fontsize=7.5,
        columnspacing=0.30,
        handlelength=0.88,
        handletextpad=0.14,
    )
    ax.grid(axis="y", alpha=0.20, lw=0.45)
    ax.text(-0.25, 1.08, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=8.8)

    fig.subplots_adjust(left=0.115, right=0.98, bottom=0.245, top=0.755, wspace=0.38)
    fig.savefig(OUT_DIR / "fig3_confounders_and_audit.pdf", metadata=PDF_META)
    plt.close(fig)


def make_fig4() -> None:
    """Plot native-224^2 singular-value spectra and per-rank OOD AUROC across k."""
    spec_path = RESULTS_DIR / "singular_spectra_curves.tsv"
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.94))

    if spec_path.exists():
        rows = read_tsv(spec_path)
        ljs_h64 = [r for r in rows if r["model_key"] == "lejepa_s_head"]
        ref_h64 = [r for r in rows if r["model_key"] == "ref_h64"]
        clean_h64 = ref_h64 if ref_h64 else [r for r in rows if r["model_key"] == "clean_h64"]
        ljs_cls = [r for r in rows if r["model_key"] == "lejepa_s_cls"]
        dv2_cls = [r for r in rows if r["model_key"] == "dinov2_s_cls"]

        # (a) Exact 64D LeJEPA head per-rank OOD AUROC across k = 1..64 with uncertainty bands on all series.
        ax = axes[0]
        k64 = np.array([int(r["sv_rank"]) for r in ljs_h64])

        def _hm_se(au: np.ndarray, n_pos: int = 500, n_neg: int = 500) -> np.ndarray:
            q1 = au / (2.0 - au)
            q2 = (2.0 * au**2) / (1.0 + au)
            var = (au * (1.0 - au) + (n_pos - 1) * (q1 - au**2) + (n_neg - 1) * (q2 - au**2)) / (n_pos * n_neg)
            return np.sqrt(np.maximum(var, 0.0))

        ljs_sh = np.array([float(r["shuf_auroc"]) for r in ljs_h64])
        ljs_ni = np.array([float(r["ninco_auroc"]) for r in ljs_h64])
        ax.plot(k64, ljs_sh, color=VERM, lw=1.35, ls="-", label="LJ-S H64 Shuf")
        ax.fill_between(k64, ljs_sh - _hm_se(ljs_sh), ljs_sh + _hm_se(ljs_sh), color=VERM, alpha=0.18, linewidth=0)
        ax.plot(k64, ljs_ni, color=NAVY, lw=1.35, ls="--", label="LJ-S H64 NINCO")
        ax.fill_between(k64, ljs_ni - _hm_se(ljs_ni), ljs_ni + _hm_se(ljs_ni), color=NAVY, alpha=0.18, linewidth=0)
        has_ref = bool(ref_h64)
        clean_lbl = "Ref-H64" if has_ref else "NormFree-H64"
        sh_ref_y = np.array([float(r["shuf_auroc"]) for r in clean_h64])
        ni_ref_y = np.array([float(r["ninco_auroc"]) for r in clean_h64])
        ax.plot(k64, sh_ref_y, color=AMBER, lw=1.30, ls="-.", label=f"{clean_lbl} Shuf")
        ax.plot(k64, ni_ref_y, color=GREEN, lw=1.30, ls=":", label=f"{clean_lbl} NINCO")
        if has_ref:
            sh_sd_key = "shuf_auroc_sd" if "shuf_auroc_sd" in clean_h64[0] and clean_h64[0]["shuf_auroc_sd"] else "shuf_se"
            ni_sd_key = "ninco_auroc_sd" if "ninco_auroc_sd" in clean_h64[0] and clean_h64[0]["ninco_auroc_sd"] else "ninco_se"
            sh_ref_sd = np.array([float(r[sh_sd_key]) for r in clean_h64])
            ni_ref_sd = np.array([float(r[ni_sd_key]) for r in clean_h64])
            ax.fill_between(k64, sh_ref_y - sh_ref_sd, sh_ref_y + sh_ref_sd, color=AMBER, alpha=0.22, linewidth=0)
            ax.fill_between(k64, ni_ref_y - ni_ref_sd, ni_ref_y + ni_ref_sd, color=GREEN, alpha=0.22, linewidth=0)
        ax.axhline(0.50, color=DARK, ls=":", lw=0.80)
        ax.set_xlim(1, 64)
        ax.set_xticks([1, 16, 32, 48, 64])
        ax.set_ylim(0.15, 0.72)
        ax.set_yticks([0.25, 0.50, 0.70])
        ax.set_xlabel(r"Head singular rank $k$ ($d=64$)", labelpad=2)
        ax.set_ylabel(r"AUROC of $\log\sigma_k$", labelpad=2)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.50, 1.02),
            ncol=2,
            frameon=False,
            fontsize=7.6,
            columnspacing=0.50,
            handlelength=1.25,
            handletextpad=0.24,
        )
        ax.grid(alpha=0.20, lw=0.45)
        ax.text(-0.26, 1.10, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=8.8)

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
            ax.plot(k382, gap, color=col, ls=ls, lw=1.30, label=lbl)
            ax.fill_between(k382, gap - se_gap, gap + se_gap, color=col, alpha=0.22, linewidth=0)

        if ljs_sub:
            _plot_cls_gap(ljs_sub, "shuf_mean", "shuf_se", "gap_shuf_se", PURPLE, ":", "LJ-S Shuf")
            _plot_cls_gap(ljs_sub, "ninco_mean", "ninco_se", "gap_ninco_se", AMBER, (0, (3, 1, 1, 1)), "LJ-S NINCO")
        _plot_cls_gap(dv2_sub, "ninco_mean", "ninco_se", "gap_ninco_se", NAVY, "--", "Dv2 NINCO")
        _plot_cls_gap(dv2_sub, "shuf_mean", "shuf_se", "gap_shuf_se", VERM, "-.", "Dv2 Shuf")
        _plot_cls_gap(dv2_sub, "mn_mean", "mn_se", "gap_mn_se", GREEN, "-", "Dv2 MNIST")

        ax.axhline(0.0, color=DARK, ls=":", lw=0.80)
        ax.axvspan(1, 16, color="#dddddd", alpha=0.60, zorder=0)
        ax.text(22, 0.28, r"Leading $k \leq 16$", fontsize=7.5, color=DARK)
        ax.set_xlim(1, 382)
        ax.set_ylim(-1.50, 0.45)
        ax.set_xticks([1, 96, 192, 288, 382])
        ax.set_yticks([-1.2, -0.6, 0.0, 0.4])
        ax.set_xlabel(r"Non-degenerate CLS rank $k \leq 382$", labelpad=2)
        ax.set_ylabel(r"Shift $\Delta\overline{\log\sigma_k}$ (nats)", labelpad=2)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.48, 1.02),
            ncol=3,
            frameon=False,
            fontsize=7.5,
            columnspacing=0.40,
            handlelength=1.00,
            handletextpad=0.18,
        )
        ax.grid(alpha=0.20, lw=0.45)
        ax.text(-0.26, 1.10, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=8.8)
    else:
        for ax in axes:
            ax.text(0.5, 0.5, "Pending singular_spectra_curves.tsv", ha="center", va="center")

    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.205, top=0.755, wspace=0.38)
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

    fig, axes = plt.subplots(2, 2, figsize=(5.5, 4.12))

    # (a) CIFAR-10 lambda sweep + B-scaled stars at lam_eff = 0.931.
    ax = axes[0, 0]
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
            lw=1.25,
            ms=3.4,
            capsize=1.4,
            label=lbl,
        )
    lam_ref = float(b_match["lam"])
    lam_eff = (256.0 * lam_ref) / ((1.0 - lam_ref) + 256.0 * lam_ref)
    ax.axvline(lam_eff, color=GRAY, ls=":", lw=0.75)
    star_series = [("svhn_maha", GREEN), ("svhn_f32", VERM), ("svhn_top1", AMBER), ("shuf_f32", BLUE)]
    for star_idx, (k_b, col_b) in enumerate(star_series):
        x_offset = (star_idx - 1.5) * 0.012
        ax.scatter(
            [lam_eff + x_offset],
            [float(b_match[k_b])],
            marker="*",
            s=42,
            facecolors="none",
            edgecolors=col_b,
            linewidths=1.0,
            zorder=7,
        )
    ax.axhline(0.5, color=GRAY, ls=":", lw=0.75)
    ax.set_xlim(0.04, 1.01)
    ax.set_ylim(0.00, 1.04)
    ax.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax.set_xlabel(r"Effective SIGReg $\lambda_{\mathrm{eff}}$", labelpad=2)
    ax.set_ylabel("OOD AUROC", labelpad=2)
    h_b, l_b = ax.get_legend_handles_labels()
    h_b.append(Line2D([0], [0], marker="*", ls="none", mfc="none", mec=DARK, mew=0.9, ms=6.2))
    l_b.append(r"$B{\times}$ ($\lambda_{\mathrm{eff}}{=}0.931$)")
    ax.legend(
        h_b,
        l_b,
        loc="lower center",
        bbox_to_anchor=(0.50, 1.02),
        ncol=3,
        frameon=False,
        fontsize=7.4,
        columnspacing=0.32,
        handlelength=1.05,
        handletextpad=0.18,
    )
    ax.grid(alpha=0.20, lw=0.45)
    ax.text(-0.26, 1.10, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=8.8)

    # (b) Nyquist audit at t_max = 3 with right-censor disclosure above 3e4 cap.
    ax = axes[0, 1]
    t3 = [r for r in nyq_rows if float(r["t_max"]) == 3.0]
    knots = [int(r["num_knots"]) for r in t3]
    xp = np.arange(len(knots))
    rng_j = np.random.default_rng(0)
    cap_y = 30000.0
    ax.axhline(cap_y, color=GRAY, ls=":", lw=0.70, zorder=2)
    ax.text(3.95, 3.8e4, r"censored $\geq 3{\times}10^4$", ha="right", va="bottom", fontsize=7.4, color=GRAY)
    for col, mk, ls, k_med, k_seeds, lbl in [
        (VERM, "o", "-", "direct_cov_err_med", "direct_seeds", r"Direct $Z$ ($\sigma_0\!=\!12$)"),
        (AMBER, "s", "-", "enc_wide16x_cov_err_med", "enc_wide16x_seeds", r"Out $16\times$ ($\lambda\!=\!1$)"),
        (BLUE, "^", "--", "enc_wide8x_cov_err_med", "enc_wide8x_seeds", r"Out $8\times$ ($\lambda\!=\!0.8$)"),
        (GREEN, "D", "-.", "enc_std1x_cov_err_med", "enc_std1x_seeds", r"Std $1\times$ ($\lambda\!=\!0.8$)"),
    ]:
        meds = np.clip(np.array([float(r[k_med]) for r in t3]), 0.08, cap_y)
        ax.plot(xp, meds, color=col, marker=mk, ls=ls, lw=1.35, ms=3.6, label=lbl, zorder=4)
        if k_seeds in t3[0] and t3[0][k_seeds]:
            for xi, r in enumerate(t3):
                pts = np.clip([float(v) for v in r[k_seeds].split(",") if v], 0.08, cap_y)
                jit = rng_j.uniform(-0.10, 0.10, size=len(pts))
                ax.scatter(np.full(len(pts), xi) + jit, pts, color=col, s=6.5, alpha=0.38, linewidths=0, zorder=3)

    ax.set_yscale("log")
    ax.set_xticks(xp, [f"{k}\n({float(r['nyquist_half_period']):.1f})" for k, r in zip(knots, t3)])
    ax.set_ylim(0.06, 2.6e5)
    ax.set_yticks([0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0])
    ax.set_xlabel(r"Knots $M$ (Nyquist $\pi/\Delta t$ at $t_{\max}\!=\!3$)", labelpad=2)
    ax.set_ylabel("CovErr (10 seeds)", labelpad=2)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.02),
        ncol=2,
        frameon=False,
        fontsize=7.4,
        columnspacing=0.45,
        handlelength=1.2,
        handletextpad=0.25,
    )
    ax.grid(alpha=0.20, lw=0.45)
    ax.text(-0.26, 1.10, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=8.8)

    # (c) FashionMNIST normalization & centered contrast shift control.
    ax = axes[1, 0]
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
        (+0.28, "preln_res_conv6", AMBER, "P", False, "LN-Res6"),
    ]
    for off, mkey, col, mk, hollow, base_lbl in pt_specs:
        row = by_mode[mkey]
        ds_shift = round(float(row[sh_col]))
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
            ms=(3.9 if mk in ("^", "P") else 3.4),
            elinewidth=0.85,
            capsize=1.4,
            label=f"{base_lbl} ({ds_shift:+d} nats)",
            zorder=4,
        )
    ax.axhline(0.5, color=GRAY, ls=":", lw=0.75, zorder=2)
    ax.set_xlim(-0.50, len(cats) - 0.50)
    ax.set_xticks(xp2, cats)
    ax.set_ylim(0.0, 0.80)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75])
    ax.set_xlabel(r"FashionMNIST split ($\lambda=0.94$)", labelpad=2)
    ax.set_ylabel("OOD AUROC", labelpad=2)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.48, 1.02),
        ncol=2,
        frameon=False,
        fontsize=7.4,
        columnspacing=0.42,
        handlelength=0.92,
        handletextpad=0.16,
    )
    ax.grid(axis="y", alpha=0.20, lw=0.45)
    ax.text(-0.26, 1.10, "(c)", transform=ax.transAxes, fontweight="bold", fontsize=8.8)

    # (d) Frozen Pre-LN DINOv2 observation-noise sweep.
    ax = axes[1, 1]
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
            lw=1.3,
            ms=3.3,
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
            lw=1.2,
            ms=3.3,
            capsize=1.3,
            label=f"{tag_m} Maha-1",
        )
    ax.axhline(0.5, color=GRAY, ls=":", lw=0.75)
    ax.set_ylim(0.38, 1.02)
    ax.set_xlabel(r"Normalized noise $\sigma_{\mathrm{obs}}$", labelpad=2)
    ax.set_ylabel("SVHN AUROC", labelpad=2)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.02),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        columnspacing=0.5,
        handlelength=1.25,
        handletextpad=0.25,
    )
    ax.grid(alpha=0.20, lw=0.45)
    ax.text(-0.26, 1.10, "(d)", transform=ax.transAxes, fontweight="bold", fontsize=8.8)

    fig.subplots_adjust(left=0.118, right=0.98, bottom=0.105, top=0.848, wspace=0.40, hspace=0.98)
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
