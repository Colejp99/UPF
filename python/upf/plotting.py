"""Shared figure style and plotting helpers (Nature Communications layout: 180 mm maximum width,
sans-serif type at 5-7 pt, vector PDF plus 600-dpi PNG)."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from scipy import stats

MM = 1 / 25.4
FULL_WIDTH = 180 * MM
QUARTILES = ["Q1", "Q2", "Q3", "Q4"]
Q_COLORS = {"Q1": "#F2B49B", "Q2": "#E07A5F", "Q3": "#B83B40", "Q4": "#6A1B3A"}
Q_LABELS = {"Q1": "Q1 (<34%)", "Q2": "Q2 (34 to <50%)", "Q3": "Q3 (50 to <65%)", "Q4": "Q4 (≥65%)"}
HL_COLORS = {"Low": "#E8A08A", "High": "#8C2541"}
PHYLUM_COLORS = {
    "Bacillota": "#E6C35C", "Firmicutes": "#E6C35C", "Bacteroidota": "#9BB4DB", "Actinomycetota": "#B7D59A",
    "Actinobacteriota": "#B7D59A", "Pseudomonadota": "#E59C8E", "Proteobacteria": "#E59C8E",
    "Fusobacteriota": "#C9A0D6", "Patescibacteria": "#8FD0C8", "Campylobacterota": "#78B48A",
    "Spirochaetota": "#C9A07A", "Synergistota": "#E8B4C8", "Thermodesulfobacteriota": "#8DBFBF",
    "Desulfobacterota": "#8DBFBF", "Verrucomicrobiota": "#F0B49A", "Methanobacteriota": "#BDBDBD",
    "Euryarchaeota": "#BDBDBD"}
POS, NEG = "#B2182B", "#2166AC"


def setup() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 6, "axes.titlesize": 6.5, "axes.labelsize": 6, "xtick.labelsize": 5.5,
        "ytick.labelsize": 5.5, "legend.fontsize": 5.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
        "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2, "lines.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "savefig.dpi": 600, "figure.dpi": 150})


def save(fig, path: Path) -> None:
    path = Path(path)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=600)
    plt.close(fig)


def panel_label(ax, letter: str, x: float = -0.22, y: float | None = None) -> None:
    y = y if y is not None else getattr(ax, "_upf_title_y", 1.04)
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def fmt_p(p: float, name: str = "P") -> str:
    if p is None or not np.isfinite(p):
        return f"{name} = NA"
    if p < 0.001:
        return f"{name} < 0.001"
    if p < 0.01:
        return f"{name} = {p:.3f}"
    return f"{name} = {p:.2f}" if p >= 0.1 else f"{name} = {p:.3f}".rstrip("0")


def corr_symbol(method: str) -> str:
    return "r" if str(method).startswith("P") else "ρ"


def header(ax, title: str, lines: list[str]) -> float:
    """Bold title with grey statistic lines beneath it, above the axes. Returns the title height (axes units)."""
    h_line = 6.2 / (ax.get_position().height * ax.figure.get_figheight() * 72)   # 5-pt lines in axes units
    ax.text(0, 1.02, "\n".join(lines), transform=ax.transAxes, fontsize=5, color="#555555", va="bottom",
            linespacing=1.15)
    y_title = 1.04 + h_line * len(lines)
    if title:
        ax.text(0, y_title, title, transform=ax.transAxes, fontsize=6.5, fontweight="bold", va="bottom")
    ax._upf_title_y = y_title
    return y_title


def raincloud(ax, values: pd.Series, groups: pd.Series, order=QUARTILES, colors=Q_COLORS, seed: int = 1) -> None:
    """Half-violin (right), box plot (median, IQR) and jittered points for each group."""
    rng = np.random.default_rng(seed)
    for i, g in enumerate(order):
        y = values[groups == g].dropna().values
        if len(y) == 0:
            continue
        c = colors[g]
        if len(y) > 2 and np.ptp(y) > 0:
            kde = stats.gaussian_kde(y)
            grid = np.linspace(y.min(), y.max(), 100)
            dens = kde(grid)
            dens = dens / dens.max() * 0.32
            ax.fill_betweenx(grid, i + 0.12, i + 0.12 + dens, color=c, alpha=0.55, lw=0)
        q1, med, q3 = np.percentile(y, [25, 50, 75])
        ax.add_patch(plt.Rectangle((i - 0.07, q1), 0.14, q3 - q1, fill=False, lw=0.5, ec="black", zorder=3))
        ax.plot([i - 0.07, i + 0.07], [med, med], color="black", lw=0.8, zorder=4)
        lo = y[y >= q1 - 1.5 * (q3 - q1)].min()
        hi = y[y <= q3 + 1.5 * (q3 - q1)].max()
        ax.plot([i, i], [lo, q1], color="black", lw=0.5)
        ax.plot([i, i], [q3, hi], color="black", lw=0.5)
        ax.scatter(i + rng.uniform(-0.06, 0.06, len(y)), y, s=5, color=c, ec="#333333", lw=0.25, zorder=5)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    ax.set_xlim(-0.5, len(order) - 0.3)


def brackets(ax, posthoc: pd.DataFrame, order=QUARTILES, show_below: float = 0.10, bold_below: float = 0.05) -> None:
    """Pairwise post hoc brackets for contrasts with adjusted P < show_below."""
    ph = posthoc[posthoc["p_adj"] < show_below].copy()
    if ph.empty:
        return
    idx = {g: i for i, g in enumerate(order)}
    ph["span"] = [abs(idx[a] - idx[b]) for a, b in zip(ph.g1, ph.g2)]
    ph = ph.sort_values("span")
    y0, y1 = ax.get_ylim()
    step = (y1 - y0) * 0.075
    level = y1
    for r in ph.itertuples():
        a, b = sorted([idx[r.g1], idx[r.g2]])
        level += step
        ax.plot([a, a, b, b], [level - step * 0.25, level, level, level - step * 0.25], color="black", lw=0.5)
        ax.text((a + b) / 2, level, fmt_p(r.p_adj), ha="center", va="bottom", fontsize=5,
                fontweight="bold" if r.p_adj < bold_below else "normal")
    ax.set_ylim(y0, level + step)


def confidence_ellipse(ax, x, y, color, n_std: float = 1.0) -> None:
    """Normal-theory ellipse; n_std = 1 covers about 68% in each axis direction (39% bivariate)."""
    if len(x) < 3:
        return
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    # chi-square quantile so that the ellipse contains 68% of a bivariate normal distribution
    scale = np.sqrt(stats.chi2.ppf(0.68, 2)) if n_std == 1.0 else n_std
    w, h = 2 * scale * np.sqrt(np.maximum(vals, 0))
    ax.add_patch(Ellipse((np.mean(x), np.mean(y)), w, h, angle=theta, fill=False, ec=color, lw=0.8))


def forest(ax, labels, est, lo, hi, colors=None, ref: float = 0.0, log: bool = False) -> None:
    y = np.arange(len(labels))[::-1]
    colors = colors if colors is not None else ["black"] * len(labels)
    for yi, e, l_, h_, c in zip(y, est, lo, hi, colors):
        ax.plot([l_, h_], [yi, yi], color="#444444", lw=0.6)
        ax.scatter([e], [yi], s=14, color=c, ec="white", lw=0.3, zorder=3)
    ax.axvline(ref, color="#888888", lw=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    if log:
        ax.set_xscale("log")


def heatmap(ax, mat: pd.DataFrame, pmat: pd.DataFrame | None = None, qmat: pd.DataFrame | None = None,
            vmax: float = 0.6, cmap: str = "RdBu_r", q_cut: float = 0.10, p_cut: float = 0.05):
    im = ax.imshow(mat.values, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    if pmat is not None:
        r, c = np.where(pmat.values < p_cut)
        ax.scatter(c, r, s=3, color="black", lw=0)
    if qmat is not None:
        r, c = np.where(qmat.values < q_cut)
        for ri, ci in zip(r, c):
            ax.add_patch(plt.Rectangle((ci - 0.5, ri - 0.5), 1, 1, fill=False, ec="black", lw=0.8))
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels(mat.columns, rotation=90)
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels(mat.index)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    return im


def q_legend(ax, loc="lower center", ncol=4, bbox=(0.5, -0.02)):
    handles = [plt.Line2D([], [], marker="o", ls="", ms=3.5, mfc=Q_COLORS[q], mec="#333333", mew=0.3,
                          label=Q_LABELS[q]) for q in QUARTILES]
    return ax.legend(handles=handles, loc=loc, ncol=ncol, frameon=False, bbox_to_anchor=bbox,
                     title="UPF quartile (% of energy)", title_fontsize=5.5)
