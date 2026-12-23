"""Static matplotlib figures for the PDF report (no browser dependency)."""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from breederlab.core.results import TraitResult  # noqa: E402
from breederlab.visualization.plots import LEAF, GRID, MARIGOLD, TEXT, TEXT2, blom_quantiles  # noqa: E402

plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT, "axes.titlesize": 9,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150,
    # user labels containing '$' must print literally, not as (possibly invalid) TeX (D10)
    "text.parse_math": False,
})


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def ranking_png(tr: TraitResult, top_n: int = 25) -> bytes:
    m = tr.means.copy()
    mc = "adjusted_mean" if "adjusted_mean" in m else "ls_mean"
    lc = "entry" if "entry" in m else "genotype"
    m = m.dropna(subset=[mc]).sort_values(mc)
    if len(m) > top_n:
        keep = m.tail(top_n)
        if "type" in m:
            keep = pd.concat([keep, m[m["type"] == "check"]]).drop_duplicates(lc)
        m = keep.sort_values(mc)
    fig, ax = plt.subplots(figsize=(6.3, max(2.2, 0.17 * len(m) + 0.8)))
    y = np.arange(len(m))
    is_chk = (m["type"] == "check").to_numpy() if "type" in m else np.zeros(len(m), bool)
    for mask, color, marker, lab in ((~is_chk, LEAF, "o", "Test entries" if "type" in m else "Genotypes"),
                                     (is_chk, MARIGOLD, "D", "Checks")):
        if mask.any():
            ax.errorbar(m[mc].to_numpy()[mask], y[mask], xerr=m["se_mean"].to_numpy()[mask], fmt=marker,
                        color=color, ms=4, elinewidth=1, capsize=0, label=lab, mec="white", mew=0.6)
    ax.axvline(tr.grand_mean, color="#999999", ls=":", lw=0.8)
    ax.set_yticks(y, m[lc].astype(str))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(tr.trait)
    shown = f"top {top_n} + checks" if len(tr.means) > len(m) else "all entries"
    ax.set_title(f"{tr.trait}: means ± 1 SE ({shown}); dotted line = grand mean", loc="left")
    if is_chk.any():
        ax.legend(frameon=False, loc="lower right")
    return _png(fig)


def residual_png(tr: TraitResult) -> bytes:
    r = tr.extra["residuals"]
    r = r[r["informative"]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.5))
    a1.scatter(r["fitted"], r["studentized"], s=12, color=LEAF, edgecolor="white", lw=0.4)
    for v in (-3, 3):
        a1.axhline(v, color="#bbbbbb", ls=":", lw=0.8)
    a1.axhline(0, color="#999999", lw=0.8)
    a1.set(xlabel="fitted value", ylabel="studentized residual", title="Residuals vs fitted")
    s = np.sort(r["studentized"].to_numpy())
    q = blom_quantiles(len(s))
    a2.scatter(q, s, s=12, color=LEAF, edgecolor="white", lw=0.4)
    a2.plot([q.min(), q.max()], [q.min(), q.max()], color="#999999", lw=0.8)
    a2.set(xlabel="normal quantile", ylabel="studentized residual", title="Normal Q-Q")
    fig.tight_layout()
    return _png(fig)


def correlation_png(R: pd.DataFrame, title: str) -> bytes:
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
    n = len(R)
    Z = R.to_numpy(float).copy()
    Z[np.triu_indices(n, 1)] = np.nan
    fig, ax = plt.subplots(figsize=(min(6.3, 1.0 + 0.7 * n), min(5.5, 0.8 + 0.6 * n)))
    lim = max(1.0, np.nanmax(np.abs(Z)))
    ax.imshow(Z, cmap=cmap, vmin=-lim, vmax=lim)
    for i in range(n):
        for j in range(i):
            if np.isfinite(Z[i, j]):
                ax.text(j, i, f"{Z[i, j]:.2f}", ha="center", va="center", fontsize=7, color=TEXT)
    ax.set_xticks(range(n), R.columns, rotation=45, ha="right")
    ax.set_yticks(range(n), R.index)
    ax.grid(False)
    ax.set_title(title, loc="left")
    return _png(fig)


def biplot_png(scores: pd.DataFrame, loadings: pd.DataFrame, pct, groups=None) -> bytes:
    fig, ax = plt.subplots(figsize=(6.3, 4.6))
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    if groups is None:
        ax.scatter(scores.iloc[:, 0], scores.iloc[:, 1], s=14, color=LEAF, edgecolor="white", lw=0.4)
    else:
        g = groups.loc[scores.index]
        for k, cl in enumerate(sorted(g.unique())):
            idx = g.index[g == cl]
            ax.scatter(scores.loc[idx].iloc[:, 0], scores.loc[idx].iloc[:, 1], s=14,
                       color=colors[k] if k < 8 else "#9c9c9c", edgecolor="white", lw=0.4,
                       label=f"Cluster {cl}" if k < 8 else None)
        ax.legend(frameon=False, fontsize=7, loc="best")
    sc = 0.85 * np.abs(scores.iloc[:, :2].to_numpy()).max() / max(1e-12, np.abs(loadings.iloc[:, :2].to_numpy()).max())
    for t in loadings.index:
        x, y = loadings.loc[t].iloc[0] * sc, loadings.loc[t].iloc[1] * sc
        ax.annotate("", xy=(x, y), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9))
        ax.text(x * 1.08, y * 1.08, str(t), fontsize=7, color=TEXT, clip_on=True)
    # annotations do not enter autoscaling: include the arrow tips (and their labels) in the view
    tips = loadings.iloc[:, :2].to_numpy() * sc * 1.15
    ax.update_datalim(tips)
    ax.autoscale_view()
    ax.axhline(0, color="#cccccc", lw=0.6)
    ax.axvline(0, color="#cccccc", lw=0.6)
    ax.set_xlabel(f"PC1 ({100 * pct[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({100 * pct[1]:.1f}%)")
    ax.set_title("PCA biplot (points: genotypes; arrows: trait loadings)", loc="left")
    return _png(fig)
