"""Static matplotlib figures for the PDF report (no browser dependency)."""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from breederlab.core.results import TraitResult  # noqa: E402
from breederlab.visualization.plots import BLUE, GRID, ORANGE, TEXT, TEXT2, blom_quantiles  # noqa: E402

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
    for mask, color, marker, lab in ((~is_chk, BLUE, "o", "Test entries" if "type" in m else "Genotypes"),
                                     (is_chk, ORANGE, "D", "Checks")):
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
    a1.scatter(r["fitted"], r["studentized"], s=12, color=BLUE, edgecolor="white", lw=0.4)
    for v in (-3, 3):
        a1.axhline(v, color="#bbbbbb", ls=":", lw=0.8)
    a1.axhline(0, color="#999999", lw=0.8)
    a1.set(xlabel="fitted value", ylabel="studentized residual", title="Residuals vs fitted")
    s = np.sort(r["studentized"].to_numpy())
    q = blom_quantiles(len(s))
    a2.scatter(q, s, s=12, color=BLUE, edgecolor="white", lw=0.4)
    a2.plot([q.min(), q.max()], [q.min(), q.max()], color="#999999", lw=0.8)
    a2.set(xlabel="normal quantile", ylabel="studentized residual", title="Normal Q-Q")
    fig.tight_layout()
    return _png(fig)
