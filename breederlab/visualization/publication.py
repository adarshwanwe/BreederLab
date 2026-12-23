"""Publication figure catalogue: journal-quality static figures with alternative styles.

Presentation only. Every number drawn comes from the engine (correlations, PCA, clusters)
or is a direct transformation stated on the figure (z-scores, cluster means). Each builder
returns the figure and the tables behind it, which are exported with it.

Exact output size: figures are laid out with constrained layout at the requested width and
saved without tight cropping, so a 85 mm figure is 85 mm wide in the file.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_rgb  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Circle, Ellipse, Patch, Polygon, Rectangle  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402

from breederlab.multivariate import pca as _pca  # noqa: E402
from breederlab.multivariate.divergence import _ward_tree  # noqa: E402

# ---------------------------------------------------------------- fonts
_FONT_DIR = Path(__file__).with_name("fonts")
for _f in sorted(_FONT_DIR.glob("*.ttf")):
    try:
        font_manager.fontManager.addfont(str(_f))
    except Exception:  # a damaged font file must not stop the app
        pass
_INSTALLED = {f.name for f in font_manager.fontManager.ttflist}


def _available(names: list[str]) -> list[str]:
    """Keep only installed families (missing ones make matplotlib log a warning per text)."""
    have = [n for n in names if n in _INSTALLED]
    return have or ["DejaVu Sans"]


# Arial is used where installed (Windows); otherwise the bundled, metrically identical Liberation Sans
FONTS = {"Arial / Liberation Sans": _available(["Arial", "Liberation Sans"]),
         "Helvetica": _available(["Helvetica", "Arial", "Liberation Sans"]),
         "Times New Roman": _available(["Times New Roman", "Liberation Serif", "DejaVu Serif"])}

# ---------------------------------------------------------------- palettes
TEXT, TEXT2, GRID, AXIS = "#1a1a1a", "#555555", "#e6e6e6", "#8c8c8c"
DIVERGING = {
    "Blue – red (positive red)": ["#104281", "#2a78d6", "#9ec5f4", "#f0efec", "#f4aeae", "#e34948", "#9e2323"],
    "Red – blue (positive blue)": ["#9e2323", "#e34948", "#f4aeae", "#f0efec", "#9ec5f4", "#2a78d6", "#104281"],
    "Purple – green": ["#5b1a6e", "#9970ab", "#d6c1de", "#f0efec", "#c2e3c0", "#4fa04f", "#16632a"],
    "Grayscale": ["#1a1a1a", "#6b6b6b", "#bdbdbd", "#f5f5f5", "#bdbdbd", "#6b6b6b", "#1a1a1a"],
}
SEQUENTIAL = ["#f0f5fc", "#9ec5f4", "#2a78d6", "#104281"]
CATEGORICAL = {
    "BreederLab (8 hues)": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    "Okabe–Ito (colour-blind safe, 6)": ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"],
    "Grayscale (shapes carry identity)": ["#1a1a1a", "#7a7a7a", "#b5b5b5", "#4a4a4a", "#9a9a9a", "#d0d0d0"],
}
OTHER = "#a6a6a6"
MARKERS = ["o", "^", "s", "D", "v", "P", "X", "*"]
WIDTHS_MM = {"Auto (journal column by content)": 0.0, "Single column (85 mm)": 85.0, "1.5 column (120 mm)": 120.0, "Double column (175 mm)": 175.0,
             "Thesis page (160 mm)": 160.0}
FORMATS = {"PNG": "png", "TIFF (LZW)": "tiff", "PDF (vector)": "pdf", "SVG (vector)": "svg", "EPS (vector)": "eps"}
MIME = {"png": "image/png", "tiff": "image/tiff", "pdf": "application/pdf", "svg": "image/svg+xml",
        "eps": "application/postscript"}


@dataclass
class Style:
    width_mm: float = 175.0  # 0 = auto (see auto_width_mm)
    font: str = "Arial / Liberation Sans"
    font_pt: float = 8.0
    diverging: str = "Blue – red (positive red)"
    categorical: str = "BreederLab (8 hues)"
    titles: bool = True  # journals usually put the title in the caption: switch off

    @property
    def width_in(self) -> float:
        return self.width_mm / 25.4

    def div_cmap(self):
        return LinearSegmentedColormap.from_list("div", DIVERGING[self.diverging], N=256)

    def seq_cmap(self):
        return LinearSegmentedColormap.from_list("seq", SEQUENTIAL, N=256)

    def cats(self) -> list[str]:
        return CATEGORICAL[self.categorical]

    @property
    def grayscale(self) -> bool:
        return self.diverging == "Grayscale"


@dataclass
class FigureData:
    """Everything the catalogue can draw. Missing parts make the dependent figures unavailable,
    with the reason shown, never a figure drawn from substitute numbers."""

    traits: list[str]
    means: pd.DataFrame | None = None  # genotypes × traits (adjusted means)
    correlations: dict = field(default_factory=dict)  # name -> (R, P or None, n or None)
    pca: object | None = None  # PCAResult
    clusters: dict = field(default_factory=dict)  # name -> ClusterResult
    groups: pd.DataFrame | None = None  # genotype-indexed grouping columns
    dependent: str | None = None
    simulated: bool = False
    trait_labels: dict = field(default_factory=dict)
    source_note: str = ""

    def label(self, t: str) -> str:
        return self.trait_labels.get(t, t)


@dataclass(frozen=True)
class Option:
    key: str
    label: str
    kind: str  # "choice", "int", "float", "bool", "traits"
    choices: Callable | tuple | None = None  # tuple or f(data) -> list
    default: object = None
    help: str = ""


def auto_width_mm(key: str, data: "FigureData") -> float:
    """Journal column width that suits the content: small matrices in one column, large ones across
    the page."""
    t = len(data.traits)
    n = len(data.means) if data.means is not None else 0
    if key in ("corr_mixed", "corr_triangle", "corr_split", "pca_cos2", "cluster_distances"):
        return 85.0 if t <= 6 else 120.0 if t <= 10 else 175.0
    if key in ("corr_dependent", "pca_scree", "pca_circle"):
        return 85.0 if t <= 8 else 120.0
    if key in ("cluster_means", "pca_contrib"):
        return 85.0 if t <= 5 else 120.0 if t <= 9 else 175.0
    if key in ("pca_biplot", "pca_biplot_groups", "pca_biplot_clusters"):
        return 120.0 if n <= 60 else 175.0
    if key == "corr_pairs":
        return 120.0 if t <= 4 else 175.0
    return 175.0


@dataclass(frozen=True)
class FigureSpec:
    key: str
    family: str
    name: str
    description: str
    build: Callable
    needs: Callable  # f(data, opts) -> reason string or None
    options: tuple = ()
    aspect: float = 0.8


# ---------------------------------------------------------------- helpers
def _rc(style: Style) -> dict:
    s = style.font_pt
    # explicit family list (not the generic "sans-serif"), so the font is resolved the same way when the
    # figure is saved later, outside this rc context
    return {"font.family": FONTS.get(style.font, FONTS["Arial / Liberation Sans"]), "font.size": s, "axes.titlesize": s + 1,
            "axes.titleweight": "bold", "axes.labelsize": s, "xtick.labelsize": s - 0.5, "ytick.labelsize": s - 0.5,
            "legend.fontsize": s - 0.5, "legend.title_fontsize": s, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
            "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.color": TEXT, "ytick.color": TEXT,
            "axes.labelcolor": TEXT, "text.color": TEXT, "pdf.fonttype": 42, "ps.fonttype": 42,
            "svg.fonttype": "none", "text.parse_math": False, "axes.spines.top": False,
            "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 100,
            "axes.grid": False}  # grids are switched on per figure where they help reading


def _new(style: Style, aspect: float, height_in: float | None = None) -> Figure:
    w = style.width_in
    h = height_in if height_in is not None else w * aspect
    h = min(max(h, 45 / 25.4), 9.2)  # 45 mm minimum, 234 mm (journal page) maximum
    fig = Figure(figsize=(w, h), layout="constrained")
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    FigureCanvasAgg(fig)
    fig.get_layout_engine().set(w_pad=2 / 72, h_pad=2 / 72, wspace=0.02, hspace=0.02)
    return fig


def _finish(fig: Figure, data: FigureData, style: Style, title: str | None, caption: str | None = None):
    if style.titles and title:
        fig.suptitle(title, fontsize=style.font_pt + 1.5, fontweight="bold", x=0.01, ha="left")
    note = []
    if caption:
        note.append(caption)
    if data.simulated:
        note.append("SIMULATED EXAMPLE DATA")
    if note:
        import textwrap

        width = max(40, int(style.width_mm * 2.83 / (0.5 * (style.font_pt - 1))))
        txt = "\n".join(textwrap.wrap("   ".join(note), width))
        fig.supxlabel(txt, fontsize=style.font_pt - 1, color="#b3261e" if data.simulated else TEXT2,
                      x=0.01, ha="left", linespacing=1.2)
    return fig


def stars(p) -> str:
    if p is None or not np.isfinite(p):
        return ""
    return "***" if p <= 0.001 else "**" if p <= 0.01 else "*" if p <= 0.05 else ""


def _ink_on(rgb) -> str:
    r, g, b = to_rgb(rgb)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if lum < 0.5 else TEXT


def _corr(data: FigureData, which: str):
    R, P, n = data.correlations[which]
    R = R.loc[data.traits, data.traits] if set(data.traits) <= set(R.index) else R
    if P is not None:
        P = P.loc[R.index, R.columns]
    return R, P, n


def _corr_caption(which: str, P, n) -> str:
    base = {"phenotypic": "Phenotypic correlations (r_p)", "genotypic": "Genotypic correlations (r_g)",
            "environmental": "Environmental correlations (r_e)",
            "adjusted means": "Pearson correlations of genotype means"}.get(which, which)
    if P is not None:
        base += f"; * P ≤ 0.05, ** P ≤ 0.01, *** P ≤ 0.001" + (f" (n = {n})" if n else "")
    elif which == "genotypic":
        base += "; no exact significance test exists for r_g"
    return base


def _colorbar(fig, ax, cmap, vmin, vmax, label):
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    cb = fig.colorbar(ScalarMappable(Normalize(vmin, vmax), cmap), ax=ax, fraction=0.04, pad=0.02, aspect=25)
    cb.set_label(label)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(width=0.4, length=2)
    return cb


def _corr_choices(data):
    return [k for k in ("phenotypic", "genotypic", "environmental", "adjusted means") if k in data.correlations]


def _needs_corr(data, opts):
    if not data.correlations:
        return "Correlations need at least two traits and a covariance analysis."
    if opts.get("matrix") and opts["matrix"] not in data.correlations:
        return f"The {opts['matrix']} correlation matrix is not available."
    return None


def _corr_tables(R, P):
    out = {"r": R}
    if P is not None:
        out["p"] = P
    return out


# ================================================================ CORRELATION
def corr_mixed(data, style, opts):
    """corrplot 'mixed': circles above the diagonal (size and colour = r; blank if not significant),
    coefficients below."""
    R, P, n = _corr(data, opts["matrix"])
    k = len(R)
    alpha = float(opts.get("alpha", 0.05))
    blank = bool(opts.get("blank_ns", True)) and P is not None
    fig = _new(style, 0.86)
    ax = fig.add_subplot()
    cmap = style.div_cmap()
    for i in range(k):
        for j in range(k):
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, lw=0.4, ec="#d9d9d9"))
            if i == j:
                continue
            r = R.iat[i, j]
            if not np.isfinite(r):
                continue
            if j > i:
                if blank and P.iat[i, j] > alpha:
                    continue
                c = cmap((r + 1) / 2)
                ax.add_patch(Circle((j, i), 0.47 * np.sqrt(min(abs(r), 1.0)), fc=c, ec="none",
                                    hatch="////" if style.grayscale and r < 0 else None))
            else:
                col = cmap(0.08) if r < 0 else cmap(0.92)
                if abs(r) < 0.1:
                    col = TEXT2
                ax.text(j, i, f"{r:.2f}", ha="center", va="center", fontsize=style.font_pt - 1.8, color=col,
                        fontweight="bold" if (P is not None and P.iat[i, j] <= alpha) else "normal")
    ax.set_xlim(-.5, k - .5)
    ax.set_ylim(k - .5, -.5)
    ax.set_aspect("equal")
    ax.set_xticks(range(k), [data.label(t) for t in R.columns], rotation=45, ha="left")
    ax.xaxis.tick_top()
    ax.set_yticks(range(k), [data.label(t) for t in R.index])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    _colorbar(fig, ax, cmap, -1, 1, "r")
    cap = _corr_caption(opts["matrix"], P, n)
    if blank:
        cap += f". Upper: circles only where P ≤ {alpha:g}; lower: r (bold: P ≤ {alpha:g})"
    return _finish(fig, data, style, "Correlation matrix", cap), _corr_tables(R, P)


def corr_triangle(data, style, opts):
    """Lower-triangle heatmap with r and significance stars."""
    R, P, n = _corr(data, opts["matrix"])
    k = len(R)
    cmap = style.div_cmap()
    fig = _new(style, 0.9)
    ax = fig.add_subplot()
    for i in range(1, k):
        for j in range(i):
            r = R.iat[i, j]
            if not np.isfinite(r):
                continue
            c = cmap((np.clip(r, -1, 1) + 1) / 2)
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fc=c, ec="white", lw=1.0))
            lab = f"{r:.2f}" + ("\n" + stars(P.iat[i, j]) if P is not None and stars(P.iat[i, j]) else "")
            ax.text(j, i, lab, ha="center", va="center", fontsize=style.font_pt - 2, color=_ink_on(c),
                    linespacing=1.05)
    ax.set_xlim(-.5, k - 1.5)
    ax.set_ylim(k - .5, .5)
    ax.set_aspect("equal")
    ax.set_xticks(range(k - 1), [data.label(t) for t in R.columns[:-1]], rotation=45, ha="right")
    ax.set_yticks(range(1, k), [data.label(t) for t in R.index[1:]])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    _colorbar(fig, ax, cmap, -1, 1, "r")
    return _finish(fig, data, style, "Correlation heatmap", _corr_caption(opts["matrix"], P, n)), _corr_tables(R, P)


def corr_split(data, style, opts):
    """Genotypic correlations above the diagonal, phenotypic below (one matrix, two estimates)."""
    Rg, _, _ = _corr(data, "genotypic")
    Rp, Pp, n = _corr(data, "phenotypic")
    k = len(Rg)
    cmap = style.div_cmap()
    fig = _new(style, 0.9)
    ax = fig.add_subplot()
    for i in range(k):
        for j in range(k):
            if i == j:
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fc="white", ec="#d9d9d9", lw=0.5))
                ax.text(j, i, data.label(Rg.index[i]), ha="center", va="center", fontsize=style.font_pt - 1.5,
                        fontweight="bold", wrap=True)
                continue
            r = Rg.iat[i, j] if j > i else Rp.iat[i, j]
            if not np.isfinite(r):
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fc="#f5f5f5", ec="white", lw=1))
                ax.text(j, i, "–", ha="center", va="center", fontsize=style.font_pt - 2, color=TEXT2)
                continue
            c = cmap((np.clip(r, -1, 1) + 1) / 2)
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fc=c, ec="white", lw=1.0))
            lab = f"{r:.2f}" + (stars(Pp.iat[i, j]) if j < i and Pp is not None else "")
            if abs(r) > 1:
                lab += "†"
            ax.text(j, i, lab, ha="center", va="center", fontsize=style.font_pt - 2, color=_ink_on(c))
    ax.set_xlim(-.5, k - .5)
    ax.set_ylim(k - .5, -.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    _colorbar(fig, ax, cmap, -1, 1, "r")
    cap = "Upper triangle: genotypic (r_g); lower triangle: phenotypic (r_p)"
    if Pp is not None:
        cap += "; * P ≤ 0.05, ** P ≤ 0.01, *** P ≤ 0.001 for r_p"
    if (np.abs(Rg.to_numpy()) > 1).any():
        cap += "; † |r_g| > 1 (estimate outside the parameter space)"
    return _finish(fig, data, style, "Genotypic and phenotypic correlations", cap), \
        {"r_genotypic": Rg, "r_phenotypic": Rp, **({"p_phenotypic": Pp} if Pp is not None else {})}


def corr_dependent(data, style, opts):
    """Every trait's correlation with one dependent trait (lollipop)."""
    R, P, n = _corr(data, opts["matrix"])
    dep = opts.get("dependent") or data.dependent or R.columns[-1]
    alpha = float(opts.get("alpha", 0.05))
    d = pd.DataFrame({"trait": [t for t in R.index if t != dep]})
    d["r"] = [R.at[t, dep] for t in d.trait]
    d["p"] = [P.at[t, dep] if P is not None else np.nan for t in d.trait]
    d = d.sort_values("r").reset_index(drop=True)
    cmap = style.div_cmap()
    pos, neg = cmap(0.9), cmap(0.1)
    if style.diverging.startswith("Red"):
        pos, neg = cmap(0.9), cmap(0.1)
    fig = _new(style, 0.25 + 0.045 * len(d) * 85 / style.width_mm)
    ax = fig.add_subplot()
    ax.axvline(0, color=AXIS, lw=0.8)
    for i, row in d.iterrows():
        sig = P is None or row.p <= alpha
        c = (pos if row.r > 0 else neg) if sig else OTHER
        ax.plot([0, row.r], [i, i], color=c, lw=2.2, solid_capstyle="round")
        ax.plot(row.r, i, "o", color=c, ms=5)
        ax.text(row.r + (0.03 if row.r >= 0 else -0.03), i, f"{row.r:.2f}{stars(row.p) if P is not None else ''}",
                ha="left" if row.r >= 0 else "right", va="center", fontsize=style.font_pt - 1)
    ax.set_yticks(range(len(d)), [data.label(t) for t in d.trait])
    lo, hi = min(-0.25, d.r.min() - 0.25), max(0.25, d.r.max() + 0.3)
    ax.set_xlim(max(-1.35, lo), min(1.35, hi))
    ax.set_xlabel(f"Correlation with {data.label(dep)} (r)")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.tick_params(axis="y", length=0)
    if P is not None:
        ax.legend(handles=[Line2D([], [], color=pos, lw=2.2, label="Positive"),
                           Line2D([], [], color=neg, lw=2.2, label="Negative"),
                           Line2D([], [], color=OTHER, lw=2.2, label=f"Not significant (P > {alpha:g})")],
                  loc="lower right", fontsize=style.font_pt - 1)
    return _finish(fig, data, style, f"Association with {data.label(dep)}",
                   _corr_caption(opts["matrix"], P, n)), {"correlation_with_" + dep: d}


def corr_pairs(data, style, opts):
    """Scatter-plot matrix of genotype means: scatter below, distribution on the diagonal,
    r of the plotted means above."""
    traits = [t for t in (opts.get("traits") or data.traits[:6]) if t in data.means.columns][:8]
    M = data.means[traits].dropna()
    grp = _group_series(data, opts.get("colour_by"), M.index)
    k = len(traits)
    fig = _new(style, 1.0)
    gs = fig.add_gridspec(k, k, wspace=0.05, hspace=0.05)
    cmap = style.div_cmap()
    levels, colours = _levels_colours(grp, style, "distinct hues")
    rows = []
    for i, ti in enumerate(traits):
        for j, tj in enumerate(traits):
            ax = fig.add_subplot(gs[i, j])
            ax.tick_params(labelsize=style.font_pt - 2.5, length=1.5, width=0.4, pad=1)
            if i == j:
                for lv in levels:
                    x = M[ti][grp == lv] if grp is not None else M[ti]
                    if len(x) >= 8 and x.std() > 0:
                        kde = stats.gaussian_kde(x)
                        xs = np.linspace(M[ti].min(), M[ti].max(), 120)
                        ax.fill_between(xs, kde(xs), color=colours[lv], alpha=0.3, lw=0)
                        ax.plot(xs, kde(xs), color=colours[lv], lw=0.8)
                ax.set_yticks([])
            elif i > j:
                for lv in levels:
                    sel = (grp == lv) if grp is not None else slice(None)
                    ax.scatter(M[tj][sel], M[ti][sel], s=4, color=colours[lv], lw=0, alpha=0.8)
            else:
                r, p = stats.pearsonr(M[tj], M[ti])
                rows.append({"trait_1": ti, "trait_2": tj, "r": r, "p": p, "n": len(M)})
                ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc=cmap((r + 1) / 2), ec="none"))
                ax.text(.5, .5, f"{r:.2f}{stars(p)}", transform=ax.transAxes, ha="center", va="center",
                        fontsize=style.font_pt - 0.5, fontweight="bold", color=_ink_on(cmap((r + 1) / 2)))
                ax.set_xticks([])
                ax.set_yticks([])
            if i < k - 1 or i < j:
                ax.set_xticklabels([])
            if j > 0 or i <= j:
                ax.set_yticklabels([])
            if i == 0:
                ax.set_title(data.label(tj), fontsize=style.font_pt - 1, fontweight="bold")
            if j == k - 1:
                ax.yaxis.set_label_position("right")
                ax.set_ylabel(data.label(ti), fontsize=style.font_pt - 1, fontweight="bold", rotation=270,
                              labelpad=8)
            for s in ax.spines.values():
                s.set_linewidth(0.4)
    if grp is not None:
        fig.legend(handles=[Patch(color=colours[lv], label=str(lv)) for lv in levels], loc="outside right upper")
    cap = f"Genotype means (n = {len(M)}); upper panels: Pearson r of the plotted means"
    return _finish(fig, data, style, "Scatter-plot matrix", cap), {"pairs_r": pd.DataFrame(rows), "means": M}


# ================================================================ PCA
def _pc_label(res, i):
    return f"PC{i + 1} ({100 * res.proportion[i]:.2f}%)"


def pca_scree(data, style, opts):
    res = data.pca
    ev = res.eigenvalues
    k = len(ev)
    thr = 1.0 if res.scaled else ev.mean()
    cats = style.cats()
    fig = _new(style, 0.55)
    ax = fig.add_subplot()
    x = np.arange(k)
    strong = ev >= thr
    ax.bar(x, ev, width=0.65, color=[cats[0] if s else _lighten(cats[0], 0.6) for s in strong])
    if opts.get("line", True):
        ax.plot(x, ev, color=TEXT2, lw=0.9, marker="o", ms=2.5)
    for xi, v, pr in zip(x, ev, res.proportion):
        ax.text(xi, v + ev.max() * 0.02, f"{100 * pr:.1f}%", ha="center", va="bottom", fontsize=style.font_pt - 2)
    ax.axhline(thr, ls="--", color="#c0392b", lw=0.8)
    ax.text(k - 0.6, thr + ev.max() * 0.025, "Kaiser criterion (eigenvalue = 1)" if res.scaled
            else "average eigenvalue", ha="right", fontsize=style.font_pt - 1.5, color="#c0392b")
    ax.set_xticks(x, [f"PC{i + 1}" for i in x], rotation=0 if k <= 10 else 45)
    ax.set_ylabel("Eigenvalue")
    ax.set_ylim(0, ev.max() * 1.15)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    m = int(strong.sum())
    cap = f"First {m} component(s) above the line explain {100 * res.cumulative[m - 1]:.2f}% of the variation" if m else ""
    return _finish(fig, data, style, "Scree plot", cap), {"eigenvalues": res.summary()}


def _arrow_scale(S, L):
    return 0.85 * min(np.abs(S[:, 0]).max() / max(np.abs(L[:, 0]).max(), 1e-12),
                      np.abs(S[:, 1]).max() / max(np.abs(L[:, 1]).max(), 1e-12))


MAX_LABELS = 200


def _which_labels(data, scores, opts) -> list:
    mode = opts.get("label_mode", "most extreme")
    n = int(opts.get("label_n", 10))
    idx = list(scores.index)
    if mode == "none":
        return []
    if mode == "all" and len(idx) <= MAX_LABELS:
        return idx
    if mode == "all":  # thousands of names would print as a black patch: the most extreme ones instead
        mode, n = "most extreme", MAX_LABELS
    if mode.startswith("top") and data.means is not None:
        t = opts.get("label_trait") or data.dependent or data.traits[-1]
        if t in data.means:
            return list(data.means.loc[idx, t].sort_values(ascending=False).index[:n])
    d = np.hypot(scores.iloc[:, 0], scores.iloc[:, 1])
    return list(d.sort_values(ascending=False).index[:n])


def _place_labels(ax, xs, ys, labels, fs, color=TEXT, bold=False, box=False):
    """Simple collision-avoiding placement: try 8 positions around the point, keep the first that
    does not overlap an already placed label (in display coordinates)."""
    fig = ax.figure
    fig.draw_without_rendering()  # settle the layout before measuring text
    renderer = fig.canvas.get_renderer()
    placed = []
    offs = [(4, 4), (4, -4), (-4, 4), (-4, -4), (6, 0), (-6, 0), (0, 6), (0, -6), (10, 10), (-10, -10)]
    for x, y, lab in zip(xs, ys, labels):
        best = None
        for dx, dy in offs:
            t = ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=fs,
                            ha="left" if dx > 0 else "right" if dx < 0 else "center",
                            va="bottom" if dy > 0 else "top" if dy < 0 else "center", color=color,
                            fontweight="bold" if bold else "normal",
                            bbox=dict(boxstyle="round,pad=0.12", fc=(1, 1, 1, 0.75), ec="none") if box else None)
            bb = t.get_window_extent(renderer).expanded(1.05, 1.1)
            if not any(bb.overlaps(p) for p in placed):
                best = t
                placed.append(bb)
                break
            t.remove()
        if best is None:  # keep the label anyway, nudged
            t = ax.annotate(lab, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=fs, color=color,
                            fontweight="bold" if bold else "normal")
            placed.append(t.get_window_extent(renderer))


def _biplot_base(data, style, opts, ax, colour_of=None, marker_of=None):
    res = data.pca
    a, b = int(opts.get("pc_x", 1)) - 1, int(opts.get("pc_y", 2)) - 1
    S = res.scores.iloc[:, [a, b]]
    L = res.loadings.iloc[:, [a, b]].to_numpy()
    sc = _arrow_scale(S.to_numpy(), L)
    ax.axhline(0, color=AXIS, lw=0.5, zorder=0)
    ax.axvline(0, color=AXIS, lw=0.5, zorder=0)
    return res, a, b, S, L, sc


def _draw_arrows(ax, data, style, L, sc, traits, color="#262626"):
    for (x, y), t in zip(L * sc, traits):
        ax.annotate("", xy=(x, y), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=color, lw=0.7,
                                    shrinkA=0, shrinkB=0), zorder=4)
    _place_labels(ax, (L * sc)[:, 0] * 1.04, (L * sc)[:, 1] * 1.04, [data.label(t) for t in traits],
                  style.font_pt - 1, color=TEXT, bold=True, box=True)


def pca_biplot(data, style, opts):
    """Genotypes and trait vectors on two components."""
    fig = _new(style, 0.78)
    ax = fig.add_subplot()
    res, a, b, S, L, sc = _biplot_base(data, style, opts, ax)
    ax.scatter(S.iloc[:, 0], S.iloc[:, 1], s=14, color=style.cats()[0], ec="white", lw=0.4, zorder=3)
    if opts.get("arrows", True):
        _draw_arrows(ax, data, style, L, sc, res.traits)
    lab = _which_labels(data, S, opts)
    _place_labels(ax, S.loc[lab].iloc[:, 0], S.loc[lab].iloc[:, 1], lab, style.font_pt - 2, color=TEXT2)
    ax.set_xlabel(_pc_label(res, a))
    ax.set_ylabel(_pc_label(res, b))
    ax.set_aspect("equal", adjustable="datalim")
    cap = f"{len(S)} genotypes; arrows: trait loadings ×{sc:.2f}"
    return _finish(fig, data, style, "PCA biplot", cap), _biplot_tables(data, res, S, L)


def _biplot_tables(data, res, S, L):
    return {"scores": res.scores, "loadings": res.loadings, "eigenvalues": res.summary()}


def _shape_levels(gs):
    if gs is None:
        return [None]
    lv = sorted(pd.unique(gs), key=str)
    return [v for v in lv if not _is_check(v)] + [v for v in lv if _is_check(v)]


def _group_series(data, col, index):
    if not col or data.groups is None or col not in data.groups:
        return None
    g = data.groups[col].reindex(index)
    return g.fillna("(missing)").astype(str)


_CHECK_WORDS = {"check", "checks", "control", "control(s)", "controls"}


def _dose_parts(v):
    """'EMS 0.25%' -> ('EMS', 0.25); 'Gamma 300 Gy' -> ('Gamma', 300.0); else None."""
    import re

    m = re.match(r"^\s*([A-Za-z][\w\-]*)\s*([-+]?\d+(?:\.\d+)?)", str(v))
    return (m.group(1), float(m.group(2))) if m else None


def _is_check(v) -> bool:
    return str(v).strip().lower() in _CHECK_WORDS


def _levels_colours(grp, style, mode: str = "auto", offset: int = 0):
    """Colours for group levels. 'auto': if the levels form dose series ('EMS 0.25%', 'EMS 0.50%',
    'Gamma 300 Gy' ...), each series gets one hue shaded light → dark by dose; otherwise distinct
    hues in fixed order. Checks/controls are near-black and listed last."""
    cats = style.cats()
    if offset:
        cats = cats[offset:] + cats[:offset]
    if grp is None:
        return [None], {None: cats[0]}
    raw = [lv for lv in pd.unique(grp)]
    checks = [lv for lv in raw if _is_check(lv)]
    rest = [lv for lv in raw if not _is_check(lv)]
    parts = {lv: _dose_parts(lv) for lv in rest}
    series = sorted(dict.fromkeys(p[0] for p in parts.values() if p), key=str.lower)  # stable, file-order free
    dose_mode = mode in ("auto", "shade dose series") and rest and all(parts.values()) and \
        len(series) < len(rest) and len(series) <= len(cats)
    col = {}
    if dose_mode:
        levels = sorted(rest, key=lambda v: (series.index(parts[v][0]), parts[v][1]))
        for si, sname in enumerate(series):
            members = [v for v in levels if parts[v][0] == sname]
            base = cats[si]
            m = len(members)
            for j, v in enumerate(members):  # light (low dose) -> dark (high dose)
                f = 0.55 - 0.55 * j / max(m - 1, 1) if m > 1 else 0.0
                col[v] = _darken(base, 0.35 * j / max(m - 1, 1)) if f == 0 and m > 1 else _lighten(base, f)
    else:
        try:  # natural order for numeric-looking levels
            levels = sorted(rest, key=lambda v: (float(str(v).split()[0].rstrip("%")), str(v)))
        except ValueError:
            levels = sorted(rest, key=str)
        for i, lv in enumerate(levels):
            col[lv] = cats[i] if i < len(cats) else OTHER
    for c in checks:
        col[c] = "#1f1f1f"
    return levels + checks, col


MIN_ELLIPSE_N = 5


def _title_handle(text):
    return Line2D([], [], ls="", marker="", label=str(text))


def _legend(ax, handles, style, **kw):
    leg = ax.legend(handles=handles, loc=kw.pop("loc", "center left"), bbox_to_anchor=kw.pop("bbox", (1.01, 0.5)),
                    fontsize=style.font_pt - 1, handletextpad=0.4, **kw)
    for h, t in zip(leg.legend_handles, leg.get_texts()):
        if h is not None and getattr(h, "get_marker", lambda: "o")() in ("", "None", None) and \
                not isinstance(h, Patch) and h.get_linestyle() in ("", "None"):
            t.set_fontweight("bold")
            t.set_x(-12)
    return leg


def _ellipse(ax, x, y, color, level=0.95, ls="-"):
    """Normal-theory confidence ellipse as in ggplot2 stat_ellipse(type = "norm"):
    radius √(2 F(level; 2, n − 1)). Not drawn for fewer than 5 genotypes (it would only show noise)."""
    if len(x) < MIN_ELLIPSE_N:
        return
    C = np.cov(x, y)
    vals, vecs = np.linalg.eigh(C)
    if np.any(vals <= 0):
        return
    rad = np.sqrt(2 * stats.f.ppf(level, 2, len(x) - 1))
    ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    ax.add_patch(Ellipse((np.mean(x), np.mean(y)), 2 * rad * np.sqrt(vals[1]), 2 * rad * np.sqrt(vals[0]),
                         angle=ang, fill=False, ec=color, lw=0.8, ls=ls, zorder=2))


def pca_biplot_groups(data, style, opts):
    """Genotypes coloured (and optionally shaped) by a grouping column, with 95% ellipses."""
    fig = _new(style, 0.74)
    ax = fig.add_subplot()
    res, a, b, S, L, sc = _biplot_base(data, style, opts, ax)
    gc = _group_series(data, opts.get("colour_by"), S.index)
    gs = _group_series(data, opts.get("shape_by"), S.index)
    levels, colours = _levels_colours(gc, style, opts.get("colour_mode", "auto"))
    slevels = _shape_levels(gs)
    shapes = {lv: MARKERS[i % len(MARKERS)] for i, lv in enumerate(slevels)}
    ell_by = opts.get("ellipse_by", "colour groups")
    for lv in levels:
        for sv in slevels:
            sel = np.ones(len(S), bool)
            if gc is not None:
                sel &= (gc == lv).to_numpy()
            if gs is not None:
                sel &= (gs == sv).to_numpy()
            if sel.any():
                ax.scatter(S.iloc[sel, 0], S.iloc[sel, 1], s=18, marker=shapes[sv], color=colours[lv], ec="white",
                           lw=0.4, zorder=3)
    if ell_by == "colour groups" and gc is not None:
        for lv in levels:
            sel = (gc == lv).to_numpy()
            if not _is_check(lv):
                _ellipse(ax, S.iloc[sel, 0], S.iloc[sel, 1], colours[lv])
    elif ell_by == "shape groups" and gs is not None:
        for i, sv in enumerate(slevels):
            sel = (gs == sv).to_numpy()
            if not _is_check(sv):
                _ellipse(ax, S.iloc[sel, 0], S.iloc[sel, 1], "#4d4d4d", ls=["-", "--", ":", "-."][i % 4])
    if opts.get("arrows", True):
        _draw_arrows(ax, data, style, L, sc, res.traits)
    lab = _which_labels(data, S, opts)
    _place_labels(ax, S.loc[lab].iloc[:, 0], S.loc[lab].iloc[:, 1], lab, style.font_pt - 2, color=TEXT2)
    handles = []
    if gc is not None:
        handles += [_title_handle(opts.get("colour_by"))] + [
            Line2D([], [], ls="", marker="o", ms=5, color=colours[lv], mec="white", label=str(lv)) for lv in levels]
    if gs is not None:
        handles += [_title_handle(opts.get("shape_by"))] + [
            Line2D([], [], ls="", marker=shapes[sv], ms=5, color="#6b6b6b", mec="white", label=str(sv))
            for sv in slevels]
    if handles:
        _legend(ax, handles, style)
    ax.set_xlabel(_pc_label(res, a))
    ax.set_ylabel(_pc_label(res, b))
    cap = (f"Ellipses: 95% normal-theory region per group (groups of ≥ {MIN_ELLIPSE_N}; not for checks)"
           if ell_by != "none" else "")
    t = _biplot_tables(data, res, S, L)
    if gc is not None:
        t["groups"] = pd.DataFrame({"colour": gc, **({"shape": gs} if gs is not None else {})})
    return _finish(fig, data, style, "PCA biplot by group", cap), t


def pca_biplot_clusters(data, style, opts):
    """Genotypes coloured by cluster, convex hulls and labelled centroids."""
    fig = _new(style, 0.74)
    ax = fig.add_subplot()
    res, a, b, S, L, sc = _biplot_base(data, style, opts, ax)
    cl = data.clusters[opts.get("cluster_method", "Ward")].membership.reindex(S.index)
    cats = style.cats()
    ks = sorted(cl.dropna().unique())
    gs = _group_series(data, opts.get("shape_by"), S.index)
    slevels = _shape_levels(gs)
    shapes = {lv: MARKERS[i % len(MARKERS)] for i, lv in enumerate(slevels)}
    for i, c in enumerate(ks):
        col = cats[i] if i < len(cats) else OTHER
        sel = (cl == c).to_numpy()
        P = S.iloc[sel].to_numpy()
        if opts.get("hulls", True):
            if len(P) >= 3:
                try:
                    h = ConvexHull(P)
                    ax.add_patch(Polygon(P[h.vertices], closed=True, fc=col, alpha=0.12, ec=col, lw=0.7, zorder=1))
                except Exception:
                    pass
            elif len(P) == 2:
                ax.plot(P[:, 0], P[:, 1], color=col, lw=0.7, alpha=0.6)
        for sv in slevels:
            s2 = sel & ((gs == sv).to_numpy() if gs is not None else True)
            ax.scatter(S.iloc[s2, 0], S.iloc[s2, 1], s=16, marker=shapes[sv], color=col, ec="white", lw=0.4,
                       zorder=3)
        cx, cy = P.mean(0)
        ax.text(cx, cy, _roman(c) if opts.get("roman", True) else str(c), ha="center", va="center",
                fontsize=style.font_pt - 1, fontweight="bold", color="white", zorder=5,
                bbox=dict(boxstyle="round,pad=0.25", fc=col, ec="none"))
    if opts.get("arrows", True):
        _draw_arrows(ax, data, style, L, sc, res.traits)
    handles = [Patch(fc=cats[i] if i < len(cats) else OTHER,
                     label=f"Cluster {_roman(c) if opts.get('roman', True) else c} (n = {(cl == c).sum()})")
               for i, c in enumerate(ks)]
    if gs is not None:
        handles += [_title_handle(opts.get("shape_by"))] + [
            Line2D([], [], ls="", marker=shapes[sv], ms=5, color="#6b6b6b", mec="white", label=str(sv))
            for sv in slevels]
    _legend(ax, handles, style)
    ax.set_xlabel(_pc_label(res, a))
    ax.set_ylabel(_pc_label(res, b))
    method = opts.get("cluster_method", "Ward")
    t = _biplot_tables(data, res, S, L)
    t["clusters"] = cl.rename("cluster").to_frame()
    return _finish(fig, data, style, f"PCA biplot with {method} clusters",
                   f"Clusters: {method} ({data.clusters[method].distance})"), t


def pca_circle(data, style, opts):
    """Correlation circle: traits coloured by their contribution to the two components."""
    res = data.pca
    a, b = int(opts.get("pc_x", 1)) - 1, int(opts.get("pc_y", 2)) - 1
    C = _pca.trait_pc_correlations(data.means, res).iloc[:, [a, b]]
    contrib = _pca.trait_contributions(res).iloc[:, [a, b]]
    w = (contrib.iloc[:, 0] * res.eigenvalues[a] + contrib.iloc[:, 1] * res.eigenvalues[b]) / \
        (res.eigenvalues[a] + res.eigenvalues[b])
    fig = _new(style, 0.82)
    ax = fig.add_subplot()
    ax.add_patch(Circle((0, 0), 1, fill=False, ec=AXIS, lw=0.7))
    ax.axhline(0, color=AXIS, lw=0.5, ls="--")
    ax.axvline(0, color=AXIS, lw=0.5, ls="--")
    cmap = style.seq_cmap()
    lo, hi = w.min(), w.max()
    norm = (w - lo) / (hi - lo) if hi > lo else w * 0 + 1
    for t in C.index:
        x, y = C.loc[t]
        col = cmap(0.35 + 0.65 * norm[t])
        ax.annotate("", xy=(x, y), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18",
                                                                  color=col, lw=0.9, shrinkA=0, shrinkB=0))
    _place_labels(ax, C.iloc[:, 0] * 1.05, C.iloc[:, 1] * 1.05, [data.label(t) for t in C.index],
                  style.font_pt - 1, color=TEXT, bold=True)
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.set_xlabel(_pc_label(res, a))
    ax.set_ylabel(_pc_label(res, b))
    from matplotlib.colors import LinearSegmentedColormap as _L
    _colorbar(fig, ax, _L.from_list("c", [cmap(0.35), cmap(1.0)]), lo, hi, "Contribution (%)")
    tab = C.copy()
    tab.columns = [f"r with {c}" for c in C.columns]
    tab["contribution (%)"] = w
    return _finish(fig, data, style, "PCA correlation circle",
                   "Arrow = correlation of the trait with each component"), {"trait_pc_correlations": tab}


def pca_contrib(data, style, opts):
    res = data.pca
    contrib = _pca.trait_contributions(res)
    n_pc = min(int(opts.get("n_pcs", 2)), contrib.shape[1])
    fig = _new(style, 0.38 * n_pc + 0.1)
    axs = fig.subplots(n_pc, 1, squeeze=False)[:, 0]
    exp = 100 / len(res.traits)
    cats = style.cats()
    for i, ax in enumerate(axs):
        c = contrib.iloc[:, i].sort_values(ascending=False)
        ax.bar(range(len(c)), c, width=0.7, color=[cats[0] if v > exp else _lighten(cats[0], 0.6) for v in c])
        ax.axhline(exp, ls="--", color="#c0392b", lw=0.8)
        ax.set_xticks(range(len(c)), [data.label(t) for t in c.index], rotation=45, ha="right")
        ax.set_ylabel("Contribution (%)")
        ax.set_title(f"Contribution of traits to {_pc_label(res, i)}", loc="left", fontsize=style.font_pt)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    return _finish(fig, data, style, None, f"Dashed line = equal contribution (100/{len(res.traits)} = {exp:.1f}%)"), \
        {"contributions": contrib}


def pca_cos2(data, style, opts):
    res = data.pca
    k = min(int(opts.get("n_pcs", 5)), len(res.eigenvalues))
    Q = _pca.trait_cos2(data.means, res).iloc[:, :k]
    cmap = style.seq_cmap()
    fig = _new(style, 0.2 + 0.055 * len(Q) * 85 / style.width_mm * (1 + 0.4 * (style.width_mm > 100)))
    ax = fig.add_subplot()
    for i, t in enumerate(Q.index):
        for j in range(k):
            v = Q.iat[i, j]
            c = cmap(v)
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fc=c, ec="white", lw=1))
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=style.font_pt - 1.5, color=_ink_on(c))
    ax.set_xlim(-.5, k - .5)
    ax.set_ylim(len(Q) - .5, -.5)
    ax.set_xticks(range(k), Q.columns)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(Q)), [data.label(t) for t in Q.index])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    _colorbar(fig, ax, cmap, 0, 1, "cos²")
    return _finish(fig, data, style, "Quality of representation (cos²) of traits",
                   "cos² = squared correlation between trait and component; rows sum to 1 over all components"), \
        {"cos2": _pca.trait_cos2(data.means, res)}


# ================================================================ CLUSTERS
def _roman(n) -> str:
    try:
        n = int(n)
    except (TypeError, ValueError):
        return str(n)
    vals = [(10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    out = ""
    for v, s in vals:
        while n >= v:
            out += s
            n -= v
    return out


def _needs_linkage(data, opts):
    m = opts.get("cluster_method", "Ward")
    if m not in data.clusters:
        return f"{m} clustering is not available."
    if data.clusters[m].linkage_matrix is None:
        return f"{m} clustering is not hierarchical: no dendrogram (choose Ward)."
    return None


def _cluster_colours(cr, style):
    cats = style.cats()
    ks = sorted(cr.membership.unique())
    return {c: (cats[i] if i < len(cats) else OTHER) for i, c in enumerate(ks)}


def _link_colours(link, labels_cluster: np.ndarray, colours: dict):
    n = len(labels_cluster)
    members = {i: {labels_cluster[i]} for i in range(n)}
    out = {}
    for i, (a, b, _, _) in enumerate(link):
        s = members[int(a)] | members[int(b)]
        members[n + i] = s
        out[n + i] = colours[next(iter(s))] if len(s) == 1 else "#4d4d4d"
    return out


def dendro_rect(data, style, opts):
    cr = data.clusters[opts.get("cluster_method", "Ward")]
    link = cr.linkage_matrix
    names = list(cr.membership.index)
    lab = cr.membership.to_numpy()
    colours = _cluster_colours(cr, style)
    lc = _link_colours(link, lab, colours)
    n = len(names)
    horizontal = n > 40
    fig = _new(style, 0.6, height_in=max(3.0, 0.075 * n + 1.0) if horizontal else None)
    ax = fig.add_subplot()
    avail_pt = (fig.get_figheight() * 0.86 if horizontal else fig.get_figwidth() * 0.8) * 72
    fs = max(2.0, min(style.font_pt - 1.5, 0.78 * avail_pt / max(n, 1)))
    d = dendrogram(link, labels=names, orientation="right" if horizontal else "top", ax=ax,
                   link_color_func=lambda k: lc.get(k, "#4d4d4d"), leaf_font_size=fs)
    for t in (ax.get_yticklabels() if horizontal else ax.get_xticklabels()):
        c = cr.membership[t.get_text()]
        t.set_color(colours[c])
    if horizontal:
        ax.set_xlabel("Height (Ward)")
        ax.spines["left"].set_visible(False)
    else:
        ax.set_ylabel("Height (Ward)")
        ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y" if horizontal else "x", length=0)
    ax.legend(handles=[Patch(color=colours[c], label=f"Cluster {_roman(c)} (n = {(lab == c).sum()})")
                       for c in sorted(colours)], loc="best", fontsize=style.font_pt - 1)
    order = pd.DataFrame({"genotype": d["ivl"], "cluster": [cr.membership[g] for g in d["ivl"]]})
    return _finish(fig, data, style, f"{cr.method} dendrogram (k = {len(colours)})", f"Distance: {cr.distance}"), \
        {"leaf_order": order}


def dendro_circular(data, style, opts):
    cr = data.clusters[opts.get("cluster_method", "Ward")]
    link = cr.linkage_matrix
    names = list(cr.membership.index)
    lab = cr.membership.to_numpy()
    colours = _cluster_colours(cr, style)
    lc = _link_colours(link, lab, colours)
    d = dendrogram(link, labels=names, no_plot=True, link_color_func=lambda k: lc.get(k, "#4d4d4d"))
    n = len(names)
    fig = _new(style, 1.0)
    ax = fig.add_subplot(projection="polar")
    hmax = max(np.max(d["dcoord"]), 1e-12)
    span = 2 * np.pi * (1 - 1 / (n + 2))

    def th(x):
        return (x - 5) / (10 * n) * span

    def rr(h):
        return 1 - h / hmax

    for xs, ys, col in zip(d["icoord"], d["dcoord"], d["color_list"]):
        xs, ys = np.asarray(xs), np.asarray(ys)
        ax.plot([th(xs[0])] * 2, [rr(ys[0]), rr(ys[1])], color=col, lw=0.7)
        ax.plot([th(xs[3])] * 2, [rr(ys[3]), rr(ys[2])], color=col, lw=0.7)
        arc = np.linspace(th(xs[1]), th(xs[2]), 30)
        ax.plot(arc, [rr(ys[1])] * 30, color=col, lw=0.7)
    fs = max(2.5, min(style.font_pt - 2, 700 / max(n, 1) * style.width_mm / 175))
    for i, g in enumerate(d["ivl"]):
        a = th(10 * i + 5)
        deg = np.degrees(a)
        flip = 90 < deg % 360 < 270
        ax.text(a, 1.03, g, rotation=deg + (180 if flip else 0), rotation_mode="anchor",
                ha="right" if flip else "left", va="center", fontsize=fs, color=colours[cr.membership[g]])
    ax.set_ylim(0, 1.32)
    ax.set_axis_off()
    ax.legend(handles=[Patch(color=colours[c], label=f"Cluster {_roman(c)} (n = {(lab == c).sum()})")
                       for c in sorted(colours)], loc="upper left", bbox_to_anchor=(-0.08, 1.08),
              fontsize=style.font_pt - 1.5)
    order = pd.DataFrame({"genotype": d["ivl"], "cluster": [cr.membership[g] for g in d["ivl"]]})
    return _finish(fig, data, style, f"Circular {cr.method} dendrogram ({n} genotypes, k = {len(colours)})",
                   f"Distance: {cr.distance}"), {"leaf_order": order}


def cluster_heatmap(data, style, opts):
    """Genotypes × traits z-scores, rows grouped by cluster, traits ordered by Ward clustering."""
    cr = data.clusters[opts.get("cluster_method", "Ward")]
    M = data.means.loc[cr.membership.index, data.traits]
    Z = (M - M.mean()) / M.std(ddof=1)
    cap = float(opts.get("cap", 3.0))
    Zc = Z.clip(-cap, cap)
    # rows: by cluster, within cluster by Ward order of that cluster's rows
    rows = []
    for c in sorted(cr.membership.unique()):
        idx = list(cr.membership.index[cr.membership == c])
        if len(idx) > 2:
            idx = [idx[i] for i in leaves_list(_ward_tree(Z.loc[idx].to_numpy()))]
        rows += idx
    col_link = linkage(Z.to_numpy().T, "ward") if Z.shape[1] > 2 else None
    cols = [Z.columns[i] for i in leaves_list(col_link)] if col_link is not None else list(Z.columns)
    Zo = Zc.loc[rows, cols]
    n = len(rows)
    show_names = n <= int(opts.get("max_row_labels", 160))
    h = min(9.2, max(3.2, 0.055 * n + 1.6))
    fig = _new(style, 0.6, height_in=h)
    gc = _group_series(data, opts.get("colour_by"), pd.Index(rows))
    n_ann = 1 + (gc is not None)
    gs = fig.add_gridspec(2, 1 + n_ann, height_ratios=[0.08 if col_link is not None else 0.001, 1],
                          width_ratios=[0.035] * n_ann + [1], wspace=0.01, hspace=0.005)
    ax = fig.add_subplot(gs[1, n_ann])
    cmap = style.div_cmap()
    im = ax.imshow(Zo.to_numpy(), aspect="auto", cmap=cmap, vmin=-cap, vmax=cap, interpolation="nearest")
    # gaps between clusters
    sizes = [int((cr.membership == c).sum()) for c in sorted(cr.membership.unique())]
    for y in np.cumsum(sizes)[:-1]:
        ax.axhline(y - 0.5, color="white", lw=2.0)
    ax.set_xticks(range(len(cols)), [data.label(t) for t in cols], rotation=90)
    if show_names:
        ax.set_yticks(range(n), rows, fontsize=max(2.2, min(style.font_pt - 2, 72 * h * 0.8 / n)))
        ax.yaxis.tick_right()
    else:
        ax.set_yticks([])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    colours = _cluster_colours(cr, style)
    a0 = fig.add_subplot(gs[1, 0])
    a0.imshow(np.array([[to_rgb(colours[cr.membership[g]])] for g in rows]), aspect="auto", interpolation="nearest")
    a0.set_ylim(ax.get_ylim())
    a0.set_xticks([0], ["Cluster"], rotation=90)
    a0.set_yticks([])
    for s in a0.spines.values():
        s.set_visible(False)
    a0.tick_params(length=0)
    handles = [_title_handle("Cluster")] + [Patch(color=colours[c], label=_roman(c)) for c in sorted(colours)]
    if gc is not None:
        # annotation hues start after the cluster hues, so the two strips never share a colour
        levels, gcol = _levels_colours(gc, style, opts.get("colour_mode", "auto"), offset=len(colours))
        a1 = fig.add_subplot(gs[1, 1])
        a1.imshow(np.array([[to_rgb(gcol[gc[g]])] for g in rows]), aspect="auto", interpolation="nearest")
        a1.set_ylim(ax.get_ylim())
        a1.set_xticks([0], [opts.get("colour_by")], rotation=90)
        a1.set_yticks([])
        a1.tick_params(length=0)
        for s in a1.spines.values():
            s.set_visible(False)
        handles += [_title_handle(opts.get("colour_by"))] + [Patch(color=gcol[lv], label=str(lv)) for lv in levels]
    if col_link is not None:
        ad = fig.add_subplot(gs[0, n_ann])
        dendrogram(col_link, ax=ad, no_labels=True, color_threshold=0, above_threshold_color="#4d4d4d")
        ad.set_axis_off()
    cb = fig.colorbar(im, ax=ax, location="bottom", fraction=0.025, pad=0.06 if show_names else 0.03, aspect=40,
                      shrink=0.6)
    cb.set_label(f"z-score (capped at ±{cap:g})")
    cb.outline.set_linewidth(0.4)
    leg = fig.legend(handles=handles, loc="outside right center", fontsize=style.font_pt - 1.5)
    for h, t in zip(leg.legend_handles, leg.get_texts()):
        if isinstance(h, Line2D):
            t.set_fontweight("bold")
    return _finish(fig, data, style, "Standardised genotype means (z-scores)",
                   f"Rows grouped by {cr.method} cluster; columns ordered by Ward clustering of traits"), \
        {"z_scores": Z.loc[rows, cols], "row_order": pd.DataFrame({"genotype": rows,
                                                                    "cluster": [cr.membership[g] for g in rows]})}


def cluster_means(data, style, opts):
    cr = data.clusters[opts.get("cluster_method", "Ward")]
    cm = cr.cluster_means[data.traits]
    z = (cm - cm.mean()) / cm.std(ddof=1).replace(0, np.nan)
    cmap = style.div_cmap()
    k, t = cm.shape
    fig = _new(style, 0.12 + 0.07 * k * 175 / style.width_mm * 0.6 + 0.12)
    ax = fig.add_subplot()
    for i in range(k):
        for j in range(t):
            zz = z.iat[i, j]
            c = cmap((np.clip(zz if np.isfinite(zz) else 0, -2, 2) + 2) / 4)
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fc=c, ec="white", lw=1))
            m = cm.iat[i, j]
            ax.text(j, i, f"{m:.0f}" if abs(m) >= 100 else f"{m:.1f}" if abs(m) >= 10 else f"{m:.2f}",
                    ha="center", va="center", fontsize=style.font_pt - 2, color=_ink_on(c))
    ax.set_xlim(-.5, t - .5)
    ax.set_ylim(k - .5, -.5)
    ax.set_xticks(range(t), [data.label(x) for x in cm.columns], rotation=45, ha="right")
    sizes = cr.sizes.reindex(cm.index)
    ax.set_yticks(range(k), [f"{_roman(ix.split()[-1])} (n = {s})" for ix, s in zip(cm.index, sizes)])
    ax.set_ylabel("Cluster")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    _colorbar(fig, ax, cmap, -2, 2, "z-score")
    return _finish(fig, data, style, "Cluster means",
                   "Cell value = cluster mean; colour = standardised deviation from the mean of the clusters"), \
        {"cluster_means": cm, "z": z}


def cluster_distances(data, style, opts):
    cr = data.clusters[opts.get("cluster_method", "Tocher")]
    A = cr.intra_inter
    show_d = opts.get("scale", "D (√D²)") == "D (√D²)" and cr.distance == "D²"
    V = np.sqrt(A) if show_d else A
    k = len(V)
    cmap = style.seq_cmap()
    vmax = np.nanmax(V.to_numpy())
    fig = _new(style, 0.2 + 0.07 * k * 175 / style.width_mm * 0.7)
    ax = fig.add_subplot()
    for i in range(k):
        for j in range(k):
            if j < i:
                continue
            v = V.iat[i, j]
            c = cmap(v / vmax if vmax > 0 else 0)
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fc=c, ec="white" if i != j else TEXT,
                                   lw=1 if i != j else 1.2))
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=style.font_pt - 1.5, color=_ink_on(c),
                    fontweight="bold" if i == j else "normal")
    names = [_roman(x.split()[-1]) for x in V.index]
    ax.set_xlim(-.5, k - .5)
    ax.set_ylim(k - .5, -.5)
    ax.set_xticks(range(k), names)
    ax.xaxis.tick_top()
    ax.set_yticks(range(k), names)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    label = ("D = √D²" if show_d else cr.distance)
    _colorbar(fig, ax, cmap, 0, vmax, label)
    return _finish(fig, data, style, f"Average intra- and inter-cluster distances ({cr.method})",
                   f"Diagonal (outlined) = intra-cluster; off-diagonal = inter-cluster; {label}"), \
        {"distances": V}


# ================================================================ GROUPS
def trait_by_group(data, style, opts):
    traits = [t for t in (opts.get("traits") or data.traits[:4]) if t in data.means.columns][:6]
    M = data.means[traits]
    gc = _group_series(data, opts.get("colour_by"), M.index)
    gs = _group_series(data, opts.get("shape_by"), M.index)
    levels, gcolours = _levels_colours(gc, style, opts.get("colour_mode", "auto"))
    slevels = _shape_levels(gs)
    scol = {sv: ("#1f1f1f" if _is_check(sv) else style.cats()[i % len(style.cats())]) for i, sv in enumerate(slevels)}
    ncol = 2 if len(traits) > 1 else 1
    nrow = int(np.ceil(len(traits) / ncol))
    fig = _new(style, 0.38 * nrow * (2 / ncol) + 0.12)
    axs = fig.subplots(nrow, ncol, squeeze=False).ravel()
    rng = np.random.default_rng(4)
    w = 0.75 / len(slevels)
    for ax, t in zip(axs, traits):
        for i, lv in enumerate(levels):
            for s, sv in enumerate(slevels):
                sel = (gc == lv) & ((gs == sv) if gs is not None else True)
                y = M.loc[sel[sel].index, t].dropna()
                if y.empty:
                    continue
                x = i + (s - (len(slevels) - 1) / 2) * w
                c = scol[sv] if gs is not None else gcolours[lv]
                ax.boxplot([y], positions=[x], widths=w * 0.85, patch_artist=True, showfliers=False,
                           boxprops=dict(fc=_lighten(c, 0.65), ec=c, lw=0.6),
                           medianprops=dict(color=c, lw=1.0), whiskerprops=dict(color=c, lw=0.6),
                           capprops=dict(color=c, lw=0.6))
                ax.scatter(x + rng.uniform(-w * 0.25, w * 0.25, len(y)), y, s=4, color=c, lw=0, alpha=0.8,
                           zorder=3)
        ax.set_xticks(range(len(levels)), [str(lv) for lv in levels], rotation=30, ha="right")
        ax.set_title(data.label(t), fontsize=style.font_pt, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    for ax in axs[len(traits):]:
        ax.set_visible(False)
    if gs is not None:
        fig.legend(handles=[Patch(fc=_lighten(scol[sv], 0.65), ec=scol[sv], label=str(sv)) for sv in slevels],
                   loc="outside right upper")
    tab = M.copy()
    tab["group"] = gc
    if gs is not None:
        tab["subgroup"] = gs
    return _finish(fig, data, style, f"Traits by {opts.get('colour_by')}", "Box: median and quartiles; points: genotype means"), \
        {"means_by_group": tab}


def _darken(c, f):
    r, g, b = to_rgb(c)
    return (r * (1 - f), g * (1 - f), b * (1 - f))


def _lighten(c, f):
    r, g, b = to_rgb(c)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


# ================================================================ catalogue
def _traits(d):
    return list(d.traits)


def _group_cols(d):
    return list(d.groups.columns) if d.groups is not None else []


def _cluster_methods(d):
    return list(d.clusters)


def _need_split(d, o):
    if "genotypic" not in d.correlations or "phenotypic" not in d.correlations:
        return "Needs both genotypic and phenotypic correlations (a covariance analysis of the trial)."
    return None


def _need_pca(d, o):
    return None if d.pca is not None else "PCA is not available (needs at least 3 genotypes and 2 traits)."


def _need_means(d, o):
    return None if d.means is not None and len(d.means) >= 3 else "Genotype means are not available."


def _need_group(d, o):
    if d.groups is None or d.groups.empty:
        return "Choose a grouping column (a column with one value per genotype, e.g. treatment or parent)."
    if not o.get("colour_by"):
        return "Choose a grouping column."
    return None


MAX_TREE_NAMES = 400


def _need_few_genotypes(d, o):
    n = len(d.means) if d.means is not None else 0
    if n > MAX_TREE_NAMES:
        return (f"{n} genotype names cannot be read on one printed page (limit {MAX_TREE_NAMES}). Use the clustered "
                "heatmap or the biplot by cluster; the Multivariate page shows the upper part of the tree.")
    return None


def _need_few_clusters(d, o):
    m = o.get("cluster_method", "Tocher")
    k = len(d.clusters[m].sizes) if m in d.clusters else 0
    return f"{m} gave {k} clusters: too many for a readable figure (limit 40). Choose Ward." if k > 40 else None


def _need_cluster(d, o):
    m = o.get("cluster_method", "Ward")
    return None if m in d.clusters else f"{m} clustering is not available."


def _all(*fs):
    def f(d, o):
        for g in fs:
            r = g(d, o)
            if r:
                return r
        return None
    return f


_M = Option("matrix", "Correlation matrix", "choice", _corr_choices, None)
_A = Option("alpha", "Significance level", "choice", (0.05, 0.01), 0.05)
_LBL = (Option("label_mode", "Label genotypes", "choice", ("most extreme", "top by trait", "none", "all"),
               "most extreme"),
        Option("label_n", "Number of labels", "int", (0, 60), 10),
        Option("label_trait", "Trait for 'top by trait'", "choice", _traits, None))
_PCS = (Option("pc_x", "Horizontal axis (PC)", "int", (1, 6), 1), Option("pc_y", "Vertical axis (PC)", "int", (1, 6), 2))
_CL = Option("cluster_method", "Clustering", "choice", _cluster_methods, "Ward")
_CM = Option("colour_mode", "Group colours", "choice", ("auto", "shade dose series", "distinct hues"), "auto",
             "auto: levels like 'EMS 0.25%', 'EMS 0.50%', 'Gamma 300 Gy' get one hue per mutagen, light → dark by dose")

CATALOGUE: list[FigureSpec] = [
    FigureSpec("corr_mixed", "Correlation", "Circles and coefficients (corrplot style)",
               "Circles above the diagonal, sized and coloured by r and left blank when not significant; "
               "coefficients below.", corr_mixed, _needs_corr,
               (_M, _A, Option("blank_ns", "Blank non-significant circles", "bool", None, True)), 0.86),
    FigureSpec("corr_triangle", "Correlation", "Lower-triangle heatmap with stars",
               "Coloured tiles with r and significance stars.", corr_triangle, _needs_corr, (_M,), 0.9),
    FigureSpec("corr_split", "Correlation", "Genotypic above, phenotypic below",
               "One matrix with both estimates: r_g in the upper triangle, r_p in the lower.",
               corr_split, _need_split, (), 0.9),
    FigureSpec("corr_dependent", "Correlation", "Association with one trait (lollipop)",
               "Each trait's correlation with a dependent trait such as seed yield, sorted.", corr_dependent,
               _needs_corr, (_M, _A, Option("dependent", "Dependent trait", "choice", _traits, None)), 0.6),
    FigureSpec("corr_pairs", "Correlation", "Scatter-plot matrix",
               "Pairwise scatter of genotype means, distributions and r; up to 8 traits.", corr_pairs, _need_means,
               (Option("traits", "Traits (2–8)", "traits", _traits, None),
                Option("colour_by", "Colour by", "choice", lambda d: [""] + _group_cols(d), "")), 1.0),
    FigureSpec("pca_scree", "PCA", "Scree plot", "Eigenvalues with the share of variation and the Kaiser line.",
               pca_scree, _need_pca, (), 0.55),
    FigureSpec("pca_biplot", "PCA", "Biplot", "Genotype scores with trait vectors.", pca_biplot, _need_pca,
               _PCS + _LBL + (Option("arrows", "Trait arrows", "bool", None, True),), 0.78),
    FigureSpec("pca_biplot_groups", "PCA", "Biplot by group with 95% ellipses",
               "Colour and shape by grouping columns (e.g. origin and material type, or dose and parent), with ellipses.",
               pca_biplot_groups, _all(_need_pca, _need_group),
               (Option("colour_by", "Colour by", "choice", _group_cols, None),
                Option("shape_by", "Shape by", "choice", lambda d: [""] + _group_cols(d), ""),
                Option("ellipse_by", "Ellipses for", "choice", ("colour groups", "shape groups", "none"),
                       "colour groups"), _CM) + _PCS + _LBL + (Option("arrows", "Trait arrows", "bool", None, True),), 0.74),
    FigureSpec("pca_biplot_clusters", "PCA", "Biplot by cluster with hulls",
               "Genotypes coloured by cluster, convex hulls and labelled cluster centres.", pca_biplot_clusters,
               _all(_need_pca, _need_cluster),
               (_CL, Option("shape_by", "Shape by", "choice", lambda d: [""] + _group_cols(d), ""),
                Option("hulls", "Convex hulls", "bool", None, True),
                Option("roman", "Roman cluster numbers", "bool", None, True)) + _PCS +
               (Option("arrows", "Trait arrows", "bool", None, True),), 0.74),
    FigureSpec("pca_circle", "PCA", "Correlation circle",
               "Traits as vectors of their correlation with the components, coloured by contribution.",
               pca_circle, _all(_need_pca, _need_means), _PCS, 0.82),
    FigureSpec("pca_contrib", "PCA", "Trait contributions", "Contribution of each trait to the leading components.",
               pca_contrib, _need_pca, (Option("n_pcs", "Components", "int", (1, 4), 2),), 0.86),
    FigureSpec("pca_cos2", "PCA", "Quality of representation (cos²)", "Squared trait–component correlations.",
               pca_cos2, _all(_need_pca, _need_means), (Option("n_pcs", "Components", "int", (2, 8), 5),), 0.9),
    FigureSpec("dendro_rect", "Clustering", "Dendrogram", "Ward tree coloured by cluster.", dendro_rect,
               _all(_needs_linkage, _need_few_genotypes), (_CL,), 0.6),
    FigureSpec("dendro_circular", "Clustering", "Circular dendrogram", "Ward tree drawn around a circle; suits many genotypes.",
               dendro_circular, _all(_needs_linkage, _need_few_genotypes), (_CL,), 1.0),
    FigureSpec("cluster_heatmap", "Clustering", "Clustered heatmap",
               "Standardised genotype means, rows grouped by cluster, with cluster and group annotations.",
               cluster_heatmap, _all(_need_means, _need_cluster),
               (_CL, Option("colour_by", "Annotate with", "choice", lambda d: [""] + _group_cols(d), ""), _CM,
                Option("cap", "Cap z-scores at ±", "float", (1.5, 4.0), 3.0)), 1.2),
    FigureSpec("cluster_means", "Clustering", "Cluster-mean heatmap", "Cluster means, coloured by standardised deviation.",
               cluster_means, _all(_need_cluster, _need_few_clusters), (_CL,), 0.45),
    FigureSpec("cluster_distances", "Clustering", "Intra- and inter-cluster distances",
               "Average distances within (diagonal) and between clusters (Tocher D² table as a figure).",
               cluster_distances, _all(_need_cluster, _need_few_clusters),
               (Option("cluster_method", "Clustering", "choice", _cluster_methods, "Tocher"),
                Option("scale", "Show", "choice", ("D (√D²)", "D²"), "D (√D²)")), 0.7),
    FigureSpec("trait_by_group", "Groups", "Traits by group (box plots)",
               "Distribution of genotype means per group, e.g. origin or treatment dose, split by a second column.",
               trait_by_group, _all(_need_means, _need_group),
               (Option("traits", "Traits (1–6)", "traits", _traits, None),
                Option("colour_by", "Group", "choice", _group_cols, None),
                Option("shape_by", "Split by", "choice", lambda d: [""] + _group_cols(d), ""), _CM), 1.0),
]
BY_KEY = {f.key: f for f in CATALOGUE}
FAMILIES = list(dict.fromkeys(f.family for f in CATALOGUE))


def default_options(spec: FigureSpec, data: FigureData) -> dict:
    out = {}
    for o in spec.options:
        ch = o.choices(data) if callable(o.choices) else o.choices
        if o.kind == "choice":
            out[o.key] = o.default if (o.default in (ch or []) or o.default == "") else (ch[0] if ch else None)
        elif o.kind == "traits":
            out[o.key] = list(ch[:6]) if ch else []
        else:
            out[o.key] = o.default
    return out


def render(key: str, data: FigureData, style: Style | None = None, opts: dict | None = None):
    """Build one catalogue figure. Returns (Figure, tables) or raises ValueError with the reason."""
    spec = BY_KEY[key]
    style = style or Style()
    if not style.width_mm:  # 0 = auto
        from dataclasses import replace

        style = replace(style, width_mm=auto_width_mm(key, data))
    o = default_options(spec, data)
    o.update({k: v for k, v in (opts or {}).items() if v is not None})
    reason = spec.needs(data, o)
    if reason:
        raise ValueError(reason)
    import matplotlib as mpl

    with mpl.rc_context(_rc(style)):
        fig, tables = spec.build(data, style, o)
        fig.set_size_inches(style.width_in, fig.get_figheight())
    return fig, tables


def export(fig: Figure, fmt: str = "png", dpi: int = 300) -> bytes:
    import matplotlib as mpl

    buf = io.BytesIO()
    with mpl.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"}):
        if fmt == "tiff":
            png = io.BytesIO()
            fig.savefig(png, format="png", dpi=dpi, facecolor="white")
            from PIL import Image

            im = Image.open(io.BytesIO(png.getvalue())).convert("RGB")
            im.save(buf, format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi))
        elif fmt == "png":
            fig.savefig(buf, format="png", dpi=dpi, facecolor="white", metadata={"Software": "BreederLab"})
        else:
            fig.savefig(buf, format=fmt, facecolor="white")
    return buf.getvalue()
