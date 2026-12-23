"""Interactive Plotly figures built from engine results.

These are pure functions: (result or data) -> plotly Figure, with no
statistics computed here. Normal quantiles for the Q-Q plot use Blom's
plotting positions (i - 3/8) / (n + 1/4).

Colours follow a validated categorical order: slot 1 leaf green for
genotypes/tests, slot 2 marigold for checks. Text is never drawn in series
colours.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from breederlab.core.results import DesignResult, TraitResult

LEAF, MARIGOLD = "#1f7a4d", "#e09412"
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e9e9e9", "#ffffff"
FONT = "Commissioner, 'Source Sans 3', system-ui, -apple-system, Segoe UI, sans-serif"


def _layout(fig: go.Figure, title: str, height: int = 420, **kw) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=TEXT), x=0, xanchor="left"),
        font=dict(family=FONT, size=12, color=TEXT2),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, height=height,
        margin=dict(l=10, r=20, t=50, b=40),
        hoverlabel=dict(bgcolor="white", font=dict(color=TEXT, family=FONT)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
        **kw,
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False, linecolor="#cccccc",
                     tickfont=dict(color=TEXT2))
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, linecolor="#cccccc",
                     tickfont=dict(color=TEXT2))
    return fig


# Above these sizes figures switch to a form that stays readable and quick to draw.
MANY_POINTS = 2000  # individual points are drawn by the graphics card (WebGL), or only outliers in box plots
MAX_LEAVES = 150  # branches at the foot of a dendrogram; more genotypes are shown as grouped branches
MAX_BOXES = 80  # box plots side by side


def _points(n: int):
    return go.Scattergl if n > MANY_POINTS else go.Scatter


MAP_MAX_PLOTS = 2000
GREENS = [[0, "#e3f1e8"], [0.35, "#9bcfb0"], [0.7, "#2f8f5f"], [1, "#0c3f29"]]


def trial_map_figure(d: pd.DataFrame, entity: str, trait: str, block: str | None = None,
                     replication: str | None = None, checks=None, wrap: int = 40) -> go.Figure:
    """The trial as a grid of plots in file order, shaded by the trait. Each block is a band of rows; in an
    alpha lattice each replication is a band, with a gap between its incomplete blocks."""
    n = len(d)
    val = pd.to_numeric(d[trait], errors="coerce").to_numpy(float)
    names = d[entity].astype(str).to_numpy()
    band_col = replication or block
    band = d[band_col].astype(str).to_numpy() if band_col else np.array([""] * n)
    inner = d[block].astype(str).to_numpy() if replication else None
    row, col = np.zeros(n, int), np.zeros(n, int)
    ticks, y = [], 0
    for b in pd.unique(band):
        idx = np.flatnonzero(band == b)
        ticks.append((y, b))
        if inner is None:
            width = wrap if band_col else min(wrap, int(np.ceil(np.sqrt(2.5 * n))))
            k = np.arange(len(idx))
            row[idx], col[idx] = y + k // width, k % width
        else:
            x, r = 0, y
            for ib in pd.unique(inner[idx]):
                sub = idx[inner[idx] == ib]
                if x and x + len(sub) > wrap + 10:
                    x, r = 0, r + 1
                row[sub], col[sub] = r, x + np.arange(len(sub))
                x += len(sub) + 1
        last = int(row[idx].max())
        y = last + (2 if last > ticks[-1][0] else 1)  # an empty row after a band that needed several
    nr, nc = row.max() + 1, col.max() + 1
    z, text = np.full((nr, nc), np.nan), np.full((nr, nc), "", dtype=object)
    z[row, col] = val
    where = inner if inner is not None else band
    text[row, col] = [f"{e}<br>{trait}: " + (f"{v:.4g}" if np.isfinite(v) else "no value")
                      + (f"<br>block {w}" if block else "") for e, v, w in zip(names, val, where)]
    fig = go.Figure(go.Heatmap(z=z, text=text, hovertemplate="%{text}<extra></extra>", colorscale=GREENS, xgap=3, ygap=3,
                               colorbar=dict(title=dict(text=trait, side="right"), thickness=10, outlinewidth=0)))
    mark = np.zeros(n, bool) if checks is None else np.asarray(checks, bool)
    _layout(fig, "", height=int(max(170, nr * (26 if nr <= 14 else 16) + 50)))
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=20), shapes=[
        dict(type="rect", x0=col[i] - .43, x1=col[i] + .43, y0=row[i] - .43, y1=row[i] + .43,
             line=dict(color=MARIGOLD if mark[i] else "#a9bbb1", width=2.5 if mark[i] else 1))
        for i in np.flatnonzero(mark | ~np.isfinite(val))])
    fig.update_xaxes(visible=False, range=[-0.6, max(nc, 12) - 0.4])
    fig.update_yaxes(showgrid=False, linecolor=SURFACE, range=[nr - 0.4, -0.6], tickmode="array",
                     tickvals=[t for t, _ in ticks], ticktext=[b for _, b in ticks],
                     title_text=band_col or None, showticklabels=band_col is not None)
    return fig


def ranking_figure(tr: TraitResult, design: str, top_n: int | None = None,
                   ascending: bool = False) -> go.Figure:
    """Adjusted (LS) means with ±1 SE bars, sorted; checks highlighted."""
    m = tr.means.copy()
    mean_col = "adjusted_mean" if "adjusted_mean" in m else "ls_mean"
    label_col = "entry" if "entry" in m else "genotype"
    m = m.dropna(subset=[mean_col]).sort_values(mean_col, ascending=not ascending)
    if top_n:
        keep = m.tail(top_n) if not ascending else m.head(top_n)
        if "type" in m:  # always keep checks for reference
            keep = pd.concat([keep, m[m["type"] == "check"]]).drop_duplicates(label_col)
        m = keep.sort_values(mean_col, ascending=not ascending)
    groups = [("check", MARIGOLD, "diamond"), ("test", LEAF, "circle")] if "type" in m else [(None, LEAF, "circle")]
    fig = go.Figure()
    for kind, color, symbol in groups:
        sub = m if kind is None else m[m["type"] == kind]
        if sub.empty:
            continue
        custom = np.stack([sub["se_mean"], sub["raw_mean"], sub["n"],
                           sub["block"] if "block" in sub else sub["n"] * 0], axis=1)
        fig.add_trace(go.Scatter(
            x=sub[mean_col], y=sub[label_col].astype(str), mode="markers",
            name={"check": "Checks", "test": "Test entries", None: "Genotypes"}[kind],
            marker=dict(color=color, size=9, symbol=symbol, line=dict(color="white", width=1.5)),
            error_x=dict(type="data", array=sub["se_mean"], color=color, thickness=1.5, width=0),
            customdata=custom,
            hovertemplate=("<b>%{y}</b><br>Adjusted mean %{x:.3f}<br>SE %{customdata[0]:.3f}"
                           "<br>Raw mean %{customdata[1]:.3f} (n = %{customdata[2]})"
                           + ("<br>Block %{customdata[3]}" if "block" in sub else "") + "<extra></extra>"),
        ))
    fig.add_vline(x=tr.grand_mean, line=dict(color="#999999", dash="dot", width=1))
    fig.add_annotation(x=tr.grand_mean, y=1, yref="paper", text="grand mean", showarrow=False,
                       font=dict(size=11, color=TEXT2), yanchor="bottom")
    height = max(320, 16 * len(m) + 110)
    title = f"{tr.trait}: {'adjusted' if design == 'augmented' else 'least-squares'} means ± 1 SE"
    _layout(fig, title, height=height)
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=m[label_col].astype(str).tolist(),
                     showgrid=False, tickfont=dict(size=10 if len(m) > 40 else 11))
    fig.update_xaxes(title_text=tr.trait)
    return fig


def distribution_figure(data: pd.DataFrame, trait: str) -> go.Figure:
    x = data[trait].dropna()
    fig = make_subplots(rows=2, cols=1, row_heights=[0.22, 0.78], shared_xaxes=True,
                        vertical_spacing=0.03)
    fig.add_trace(go.Box(x=x, name="", marker_color=LEAF, boxpoints="outliers", showlegend=False,
                         hovertemplate="%{x}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Histogram(x=x, marker=dict(color=LEAF, line=dict(color="white", width=2)),
                               showlegend=False, hovertemplate="%{x}: %{y} plots<extra></extra>"),
                  row=2, col=1)
    _layout(fig, f"{trait}: distribution of plot values (n = {len(x)})", height=380, bargap=0.02)
    fig.update_yaxes(showticklabels=False, showgrid=False, row=1, col=1)
    fig.update_yaxes(title_text="plots", row=2, col=1)
    fig.update_xaxes(title_text=trait, row=2, col=1)
    return fig


def by_block_figure(data: pd.DataFrame, trait: str, block: str, is_check: pd.Series | None = None,
                    what: str = "block") -> go.Figure:
    """Plot values by block, or by another grouping named in `what` (genotype in a CRD).
    `is_check`: boolean per row, marking the check plots of an augmented design."""
    fig = go.Figure()
    d = data.dropna(subset=[trait])
    order = sorted(d[block].astype(str).unique())
    if len(order) > MAX_BOXES:  # the median of each group, in place of hundreds of boxes
        med = d.groupby(d[block].astype(str))[trait].median().sort_values()
        fig.add_trace(go.Scattergl(x=np.arange(1, len(med) + 1), y=med, mode="markers", showlegend=False,
                                   marker=dict(color=LEAF, size=5), text=med.index,
                                   hovertemplate=f"{what} %{{text}}<br>median %{{y:.3f}}<extra></extra>"))
        _layout(fig, f"{trait}: median of each {what}, sorted ({len(med)} in all)", height=380)
        fig.update_xaxes(title_text=f"{what}s, lowest to highest median")
        fig.update_yaxes(title_text=trait)
        return fig
    fig.add_trace(go.Box(x=d[block].astype(str), y=d[trait], name="plots", marker_color=LEAF,
                         boxpoints="all" if len(d) <= MANY_POINTS else "outliers", jitter=0.35, pointpos=0, line=dict(width=1.5),
                         fillcolor="rgba(31,122,77,0.12)", showlegend=False,
                         hovertemplate=f"{what.capitalize()} %{{x}}<br>%{{y}}<extra></extra>"))
    if is_check is not None:
        chk = d[is_check.loc[d.index].to_numpy(bool)]
        fig.add_trace(go.Scatter(x=chk[block].astype(str), y=chk[trait], mode="markers", name="Checks",
                                 marker=dict(color=MARIGOLD, symbol="diamond", size=9,
                                             line=dict(color="white", width=1.5)),
                                 hovertemplate="Check, block %{x}<br>%{y}<extra></extra>"))
    _layout(fig, f"{trait} by {what}", height=380)
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=order, title_text=what,
                     showgrid=False)
    fig.update_yaxes(title_text=trait)
    return fig


def block_effects_figure(tr: TraitResult) -> go.Figure:
    be = tr.extra["block_effects"]
    fig = go.Figure(go.Bar(x=be["block"].astype(str), y=be["effect"], marker_color=LEAF,
                           marker_line=dict(color="white", width=2),
                           hovertemplate="Block %{x}<br>effect %{y:.3f}<extra></extra>"))
    fig.add_hline(y=0, line=dict(color="#999999", width=1))
    _layout(fig, f"{tr.trait}: estimated block effects (sum to zero)", height=340)
    fig.update_xaxes(type="category", showgrid=False, title_text="block")
    fig.update_yaxes(title_text="effect")
    return fig


def blom_quantiles(n: int) -> np.ndarray:
    return stats.norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))


def residual_figures(tr: TraitResult) -> go.Figure:
    r = tr.extra["residuals"]
    r = r[r["informative"]]
    label = "entry" if "entry" in r else "genotype"
    unit = next((c for c in ("block", "replication") if c in r), None)  # a CRD may have neither
    where = r[label].astype(str) + (f", {unit} " + r[unit].astype(str) if unit else "")
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Studentized residuals vs fitted",
                                                        "Normal Q-Q (studentized residuals)"),
                        horizontal_spacing=0.1)
    Dots = _points(len(r))
    fig.add_trace(Dots(x=r["fitted"], y=r["studentized"], mode="markers", showlegend=False,
                             marker=dict(color=LEAF, size=8, line=dict(color="white", width=1)),
                             customdata=np.stack([where, r["row"]], 1),
                             hovertemplate="%{customdata[0]} (row %{customdata[1]})"
                                           "<br>fitted %{x:.3f}<br>r* %{y:.3f}<extra></extra>"), 1, 1)
    for yv in (-3, 0, 3):
        fig.add_hline(y=yv, line=dict(color="#bbbbbb" if yv else "#999999", dash="dot" if yv else "solid",
                                      width=1), row=1, col=1)
    srt = r.sort_values("studentized")
    q = blom_quantiles(len(srt))
    fig.add_trace(Dots(x=q, y=srt["studentized"], mode="markers", showlegend=False,
                             marker=dict(color=LEAF, size=8, line=dict(color="white", width=1)),
                             customdata=np.stack([srt[label].astype(str), srt["row"]], 1),
                             hovertemplate="%{customdata[0]} (row %{customdata[1]})<br>theoretical %{x:.2f}"
                                           "<br>observed %{y:.3f}<extra></extra>"), 1, 2)
    lim = [float(np.nanmin(q)), float(np.nanmax(q))]
    fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color="#999999", width=1),
                             showlegend=False, hoverinfo="skip"), 1, 2)
    _layout(fig, f"{tr.trait}: residual diagnostics", height=400)
    fig.update_layout(margin=dict(t=80))
    fig.update_xaxes(title_text="fitted value", row=1, col=1)
    fig.update_xaxes(title_text="normal quantile", row=1, col=2)
    fig.update_yaxes(title_text="studentized residual", row=1, col=1)
    for a in fig.layout.annotations[:2]:
        a.font = dict(size=12, color=TEXT2)
    return fig


def variance_components_figure(result: DesignResult) -> go.Figure:
    """sigma2_g and sigma2_e per trait; separate panels because trait scales differ."""
    traits = [t for t, tr in result.traits.items() if tr.variance_components]
    ncol = min(6, max(1, len(traits)))
    nrow = max(1, -(-len(traits) // ncol))
    fig = make_subplots(rows=nrow, cols=ncol, subplot_titles=traits, horizontal_spacing=0.06,
                        vertical_spacing=0.3 / nrow if nrow > 1 else 0)
    for i, t in enumerate(traits, start=1):
        vc = result[t].variance_components[0]
        fig.add_trace(go.Bar(x=["σ²g", "σ²e"], y=[vc.sigma2_g, vc.sigma2_e],
                             marker_color=[LEAF, "#9c9c9c"], marker_line=dict(color="white", width=2),
                             showlegend=False, hovertemplate=f"{t}<br>%{{x}} = %{{y:.4g}}<extra></extra>"),
                      1 + (i - 1) // ncol, 1 + (i - 1) % ncol)
    _layout(fig, "Variance components (default estimator, plot basis)", height=340 if nrow == 1 else 60 + 220 * nrow)
    fig.update_xaxes(showgrid=False)
    for a in fig.layout.annotations:
        a.font = dict(size=12, color=TEXT2)
    return fig


# ---------------------------------------------------------------- multi-trait figures
# validated categorical order (dataviz reference palette, light mode); never cycled
CATEGORICAL = ["#1f7a4d", "#e09412", "#5b5fc7", "#c2467f", "#2a9fc4", "#b5521f", "#a57be0", "#5f8f00"]
DIV_NEG, DIV_MID, DIV_POS = "#7d3f98", "#f1f1f1", "#1f7a4d"


def correlation_heatmap(R: pd.DataFrame, title: str, pvals: pd.DataFrame | None = None) -> go.Figure:
    """Lower triangle with values; red = negative, blue = positive, gray = 0."""
    names = list(R.index)
    n = len(names)
    Z = R.to_numpy(float).copy()
    text = np.full((n, n), "", dtype=object)
    for i in range(n):
        for j in range(n):
            if j > i:
                Z[i, j] = np.nan
            elif np.isfinite(Z[i, j]):
                s = ""
                if pvals is not None and i != j:
                    p = pvals.iloc[i, j]
                    s = "**" if p < 0.01 else "*" if p < 0.05 else ""
                text[i, j] = f"{Z[i, j]:.2f}{s}" if i != j else ""
    zlim = max(1.0, float(np.nanmax(np.abs(Z))) if np.isfinite(Z).any() else 1.0)
    fig = go.Figure(go.Heatmap(
        z=Z, x=names, y=names, zmin=-zlim, zmax=zlim, text=text, texttemplate="%{text}",
        textfont=dict(size=11, color=TEXT), xgap=2, ygap=2, hoverongaps=False,
        colorscale=[[0, DIV_NEG], [0.5, DIV_MID], [1, DIV_POS]], colorbar=dict(thickness=10, len=0.8),
        hovertemplate="%{y} – %{x}<br>r = %{z:.3f}<extra></extra>"))
    _layout(fig, title, height=max(360, 46 * n + 120))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, tickangle=-35)
    return fig


def genetic_parameters_figure(gp: pd.DataFrame) -> go.Figure:
    g = gp[np.isfinite(gp["PCV (%)"])]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("GCV and PCV (%)", "h² (%) and GAM (%)"),
                        horizontal_spacing=0.1)
    for col, name, color, c in (("GCV (%)", "GCV", LEAF, 1), ("PCV (%)", "PCV", MARIGOLD, 1)):
        fig.add_trace(go.Bar(x=g["Trait"], y=g[col], name=name, marker_color=color,
                             marker_line=dict(color="white", width=2),
                             hovertemplate="%{x}<br>" + name + " %{y:.2f}%<extra></extra>"), 1, c)
    fig.add_trace(go.Bar(x=g["Trait"], y=100 * g["h² (broad sense)"], name="h²", marker_color=CATEGORICAL[2],
                         marker_line=dict(color="white", width=2),
                         hovertemplate="%{x}<br>h² %{y:.1f}%<extra></extra>"), 1, 2)
    fig.add_trace(go.Bar(x=g["Trait"], y=g["GAM (%)"], name="GAM", marker_color=CATEGORICAL[3],
                         marker_line=dict(color="white", width=2),
                         hovertemplate="%{x}<br>GAM %{y:.2f}%<extra></extra>"), 1, 2)
    for y in (10, 20):
        fig.add_hline(y=y, line=dict(color="#bbbbbb", dash="dot", width=1), row=1, col=1)
    for y in (30, 60):
        fig.add_hline(y=y, line=dict(color="#bbbbbb", dash="dot", width=1), row=1, col=2)
    _layout(fig, "Genetic variability (dotted lines: class thresholds)", height=420, barmode="group")
    fig.update_layout(margin=dict(t=90), legend=dict(y=1.12))
    for a in fig.layout.annotations[:2]:
        a.font = dict(size=12, color=TEXT2)
    fig.update_xaxes(showgrid=False)
    return fig


def path_figure(direct: pd.Series, dependent: str, residual: float) -> go.Figure:
    d = direct.sort_values()
    fig = go.Figure(go.Bar(x=d.to_numpy(), y=d.index, orientation="h",
                           marker_color=[DIV_POS if v >= 0 else DIV_NEG for v in d],
                           marker_line=dict(color="white", width=2),
                           hovertemplate="%{y}<br>direct effect %{x:.3f}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color="#999999", width=1))
    _layout(fig, f"Direct effects on {dependent} (residual effect {residual:.3f})",
            height=max(300, 34 * len(d) + 120))
    fig.update_yaxes(showgrid=False)
    return fig


def scree_figure(summary: pd.DataFrame) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": False}]])
    fig.add_trace(go.Bar(x=summary["Component"], y=summary["Variance (%)"], name="Variance (%)",
                         marker_color=LEAF, marker_line=dict(color="white", width=2),
                         hovertemplate="%{x}<br>%{y:.2f}% (eigenvalue %{customdata:.3f})<extra></extra>",
                         customdata=summary["Eigenvalue"]))
    fig.add_trace(go.Scatter(x=summary["Component"], y=summary["Cumulative (%)"], name="Cumulative (%)",
                             mode="lines+markers", line=dict(color=MARIGOLD, width=2), marker=dict(size=8),
                             hovertemplate="%{x}<br>cumulative %{y:.1f}%<extra></extra>"))
    _layout(fig, "Variance explained by principal components", height=360)
    fig.update_yaxes(title_text="% of total variance", range=[0, 105])
    fig.update_xaxes(showgrid=False)
    return fig


def biplot_figure(scores: pd.DataFrame, loadings: pd.DataFrame, pct: np.ndarray, a: int = 0, b: int = 1,
                  groups: pd.Series | None = None) -> go.Figure:
    pa, pb = scores.columns[a], scores.columns[b]
    Dots = _points(len(scores))
    fig = go.Figure()
    if groups is None:
        fig.add_trace(Dots(x=scores[pa], y=scores[pb], mode="markers", name="Genotypes",
                                 marker=dict(color=LEAF, size=8, line=dict(color="white", width=1)),
                                 text=scores.index.astype(str),
                                 hovertemplate="%{text}<br>" + pa + " %{x:.2f}<br>" + pb + " %{y:.2f}<extra></extra>"))
    else:
        groups = groups.loc[groups.index.intersection(scores.index)]
        order = groups.value_counts().index.tolist()  # largest first
        named = order if len(order) <= len(CATEGORICAL) else order[:len(CATEGORICAL) - 1]
        for k, cl in enumerate(sorted(named)):
            idx = groups.index[groups == cl]
            fig.add_trace(Dots(x=scores.loc[idx, pa], y=scores.loc[idx, pb], mode="markers",
                                     name=f"Cluster {cl}",
                                     marker=dict(color=CATEGORICAL[k], size=8, line=dict(color="white", width=1)),
                                     text=idx.astype(str),
                                     hovertemplate="%{text} (cluster " + str(cl) + ")<extra></extra>"))
        rest = [c for c in order if c not in named]
        if rest:  # a ninth hue is never generated: small clusters fold into "other"
            idx = groups.index[groups.isin(rest)]
            fig.add_trace(Dots(x=scores.loc[idx, pa], y=scores.loc[idx, pb], mode="markers",
                                     name=f"Other clusters ({len(rest)})",
                                     marker=dict(color="#9c9c9c", size=8, line=dict(color="white", width=1)),
                                     text=[f"{g} (cluster {groups[g]})" for g in idx],
                                     hovertemplate="%{text}<extra></extra>"))
    scale = 0.85 * float(np.max(np.abs(scores[[pa, pb]].to_numpy()))) / max(
        1e-12, float(np.max(np.abs(loadings[[pa, pb]].to_numpy()))))
    for t in loadings.index:
        x, y = loadings.loc[t, pa] * scale, loadings.loc[t, pb] * scale
        fig.add_annotation(x=x, y=y, ax=0, ay=0, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                           arrowhead=2, arrowsize=1, arrowwidth=1.5, arrowcolor="#555555", text="")
        fig.add_annotation(x=x * 1.08, y=y * 1.08, text=str(t), showarrow=False, font=dict(size=11, color=TEXT))
    _layout(fig, f"PCA biplot ({pa} {100 * pct[a]:.1f}%, {pb} {100 * pct[b]:.1f}%)", height=560)
    fig.update_xaxes(title_text=f"{pa} ({100 * pct[a]:.1f}%)", zeroline=True, zerolinecolor="#cccccc")
    fig.update_yaxes(title_text=f"{pb} ({100 * pct[b]:.1f}%)", zeroline=True, zerolinecolor="#cccccc")
    return fig


def dendrogram_figure(link: np.ndarray, labels: list, k: int, title: str) -> go.Figure:
    from scipy.cluster.hierarchy import dendrogram

    cut = link[-(k - 1), 2] if k > 1 else link[-1, 2] * 1.01
    grouped = len(labels) > MAX_LEAVES
    # a grouped branch is labelled by scipy with the number of genotypes in it, e.g. "(12)"
    dn = dendrogram(link, labels=[str(x) for x in labels], no_plot=True, color_threshold=cut,
                    **(dict(truncate_mode="lastp", p=MAX_LEAVES) if grouped else {}))
    fig = go.Figure()
    xs = [v for part in dn["icoord"] for v in (*part, None)]  # one trace: far quicker than one per merge
    ys = [v for part in dn["dcoord"] for v in (*part, None)]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#5b6675", width=1.2),
                             hoverinfo="skip", showlegend=False))
    fig.add_hline(y=cut, line=dict(color=MARIGOLD, dash="dot", width=1.5),
                  annotation_text=f"cut: {k} clusters", annotation_font=dict(size=11, color=TEXT2))
    ticks = [5 + 10 * i for i in range(len(dn["ivl"]))]
    if grouped:
        title += f"; top {MAX_LEAVES} branches of {len(labels)} genotypes, (n) = genotypes in the branch"
    _layout(fig, title, height=460)
    fig.update_xaxes(tickvals=ticks, ticktext=dn["ivl"], tickangle=-90, showgrid=False,
                     tickfont=dict(size=8 if len(ticks) > 60 else 10))
    fig.update_yaxes(title_text="merge height")
    return fig
