"""Interactive Plotly figures built from engine results.

These are pure functions: (result or data) -> plotly Figure, with no
statistics computed here. Normal quantiles for the Q-Q plot use Blom's
plotting positions (i - 3/8) / (n + 1/4).

Colours follow a validated categorical order: slot 1 blue for
genotypes/tests, slot 2 orange for checks. Text is never drawn in series
colours.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from breederlab.core.results import DesignResult, TraitResult

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e9e9e9", "#ffffff"
FONT = "Inter, 'Source Sans 3', system-ui, -apple-system, Segoe UI, sans-serif"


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
    groups = [("check", ORANGE, "diamond"), ("test", BLUE, "circle")] if "type" in m else [(None, BLUE, "circle")]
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
    fig.add_trace(go.Box(x=x, name="", marker_color=BLUE, boxpoints="outliers", showlegend=False,
                         hovertemplate="%{x}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Histogram(x=x, marker=dict(color=BLUE, line=dict(color="white", width=2)),
                               showlegend=False, hovertemplate="%{x}: %{y} plots<extra></extra>"),
                  row=2, col=1)
    _layout(fig, f"{trait}: distribution of plot values (n = {len(x)})", height=380, bargap=0.02)
    fig.update_yaxes(showticklabels=False, showgrid=False, row=1, col=1)
    fig.update_yaxes(title_text="plots", row=2, col=1)
    fig.update_xaxes(title_text=trait, row=2, col=1)
    return fig


def by_block_figure(data: pd.DataFrame, trait: str, block: str, type_col: str | None = None) -> go.Figure:
    fig = go.Figure()
    d = data.dropna(subset=[trait])
    order = sorted(d[block].astype(str).unique())
    fig.add_trace(go.Box(x=d[block].astype(str), y=d[trait], name="plots", marker_color=BLUE,
                         boxpoints="all", jitter=0.35, pointpos=0, line=dict(width=1.5),
                         fillcolor="rgba(37,125,224,0.10)", showlegend=False,
                         hovertemplate="Block %{x}<br>%{y}<extra></extra>"))
    if type_col and type_col in d:
        chk = d[d[type_col] == "check"]
        fig.add_trace(go.Scatter(x=chk[block].astype(str), y=chk[trait], mode="markers", name="Checks",
                                 marker=dict(color=ORANGE, symbol="diamond", size=9,
                                             line=dict(color="white", width=1.5)),
                                 hovertemplate="Check, block %{x}<br>%{y}<extra></extra>"))
    _layout(fig, f"{trait} by block", height=380)
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=order, title_text="block",
                     showgrid=False)
    fig.update_yaxes(title_text=trait)
    return fig


def block_effects_figure(tr: TraitResult) -> go.Figure:
    be = tr.extra["block_effects"]
    fig = go.Figure(go.Bar(x=be["block"].astype(str), y=be["effect"], marker_color=BLUE,
                           marker_line=dict(color="white", width=2),
                           hovertemplate="Block %{x}<br>effect %{y:.3f}<extra></extra>"))
    fig.add_hline(y=0, line=dict(color="#999999", width=1))
    _layout(fig, f"{tr.trait}: estimated block effects (sum to zero, from checks)", height=340)
    fig.update_xaxes(type="category", showgrid=False, title_text="block")
    fig.update_yaxes(title_text="effect")
    return fig


def blom_quantiles(n: int) -> np.ndarray:
    return stats.norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))


def residual_figures(tr: TraitResult) -> go.Figure:
    r = tr.extra["residuals"]
    r = r[r["informative"]]
    label = "entry" if "entry" in r else "genotype"
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Studentized residuals vs fitted",
                                                        "Normal Q-Q (studentized residuals)"),
                        horizontal_spacing=0.1)
    fig.add_trace(go.Scatter(x=r["fitted"], y=r["studentized"], mode="markers", showlegend=False,
                             marker=dict(color=BLUE, size=8, line=dict(color="white", width=1)),
                             customdata=np.stack([r[label].astype(str), r["block"].astype(str), r["row"]], 1),
                             hovertemplate="%{customdata[0]}, block %{customdata[1]} (row %{customdata[2]})"
                                           "<br>fitted %{x:.3f}<br>r* %{y:.3f}<extra></extra>"), 1, 1)
    for yv in (-3, 0, 3):
        fig.add_hline(y=yv, line=dict(color="#bbbbbb" if yv else "#999999", dash="dot" if yv else "solid",
                                      width=1), row=1, col=1)
    srt = r.sort_values("studentized")
    q = blom_quantiles(len(srt))
    fig.add_trace(go.Scatter(x=q, y=srt["studentized"], mode="markers", showlegend=False,
                             marker=dict(color=BLUE, size=8, line=dict(color="white", width=1)),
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
    fig = make_subplots(rows=1, cols=max(1, len(traits)), subplot_titles=traits, horizontal_spacing=0.06)
    for i, t in enumerate(traits, start=1):
        vc = result[t].variance_components[0]
        fig.add_trace(go.Bar(x=["σ²g", "σ²e"], y=[vc.sigma2_g, vc.sigma2_e],
                             marker_color=[BLUE, "#9c9c9c"], marker_line=dict(color="white", width=2),
                             showlegend=False, hovertemplate=f"{t}<br>%{{x}} = %{{y:.4g}}<extra></extra>"),
                      1, i)
    _layout(fig, "Variance components (default estimator, plot basis)", height=340)
    fig.update_xaxes(showgrid=False)
    for a in fig.layout.annotations:
        a.font = dict(size=12, color=TEXT2)
    return fig
