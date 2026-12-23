"""Presentation helpers. No statistics here."""

from __future__ import annotations

import base64
import html
import inspect
import re

import pandas as pd
import streamlit as st

from breederlab.core.flags import Severity

CSS = """
<style>
  :root { --bl-ink:#1c2b24; --bl-ink2:#52655b; --bl-rule:#d3dfd8; --bl-soft:#eef4f0; --bl-leaf:#1f7a4d;
          --bl-check:#e09412; }
  .block-container { padding-top: 2.6rem; padding-bottom: 4rem; max-width: 1240px; }
  h1 { font-size: 2.3rem !important; line-height: 1.1 !important; padding-bottom: 0.35rem !important; }
  h2, h3 { font-size: 1.4rem !important; }
  .bl-sub { color: var(--bl-ink2); margin-top: -0.2rem; margin-bottom: 1.3rem; font-size: 1rem; max-width: 70ch; }
  .bl-sim { border-left: 4px solid var(--bl-check); background: #fdf4e3; color: #6b4300; padding: 0.55rem 0.9rem;
            font-size: 0.9rem; margin-bottom: 0.8rem; }
  .bl-formula { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.85rem;
                background: var(--bl-soft); border-radius: 4px; padding: 0.55rem 0.8rem; color: var(--bl-ink);
                overflow-x: auto; }

  [data-testid="stMain"] [data-testid="stCaptionContainer"] { color: var(--bl-ink2); opacity: 1; }
  [data-testid="stMain"] [data-testid="stCaptionContainer"] p { color: var(--bl-ink2) !important; opacity: 1; }

  /* sidebar: progress of the work, one square per stage as on a field plan */
  .bl-tag { font-size: 0.8rem; opacity: 0.8; }
  .bl-stage { display: grid; grid-template-columns: 14px 1fr; gap: 0 0.65rem; align-items: start;
              font-size: 0.88rem; line-height: 1.35; margin-bottom: 0.6rem; }
  .bl-stage i { width: 14px; height: 14px; margin-top: 0.15rem; border: 1.5px solid #8fb5a3; border-radius: 2px; }
  .bl-stage.done i { background: #8fd0a8; border-color: #8fd0a8; }
  .bl-stage.stale i { background: #f0a92b; border-color: #f0a92b; }
  .bl-stage span { opacity: 0.8; overflow-wrap: anywhere; }

  /* key figures: ruled like a record sheet, not boxed */
  div[data-testid="stMetric"] { border-top: 3px solid var(--bl-leaf); padding: 0.45rem 0 0.2rem; }
  div[data-testid="stMetricLabel"] p { color: var(--bl-ink2); font-size: 0.85rem; }
  div[data-testid="stMetricValue"] { font-size: 1.6rem; font-variant-numeric: tabular-nums; }

  /* tabs and links between steps */
  button[data-baseweb="tab"] p, [data-testid="stTab"] p { font-size: 0.98rem; font-weight: 500; }
  [data-testid="stMain"] a[data-testid="stPageLink-NavLink"] { border: 1.5px solid var(--bl-leaf); border-radius: 4px;
      padding: 0.45rem 0.9rem; width: fit-content; margin-top: 0.6rem; }
  [data-testid="stMain"] a[data-testid="stPageLink-NavLink"] :is(p, span) { color: var(--bl-leaf); font-weight: 600; }
  [data-testid="stMain"] a[data-testid="stPageLink-NavLink"]:hover { background: var(--bl-soft); }
  a:focus-visible, button:focus-visible { outline: 3px solid var(--bl-check) !important; outline-offset: 2px; }

  /* field plans of the four designs */
  .bl-plan img { display: block; height: 96px; width: auto; max-width: 100%; }
  .bl-plan b { display: block; font-family: "Zilla Slab", Georgia, serif; font-weight: 600; font-size: 1.2rem;
               margin-top: 0.7rem; }
  .bl-plan p { font-size: 0.9rem; line-height: 1.45; color: var(--bl-ink2); margin: 0.15rem 0 0.2rem; min-height: 5.8em; }
  .bl-key { font-size: 0.88rem; color: var(--bl-ink2); }
  .bl-key i { display: inline-block; width: 11px; height: 11px; border-radius: 2px; margin: 0 0.35rem 0 0; }
  @media (max-width: 640px) { .bl-plan p { min-height: 0; } h1 { font-size: 1.9rem !important; }
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] [data-testid="stMetric"]) > [data-testid="stColumn"] {
      min-width: calc(50% - 1rem); flex: 1 1 calc(50% - 1rem); } }
</style>
"""


_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~$])")


def md(text) -> str:
    """Escape user-supplied text for Streamlit Markdown, so labels such as
    '![x](http://...)' or '**' print literally (audit D11)."""
    return _MD_SPECIAL.sub(r"\\\1", str(text))


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "") -> None:
    st.title(title)
    if subtitle:
        st.markdown(f'<div class="bl-sub">{html.escape(subtitle)}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- field plans
_GREENS = ["#0f4a30", "#1f7a4d", "#3f9a69", "#6cb58c", "#9bcfb0", "#c6e4d1"]
CHECKS = ["#e09412", "#f6cd84"]
PLAN_TEXT = {
    "crd": ("CRD", "Pots or plots in one uniform area. Genotypes are repeated and placed anywhere at random."),
    "rcbd": ("RCBD", "The field is divided into blocks. Every genotype grows once in every block."),
    "augmented": ("Augmented", "Many new entries, each grown once. Only the checks are repeated, in blocks of any size."),
    "alpha": ("Alpha lattice", "Many genotypes. Each replication is split into small blocks."),
}


def plan_img(design: str) -> str:
    """Small field plan of a design: one square per plot, one shade per genotype, checks in marigold."""
    s, step = 14, 17  # plot size; plot + gap
    band = step + 9  # rows separated by a path between blocks
    if design == "crd":
        order = [3, 0, 5, 2, 2, 4, 1, 0, 5, 1, 3, 4, 0, 2, 5, 3, 1, 4, 4, 5, 2, 1, 0, 3]
        cells = [(i % 6 * step, i // 6 * step, _GREENS[k]) for i, k in enumerate(order)]
    elif design == "augmented":  # C, D = two checks; every t is a different entry
        colour = {"C": CHECKS[0], "D": CHECKS[1], "t": _GREENS[2]}
        cells = [(c * step, r * band, colour[k]) for r, p in enumerate(("tCtttDtt", "DttCtt", "ttDtttCtt"))
                 for c, k in enumerate(p)]
    else:
        gap = 8 if design == "alpha" else 0
        plans = ([0, 1, 2, 3, 4, 5], [0, 3, 1, 4, 2, 5], [0, 4, 2, 3, 1, 5]) if gap else \
            ([2, 0, 4, 1, 5, 3], [5, 3, 1, 0, 2, 4], [1, 4, 3, 5, 0, 2])
        cells = [(c * step + c // 2 * gap, r * band, _GREENS[k]) for r, p in enumerate(plans) for c, k in enumerate(p)]
    w, h = max(x for x, _, _ in cells) + s, max(y for _, y, _ in cells) + s
    rects = "".join(f'<rect x="{x}" y="{y}" width="{s}" height="{s}" rx="2" fill="{c}"/>' for x, y, c in cells)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
           f'width="{w}" height="{h}">{rects}</svg>')
    # as an image: Streamlit removes inline <svg> from page HTML
    return (f'<img alt="Field plan of the {PLAN_TEXT[design][0]} design" '
            f'src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}">')


def plan(design: str, text: bool = True) -> None:
    name, what = PLAN_TEXT[design]
    st.html(f'<div class="bl-plan">{plan_img(design)}' + (f"<b>{name}</b><p>{what}</p>" if text else "") + "</div>")


def plan_key() -> None:
    st.html(f'<div class="bl-key">One square is one plot. <i style="background:{_GREENS[2]};margin-left:.7rem"></i>'
            "Genotypes. The same shade is the same genotype, except in the augmented plan, where every green plot is a "
            f'different entry. <i style="background:{CHECKS[0]};margin-left:.7rem"></i>Checks</div>')


def simulated_banner() -> None:
    from breederlab.services.analysis import EXAMPLE_NOTE

    st.markdown(f'<div class="bl-sim">{EXAMPLE_NOTE}</div>', unsafe_allow_html=True)


def _is_p(col: str) -> bool:
    c = col.lower()
    return c == "p" or c.startswith("p (") or c.startswith("pr(")


def p_text(p) -> str:
    if p is None or pd.isna(p):
        return ""
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


MAX_TABLE_ROWS = 5000  # rows sent to the browser; downloads and reports always hold all rows


def table(df: pd.DataFrame, height: int | str = "auto", key: str | None = None, raw: bool = False,
          **kw) -> None:
    """Interactive table. Results get consistent number formatting (values stay numeric for
    sorting); p-values are shown as text (<0.0001). raw=True shows data exactly as stored."""
    if len(df) > MAX_TABLE_ROWS:
        st.caption(f"First {MAX_TABLE_ROWS:,} of {len(df):,} rows shown.")
        df = df.head(MAX_TABLE_ROWS)
    cfg = {}
    if not raw:
        df = df.copy()
        for c in df.columns:
            if _is_p(str(c)) and pd.api.types.is_numeric_dtype(df[c]):
                df[c] = df[c].map(p_text)
    for c in ([] if raw else df.columns):
        if pd.api.types.is_float_dtype(df[c]):
            cfg[c] = st.column_config.NumberColumn(format="%.4f")
        elif pd.api.types.is_bool_dtype(df[c]):
            cfg[c] = st.column_config.CheckboxColumn()
    if not raw and "placeholder" in inspect.signature(st.dataframe).parameters:
        kw.setdefault("placeholder", "")  # empty cells instead of the word None
    st.dataframe(df, column_config=cfg, hide_index=True, height=height, key=key, width="stretch", **kw)


def anova_table(tab) -> None:
    df = tab.to_frame()
    df["Source"] = df["Source"].str.replace("  ", " ", regex=False)  # visible indentation
    st.markdown(f"**{tab.title}**")
    table(df.drop(columns=["Error term"]).astype({"df": int}))
    st.caption(f"Sums of squares: {tab.ss_type}. F = MS / MS(Error). {tab.note}")


_ICON = {Severity.BLOCKING: ":material/block:", Severity.WARNING: ":material/warning:", Severity.INFO: ":material/info:"}


def flags(flag_list, empty_text: str = "No warnings.") -> None:
    if not flag_list:
        st.success(empty_text, icon=":material/check_circle:")
        return
    for f in sorted(flag_list, key=lambda x: ["blocking", "warning", "info"].index(x.severity.value)):
        where = f" ({md(f.trait)})" if f.trait else ""
        msg = f"**{f.code}**{where}: {md(f.message)}"
        {Severity.BLOCKING: st.error, Severity.WARNING: st.warning, Severity.INFO: st.info}[f.severity](
            msg, icon=_ICON[f.severity])


def formula(text: str) -> None:
    st.markdown(f'<div class="bl-formula">{html.escape(text)}</div>', unsafe_allow_html=True)
