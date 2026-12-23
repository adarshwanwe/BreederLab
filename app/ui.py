"""Presentation helpers. No statistics here."""

from __future__ import annotations

import html
import re

import pandas as pd
import streamlit as st

from breederlab.core.flags import Severity

CSS = """
<style>
  :root { --bl-ink:#1f2a37; --bl-ink2:#5b6675; --bl-rule:#dde3ea; --bl-soft:#f4f6f9; --bl-accent:#1b64be; }
  .block-container { padding-top: 2.2rem; max-width: 1280px; }
  h1, h2, h3 { color: var(--bl-ink); letter-spacing: -0.01em; }
  h1 { font-weight: 650; font-size: 1.75rem !important; }
  .bl-sub { color: var(--bl-ink2); margin-top: -0.6rem; margin-bottom: 1.2rem; font-size: 0.95rem; }
  .bl-brand { font-weight: 700; font-size: 1.15rem; color: var(--bl-ink); letter-spacing: -0.01em; }
  .bl-brand span { color: var(--bl-accent); }
  .bl-tag { color: var(--bl-ink2); font-size: 0.78rem; margin-top: -0.2rem; }
  .bl-step { font-size: 0.85rem; color: var(--bl-ink2); line-height: 1.7; }
  .bl-step b { color: var(--bl-ink); font-weight: 600; }
  .bl-sim { border-left: 3px solid #b42318; background: #fef3f2; color: #7a271a; padding: 0.55rem 0.8rem;
            border-radius: 4px; font-size: 0.88rem; margin-bottom: 0.8rem; }
  .bl-formula { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.85rem;
                background: var(--bl-soft); border: 1px solid var(--bl-rule); border-radius: 4px;
                padding: 0.5rem 0.75rem; color: var(--bl-ink); }
  div[data-testid="stMetric"] { background: var(--bl-soft); border: 1px solid var(--bl-rule);
                                border-radius: 6px; padding: 0.6rem 0.8rem; }
  div[data-testid="stMetricLabel"] p { color: var(--bl-ink2); font-size: 0.8rem; }
  div[data-testid="stMetricValue"] { font-size: 1.35rem; color: var(--bl-ink); }
  section[data-testid="stSidebar"] { border-right: 1px solid var(--bl-rule); }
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
    st.dataframe(df, column_config=cfg, hide_index=True, height=height, key=key, width="stretch", **kw)


def anova_table(tab) -> None:
    df = tab.to_frame()
    df["Source"] = df["Source"].str.replace("  ", " ", regex=False)  # visible indentation
    st.markdown(f"**{tab.title}**")
    table(df.drop(columns=["Error term"]).astype({"df": int}))
    st.caption(f"Sums of squares: {tab.ss_type}. F = MS / MS(Error). {tab.note}")


_ICON = {Severity.BLOCKING: "⛔", Severity.WARNING: "⚠️", Severity.INFO: "ℹ️"}


def flags(flag_list, empty_text: str = "No warnings.") -> None:
    if not flag_list:
        st.success(empty_text, icon="✅")
        return
    for f in sorted(flag_list, key=lambda x: ["blocking", "warning", "info"].index(x.severity.value)):
        where = f" ({md(f.trait)})" if f.trait else ""
        msg = f"**{f.code}**{where}: {md(f.message)}"
        {Severity.BLOCKING: st.error, Severity.WARNING: st.warning, Severity.INFO: st.info}[f.severity](
            msg, icon=_ICON[f.severity])


def formula(text: str) -> None:
    st.markdown(f'<div class="bl-formula">{html.escape(text)}</div>', unsafe_allow_html=True)
