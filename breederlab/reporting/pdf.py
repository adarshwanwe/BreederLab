"""PDF report (ReportLab).

Sections: title and data identity; trait summary; methods (model, effects,
formulas, assumptions, diagnostics, data handling); one section per trait
(ANOVA, SE/CD, variance components, diagnostics, a factual interpretation,
warnings, figures, top means); appendix (all warnings, settings, provenance,
transformations, validation).

The interpretation text is generated from fixed templates. It states test
outcomes at the chosen alpha and never claims more than the test shows.
"""

from __future__ import annotations

import io
from dataclasses import asdict
from xml.sax.saxutils import escape as _xml_escape
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from breederlab.reporting.context import ReportContext
from breederlab.reporting.figures import ranking_png, residual_png
from breederlab.reporting.methods_text import DATA_HANDLING_TEXT, DIAGNOSTICS_TEXT, METHODS
from breederlab.services import analysis as svc

_FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DejaVu", str(_FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(_FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Oblique", str(_FONT_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu-Oblique")

INK, INK2, RULE, HEADBG = colors.HexColor("#1F2A37"), colors.HexColor("#555F6D"), colors.HexColor("#C9D2DE"), colors.HexColor("#EEF2F7")
_ss = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("t", parent=_ss["Title"], fontName="DejaVu-Bold", fontSize=18, textColor=INK, alignment=TA_LEFT, spaceAfter=4),
    "h1": ParagraphStyle("h1", parent=_ss["Heading1"], fontName="DejaVu-Bold", fontSize=13, textColor=INK, spaceBefore=10, spaceAfter=6),
    "h2": ParagraphStyle("h2", parent=_ss["Heading2"], fontName="DejaVu-Bold", fontSize=10.5, textColor=INK, spaceBefore=8, spaceAfter=4),
    "body": ParagraphStyle("b", parent=_ss["BodyText"], fontName="DejaVu", fontSize=8.8, leading=12, textColor=INK),
    "small": ParagraphStyle("s", parent=_ss["BodyText"], fontName="DejaVu", fontSize=7.4, leading=9.5, textColor=INK2),
    "cell": ParagraphStyle("c", fontName="DejaVu", fontSize=7.2, leading=8.8, textColor=INK),
    "cellb": ParagraphStyle("cb", fontName="DejaVu-Bold", fontSize=7.2, leading=8.8, textColor=INK),
    "warn": ParagraphStyle("w", parent=_ss["BodyText"], fontName="DejaVu-Bold", fontSize=9, textColor=colors.HexColor("#B42318"),
                           borderColor=colors.HexColor("#B42318"), borderWidth=0.8, borderPadding=5, spaceBefore=6, spaceAfter=10),
}
WIDTH = A4[0] - 36 * mm


def esc(text) -> str:
    """Escape text for ReportLab Paragraph mini-markup (audit D10).

    Every user-derived string (labels, trait and project names, file names, flag
    messages) goes through this, so '<b>', '&' or '<1>' print literally instead of
    crashing the build or injecting markup.
    """
    return _xml_escape(str(text))


def P(text, style="body") -> Paragraph:
    return Paragraph(esc(text), S[style])


def _fmt(v, col=""):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    if isinstance(v, (float, np.floating)):
        if col.lower().startswith("p"):
            return "<0.0001" if v < 1e-4 else f"{v:.4f}"
        a = abs(v)
        return f"{v:.4g}" if (a >= 1e5 or (0 < a < 1e-3)) else f"{v:.4f}".rstrip("0").rstrip(".") if a < 1000 else f"{v:.2f}"
    return str(v)


def _table(df: pd.DataFrame, col_widths=None, max_rows=None) -> Table:
    df = df if max_rows is None else df.head(max_rows)
    data = [[Paragraph(esc(c), S["cellb"]) for c in df.columns]]
    for rec in df.itertuples(index=False):
        data.append([Paragraph(_indent(esc(_fmt(v, str(c)))), S["cell"]) for v, c in zip(rec, df.columns)])
    if col_widths is None and len(df.columns) >= 4:
        first = 0.30 * WIDTH
        col_widths = [first] + [(WIDTH - first) / (len(df.columns) - 1)] * (len(df.columns) - 1)
    t = Table(data, colWidths=col_widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HEADBG),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, RULE),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def _indent(text: str) -> str:
    """Keep leading-space indentation (ANOVA sub-rows); Paragraph would collapse it."""
    n = len(text) - len(text.lstrip(" "))
    return "&nbsp;" * (2 * n) + text.lstrip(" ") if n else text


def _p_text(p: float) -> str:
    return "p < 0.0001" if p < 1e-4 else f"p = {p:.4f}"


def _anova_df(tab) -> pd.DataFrame:
    return tab.to_frame().drop(columns=["Error term"])


def _bullets(lines):
    return [Paragraph("• " + esc(ln), S["body"]) for ln in lines]


def interpretation(ctx: ReportContext, trait: str) -> list[str]:
    tr = ctx.result[trait]
    alpha = ctx.result.provenance.spec.get("alpha", 0.05)
    out = []
    # Only tests of adjusted effects (audit D3). A row "ignoring" other terms still
    # contains their effects, so it is not a test of that factor; for blocks the
    # valid test is the one eliminating treatments (second table when present).
    rows = [r for tab in tr.anova for r in tab.rows]
    for r in rows:
        name = r.source.strip()
        if (r.f is None or "ignoring" in name or name.startswith(("Test and", "Total", "Error"))):
            continue
        sig = "statistically significant" if r.p < alpha else "not statistically significant"
        out.append(f"{name}: {sig} at α = {alpha} (F({r.df}, {tr.error_df}) = {r.f:.3f}, "
                   f"{_p_text(r.p)}).")
    if any(f.code in ("ZERO_ERROR_VARIANCE", "CONSTANT_TRAIT") for f in tr.flags):
        out.append("No F-tests are reported: the error variance is zero up to rounding (see warnings).")
    out.append(f"Coefficient of variation: {tr.cv_percent:.2f}% (error df = {tr.error_df}).")
    vcs = tr.variance_components
    if vcs:
        v = vcs[0]
        out.append(f"Variance components ({v.method.split('(')[0].strip()}): σ²g = {_fmt(v.sigma2_g)}, "
                   f"σ²e = {_fmt(v.sigma2_e)}, σ²p = {_fmt(v.sigma2_p)} ({v.basis}).")
        if v.sigma2_g < 0:
            out.append("σ²g is negative: the genotype mean square is smaller than the error mean "
                       "square. Ratios that use σ²g are not interpretable for this trait.")
    diag = svc.diagnostics_table(ctx.result, trait)
    low = diag[diag["p"] < 0.05]
    if len(low):
        out.append("Diagnostics suggesting assumption problems (p < 0.05): " + "; ".join(low["Test"]) +
                   ". Examine the residual plots and consider a transformation.")
    else:
        out.append("No diagnostic screening test was significant at 0.05. These tests have "
                   "limited power, so this does not show that the assumptions hold.")
    if any(f.severity.value != "info" for f in tr.flags):
        out.append("See the warnings below before interpreting this trait.")
    return out


def _on_page(canvas, doc, ctx: ReportContext):
    canvas.saveState()
    canvas.setFont("DejaVu", 7)
    canvas.setFillColor(INK2)
    left = f"BreederLab · {ctx.project}" + ("  ·  SIMULATED EXAMPLE DATA" if ctx.is_example else "")
    canvas.drawString(18 * mm, 10 * mm, left)
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"page {doc.page}")
    canvas.restoreState()


def build_pdf(ctx: ReportContext) -> bytes:
    res = ctx.result
    m = METHODS[ctx.design]
    st = []
    st.append(Paragraph("BreederLab analysis report", S["title"]))
    st.append(P(f"{ctx.project} · {m['title']}"))
    if ctx.is_example:
        st.append(Paragraph(svc.EXAMPLE_NOTE, S["warn"]))
    ident = pd.DataFrame([
        ("Data file", ctx.source.get("filename", "")), ("Sheet", ctx.source.get("sheet") or "—"),
        ("Rows × columns", f"{ctx.source.get('rows', len(ctx.data))} × {ctx.source.get('columns', ctx.data.shape[1])}"),
        ("File SHA-256", ctx.source.get("file_sha256", "")),
        ("Analysed data SHA-256", res.provenance.data_sha256),
        ("Generated (UTC)", res.provenance.timestamp_utc),
        ("Engine", f"BreederLab {res.provenance.engine_version} (Python {res.provenance.python_version}, "
                   f"NumPy {res.provenance.numpy_version}, SciPy {res.provenance.scipy_version})"),
    ] + ([("Prepared by", ctx.author)] if ctx.author else []), columns=["Item", "Value"])
    st += [Spacer(1, 4), _table(ident, [40 * mm, WIDTH - 40 * mm])]

    st.append(Paragraph("1. Summary of traits", S["h1"]))
    summ = svc.trait_summary(res)
    st.append(_table(summ))
    st.append(Paragraph("σ²: default estimator, plot basis. 'Warnings' counts flags of warning or "
                        "blocking severity.", S["small"]))

    st.append(Paragraph("2. Methods", S["h1"]))
    st.append(Paragraph("Model", S["h2"]))
    st.append(P(m["model"]))
    st.append(Paragraph("Fixed and random effects", S["h2"]))
    st += _bullets(m["effects"])
    st.append(Paragraph("Formulas", S["h2"]))
    st += _bullets(m["formulas"])
    st.append(Paragraph("Assumptions", S["h2"]))
    st += _bullets(m["assumptions"])
    st.append(Paragraph("Diagnostics", S["h2"]))
    st += _bullets(DIAGNOSTICS_TEXT)
    st.append(Paragraph("Data handling", S["h2"]))
    st += _bullets(DATA_HANDLING_TEXT)

    for k, (t, tr) in enumerate(res.traits.items(), start=3):
        st.append(PageBreak())
        st.append(P(f"{k}. {t}", "h1"))
        st.append(Paragraph(f"n = {tr.n_obs} plots · grand mean = {_fmt(tr.grand_mean)} · "
                            f"CV = {tr.cv_percent:.2f}% · error df = {tr.error_df} · "
                            f"MS error = {_fmt(tr.error_ms)}", S["small"]))
        st.append(Paragraph("Interpretation", S["h2"]))
        st += _bullets(interpretation(ctx, t))
        for tab in tr.anova:
            st.append(KeepTogether([P(tab.title, "h2"), _table(_anova_df(tab)),
                                    P(f"Sums of squares: {tab.ss_type}. {tab.note}", "small")]))
        se = tr.standard_errors.drop(columns=[c for c in ("alpha",) if c in tr.standard_errors])
        st.append(KeepTogether([Paragraph(f"Standard errors and critical differences (α = "
                                          f"{tr.standard_errors['alpha'].iloc[0]})", S["h2"]), _table(se)]))
        vct = svc.variance_components_table(res, t).drop(columns=["MS (genotype) from"])
        st.append(KeepTogether([Paragraph("Variance components", S["h2"]), _table(vct)]))
        st.append(KeepTogether([Paragraph("Diagnostics", S["h2"]), _table(svc.diagnostics_table(res, t))]))
        if tr.flags:
            st.append(Paragraph("Warnings", S["h2"]))
            st += _bullets([f"[{f.severity.value}] {f.code}: {f.message}" for f in tr.flags])
        st.append(Spacer(1, 6))
        rk = ranking_png(tr)
        st.append(Image(io.BytesIO(rk), width=WIDTH, height=WIDTH * _aspect(rk), kind="proportional"))
        rp = residual_png(tr)
        st.append(Image(io.BytesIO(rp), width=WIDTH, height=WIDTH * _aspect(rp), kind="proportional"))
        mean_col = "adjusted_mean" if "adjusted_mean" in tr.means else "ls_mean"
        top = tr.means.sort_values(mean_col, ascending=False)
        st.append(KeepTogether([Paragraph("Highest means (top 15; the full table is in the Excel "
                                          "export)", S["h2"]), _table(top, max_rows=15)]))

    st.append(PageBreak())
    st.append(Paragraph("Appendix A. All warnings", S["h1"]))
    ft = svc.flags_table(res)
    st.append(_table(ft) if len(ft) else Paragraph("No warnings.", S["body"]))
    if ctx.validation_flags:
        st.append(Paragraph("Data validation", S["h2"]))
        st += _bullets([f"[{f.severity.value}] {f.code}: {f.message}" + (f" ({f.trait})" if f.trait else "")
                        for f in ctx.validation_flags])
    st.append(Paragraph("Appendix B. Settings and provenance", S["h1"]))
    prov = asdict(res.provenance)
    spec = prov.pop("spec")
    st.append(_table(pd.DataFrame({"Setting": list(spec), "Value": [str(v) for v in spec.values()]})))
    st.append(Spacer(1, 6))
    st.append(_table(pd.DataFrame({"Item": list(prov), "Value": [str(v) for v in prov.values()]})))
    st.append(Paragraph("Data transformations (audit log)", S["h2"]))
    st.append(_table(pd.DataFrame(ctx.transform_log)) if ctx.transform_log
              else Paragraph("None: the uploaded data were analysed as read.", S["body"]))

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                            bottomMargin=18 * mm, title=f"BreederLab report: {ctx.project}",
                            author=ctx.author or "BreederLab")
    doc.build(st, onFirstPage=lambda c, d: _on_page(c, d, ctx), onLaterPages=lambda c, d: _on_page(c, d, ctx))
    return buf.getvalue()


def _aspect(png: bytes) -> float:
    from PIL import Image as PILImage

    with PILImage.open(io.BytesIO(png)) as im:
        return im.height / im.width
