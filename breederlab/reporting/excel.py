"""Excel workbook export (openpyxl). Values are written as numbers, never as
formatted text, so they stay usable for further calculation."""

from __future__ import annotations

import io
import re
from dataclasses import asdict

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from breederlab.reporting.context import ReportContext
from breederlab.reporting.methods_text import DATA_HANDLING_TEXT, DIAGNOSTICS_TEXT, METHODS
from breederlab.services import analysis as svc

HEAD_FILL = PatternFill("solid", fgColor="EEF2F7")
TITLE = Font(bold=True, size=13, color="1F2A37")
SUB = Font(bold=True, size=11, color="1F2A37")
HEAD = Font(bold=True, color="1F2A37")
NOTE = Font(italic=True, color="666666")
WARN = Font(bold=True, color="B42318")
THIN = Border(bottom=Side(style="thin", color="C9D2DE"))
NUM = "0.0000"
P_FMT = '[<0.0001]"<0.0001";0.0000'


def _text(ws, row: int, col: int, value):
    """Write a cell; text is always stored as text (audit D8).

    openpyxl turns any string starting with '=' into a formula, so a genotype label or
    filename such as '=HYPERLINK(...)' or a DDE payload would become live in Excel.
    """
    cell = ws.cell(row, col, value)
    if isinstance(value, str) and value.startswith("="):
        cell.data_type = "s"
    return cell


def _sheet_name(prefix: str, name: str, used: set) -> str:
    base = re.sub(r"[\[\]\*\?/\\:]", "_", f"{prefix}{name}")[:31]
    out, i = base, 2
    while out in used:
        out = f"{base[:28]}~{i}"
        i += 1
    used.add(out)
    return out


def _write_df(ws, df: pd.DataFrame, row: int, title: str | None = None, note: str | None = None,
              p_cols=("p", "p (genotypes)", "Pr(>F)")) -> int:
    if title:
        _text(ws, row, 1, title).font = SUB
        row += 1
    if note:
        _text(ws, row, 1, note).font = NOTE
        row += 1
    for j, c in enumerate(df.columns, start=1):
        cell = _text(ws, row, j, str(c))
        cell.font, cell.fill, cell.border = HEAD, HEAD_FILL, THIN
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    for i, rec in enumerate(df.itertuples(index=False), start=row + 1):
        for j, v in enumerate(rec, start=1):
            if isinstance(v, (float, np.floating)):
                v = None if not np.isfinite(v) else float(v)
                cell = _text(ws, i, j, v)
                cell.number_format = P_FMT if df.columns[j - 1] in p_cols else NUM
            elif isinstance(v, (np.integer,)):
                _text(ws, i, j, int(v))
            elif isinstance(v, (bool, np.bool_)):
                _text(ws, i, j, bool(v))
            elif v is None or (not isinstance(v, (str, int)) and pd.isna(v)):
                _text(ws, i, j, None)
            else:
                _text(ws, i, j, v if isinstance(v, (int, str)) else str(v))
    return row + len(df) + 2


def _autowidth(ws, max_width=60):
    widths = {}
    for row in ws.iter_rows():
        for c in row:
            if c.value is not None:
                widths[c.column] = max(widths.get(c.column, 0), min(max_width, len(str(c.value)) + 2))
    for col, w in widths.items():
        ws.column_dimensions[get_column_letter(col)].width = max(9, w)


def _text_block(ws, row: int, title: str, lines: list[str]) -> int:
    _text(ws, row, 1, title).font = SUB
    row += 1
    for ln in lines:
        c = _text(ws, row, 1, ln)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        row += 1
    return row + 1


def build_workbook(ctx: ReportContext) -> bytes:
    res = ctx.result
    wb = Workbook()
    used: set = set()

    # Summary
    ws = wb.active
    ws.title = _sheet_name("", "Summary", used)
    _text(ws, 1, 1, f"BreederLab analysis: {ctx.project}").font = TITLE
    r = 2
    if ctx.is_example:
        _text(ws, r, 1, svc.EXAMPLE_NOTE).font = WARN
        r += 1
    info = [("Design", METHODS[ctx.design]["title"]), ("Model", res.model),
            ("Data file", ctx.source.get("filename", "")), ("Sheet", ctx.source.get("sheet") or ""),
            ("File SHA-256", ctx.source.get("file_sha256", "")),
            ("Analysed data SHA-256", res.provenance.data_sha256),
            ("Engine version", res.provenance.engine_version), ("Generated (UTC)", res.provenance.timestamp_utc)]
    for k, v in info:
        _text(ws, r, 1, k).font = HEAD
        _text(ws, r, 2, str(v))
        r += 1
    r += 1
    r = _write_df(ws, svc.trait_summary(res), r, "Trait summary",
                  "σ² values: default estimator, plot basis. Genotypes random for variance components.")
    r = _write_df(ws, svc.flags_table(res), r, "Warnings and notes")
    _autowidth(ws)

    # per trait
    for t, tr in res.traits.items():
        ws = wb.create_sheet(_sheet_name("", t, used))
        _text(ws, 1, 1, f"{t}").font = TITLE
        _text(ws, 2, 1, f"n = {tr.n_obs}; grand mean = {tr.grand_mean:.4f}; CV% = {tr.cv_percent:.2f}; "
                      f"error df = {tr.error_df}; MS error = {tr.error_ms:.6g}").font = NOTE
        r = 4
        for tab in tr.anova:
            r = _write_df(ws, tab.to_frame(), r, tab.title, f"SS: {tab.ss_type}. {tab.note}".strip())
        r = _write_df(ws, tr.standard_errors, r, "Standard errors of difference and critical difference")
        r = _write_df(ws, svc.variance_components_table(res, t), r, "Variance components")
        r = _write_df(ws, svc.diagnostics_table(res, t), r, "Model diagnostics (screening tests)")
        fl = pd.DataFrame([asdict(f) | {"severity": f.severity.value} for f in tr.flags])
        if len(fl):
            r = _write_df(ws, fl, r, "Warnings")
        _autowidth(ws)
        wm = wb.create_sheet(_sheet_name("Means ", t, used))
        _write_df(wm, tr.means, 1)
        wm.auto_filter.ref = wm.dimensions
        wm.freeze_panes = "A2"
        _autowidth(wm)
        if "block_effects" in tr.extra:
            _write_df(wm, tr.extra["block_effects"], 1 + len(tr.means) + 3, "Block effects (sum to zero)")

    # Methods
    ws = wb.create_sheet(_sheet_name("", "Methods", used))
    m = METHODS[ctx.design]
    _text(ws, 1, 1, m["title"]).font = TITLE
    r = _text_block(ws, 3, "Model", [m["model"]])
    r = _text_block(ws, r, "Fixed and random effects", m["effects"])
    r = _text_block(ws, r, "Formulas", m["formulas"])
    r = _text_block(ws, r, "Assumptions", m["assumptions"])
    r = _text_block(ws, r, "Diagnostics", DIAGNOSTICS_TEXT)
    r = _text_block(ws, r, "Data handling", DATA_HANDLING_TEXT)
    _text_block(ws, r, "References", m["references"])
    ws.column_dimensions["A"].width = 120

    # Settings & provenance
    ws = wb.create_sheet(_sheet_name("", "Settings & provenance", used))
    prov = asdict(res.provenance)
    spec = prov.pop("spec")
    r = _write_df(ws, pd.DataFrame({"Setting": list(spec), "Value": [str(v) for v in spec.values()]}), 1,
                  "Analysis settings")
    r = _write_df(ws, pd.DataFrame({"Item": list(prov), "Value": [str(v) for v in prov.values()]}), r,
                  "Provenance")
    r = _write_df(ws, pd.DataFrame(ctx.transform_log or [{"action": "(none)", "detail": "", "n_affected": 0}]),
                  r, "Data transformations (audit log)")
    if ctx.validation_flags:
        _write_df(ws, pd.DataFrame([{"severity": f.severity.value, "code": f.code, "trait": f.trait,
                                     "message": f.message} for f in ctx.validation_flags]), r,
                  "Data validation")
    _autowidth(ws)

    ws = wb.create_sheet(_sheet_name("", "Analysed data", used))
    _write_df(ws, ctx.data, 1)
    ws.freeze_panes = "A2"
    _autowidth(ws)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
