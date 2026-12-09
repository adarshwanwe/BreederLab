import re

import streamlit as st

import state
import ui
from breederlab.reporting.context import ReportContext
from breederlab.reporting.excel import build_workbook
from breederlab.reporting.pdf import build_pdf

ui.page_header("Reports", "Download the complete analysis as an Excel workbook or a PDF report.")

res = st.session_state.result
if res is None:
    st.info("No analysis yet.")
    st.page_link("views/design.py", label="Go to Design & analysis", icon=":material/arrow_back:")
    st.stop()
current = state.result_is_current()
if not current:
    st.error("The data or settings changed after the last run. Re-run the analysis before exporting, "
             "so the report matches what you see.", icon="⛔")
    st.stop()
if st.session_state.is_example:
    ui.simulated_banner()

st.text_input("Prepared by (optional, printed in the PDF)", key="author")
ctx = ReportContext(
    project=st.session_state.project_name, design=st.session_state.design, result=res,
    data=state.analysis_data(), source=state.source_info(),
    transform_log=st.session_state.transform_log.as_records(),
    validation_flags=st.session_state.get("validation_flags", []),
    is_example=st.session_state.is_example, author=st.session_state.author)
stem = re.sub(r"[^A-Za-z0-9_-]+", "_", st.session_state.project_name).strip("_") or "breederlab"
if st.session_state.is_example:
    stem += "_SIMULATED"


@st.cache_data(show_spinner=False, max_entries=8)
def _excel(key: str, project: str, _ctx: ReportContext) -> bytes:
    return build_workbook(_ctx)


@st.cache_data(show_spinner=False, max_entries=8)
def _pdf(key: str, project: str, author: str, _ctx: ReportContext) -> bytes:
    return build_pdf(_ctx)


c1, c2 = st.columns(2, gap="large")
with c1:
    st.subheader("Excel workbook")
    st.markdown("- Trait summary and all warnings\n- One sheet per trait: ANOVA tables, SE(d)/CD, "
                "variance components, diagnostics\n- Sortable, filterable means for each trait\n"
                "- Methods, settings, provenance, change log, analysed data")
    with st.spinner("Building workbook…"):
        xls = _excel(st.session_state.result_key, ctx.project, ctx)
    st.download_button("Download Excel (.xlsx)", xls, f"{stem}.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       type="primary", width="stretch")
with c2:
    st.subheader("PDF report")
    st.markdown("- Data identity (file and data hashes)\n- Methods: model, fixed and random effects, formulas, "
                "assumptions\n- Per trait: interpretation, ANOVA, comparisons, variance components, "
                "diagnostics, figures\n- Appendix: warnings, settings, provenance")
    if st.button("Build PDF", width="stretch"):
        st.session_state.pdf_ready = True
    if st.session_state.get("pdf_ready"):
        with st.spinner("Building PDF…"):
            pdf = _pdf(st.session_state.result_key, ctx.project, ctx.author, ctx)
        st.download_button("Download PDF", pdf, f"{stem}.pdf", "application/pdf", type="primary",
                           width="stretch")

st.caption("Both files are generated from the current results only. Numbers in the workbook stay "
           "numeric, so they remain usable in further calculations.")
