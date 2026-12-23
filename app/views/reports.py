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
             "so the report matches what you see.", icon=":material/block:")
    st.stop()
if st.session_state.is_example:
    ui.simulated_banner()

st.text_input("Prepared by (optional, printed in the PDF)", key="author")
from breederlab.services import analysis as svc  # noqa: E402

ss = st.session_state
include_extra = st.toggle("Include genetic parameters, correlations, path analysis, PCA and clustering",
                          value=True, help="Uses the choices made on those pages (or their defaults).")
extras: dict = {}
if include_extra:
    with st.spinner("Computing genetic parameters and multi-trait analyses…"):
        traits = list(state.choice("mv_traits") or res.traits)
        extras = state.cached_report_extras(
            ss.result_key, tuple(traits), float(state.choice("gp_k", svc.gpmod.DEFAULT_K)), state.choice("gp_vc"),
            state.choice("path_dep"), tuple(state.choice("path_preds") or ()), state.choice("path_matrix", "genotypic"),
            int(state.choice("ward_k", 4)), state.choice("ward_dist", "standardised Euclidean"), bool(state.choice("mv_scale", True)),
            _df=state.analysis_data(), design=ss.design, spec_json=state.current_spec_json(), _result=res)
    for note in extras.get("notes", []):
        st.caption(f"Not in report: {note}")
ctx = ReportContext(
    project=st.session_state.project_name, design=st.session_state.design, result=res,
    data=state.analysis_data(), source=state.source_info(),
    transform_log=st.session_state.transform_log.as_records(),
    validation_flags=st.session_state.get("validation_flags", []),
    is_example=st.session_state.is_example, author=st.session_state.author, extras=extras)
report_key = f"{ss.result_key}|{include_extra}|{sorted((k, str(v)) for k, v in ss.get('report_choices', {}).items())}"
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
    cells = ctx.data.size + sum(tr.means.size for tr in res.traits.values())
    large = cells > 100_000  # building takes several seconds: only when asked for
    if large and st.button("Build Excel", width="stretch"):
        ss.xlsx_ready = report_key
    if not large or ss.get("xlsx_ready") == report_key:
        with st.spinner("Building workbook…"):
            xls = _excel(report_key, ctx.project, ctx)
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
            pdf = _pdf(report_key, ctx.project, ctx.author, ctx)
        st.download_button("Download PDF", pdf, f"{stem}.pdf", "application/pdf", type="primary",
                           width="stretch")

st.caption("Both files are generated from the current results only. Numbers in the workbook stay "
           "numeric, so they remain usable in further calculations.")
