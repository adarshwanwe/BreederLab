import streamlit as st

import state
import ui
from breederlab.core.exceptions import BreederLabError
from breederlab.services import analysis as svc
from breederlab.visualization import plots

ui.page_header("Association", "Genotypic, phenotypic and environmental correlations, and path coefficient analysis.")
res, data, spec_json = state.require_current_result()
if st.session_state.is_example:
    ui.simulated_banner()
all_traits = list(res.traits)
if len(all_traits) < 2:
    st.info("Analyse at least two traits to compute correlations.")
    st.stop()
traits = st.multiselect("Traits", all_traits, default=st.session_state.get("assoc_traits") or all_traits,
                        key="assoc_traits")
if len(traits) < 2:
    st.stop()
try:
    cov, corr = state.cached_association(st.session_state.result_key, tuple(traits), data,
                                         st.session_state.design, spec_json, res)
except BreederLabError as exc:
    st.error(str(exc))
    st.stop()
st.caption(f"Analysis of covariance on {cov.n_plots} plots with all selected traits observed "
           f"({cov.basis}; df genotypes {cov.df_g}, error {cov.df_e}; k = {cov.k:.4f}).")
ui.flags(list(corr.flags), "No issues with the covariance analysis.")

tg, tp, te, tm, tpath = st.tabs(["Genotypic", "Phenotypic", "Environmental", "Adjusted means", "Path analysis"])
cfg = {"displaylogo": False}
with tg:
    st.plotly_chart(plots.correlation_heatmap(corr.rg, "Genotypic correlations (r_g)"), width="stretch", config=cfg)
    ui.table(svc.correlation_table(corr, "genotypic"))
    st.caption("r_g has no exact test, so no p-values are given. Values outside ±1 are shown as estimated and "
               "flagged.")
with tp:
    st.plotly_chart(plots.correlation_heatmap(corr.rp, "Phenotypic correlations (r_p)", corr.rp_p),
                    width="stretch", config=cfg)
    ui.table(svc.correlation_table(corr, "phenotypic"))
    st.caption(f"* p < 0.05, ** p < 0.01 (t-test on n_g − 2 = {corr.n_genotypes - 2} df).")
with te:
    st.plotly_chart(plots.correlation_heatmap(corr.re, "Environmental (error) correlations (r_e)"),
                    width="stretch", config=cfg)
    ui.table(svc.correlation_table(corr, "environmental"))
with tm:
    st.plotly_chart(plots.correlation_heatmap(corr.means_r, "Pearson correlations of adjusted means",
                                              corr.means_p), width="stretch", config=cfg)
    ui.table(svc.correlation_table(corr, "means"))
    st.caption(f"{corr.n_genotypes} genotypes" + (" (test entries only)" if st.session_state.design == "augmented"
                                                  else "") + ". * p < 0.05, ** p < 0.01.")
with tpath:
    default_dep = next((t for t in traits if "yield" in t.lower() or t.upper().startswith("SYP")), traits[-1])
    c1, c2 = st.columns([1, 2])
    dep = c1.selectbox("Dependent trait", traits, index=traits.index(st.session_state.get("path_dep", default_dep))
                       if st.session_state.get("path_dep", default_dep) in traits else 0, key="path_dep")
    matrix = c1.radio("Correlation matrix", ["genotypic", "phenotypic"], key="path_matrix", horizontal=True)
    preds = c2.multiselect("Causal (independent) traits", [t for t in traits if t != dep],
                           default=[t for t in traits if t != dep], key="path_preds")
    state.remember(path_dep=dep, path_matrix=matrix, path_preds=tuple(preds))
    if preds:
        pr = svc.path(corr, dep, preds, matrix)
        ui.flags(list(pr.flags), "Matrix is positive definite; no multicollinearity warnings.")
        if pr.computed:
            m1, m2, m3 = st.columns(3)
            m1.metric("Residual effect", f"{pr.residual:.4f}")
            m2.metric("R²", f"{pr.r_squared:.4f}")
            m3.metric("Condition number", f"{pr.condition_number:.1f}")
            st.markdown("**Direct (diagonal) and indirect effects**: row = trait, column = via which trait")
            ui.table(pr.effects.reset_index().rename(columns={"index": "Trait"}))
            st.plotly_chart(plots.path_figure(pr.direct, dep, pr.residual), width="stretch", config=cfg)
            st.caption("Dewey & Lu (1959). Magnitude classes (Lenka & Mishra 1973): <0.10 negligible, "
                       "0.10–0.19 low, 0.20–0.29 moderate, 0.30–0.99 high, ≥1 very high.")
