import streamlit as st

import state
import ui
from breederlab.services import analysis as svc
from breederlab.visualization import plots

ui.page_header("Plots", "Interactive figures. Hover for values; use the toolbar to zoom or save as PNG.")

res = st.session_state.result
if res is None:
    st.info("No analysis yet.")
    st.page_link("views/design.py", label="Go to Design & analysis", icon=":material/arrow_back:")
    st.stop()
if not state.result_is_current():
    st.warning("Figures show an earlier run; data or settings have changed since.", icon=":material/warning:")
if st.session_state.is_example:
    ui.simulated_banner()

design = st.session_state.design
data = state.analysis_data()
roles = st.session_state.roles
trait = st.selectbox("Trait", list(res.traits), key="plots_trait")
tr = res[trait]
cfg = {"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 3, "filename": f"breederlab_{trait}"}}

t1, t2, t3, t4 = st.tabs(["Ranking", "Distribution", "Residuals", "Variance components"])
with t1:
    n_all = int(tr.means.iloc[:, 0].size)
    c1, c2 = st.columns([3, 1])
    top = c1.slider("Show top entries", 5, min(n_all, 200), min(n_all, 40), key="rank_top") if n_all > 5 else n_all
    asc = c2.toggle("Lowest first", key="rank_asc",
                    help="For traits where lower is better (e.g. days to flowering).")
    st.plotly_chart(plots.ranking_figure(tr, design, top_n=top if top < n_all else None, ascending=asc),
                    config=cfg, width="stretch")
    st.caption("Bars show ± 1 SE of each adjusted mean, not a significance test. Use the CD on the "
               "Results page for pairwise comparisons."
               + (" Checks are always shown." if design == "augmented" else "")
               + (f" Up to 200 of the {n_all:,} entries can be drawn; the Results page lists all." if n_all > 200 else ""))
with t2:
    st.plotly_chart(plots.distribution_figure(data, trait), config=cfg, width="stretch")
    if design == "crd":
        by = plots.by_block_figure(data, trait, roles["entity"], what="genotype")
    elif roles.get("block"):
        by = plots.by_block_figure(data, trait, roles["block"],
                                   svc.check_mask(data, state.current_spec()) if design == "augmented" else None)
    else:
        by = None  # augmented design without blocks
    if by is not None:
        st.plotly_chart(by, config=cfg, width="stretch")
    if "block_effects" in tr.extra:
        st.plotly_chart(plots.block_effects_figure(tr), config=cfg, width="stretch")
with t3:
    st.plotly_chart(plots.residual_figures(tr), config=cfg, width="stretch")
    st.caption("Look for funnels (unequal variance), curvature (non-additivity) and points beyond ±3."
               + (" Check plots only: unreplicated test entries have leverage 1 and carry no residual "
                  "information." if design == "augmented" else ""))
with t4:
    st.plotly_chart(plots.variance_components_figure(res), config=cfg, width="stretch")
    st.caption("Separate panels per trait because the traits are on different scales.")
