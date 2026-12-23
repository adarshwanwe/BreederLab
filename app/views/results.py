import streamlit as st

import state
import ui
from breederlab.services import analysis as svc

ui.page_header("Results", "ANOVA, adjusted means, comparisons, variance components and diagnostics.")

res = st.session_state.result
if res is None:
    st.info("No analysis yet.")
    st.page_link("views/design.py", label="Go to Design & analysis", icon=":material/arrow_back:")
    st.stop()
if not state.result_is_current():
    st.warning("These results are from an earlier run: the data or settings have changed since. "
               "Re-run on the Design & analysis page.", icon=":material/warning:")
if st.session_state.is_example:
    ui.simulated_banner()

design = st.session_state.design
st.markdown(f"**{svc.DESIGNS[design].label}** · model `{res.model}`")

st.subheader("All traits")
ui.table(svc.trait_summary(res))
st.caption("σ²: default estimator (see the Variance components tab), plot basis. The F-test is for "
           "genotypes (CRD, RCBD, alpha lattice) or treatments eliminating blocks (augmented). Warnings counts flags of "
           "warning or blocking severity.")
if res.flags:
    with st.expander(f"Design-level notes ({len(res.flags)})", expanded=True):
        ui.flags(list(res.flags))

st.divider()
trait = st.selectbox("Trait", list(res.traits), key="results_trait")
tr = res[trait]
c = st.columns(5)
c[0].metric("Plots analysed", tr.n_obs)
c[1].metric("Grand mean", f"{tr.grand_mean:.4g}")
c[2].metric("CV %", f"{tr.cv_percent:.2f}")
c[3].metric("Error df", tr.error_df)
c[4].metric("MS error", f"{tr.error_ms:.4g}")

n_flag = sum(f.severity.value != "info" for f in tr.flags)
tabs = st.tabs(["ANOVA", "Means", "Comparisons", "Variance components", "Diagnostics",
                f"Warnings ({n_flag})" if n_flag else "Warnings"])
with tabs[0]:
    for tab in tr.anova:
        ui.anova_table(tab)
    st.caption("Effects: " + "; ".join(f"{k}: {v}" for k, v in res.effects.items()))

with tabs[1]:
    m = tr.means
    q = st.text_input("Filter entries", placeholder="type part of a name", key="means_filter")
    lab = "entry" if "entry" in m else "genotype"
    show = m[m[lab].astype(str).str.contains(q, case=False, regex=False)] if q else m
    ui.table(show, height=460)
    st.caption("Least-squares (adjusted) means. With missing data or an augmented design they "
               "differ from raw means. NaN marks a mean that is not estimable from the data.")
    st.download_button("Download means (CSV)", svc.safe_csv(m).encode(), f"{trait}_means.csv", "text/csv")
    if "block_effects" in tr.extra:
        st.markdown("**Block effects** (estimated from checks; sum to zero)")
        ui.table(tr.extra["block_effects"])

with tabs[2]:
    ui.table(tr.standard_errors)
    alpha = tr.standard_errors["alpha"].iloc[0]
    st.caption(f"CD = t(α/2, error df) × SE(d) at α = {alpha}. CD applies to planned pairwise "
               "comparisons; comparing many pairs inflates the error rate.")

with tabs[3]:
    ui.table(svc.variance_components_table(res, trait))
    st.caption("Genotypes / test entries treated as random. The first row is the default estimator. "
               "Other rows show alternative conventions for comparison. A negative σ²g is reported as "
               "estimated and flagged.")

with tabs[4]:
    ui.table(svc.diagnostics_table(res, trait))
    st.caption("Screening tests with limited power when error df are few. See the residual plots on "
               "the Plots page.")
    r = tr.extra["residuals"]
    big = r[r["studentized"].abs() > 3]
    if len(big):
        st.markdown("**Plots with |studentized residual| > 3**: check them against field records.")
        ui.table(big)

with tabs[5]:
    ui.flags(list(tr.flags))

st.page_link("views/plots.py", label="Next: plots", icon=":material/arrow_forward:")
