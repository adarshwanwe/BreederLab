import streamlit as st

import state
import ui
from breederlab.genetic_parameters import variability as gpm
from breederlab.services import analysis as svc
from breederlab.visualization import plots

ui.page_header("Genetic parameters", "GCV, PCV, broad-sense heritability and genetic advance for every trait.")
res, data, _ = state.require_current_result()
if st.session_state.is_example:
    ui.simulated_banner()

labels = svc.vc_method_labels(res)
c1, c2, c3 = st.columns([1.3, 1, 1])
vc = c1.selectbox("Variance components", labels, key="gp_vc",
                  help="The first option is the default for this design. Alternatives are shown for comparison.")
mode = c2.radio("Selection intensity", ["5% (k = 2.06)", "Other proportion"], key="gp_kmode")
if mode == "Other proportion":
    p = c2.number_input("Selected proportion (%)", 0.1, 50.0, 5.0, 0.5, key="gp_p") / 100
    finite = c3.toggle("Correct for a finite number of genotypes", key="gp_finite",
                       help="Exact expected selection differential for selecting the best m of N "
                            "genotypes (normal order statistics). Matters when N is small.")
    if finite:
        N = int(svc.adjusted_means_matrix(res, [next(iter(res.traits))]).dropna().shape[0])
        m = max(1, round(p * N))
        k = gpm.selection_intensity_finite(m, N)
        c3.caption(f"Selecting {m} of {N} genotypes: k = {k:.4f} (infinite population: "
                   f"{gpm.selection_intensity(p):.4f})")
    else:
        k = gpm.selection_intensity(p)
        c3.caption(f"k = φ(z)/p = {k:.4f}")
else:
    k = gpm.DEFAULT_K
st.session_state.gp_k = k
state.remember(gp_k=float(k), gp_vc=vc)

tab, flags, rows = svc.genetic_parameters(res, k=k, vc_method=vc)
st.subheader("Table")
ui.table(tab.drop(columns=["Variance components", "Basis", "Mean basis"]))
st.caption(f"k = {k:.4f}. Mean: {rows[0].mean_basis if rows else ''}. Variance components: {vc}; basis: "
           f"{rows[0].vc_basis if rows else ''}. Classes: GCV/PCV and GAM <10 low, 10–20 moderate, >20 high; "
           "h² <30% low, 30–60% moderate, >60% high.")
st.download_button("Download table (CSV)", svc.safe_csv(tab).encode(), "genetic_parameters.csv", "text/csv")
if flags:
    ui.flags(flags)
st.plotly_chart(plots.genetic_parameters_figure(tab), width="stretch", config={"displaylogo": False})
with st.expander("Formulas"):
    ui.formula("GCV = 100·√σ²g / x̄    PCV = 100·√σ²p / x̄    ECV = 100·√σ²e / x̄")
    ui.formula("h² = σ²g / σ²p    GA = k·√σ²p·h²    GAM = 100·GA / x̄")
    st.caption("Burton (1952); Burton & DeVane (1953); Hanson et al. (1956); Johnson et al. (1955); "
               "Sivasubramanian & Madhavamenon (1973); Robinson et al. (1949). A negative σ²g is reported "
               "but used as 0; nothing is computed when σ²p ≤ 0.")
