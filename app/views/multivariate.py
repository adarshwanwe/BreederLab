import pandas as pd
import streamlit as st

import state
import ui
from breederlab.core.exceptions import BreederLabError
from breederlab.services import analysis as svc
from breederlab.visualization import plots

ui.page_header("Multivariate", "Principal components, Mahalanobis D², Tocher and Ward clustering of genotypes.")
res, data, spec_json = state.require_current_result()
if st.session_state.is_example:
    ui.simulated_banner()
all_traits = list(res.traits)
if len(all_traits) < 2:
    st.info("Analyse at least two traits for multivariate analysis.")
    st.stop()
c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
traits = c1.multiselect("Traits", all_traits, default=st.session_state.get("mv_traits") or all_traits, key="mv_traits")
scale = c2.toggle("Standardise", value=True, key="mv_scale",
                  help="On: PCA of the correlation matrix, so every trait counts equally. Off: covariance matrix.")
ward_k = c3.slider("Ward clusters", 2, 8, 4, key="ward_k")
ward_dist = c4.radio("Ward distance", ["standardised Euclidean", "D²"], key="ward_dist")
state.remember(mv_traits=tuple(traits), mv_scale=bool(scale), ward_k=int(ward_k), ward_dist=ward_dist)
if len(traits) < 2:
    st.stop()
try:
    cov, _ = state.cached_association(st.session_state.result_key, tuple(traits), data,
                                      st.session_state.design, spec_json, res)
    mv = state.cached_multivariate(st.session_state.result_key, tuple(traits), scale, ward_k, ward_dist, cov, res)
except (BreederLabError, ValueError) as exc:
    st.error(str(exc))
    st.stop()
ui.flags(list(mv["flags"]) + list(mv["pca"].flags), "No issues.")
p = mv["pca"]


def _members(cr) -> pd.Series:
    """Names in each cluster, shortened for very large clusters."""
    def names(s):
        return ", ".join(map(str, s.index[:300])) + (f" … and {len(s) - 300:,} more" if len(s) > 300 else "")
    return cr.membership.groupby(cr.membership).apply(names)


def _membership_csv(cr) -> bytes:
    return svc.safe_csv(pd.DataFrame({"genotype": cr.membership.index.astype(str),
                                      "cluster": cr.membership.to_numpy()})).encode()


def _largest_only(cr) -> None:
    if len(cr.intra_inter) < len(cr.sizes):
        st.caption(f"The {len(cr.intra_inter)} largest of {len(cr.sizes):,} clusters.")


cfg = {"displaylogo": False}
t1, t2, t3 = st.tabs(["PCA", "D² and Tocher", "Ward clustering"])
with t1:
    ui.table(p.summary())
    st.plotly_chart(plots.scree_figure(p.summary()), width="stretch", config=cfg)
    pcs = list(p.scores.columns)
    a, b = st.columns(2)
    xa = a.selectbox("Horizontal axis", pcs, 0, key="bi_a")
    yb = b.selectbox("Vertical axis", pcs, 1 if len(pcs) > 1 else 0, key="bi_b")
    st.plotly_chart(plots.biplot_figure(p.scores, p.loadings, p.proportion, pcs.index(xa), pcs.index(yb),
                                        mv["ward"].membership), width="stretch", config=cfg)
    st.markdown("**Loadings (eigenvectors)**")
    ui.table(p.loadings.reset_index().rename(columns={"index": "Trait"}))
    st.caption(("Correlation matrix (standardised traits)" if scale else "Covariance matrix") +
               f"; {len(p.genotypes)} genotypes. Kaiser criterion: eigenvalue > 1. Signs are arbitrary; the "
               "largest loading of each component is made positive. Points coloured by Ward cluster.")
    st.download_button("Download PC scores (CSV)", svc.safe_csv(p.scores.reset_index()).encode(), "pca_scores.csv")
with t2:
    if "tocher" not in mv:
        st.info("D² needs a non-singular error dispersion matrix (see the warning above).")
    else:
        tc = mv["tocher"]
        st.markdown(f"**Tocher's method**: {len(tc.sizes)} clusters (θ = {mv['tocher_theta']:.3f}, the largest "
                    "nearest-neighbour D²)")
        memb = _members(tc)
        ui.table(pd.DataFrame({"Cluster": [f"Cluster {c}" for c in memb.index], "Size": tc.sizes.to_numpy(),
                                   "Genotypes": memb.to_numpy()}))
        st.markdown("**Average intra-cluster (diagonal) and inter-cluster D²**")
        _largest_only(tc)
        ui.table(tc.intra_inter.reset_index().rename(columns={"index": ""}))
        st.markdown("**Cluster means**")
        ui.table(tc.cluster_means.reset_index().rename(columns={"index": "Cluster"}))
        st.markdown("**Contribution of traits to divergence** (Singh 1981)")
        ui.table(mv["contribution"])
        st.caption("D² = (x̄ᵢ − x̄ⱼ)′ W⁻¹ (x̄ᵢ − x̄ⱼ), W = error variance–covariance matrix (Mahalanobis 1936; Rao "
                   "1952). The contribution ranking uses Rao's transformed (uncorrelated) variables, which depend "
                   "on trait order.")
        c1, c2 = st.columns(2)
        c1.download_button("Download cluster membership (CSV)", _membership_csv(tc), "tocher_clusters.csv")
        if "D2" in mv:
            c2.download_button("Download D² matrix (CSV)", state.memo(
                "d2csv", (st.session_state.result_key, tuple(traits)),
                lambda: svc.safe_csv(mv["D2"].reset_index()).encode()), "D2_matrix.csv")
        else:
            c2.caption(f"The D² matrix is offered for up to {svc.MAX_D2_MATRIX:,} genotypes; this trial has "
                       f"{len(mv['means']):,}. Clusters and distances above use all of them.")
with t3:
    w = mv["ward"]
    st.plotly_chart(plots.dendrogram_figure(w.linkage_matrix, list(w.membership.index), ward_k,
                                            f"Ward's dendrogram ({w.distance})"), width="stretch", config=cfg)
    memb = _members(w)
    ui.table(pd.DataFrame({"Cluster": [f"Cluster {c}" for c in memb.index], "Size": w.sizes.to_numpy(),
                               "Genotypes": memb.to_numpy()}))
    st.markdown(f"**Average intra- (diagonal) and inter-cluster distances** ({w.distance})")
    ui.table(w.intra_inter.reset_index().rename(columns={"index": ""}))
    st.download_button("Download Ward cluster membership (CSV)", _membership_csv(w), "ward_clusters.csv")
    st.markdown("**Cluster means**")
    ui.table(w.cluster_means.reset_index().rename(columns={"index": "Cluster"}))
    st.caption("Ward (1963) minimum-variance method, equivalent to R hclust(method = 'ward.D2').")
