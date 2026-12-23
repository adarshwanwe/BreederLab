"""Large trials: the fast algorithms give the numbers of the direct (dense) ones, and stay fast.

Time limits are several times what a slow two-core machine needs, so they only fail if an
algorithm goes back to a cost that grows with the cube of the number of plots.
"""

import time

import numpy as np
import pandas as pd
import pytest
from scipy.cluster.hierarchy import linkage

from breederlab.association import covariance
from breederlab.experimental_designs import base
from breederlab.multivariate import divergence as dv
from breederlab.services import analysis as svc
from breederlab.simulation.synthetic import (
    simulate_alpha_lattice,
    simulate_augmented,
    simulate_crd,
    simulate_rcbd,
)
from breederlab.statistical_analysis.absorption import (
    difference_se_summary,
    entry_block_model,
    mean_difference_variance,
)
from breederlab.statistical_analysis.linear import LeastSquaresFit, SequentialDecomposition, indicator_matrix
from breederlab.statistical_analysis.reml import fit_reml, mean_pairwise_diff_variance
from breederlab.statistical_analysis.reml_blocks import IncompleteBlockREML


def _codes(df, *cols):
    return [base.encode(df[c].astype(str) if isinstance(c, str) else c)[0] for c in cols]


# ---------------------------------------------------------------- same numbers as the direct method
@pytest.mark.parametrize("seed", range(12))
def test_entry_block_model_equals_dense_least_squares(seed):
    rng = np.random.default_rng(seed)
    g, r = int(rng.integers(4, 15)), int(rng.integers(2, 6))
    df, _ = simulate_rcbd(g, r, missing=int(rng.integers(0, g // 2 + 1)), seed=seed)
    y = df["yield"].to_numpy()
    gc, bc = _codes(df, "genotype", "block")
    ng, nb, n = gc.max() + 1, bc.max() + 1, len(y)
    G, B = indicator_matrix(gc, ng), indicator_matrix(bc, nb)
    dec = SequentialDecomposition.build([("Block", B), ("Genotype", G)])
    m = entry_block_model(gc, ng, bc, nb)
    assert m.residual_df == dec.residual_df and m.df_entry_adjusted == dec.dfs[1]
    np.testing.assert_allclose(np.sum(m.entry_adjusted(y) ** 2), dec.ss(y)[1], rtol=1e-9)
    np.testing.assert_allclose(np.sum(m.residuals(y) ** 2), dec.residual_ss(y), rtol=1e-9)
    np.testing.assert_allclose(m.k_entry_adjusted(), dec.ems_coefficient("Genotype", G), rtol=1e-10)
    fit = LeastSquaresFit.fit(np.hstack([np.ones((n, 1)), B, G]), y)
    L = np.hstack([np.ones((ng, 1)), np.full((ng, nb), 1 / nb), np.eye(ng)])
    est, A, ok = m.ls_means(y, np.full(nb, 1 / nb))
    np.testing.assert_array_equal(ok, fit.estimable(L))
    np.testing.assert_allclose(est[ok], fit.estimate(L).ravel()[ok], rtol=1e-9)
    V = fit.variance(L, 1.0)
    i, j = np.triu_indices(ng, 1)
    dense = np.sqrt(np.diag(V)[i] + np.diag(V)[j] - 2 * V[i, j])
    np.testing.assert_allclose(difference_se_summary(1 / m.r, A, chunk=3),
                               (dense.mean(), dense.min(), dense.max()), rtol=1e-8)
    np.testing.assert_allclose(mean_difference_variance(1 / m.r, A), np.mean(dense ** 2), rtol=1e-8)


@pytest.mark.parametrize("seed", range(12))
def test_block_reml_equals_dense_reml(seed):
    """Complete layouts, missing plots, unequal blocks; variances also at zero."""
    rng = np.random.default_rng(100 + seed)
    k, s, r = int(rng.integers(3, 6)), int(rng.integers(3, 6)), int(rng.integers(2, 4))
    df, _ = simulate_alpha_lattice(k * s, k, r, sigma2_g=float(rng.choice([0, 16])),
                                   sigma2_b=float(rng.choice([0, 6])), seed=seed,
                                   missing=int(rng.choice([0, 0, 3])), mu=float(rng.choice([50, 5000])))
    df = df.dropna(subset=["yield"])
    y, n = df["yield"].to_numpy(), len(df)
    gc, rc, bc = _codes(df, "genotype", "rep", df["rep"].astype(str) + df["block"].astype(str))
    G, R, B = (indicator_matrix(c, c.max() + 1) for c in (gc, rc, bc))
    ng, nr, nb, one = G.shape[1], R.shape[1], B.shape[1], np.ones((n, 1))
    rep_of = np.zeros(nb, int)
    rep_of[bc] = rc
    fast = IncompleteBlockREML(entry_block_model(gc, ng, bc, nb), rep_of, nr)

    def same_fit(f, d):
        assert f.loglik == pytest.approx(d.loglik, abs=1e-7)  # same maximum of the same likelihood
        scale = sum(d.sigma2.values())
        for c, v in d.sigma2.items():
            assert f.sigma2[c] == pytest.approx(v, abs=2e-3 * scale)

    f, d = fast.genotypes_fixed(y, reps_random=False), fit_reml(y, np.hstack([one, R, G]), {"block": B})
    L = np.hstack([np.ones((ng, 1)), np.full((ng, nr), 1 / nr), np.eye(ng)])
    same_fit(f, d)
    ok = d.estimable(L)
    np.testing.assert_array_equal(f.estimable, ok)
    np.testing.assert_allclose(f.mean[ok], d.estimate(L).ravel()[ok], rtol=1e-4)
    V = d.variance(L)
    np.testing.assert_allclose((f.d + np.sum(f.A ** 2, 1))[ok], np.diag(V)[ok], rtol=2e-3)
    np.testing.assert_allclose(f.vbar, mean_pairwise_diff_variance(V[np.ix_(ok, ok)]), rtol=2e-3)

    f, d = (fast.genotypes_fixed(y, reps_random=True),
            fit_reml(y, np.hstack([one, G]), {"replication": R, "block": B}))
    L = np.hstack([np.ones((ng, 1)), np.eye(ng)])
    same_fit(f, d)
    np.testing.assert_allclose(f.mean, d.estimate(L).ravel(), rtol=1e-4)
    C = L[:-1] - L[-1]
    cb = C @ d.beta
    wald = cb @ np.linalg.solve(C @ d.XtViX_pinv @ C.T, cb) / (ng - 1)
    assert f.wald[0] == pytest.approx(wald, rel=2e-3) and f.wald[1] == ng - 1

    f, d = fast.genotypes_random(y), fit_reml(y, np.hstack([one, R]), {"block": B, "genotype": G})
    same_fit(f, d)
    u, pev = d.blup("genotype")
    np.testing.assert_allclose(f.blup, u, atol=3e-3 * max(1.0, np.abs(u).max()))
    assert f.vbar_blup == pytest.approx(mean_pairwise_diff_variance(pev), rel=5e-3, abs=1e-6)


@pytest.mark.parametrize("seed", range(15))
def test_clustering_without_distance_matrix_is_identical(seed):
    rng = np.random.default_rng(seed)
    n, t = int(rng.integers(5, 120)), int(rng.integers(2, 6))
    X = pd.DataFrame(rng.normal(size=(n, t)) @ rng.normal(size=(t, t)) + 4 * rng.integers(0, 3, (n, 1)))
    W = np.cov(rng.normal(size=(40, t)).T)
    D2, rao = dv.mahalanobis_d2(X, W), dv.rao_transform(X, W)
    a, b = dv.tocher(D2), dv.tocher_points(rao)
    pd.testing.assert_series_equal(a, b)
    assert a.attrs["theta"] == pytest.approx(b.attrs["theta"])
    pd.testing.assert_frame_equal(dv.summarise("T", a, D2, X, "D²").intra_inter,
                                  dv.summarise_points("T", a, rao, X, "D²").intra_inter)
    np.testing.assert_allclose(dv.ward_linkage(rao.to_numpy()), linkage(rao.to_numpy(), "ward"), atol=1e-9)
    Y, (i, j) = rao.to_numpy(), np.triu_indices(n, 1)
    np.testing.assert_array_equal(dv.trait_contribution(X, W)["Times ranked first"],
                                  np.bincount(np.argmax(np.abs(Y[i] - Y[j]), axis=1), minlength=t))


# ---------------------------------------------------------------- speed
def _traits(df, k, seed=0):
    rng = np.random.default_rng(seed)
    names = [f"t{i}" for i in range(k)]
    for nm in names:
        df[nm] = df["yield"] + rng.normal(0, 3, len(df))
    return names


@pytest.mark.parametrize("design", ["crd", "rcbd", "augmented", "alpha"])
def test_large_trial_runs_quickly(design):
    if design == "alpha":
        df, _ = simulate_alpha_lattice(1000, 10, 3, seed=1)
        cols, k, limit = dict(genotype="genotype", replication="rep", block="block"), 2, 60
    elif design == "augmented":
        df, _ = simulate_augmented(4, 5000, 50, seed=1)
        cols, k, limit = dict(entry="entry", block="block", entry_type="type"), 5, 60
    elif design == "rcbd":
        df, _ = simulate_rcbd(3000, 3, missing=20, seed=1)
        cols, k, limit = dict(genotype="genotype", block="block"), 10, 40
    else:
        df, _ = simulate_crd(3000, 3, seed=1)
        cols, k, limit = dict(genotype="genotype"), 10, 40
    names = _traits(df, k)
    spec = svc.build_spec(design, **cols, traits=names)
    t0 = time.perf_counter()
    res = svc.run_analysis(df, design, spec)
    cov = covariance.analyse(df, design, spec, names)
    mv = svc.multivariate(cov, res, names)
    assert time.perf_counter() - t0 < limit
    assert "D2" not in mv or len(mv["D2"]) <= svc.MAX_D2_MATRIX
    assert len(mv["ward"].membership) == len(mv["tocher"].membership) == len(mv["means"])
    assert res[names[0]].extra.get("se_d_pairs") is None  # no table of millions of pairs


# ---------------------------------------------------------------- figures and reports
def test_figures_and_pdf_of_a_large_trial():
    """Cluster rows with thousands of names cannot be taller than a PDF page; one line per merge made
    dendrograms unusable; 40 traits could not be laid out in one row."""
    from breederlab.reporting.context import ReportContext
    from breederlab.reporting.pdf import build_pdf
    from breederlab.visualization import plots
    from breederlab.visualization import publication as pub

    df, _ = simulate_rcbd(2500, 2, seed=3)
    names = _traits(df, 20)
    spec = svc.build_spec("rcbd", genotype="genotype", block="block", traits=names)
    res = svc.run_analysis(df, "rcbd", spec)
    ex = svc.report_extras(res, df, "rcbd", spec, traits=names[:3])
    w = ex["mv"]["ward"]
    fig = plots.dendrogram_figure(w.linkage_matrix, list(w.membership.index), 4, "Ward")
    assert len(fig.data) == 1 and len(fig.layout.xaxis.ticktext) == plots.MAX_LEAVES
    assert plots.residual_figures(res["t0"]).data[0].type == "scattergl"
    assert len(plots.variance_components_figure(res).data) == 20
    assert "median" in plots.by_block_figure(df, "t0", "genotype", what="genotype").layout.title.text
    fd = svc.figure_data(res, df, "genotype", ex["cov"], ex["corr"], ex["mv"])
    with pytest.raises(ValueError, match="cannot be read"):
        pub.render("dendro_rect", fd)
    pub.render("cluster_heatmap", fd)
    one = svc.build_spec("rcbd", genotype="genotype", block="block", traits=names[:3])
    ctx = ReportContext(project="Large", design="rcbd", result=svc.run_analysis(df, "rcbd", one), data=df,
                        source={"filename": "x.csv"}, extras=ex)
    assert build_pdf(ctx).startswith(b"%PDF")


def test_fast_excel_rows_equal_the_ordinary_ones(monkeypatch):
    from openpyxl import Workbook

    from breederlab.reporting import excel

    df = pd.DataFrame({"g": ["=1+1", None, "a"], "x": [1.5, np.nan, np.inf], "n": [1, 2, 3], "p": [0.01, 0.5, 1e-9],
                       "b": [True, False, True]})
    out = []
    for limit in (500, 0):
        monkeypatch.setattr(excel, "FAST_ROWS", limit)
        ws = Workbook().active
        excel._write_df(ws, df, 1)
        out.append([[c.value is not None and (c.value, c.data_type, c.number_format) for c in row]
                    for row in ws.iter_rows()])
    assert out[0] == out[1]
