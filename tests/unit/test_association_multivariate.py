"""Association and multivariate: refusal rules, edge cases, invariants."""

import numpy as np
import pandas as pd
import pytest

from breederlab.association.correlation import correlations, stars
from breederlab.association.covariance import analyse
from breederlab.association.path_analysis import lenka_mishra, path_analysis
from breederlab.multivariate import divergence as dv
from breederlab.multivariate.pca import pca
from breederlab.services import analysis as svc


def _R(m, names):
    return pd.DataFrame(np.array(m, float), index=names, columns=names)


def test_path_two_predictors_closed_form():
    # p1 = (r1y - r12 r2y)/(1 - r12^2)
    R = _R([[1, .4, .6], [.4, 1, .5], [.6, .5, 1]], ["x1", "x2", "y"])
    pr = path_analysis(R, "y", ["x1", "x2"], "phenotypic")
    p1 = (.6 - .4 * .5) / (1 - .16)
    p2 = (.5 - .4 * .6) / (1 - .16)
    assert pr.direct["x1"] == pytest.approx(p1) and pr.direct["x2"] == pytest.approx(p2)
    assert pr.effects.loc["x1", "x2"] == pytest.approx(.4 * p2)  # indirect via x2
    assert pr.residual == pytest.approx(np.sqrt(1 - (p1 * .6 + p2 * .5)))


def test_path_refuses_non_positive_definite_and_out_of_range():
    names = ["a", "b", "c", "y"]
    notpd = _R([[1, .9, -.9, .5], [.9, 1, .9, .5], [-.9, .9, 1, .5], [.5, .5, .5, 1]], names)
    pr = path_analysis(notpd, "y", ["a", "b", "c"], "genotypic")
    assert not pr.computed and any("not positive definite" in f.message for f in pr.flags)
    bad = _R([[1, 1.2, .5], [1.2, 1, .5], [.5, .5, 1]], ["a", "b", "y"])
    assert not path_analysis(bad, "y", ["a", "b"], "genotypic").computed


def test_path_flags_collinearity():
    R = _R([[1, .97, .6], [.97, 1, .62], [.6, .62, 1]], ["a", "b", "y"])
    pr = path_analysis(R, "y", ["a", "b"], "phenotypic")
    assert pr.computed and any(f.code == "PATH_MULTICOLLINEARITY" for f in pr.flags)


def test_lenka_mishra_classes():
    assert [lenka_mishra(v) for v in (0.05, 0.15, 0.25, 0.5, -1.2)] == \
        ["negligible", "low", "moderate", "high", "very high"]


def test_stars():
    assert (stars(0.001), stars(0.03), stars(0.2), stars(np.nan)) == ("**", "*", "", "")


def test_listwise_and_rg_undefined_flags():
    from breederlab.simulation.synthetic import simulate_rcbd

    df, _ = simulate_rcbd(12, 3, seed=1)
    df2, _ = simulate_rcbd(12, 3, sigma2_g=0.0, sigma2_e=9, seed=2, trait="noise")
    df = df.merge(df2, on=["genotype", "block"])
    df.loc[0, "yield"] = np.nan
    spec = svc.build_spec("rcbd", genotype="genotype", block="block", traits=["yield", "noise"])
    cov = analyse(df, "rcbd", spec, ["yield", "noise"])
    assert any(f.code == "LISTWISE_DELETION" for f in cov.flags) and cov.n_plots == 35
    res = svc.run_analysis(df, "rcbd", spec)
    c = correlations(cov, svc.adjusted_means_matrix(res, ["yield", "noise"]))
    if cov.Sg[1, 1] <= 0:
        assert any(f.code == "RG_UNDEFINED" for f in c.flags) and np.isnan(c.rg.loc["yield", "noise"])


def test_error_matrix_singular_flag():
    from breederlab.simulation.synthetic import simulate_rcbd

    frames = [simulate_rcbd(5, 2, seed=s, trait=f"t{s}")[0] for s in range(6)]
    df = frames[0]
    for f in frames[1:]:
        df = df.merge(f, on=["genotype", "block"])
    traits = [f"t{s}" for s in range(6)]  # error df = 4 < 6 traits
    cov = analyse(df, "rcbd", svc.build_spec("rcbd", genotype="genotype", block="block", traits=traits), traits)
    assert any(f.code == "ERROR_MATRIX_SINGULAR" for f in cov.flags)
    assert dv.check_error_matrix(cov.ME, cov.df_e, 6)[0].code == "D2_NOT_POSSIBLE"


def test_tocher_recovers_separated_groups():
    rng = np.random.default_rng(0)
    # three tight groups (between-group D² ~144) + one isolated genotype whose nearest-
    # neighbour D² (~29) sets theta, as typically happens in real data
    centres = np.array([[0, 0], [12, 0], [0, 12]])
    X = np.vstack([c + rng.normal(0, .3, (4, 2)) for c in centres] + [np.array([[4.5, -3.0]])])
    m = pd.DataFrame(X, index=[f"g{i}" for i in range(13)], columns=["a", "b"])
    D2 = dv.mahalanobis_d2(m, np.eye(2))
    toc = dv.tocher(D2)
    lab = toc.to_numpy()
    assert all(len(set(lab[i * 4:(i + 1) * 4])) == 1 for i in range(3))  # each group kept together
    assert len({lab[0], lab[4], lab[8]}) == 3  # groups not merged
    assert 20 < toc.attrs["theta"] < 40
    s = dv.summarise("Tocher", toc, D2, m, "D²")
    A = s.intra_inter.to_numpy()
    sizes = s.sizes.to_numpy()
    intra = np.diag(A)[sizes > 1]
    assert intra.max() < A[~np.eye(len(A), dtype=bool)].min()
    assert intra.max() <= toc.attrs["theta"]


def test_mahalanobis_identity_error_is_squared_euclidean():
    rng = np.random.default_rng(3)
    m = pd.DataFrame(rng.normal(size=(6, 3)), columns=list("abc"))
    D2 = dv.mahalanobis_d2(m, np.eye(3)).to_numpy()
    X = m.to_numpy()
    E = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    np.testing.assert_allclose(D2, E, atol=1e-12)


def test_pca_deterministic_signs_and_total_variance():
    rng = np.random.default_rng(4)
    m = pd.DataFrame(rng.normal(size=(20, 4)) @ rng.normal(size=(4, 4)), columns=list("abcd"))
    p1, p2 = pca(m), pca(m.sample(frac=1, random_state=1))
    np.testing.assert_allclose(p1.loadings.to_numpy(), p2.loadings.to_numpy(), atol=1e-10)
    assert p1.eigenvalues.sum() == pytest.approx(4.0)  # correlation PCA: trace = number of traits
    for j in range(4):
        col = p1.loadings.iloc[:, j]
        assert col.iloc[np.argmax(np.abs(col.to_numpy()))] > 0


def test_ward_relabel_by_size():
    assert list(dv.relabel_by_size(np.array([3, 3, 1, 2, 2, 2]))) == [2, 2, 3, 1, 1, 1]
