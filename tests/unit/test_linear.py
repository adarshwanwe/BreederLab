"""Least-squares engine checked against statsmodels/numpy and closed-form results."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

from breederlab.statistical_analysis.linear import (
    LeastSquaresFit,
    SequentialDecomposition,
    indicator_matrix,
)


@pytest.fixture
def unbalanced_two_way():
    rng = np.random.default_rng(3)
    a = rng.integers(0, 4, 40)
    b = rng.integers(0, 3, 40)
    y = 10 + a * 1.5 - b + rng.normal(0, 1, 40)
    return a, b, y


def test_sequential_ss_matches_statsmodels_type1(unbalanced_two_way):
    a, b, y = unbalanced_two_way
    dec = SequentialDecomposition.build([("A", indicator_matrix(a, 4)), ("B", indicator_matrix(b, 3))])
    df = pd.DataFrame({"y": y, "a": a, "b": b})
    ref = anova_lm(smf.ols("y ~ C(a) + C(b)", df).fit(), typ=1)
    np.testing.assert_allclose(dec.ss(y), ref["sum_sq"].iloc[:2], rtol=1e-10)
    assert dec.dfs == [3, 2]
    assert dec.residual_df == int(ref["df"].iloc[2])
    np.testing.assert_allclose(dec.residual_ss(y), ref["sum_sq"].iloc[2], rtol=1e-10)


def test_partition_sums_to_total(unbalanced_two_way):
    a, b, y = unbalanced_two_way
    dec = SequentialDecomposition.build([("B", indicator_matrix(b, 3)), ("A", indicator_matrix(a, 4))])
    assert dec.ss(y).sum() + dec.residual_ss(y) == pytest.approx(dec.total_ss(y), rel=1e-12)


def test_residual_matches_numpy_lstsq(unbalanced_two_way):
    a, b, y = unbalanced_two_way
    X = np.hstack([np.ones((40, 1)), indicator_matrix(a, 4), indicator_matrix(b, 3)])
    dec = SequentialDecomposition.build([("A", X[:, 1:5]), ("B", X[:, 5:])])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    assert dec.residual_ss(y) == pytest.approx(float(np.sum((y - X @ beta) ** 2)), rel=1e-10)


def test_cross_products_reduce_to_ss(unbalanced_two_way):
    a, b, y = unbalanced_two_way
    dec = SequentialDecomposition.build([("A", indicator_matrix(a, 4))])
    np.testing.assert_allclose(dec.sp(y, y), dec.ss(y))


def test_ems_coefficient_one_way_unbalanced_closed_form():
    """Searle (1971): one-way random model, k = (N - sum n_i^2 / N) / (a - 1)."""
    n_i = np.array([2, 5, 3, 7, 1])
    codes = np.repeat(np.arange(5), n_i)
    Z = indicator_matrix(codes, 5)
    dec = SequentialDecomposition.build([("A", Z)])
    N = n_i.sum()
    assert dec.ems_coefficient("A", Z) == pytest.approx((N - np.sum(n_i**2) / N) / 4, rel=1e-12)


def test_ems_coefficient_balanced_rcbd_equals_r():
    g, r = 7, 4
    gc = np.tile(np.arange(g), r)
    bc = np.repeat(np.arange(r), g)
    G = indicator_matrix(gc, g)
    dec = SequentialDecomposition.build([("Block", indicator_matrix(bc, r)), ("Genotype", G)])
    assert dec.ems_coefficient("Genotype", G) == pytest.approx(r, rel=1e-12)


def test_rank_deficiency_detected():
    x = np.repeat([0, 1], 5)
    A = indicator_matrix(x, 2)
    dec = SequentialDecomposition.build([("A", A), ("A_again", A)])
    assert dec.dfs == [1, 0]


def test_estimability():
    # two disconnected groups: level effects not comparable across groups
    a = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    b = np.array([0, 1, 0, 1, 2, 3, 2, 3])
    X = np.hstack([np.ones((8, 1)), indicator_matrix(a, 4), indicator_matrix(b, 4)])
    fit = LeastSquaresFit.fit(X, np.arange(8.0))
    within = np.zeros(9); within[1], within[2] = 1, -1  # a0 - a1: estimable
    across = np.zeros(9); across[1], across[3] = 1, -1  # a0 - a2: not estimable
    assert fit.is_estimable(within)
    assert not fit.is_estimable(across)
