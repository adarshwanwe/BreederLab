"""Augmented RCBD: Federer (1956) hand formulas, validation and flags."""

import numpy as np
import pandas as pd
import pytest

from breederlab.core.exceptions import DesignError, SpecificationError
from breederlab.core.flags import Severity
from breederlab.experimental_designs.augmented_rcbd import (
    AugmentedRCBDSpec,
    analyse_augmented_rcbd,
)

# 3 blocks, checks A and B in every block, 6 tests (2 per block)
PLOTS = [
    ("B1", "A", 10), ("B1", "B", 14), ("B1", "T1", 12), ("B1", "T2", 17),
    ("B2", "A", 13), ("B2", "B", 15), ("B2", "T3", 11), ("B2", "T4", 19),
    ("B3", "A", 7), ("B3", "B", 13), ("B3", "T5", 16), ("B3", "T6", 9),
]


def _frame(plots=PLOTS):
    return pd.DataFrame(
        [{"block": b, "entry": e, "type": "check" if e in "AB" else "test", "y": float(v)}
         for b, e, v in plots]
    )


SPEC = AugmentedRCBDSpec(entry="entry", block="block", traits=["y"], entry_type="type")


def _federer_hand(df):
    chk = df[df.type == "check"]
    b, c = chk.block.nunique(), chk.entry.nunique()
    two = chk.pivot(index="entry", columns="block", values="y").to_numpy()
    gm = two.mean()
    ss_check = b * np.sum((two.mean(axis=1) - gm) ** 2)
    resid = two - two.mean(axis=1, keepdims=True) - two.mean(axis=0, keepdims=True) + gm
    ss_e = np.sum(resid**2)  # Block x Check interaction
    df_e = (b - 1) * (c - 1)
    rj = dict(zip(sorted(chk.block.unique()), two.mean(axis=0) - gm))
    tests = df[df.type == "test"]
    adj = {e: y - rj[bl] for e, y, bl in zip(tests.entry, tests.y, tests.block)}
    return dict(b=b, c=c, ss_check=ss_check, ss_e=ss_e, df_e=df_e, ms_e=ss_e / df_e,
                adj=adj, check_means=dict(zip(sorted(chk.entry.unique()), two.mean(axis=1))))


def test_error_and_check_ss_match_federer():
    h = _federer_hand(_frame())
    r = analyse_augmented_rcbd(_frame(), SPEC)["y"]
    t1, t2 = r.anova
    assert r.error_df == h["df_e"] == 2
    assert t1.row("Error").ss == pytest.approx(h["ss_e"], rel=1e-12)
    assert t1.row("  Check").ss == pytest.approx(h["ss_check"], rel=1e-12)
    assert t2.row("  Check").ss == pytest.approx(h["ss_check"], rel=1e-12)  # orthogonal to blocks


def test_adjusted_means_match_federer():
    h = _federer_hand(_frame())
    m = analyse_augmented_rcbd(_frame(), SPEC)["y"].means.set_index("entry")
    for e, v in h["adj"].items():
        assert m.loc[e, "adjusted_mean"] == pytest.approx(v, rel=1e-12)
    for e, v in h["check_means"].items():
        assert m.loc[e, "adjusted_mean"] == pytest.approx(v, rel=1e-12)


def test_four_standard_errors_match_federer():
    h = _federer_hand(_frame())
    b, c, mse = h["b"], h["c"], h["ms_e"]
    expected = {
        "two checks": np.sqrt(2 * mse / b),
        "two tests, same block": np.sqrt(2 * mse),
        "two tests, different blocks": np.sqrt(2 * mse * (1 + 1 / c)),
        "test vs check": np.sqrt(mse * (1 + 1 / b + 1 / c - 1 / (b * c))),
    }
    se = analyse_augmented_rcbd(_frame(), SPEC)["y"].standard_errors.set_index("comparison")
    for k, v in expected.items():
        assert se.loc[k, "se_d"] == pytest.approx(v, rel=1e-10)
        assert se.loc[k, "se_d_min"] == pytest.approx(se.loc[k, "se_d_max"], rel=1e-10)


def test_partitions_are_consistent():
    t1, t2 = analyse_augmented_rcbd(_frame(), SPEC)["y"].anova
    trt = t1.row("Treatment (eliminating blocks)")
    parts = [t1.row("  Check"), t1.row("    Test vs Check (elim. blocks, checks)"),
             t1.row("    Test (elim. blocks, checks, test vs check)")]
    assert sum(p.ss for p in parts) == pytest.approx(trt.ss, rel=1e-12)
    assert sum(p.df for p in parts) == trt.df == 7  # c + t - 1
    lhs = t1.row("Block (ignoring treatments)").ss + trt.ss
    rhs = t2.row("Treatment (ignoring blocks)").ss + t2.row("Block (eliminating treatments)").ss
    assert lhs == pytest.approx(rhs, rel=1e-12)


def test_variance_components_three_conventions_reported():
    r = analyse_augmented_rcbd(_frame(), SPEC)["y"]
    exact, conv, raw = r.variance_components
    assert exact.ems_coefficient < 1
    assert conv.ems_coefficient == 1.0
    ms_t = r.anova[0].row("    Test (elim. blocks, checks, test vs check)").ms
    assert exact.sigma2_g == pytest.approx((ms_t - r.error_ms) / exact.ems_coefficient)
    assert conv.sigma2_g == pytest.approx(ms_t - r.error_ms)
    ms_raw = r.anova[1].row("  Test").ms
    assert raw.sigma2_g == pytest.approx(ms_raw - r.error_ms)


def test_checks_list_equivalent_to_type_column():
    a = analyse_augmented_rcbd(_frame(), SPEC)["y"]
    spec2 = AugmentedRCBDSpec(entry="entry", block="block", traits=["y"], checks=["A", "B"])
    b = analyse_augmented_rcbd(_frame().drop(columns="type"), spec2)["y"]
    pd.testing.assert_frame_equal(a.means, b.means)


def test_input_not_modified():
    df = _frame()
    before = df.copy(deep=True)
    analyse_augmented_rcbd(df, SPEC)
    pd.testing.assert_frame_equal(df, before)


def test_missing_check_plot_flagged_and_analysed():
    df = _frame([p for p in PLOTS if p[:2] != ("B2", "A")])
    res = analyse_augmented_rcbd(df, SPEC)
    assert any(f.code == "CHECK_MISSING_IN_BLOCK" for f in res.flags)
    assert res["y"].error_df == 1


def test_block_without_checks_only_loses_its_own_tests():
    plots = PLOTS + [("B4", "T7", 14), ("B4", "T8", 15)]
    res = analyse_augmented_rcbd(_frame(plots), SPEC)
    f = next(f for f in res.flags if f.code == "BLOCK_WITHOUT_CHECKS")
    assert f.severity == Severity.WARNING and "B4" in f.message
    m = res["y"].means.set_index("entry")
    assert m.loc[["T7", "T8"], "adjusted_mean"].isna().all()  # not estimable -> not reported
    assert m.loc["T7", "raw_mean"] == 14
    assert any(f.code == "MEANS_NOT_ESTIMABLE" and "T7" in f.message for f in res["y"].flags)
    # everything else is exactly what the three proper blocks give on their own
    alone = analyse_augmented_rcbd(_frame(), SPEC)["y"].means.set_index("entry")
    np.testing.assert_allclose(m.loc[alone.index, "adjusted_mean"], alone["adjusted_mean"], rtol=1e-12)
    np.testing.assert_allclose(m.loc[alone.index, "se_mean"], alone["se_mean"], rtol=1e-12)


def test_replicated_test_flagged():
    res = analyse_augmented_rcbd(_frame(PLOTS + [("B3", "T1", 13)]), SPEC)
    assert any(f.code == "REPLICATED_TEST" for f in res.flags)


@pytest.mark.parametrize("plots_or_mut, exc", [
    (lambda d: d[d.entry != "B"], DesignError),                       # one check, once per block
    (lambda d: d[d.block == "B1"], DesignError),                      # one block
    (lambda d: d[d.type == "check"], DesignError),                    # no tests
    (lambda d: d.assign(type=np.where(d.index == 0, "test", d.type)), DesignError),  # A both
    (lambda d: d.drop(columns="y"), SpecificationError),
])
def test_invalid_inputs_raise(plots_or_mut, exc):
    with pytest.raises(exc):
        analyse_augmented_rcbd(plots_or_mut(_frame()), SPEC)


def test_unknown_check_label_raises():
    spec = AugmentedRCBDSpec(entry="entry", block="block", traits=["y"], checks=["A", "Z"])
    with pytest.raises(DesignError):
        analyse_augmented_rcbd(_frame(), spec)


def test_spec_requires_exactly_one_check_source():
    with pytest.raises(ValueError):
        AugmentedRCBDSpec(entry="e", block="b", traits=["y"])
    with pytest.raises(ValueError):
        AugmentedRCBDSpec(entry="e", block="b", traits=["y"], checks=["A"], entry_type="t")


# ------------------------------------------------------------ any layout, any material
from breederlab.association.covariance import analyse as cov_analyse  # noqa: E402
from breederlab.experimental_designs.augmented_rcbd import (  # noqa: E402
    _contrasts,
    detect_checks,
    layout_summary,
)
from breederlab.simulation.synthetic import simulate_augmented_flexible  # noqa: E402
from breederlab.statistical_analysis.linear import (  # noqa: E402
    LeastSquaresFit,
    SequentialDecomposition,
    indicator_matrix,
)

FLEX = AugmentedRCBDSpec(entry="entry", block="block", traits=["yield"], entry_type="type")


def _random_layout(seed):
    """Random blocks (0-14 tests), 1-6 checks, checks missing / repeated at random, some replicated tests."""
    rng = np.random.default_rng(seed)
    b, c = int(rng.integers(2, 7)), int(rng.integers(1, 7))
    checks = [[i for i in range(c) for _ in range(int(rng.choice([0, 1, 1, 1, 2, 3])))] or [0] for _ in range(b)]
    df, _ = simulate_augmented_flexible([int(x) for x in rng.integers(0, 15, b)], checks, seed=seed)
    tests = df[df.type == "test"]
    if seed % 3 == 0 and len(tests) > 4:  # partially replicated tests
        again = tests.sample(3, random_state=seed).assign(block=lambda d: rng.choice(df.block.unique(), len(d)))
        again["yield"] += rng.normal(0, 2, len(again))
        df = pd.concat([df, again], ignore_index=True)
    return df


@pytest.mark.parametrize("seed", range(60))
def test_absorption_equals_dense_least_squares(seed):
    """Every number equals a dense least-squares fit that shares none of the absorption code."""
    df = _random_layout(seed)
    chk = (df.type == "check").to_numpy()
    levels = sorted(df.entry[chk].unique()) + sorted(df.entry[~chk].unique())
    c, v = df.entry[chk].nunique(), len(levels)
    ec = df.entry.map({e: i for i, e in enumerate(levels)}).to_numpy()
    bl = sorted(df.block.unique())
    bc = df.block.map({x: i for i, x in enumerate(bl)}).to_numpy()
    y, B, T = df["yield"].to_numpy(), indicator_matrix(bc, len(bl)), indicator_matrix(ec, v)
    if v == c:
        pytest.skip("no tests drawn")
    d1 = SequentialDecomposition.build([("Block", B), ("Check", _contrasts(ec, chk, c)),
                                        ("TvC", (~chk).astype(float)[:, None]),
                                        ("Test", _contrasts(ec - c, ~chk, v - c))])
    if d1.residual_df < 1:
        with pytest.raises(DesignError):
            analyse_augmented_rcbd(df, FLEX)
        return
    res = analyse_augmented_rcbd(df, FLEX)
    tr = res["yield"]
    assert tr.error_df == d1.residual_df == layout_summary(df, FLEX)["error_df"]
    assert tr.error_ms == pytest.approx(d1.residual_ss(y) / d1.residual_df, rel=1e-9)
    t1, t2 = tr.anova
    row = t1.row("    Test (elim. blocks, checks, test vs check)")
    assert row.df == d1.dfs[3] and row.ss == pytest.approx(d1.ss(y)[3], rel=1e-9, abs=1e-8)
    if row.df:
        assert tr.variance_components[0].ems_coefficient == pytest.approx(
            d1.ems_coefficient("Test", T[:, c:]), rel=1e-9)
    d2 = SequentialDecomposition.build([("Entry", T), ("Block", B)])
    blk = t2.row("Block (eliminating treatments)")
    assert blk.df == d2.dfs[1] and blk.ss == pytest.approx(d2.ss(y)[1], rel=1e-9, abs=1e-8)
    if any(f.code == "NOT_CONNECTED" for f in tr.flags):
        return
    # least-squares means over the blocks linked to the checks
    fit = LeastSquaresFit.fit(np.hstack([np.ones((len(y), 1)), B, T]), y)
    good = tr.extra["block_effects"]["effect"].notna().to_numpy()
    L = np.hstack([np.ones((v, 1)), np.tile(good / good.sum(), (v, 1)), np.eye(v)])
    ok = fit.estimable(L)
    m = tr.means.set_index("entry").loc[levels]
    np.testing.assert_array_equal(m.adjusted_mean.notna().to_numpy(), ok)
    np.testing.assert_allclose(m.adjusted_mean[ok], fit.estimate(L).ravel()[ok], rtol=1e-9)
    V = fit.variance(L, tr.error_ms)
    np.testing.assert_allclose(m.se_mean[ok], np.sqrt(np.diag(V))[ok], rtol=1e-8)
    # SE(d): every pair, counted once
    i, j = np.triu_indices(int(ok.sum()), 1)
    Vk = V[np.ix_(ok, ok)]
    s = np.sqrt(np.diag(Vk)[i] + np.diag(Vk)[j] - 2 * Vk[i, j])
    se = tr.standard_errors
    assert se.n_pairs.sum() == len(s)
    assert np.nansum(se.se_d * se.n_pairs) == pytest.approx(s.sum(), rel=1e-8)
    assert se.se_d_min.min() == pytest.approx(s.min(), rel=1e-8)
    assert se.se_d_max.max() == pytest.approx(s.max(), rel=1e-8)


@pytest.mark.parametrize("n_checks", [1, 2, 5, 12, 30])
def test_any_number_of_checks(n_checks):
    reps = 2 if n_checks == 1 else 1
    df, _ = simulate_augmented_flexible([3, 25, 11], [list(range(n_checks)) * reps] * 3, seed=n_checks)
    tr = analyse_augmented_rcbd(df, FLEX)["yield"]
    assert tr.extra["n_checks"] == n_checks and tr.means.adjusted_mean.notna().all()
    assert tr.error_df == (3 if n_checks == 1 else 2 * (n_checks - 1))
    assert [r.source for r in tr.anova[0].rows].count("  Check") == (n_checks > 1)


def test_single_check_once_per_block_explains_what_to_do_and_works_without_blocks():
    df, _ = simulate_augmented_flexible([10] * 6, [[0]] * 6, seed=3)
    with pytest.raises(DesignError, match="without blocks"):
        analyse_augmented_rcbd(df, FLEX)
    res = analyse_augmented_rcbd(df, AugmentedRCBDSpec(entry="entry", block=None, traits=["yield"], entry_type="type"))
    tr, chk = res["yield"], df.loc[df.type == "check", "yield"]
    assert res.design == "Augmented CRD (no blocks)" and tr.error_df == 5
    assert tr.error_ms == pytest.approx(chk.var(ddof=1), rel=1e-12)
    tests = df.loc[df.type == "test", "yield"]
    vc = tr.variance_components[0]
    assert vc.ems_coefficient == pytest.approx(1) and vc.sigma2_g == pytest.approx(tests.var(ddof=1) - chk.var(ddof=1))
    m = tr.means.set_index("entry")
    np.testing.assert_allclose(m.adjusted_mean, m.raw_mean)
    se = tr.standard_errors.set_index("comparison").se_d
    assert se["two tests"] == pytest.approx(np.sqrt(2 * tr.error_ms))
    assert se["test vs check"] == pytest.approx(np.sqrt(tr.error_ms * (1 + 1 / 6)))


def test_check_marks_can_be_several_words_and_blank_means_test():
    df = _frame()
    df["type"] = [{"A": "Check ", "B": "control"}.get(e) for e in df.entry]  # tests left blank
    r = analyse_augmented_rcbd(df, SPEC.model_copy(update={"check_value": ["Check", "control"]}))["y"]
    pd.testing.assert_frame_equal(r.means, analyse_augmented_rcbd(_frame(), SPEC)["y"].means)


def test_checks_found_from_repetition():
    assert detect_checks(_frame().entry) == ["A", "B"]
    assert detect_checks(pd.Series(["IC-1", "IC-2", 7, 7, None])) == ["7"]


def test_entry_names_differing_only_in_spelling_are_flagged():
    df = _frame().replace({"entry": {"T1": "JS 335", "T5": "js-335"}})
    f = next(f for f in analyse_augmented_rcbd(df, SPEC).flags if f.code == "SIMILAR_ENTRY_NAMES")
    assert "JS 335" in f.message and "js-335" in f.message


def test_separate_groups_of_blocks_are_blocking_with_advice():
    df, _ = simulate_augmented_flexible([5] * 4, [[0, 1], [0, 1], [2, 3], [2, 3]], seed=1)
    res = analyse_augmented_rcbd(df, FLEX)
    assert any(f.code == "NOT_CONNECTED" and f.severity == Severity.BLOCKING and "Analyse each group" in f.message
               for f in res.flags)


def test_multitrait_matrices_agree_with_single_trait_results_on_irregular_layouts():
    for blk in ("block", None):
        df = _random_layout(3)
        df["z"] = df["yield"] * 0.3 + np.random.default_rng(0).normal(0, 1, len(df))
        spec = FLEX.model_copy(update={"traits": ["yield", "z"], "block": blk})
        cov, res = cov_analyse(df, "augmented", spec, ["yield", "z"]), analyse_augmented_rcbd(df, spec)
        for i, t in enumerate(spec.traits):
            assert cov.Sg[i, i] == pytest.approx(res[t].variance_components[0].sigma2_g, rel=1e-10)
            assert cov.ME[i, i] == pytest.approx(res[t].error_ms, rel=1e-10)


def test_sigma2_g_is_unbiased_on_a_very_irregular_layout():
    est, mse = [], []
    for s in range(400):
        df, _ = simulate_augmented_flexible([3, 30, 12, 0, 9], [[0, 1, 2], [0, 1], [1, 2, 2], [0, 2], [0, 1, 2]],
                                            sigma2_g=9, sigma2_e=4, seed=1000 + s)
        tr = analyse_augmented_rcbd(df, FLEX)["yield"]
        est.append(tr.variance_components[0].sigma2_g)
        mse.append(tr.error_ms)
    for x, truth in ((est, 9), (mse, 4)):
        assert abs(np.mean(x) - truth) < 4 * np.std(x) / np.sqrt(len(x))


def test_five_thousand_accessions_run_quickly():
    import time

    df, _ = simulate_augmented_flexible([250] * 20, [[0, 1, 2, 3]] * 20, seed=1)
    t = time.time()
    tr = analyse_augmented_rcbd(df, FLEX)["yield"]
    assert len(tr.means) == 5004 and tr.means.adjusted_mean.notna().all()
    assert time.time() - t < 20  # about 0.2 s here; the dense fit needed many minutes
