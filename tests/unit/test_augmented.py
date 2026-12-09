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


def test_block_without_checks_is_blocking():
    plots = PLOTS + [("B4", "T7", 14), ("B4", "T8", 15)]
    res = analyse_augmented_rcbd(_frame(plots), SPEC)
    assert any(f.code == "BLOCK_WITHOUT_CHECKS" and f.severity == Severity.BLOCKING
               for f in res.flags)
    m = res["y"].means.set_index("entry")
    assert np.isnan(m.loc["T7", "adjusted_mean"])  # not estimable -> not reported
    assert any(f.code == "NOT_CONNECTED" for f in res["y"].flags)


def test_replicated_test_flagged():
    res = analyse_augmented_rcbd(_frame(PLOTS + [("B3", "T1", 13)]), SPEC)
    assert any(f.code == "REPLICATED_TEST" for f in res.flags)


@pytest.mark.parametrize("plots_or_mut, exc", [
    (lambda d: d[d.entry != "B"], DesignError),                       # one check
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
