"""CRD: textbook hand calculation (exact rational arithmetic), validation and flags."""

from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from breederlab.core.exceptions import DesignError, EstimationError, SpecificationError
from breederlab.experimental_designs.crd import CRDSpec, analyse_crd
from breederlab.experimental_designs.rcbd import RCBDSpec, analyse_rcbd
from breederlab.reporting.context import ReportContext
from breederlab.reporting.pdf import build_pdf, interpretation
from breederlab.services import analysis as svc

EQUAL = {"G1": [20, 22, 25, 21], "G2": [18, 19, 23, 17], "G3": [25, 27, 26, 30], "G4": [15, 18, 20, 16]}
UNEQUAL = {"G1": [20, 22, 25, 21, 24], "G2": [18, 19, 23], "G3": [25, 27], "G4": [15, 18, 20, 16]}
SPEC = CRDSpec(genotype="genotype", replication="rep", traits=["y"])


def _frame(table):
    return pd.DataFrame([{"genotype": g, "rep": f"R{j + 1}", "y": float(v)}
                         for g, vals in table.items() for j, v in enumerate(vals)])


def _hand(table):
    """Correction-factor formulas (Gomez & Gomez 1984, ch. 2), exact fractions."""
    vals = [[Fraction(v) for v in row] for row in table.values()]
    N, g = sum(map(len, vals)), len(vals)
    CF = sum(map(sum, vals)) ** 2 / N
    total = sum(v * v for row in vals for v in row) - CF
    ss_g = sum(sum(row) ** 2 / len(row) for row in vals) - CF
    k = (N - Fraction(sum(len(r) ** 2 for r in vals), N)) / (g - 1)
    ms_g, ms_e = ss_g / (g - 1), (total - ss_g) / (N - g)
    return dict(N=N, g=g, total=total, ss_g=ss_g, ss_e=total - ss_g, ms_g=ms_g, ms_e=ms_e, k=k,
                s2g=(ms_g - ms_e) / k, mean=sum(map(sum, vals)) / N)


@pytest.mark.parametrize("table", [EQUAL, UNEQUAL])
def test_matches_hand_calculation(table):
    h = _hand(table)
    tr = analyse_crd(_frame(table), SPEC)["y"]
    tab = tr.anova[0]
    assert len(tr.anova) == 1 and [r.source for r in tab.rows] == ["Genotype", "Error", "Total"]
    assert [r.df for r in tab.rows] == [h["g"] - 1, h["N"] - h["g"], h["N"] - 1]
    for src, key in (("Genotype", "ss_g"), ("Error", "ss_e"), ("Total", "total")):
        assert tab.row(src).ss == pytest.approx(float(h[key]), rel=1e-12)
    f = float(h["ms_g"] / h["ms_e"])
    assert tab.row("Genotype").f == pytest.approx(f, rel=1e-12)
    assert tab.row("Genotype").p == pytest.approx(stats.f.sf(f, h["g"] - 1, h["N"] - h["g"]), rel=1e-10)
    vc = tr.variance_components[0]
    assert vc.ems_coefficient == pytest.approx(float(h["k"]), rel=1e-12)
    assert vc.sigma2_g == pytest.approx(float(h["s2g"]), rel=1e-12)
    assert tr.cv_percent == pytest.approx(100 * float(h["ms_e"]) ** 0.5 / float(h["mean"]))
    # means, SE(m), every SE(d), CD
    m = tr.means.set_index("genotype")
    for g, vals in table.items():
        assert m.loc[g, "ls_mean"] == pytest.approx(np.mean(vals)) == pytest.approx(m.loc[g, "raw_mean"])
        assert m.loc[g, "se_mean"] == pytest.approx(np.sqrt(float(h["ms_e"]) / len(vals)))
    for _, r in tr.extra["se_d_pairs"].iterrows():
        want = np.sqrt(float(h["ms_e"]) * (1 / len(table[r.g1]) + 1 / len(table[r.g2])))
        assert r.se_d == pytest.approx(want)
    se = tr.standard_errors
    np.testing.assert_allclose(se["cd"], stats.t.ppf(0.975, h["N"] - h["g"]) * se["se_d"])
    assert len(se) == (1 if table is EQUAL else 3)


def test_error_equals_rcbd_error_plus_blocks():
    """On the same table, SS_E(CRD) = SS_E(RCBD) + SS_Block, and SS_G is the same."""
    df = _frame(EQUAL)
    c = analyse_crd(df, SPEC)["y"].anova[0]
    b = analyse_rcbd(df, RCBDSpec(genotype="genotype", block="rep", traits=["y"]))["y"].anova[0]
    assert c.row("Genotype").ss == pytest.approx(b.row("Genotype").ss)
    assert c.row("Error").ss == pytest.approx(b.row("Error").ss + b.row("Block").ss)
    assert c.row("Error").df == b.row("Error").df + b.row("Block").df


def test_replication_column_is_only_a_label():
    df = _frame(UNEQUAL)
    a = analyse_crd(df, SPEC)["y"]
    b = analyse_crd(df.drop(columns="rep"), CRDSpec(genotype="genotype", traits=["y"]))["y"]
    pd.testing.assert_frame_equal(a.anova[0].to_frame(), b.anova[0].to_frame())


def test_row_order_and_affine_invariance():
    df = _frame(UNEQUAL)
    a = analyse_crd(df, SPEC)["y"]
    b = analyse_crd(df.assign(y=5 + 3 * df.y).sample(frac=1, random_state=2), SPEC)["y"]
    assert b.anova[0].row("Genotype").f == pytest.approx(a.anova[0].row("Genotype").f, rel=1e-10)
    assert b.error_ms == pytest.approx(9 * a.error_ms, rel=1e-10)


def test_missing_values_reported_and_input_untouched():
    df = _frame(EQUAL)
    df.loc[0, "y"] = np.nan
    before = df.copy(deep=True)
    res = analyse_crd(df, SPEC)
    pd.testing.assert_frame_equal(df, before)
    tr = res["y"]
    assert tr.n_obs == 15 and tr.error_df == 11
    assert {"MISSING_TRAIT_VALUES", "UNEQUAL_SED"} <= {f.code for f in tr.flags}


@pytest.mark.parametrize("mutate, exc", [
    (lambda d: pd.concat([d, d.iloc[[0]]]), DesignError),                       # same unit twice
    (lambda d: d[d.genotype == "G1"], DesignError),                             # one genotype
    (lambda d: d[d.rep == "R1"], DesignError),                                  # nothing replicated
    (lambda d: d.assign(y=d.y.where(d.rep == "R1")), EstimationError),          # no error df for the trait
    (lambda d: d.assign(y=d.y.astype(str)), SpecificationError),                # non-numeric trait
    (lambda d: d.assign(genotype=d.genotype.where(d.index != 2)), SpecificationError),
    (lambda d: d.drop(columns="genotype"), SpecificationError),
])
def test_invalid_inputs_raise(mutate, exc):
    with pytest.raises(exc):
        analyse_crd(mutate(_frame(EQUAL)), SPEC)


def test_degenerate_and_negative_variance_flags():
    codes = lambda df: {f.code for f in analyse_crd(df, SPEC)["y"].flags}  # noqa: E731
    df = _frame(EQUAL)
    assert "CONSTANT_TRAIT" in codes(df.assign(y=5.0))
    assert "ZERO_ERROR_VARIANCE" in codes(df.assign(y=df.genotype.str[1:].astype(float)))
    assert "NEGATIVE_SIGMA2_G" in codes(_frame({"G1": [1, 2, 3], "G2": [3, 1, 2], "G3": [2, 3, 1]}))


def test_two_plots_per_genotype_gives_no_variance_test():
    """With 2 plots each, |residual - median| is equal within a genotype: the test would always reject."""
    rng = np.random.default_rng(1)
    df = _frame({f"G{i}": rng.normal(10, 1, 2) for i in range(8)})
    names = svc.diagnostics_table(svc.run_analysis(df, "crd", SPEC), "y")["Test"]
    assert not names.str.contains("Brown").any() and names.str.contains("Shapiro").any()


@pytest.mark.parametrize("table", [{"G1": [1, 2], "G2": [5]}, {"G1": [1, 2, 4], "G2": [5], "G3": [7, 9]}])
def test_smallest_layouts_still_produce_a_report(table):
    df = _frame(table)
    res = svc.run_analysis(df, "crd", SPEC)
    assert any(f.code == "SINGLE_UNIT_GENOTYPES" for f in res["y"].flags)
    ctx = ReportContext("p", "crd", res, df)
    assert interpretation(ctx, "y") and build_pdf(ctx)[:4] == b"%PDF"
