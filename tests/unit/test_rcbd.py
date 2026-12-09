"""RCBD: textbook hand calculation (exact rational arithmetic), validation and flags."""

from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from breederlab.core.exceptions import DesignError, SpecificationError
from breederlab.core.flags import Severity
from breederlab.experimental_designs.rcbd import RCBDSpec, analyse_rcbd

# 4 genotypes x 3 blocks, small integers so the hand calculation is exact
TABLE = {
    "G1": [20, 22, 25],
    "G2": [18, 19, 23],
    "G3": [25, 27, 26],
    "G4": [15, 18, 20],
}


def _frame(table=TABLE):
    return pd.DataFrame(
        [{"genotype": g, "block": f"R{j + 1}", "y": float(v)}
         for g, vals in table.items() for j, v in enumerate(vals)]
    )


SPEC = RCBDSpec(genotype="genotype", block="block", traits=["y"])


def _hand_calculation(table):
    """Correction-factor formulas (Gomez & Gomez 1984, ch. 2), exact fractions."""
    vals = [[Fraction(v) for v in row] for row in table.values()]
    g, r = len(vals), len(vals[0])
    N = g * r
    GT = sum(sum(row) for row in vals)
    CF = GT * GT / N
    total = sum(v * v for row in vals for v in row) - CF
    ss_g = sum(sum(row) ** 2 for row in vals) / r - CF
    ss_b = sum(sum(vals[i][j] for i in range(g)) ** 2 for j in range(r)) / g - CF
    ss_e = total - ss_g - ss_b
    df_e = (g - 1) * (r - 1)
    return dict(total=total, ss_g=ss_g, ss_b=ss_b, ss_e=ss_e, df_e=df_e,
                ms_g=ss_g / (g - 1), ms_b=ss_b / (r - 1), ms_e=ss_e / df_e, r=r,
                mean=GT / N)


def test_anova_matches_hand_calculation():
    h = _hand_calculation(TABLE)
    res = analyse_rcbd(_frame(), SPEC)["y"]
    tab = res.anova[0]
    assert len(res.anova) == 1  # balanced: one table
    assert tab.row("Genotype").ss == pytest.approx(float(h["ss_g"]), rel=1e-12)
    assert tab.row("Block").ss == pytest.approx(float(h["ss_b"]), rel=1e-12)
    assert tab.row("Error").ss == pytest.approx(float(h["ss_e"]), rel=1e-12)
    assert tab.row("Total").ss == pytest.approx(float(h["total"]), rel=1e-12)
    assert tab.row("Error").df == h["df_e"] == res.error_df
    f = float(h["ms_g"] / h["ms_e"])
    assert tab.row("Genotype").f == pytest.approx(f, rel=1e-12)
    assert tab.row("Genotype").p == pytest.approx(stats.f.sf(f, 3, 6), rel=1e-10)
    assert tab.row("Genotype").error_term == "Error"


def test_variance_components_hand_calculation():
    h = _hand_calculation(TABLE)
    res = analyse_rcbd(_frame(), SPEC)["y"]
    plot, entry = res.variance_components
    s2g = (h["ms_g"] - h["ms_e"]) / h["r"]
    assert plot.ems_coefficient == pytest.approx(3.0)
    assert plot.sigma2_g == pytest.approx(float(s2g), rel=1e-12)
    assert plot.sigma2_e == pytest.approx(float(h["ms_e"]), rel=1e-12)
    assert plot.sigma2_p == pytest.approx(float(s2g + h["ms_e"]), rel=1e-12)
    assert entry.sigma2_p == pytest.approx(float(s2g + h["ms_e"] / 3), rel=1e-12)
    assert "plot" in plot.basis and "entry mean" in entry.basis


def test_means_sed_cd_cv_hand_calculation():
    h = _hand_calculation(TABLE)
    res = analyse_rcbd(_frame(), SPEC)["y"]
    for g, vals in TABLE.items():
        row = res.means.set_index("genotype").loc[g]
        assert row.ls_mean == pytest.approx(np.mean(vals))
        assert row.se_mean == pytest.approx(np.sqrt(float(h["ms_e"]) / 3), rel=1e-10)
    sed = np.sqrt(2 * float(h["ms_e"]) / 3)
    se = res.standard_errors.iloc[0]
    assert se.se_d == pytest.approx(sed, rel=1e-12)
    assert se.cd == pytest.approx(stats.t.ppf(0.975, 6) * sed, rel=1e-12)
    assert res.cv_percent == pytest.approx(100 * np.sqrt(float(h["ms_e"])) / float(h["mean"]))


def test_negative_sigma2_g_flagged_not_hidden():
    # Latin-square pattern: genotype and block means identical -> SS_G = 0 < MS_E
    t = {"G1": [1, 2, 3], "G2": [2, 3, 1], "G3": [3, 1, 2]}
    res = analyse_rcbd(_frame(t), SPEC)["y"]
    vc = res.variance_components[0]
    assert vc.sigma2_g < 0
    assert vc.sigma2_g_truncated == 0.0
    assert any(f.code == "NEGATIVE_SIGMA2_G" for f in res.flags)


def test_input_not_modified_and_hash_stable():
    df = _frame()
    before = df.copy(deep=True)
    r1 = analyse_rcbd(df, SPEC)
    r2 = analyse_rcbd(df, SPEC)
    pd.testing.assert_frame_equal(df, before)
    assert r1.provenance.data_sha256 == r2.provenance.data_sha256


def test_row_order_does_not_change_results():
    df = _frame()
    a = analyse_rcbd(df, SPEC)["y"]
    b = analyse_rcbd(df.sample(frac=1, random_state=5), SPEC)["y"]
    assert a.anova[0].row("Genotype").ss == pytest.approx(b.anova[0].row("Genotype").ss, rel=1e-12)


def test_missing_trait_value_reported_and_unbalanced_path():
    df = _frame()
    df.loc[0, "y"] = np.nan
    res = analyse_rcbd(df, SPEC)["y"]
    assert any(f.code == "MISSING_TRAIT_VALUES" for f in res.flags)
    assert res.n_obs == 11 and res.error_df == 5
    assert len(res.anova) == 2  # both sequential orders reported
    assert res.anova[0].row("Genotype (eliminating blocks)").df == 3
    assert 2 < res.variance_components[0].ems_coefficient < 3


def test_multiple_traits():
    df = _frame()
    df["y2"] = df["y"] * 2 + 1
    res = analyse_rcbd(df, RCBDSpec(genotype="genotype", block="block", traits=["y", "y2"]))
    assert res["y2"].anova[0].row("Genotype").f == pytest.approx(res["y"].anova[0].row("Genotype").f)


@pytest.mark.parametrize("mutate, exc", [
    (lambda d: pd.concat([d, d.iloc[[0]]]), DesignError),            # duplicate plot
    (lambda d: d[d.block == "R1"], DesignError),                      # one block
    (lambda d: d[d.genotype == "G1"], DesignError),                   # one genotype
    (lambda d: d.assign(y=d.y.astype(str)), SpecificationError),      # non-numeric trait
    (lambda d: d.assign(block=d.block.where(d.index != 2)), SpecificationError),  # NA block
    (lambda d: d.drop(columns="block"), SpecificationError),          # missing column
])
def test_invalid_inputs_raise(mutate, exc):
    with pytest.raises(exc):
        analyse_rcbd(mutate(_frame()), SPEC)


def test_low_error_df_warning():
    res = analyse_rcbd(_frame(), SPEC)["y"]  # df_e = 6
    assert any(f.code == "LOW_ERROR_DF" and f.severity == Severity.WARNING for f in res.flags)


def test_spec_validation():
    with pytest.raises(ValueError):
        RCBDSpec(genotype="g", block="b", traits=[])
    with pytest.raises(ValueError):
        RCBDSpec(genotype="g", block="b", traits=["y", "y"])
    with pytest.raises(ValueError):
        RCBDSpec(genotype="g", block="b", traits=["y"], alpha=1.5)
