"""Invariants that must hold for ANY dataset (hypothesis generates the data)."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from breederlab.experimental_designs.augmented_rcbd import AugmentedRCBDSpec, analyse_augmented_rcbd
from breederlab.experimental_designs.rcbd import RCBDSpec, analyse_rcbd

SETTINGS = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
RSPEC = RCBDSpec(genotype="g", block="b", traits=["y"])
ASPEC = AugmentedRCBDSpec(entry="e", block="b", traits=["y"], entry_type="k")


@st.composite
def rcbd_data(draw):
    g = draw(st.integers(2, 7))
    r = draw(st.integers(2, 5))
    vals = draw(st.lists(st.floats(-1e3, 1e3, allow_nan=False), min_size=g * r, max_size=g * r))
    df = pd.DataFrame({"g": np.repeat([f"G{i}" for i in range(g)], r),
                       "b": np.tile([f"B{j}" for j in range(r)], g), "y": vals})
    n_drop = draw(st.integers(0, max(0, min(3, g * r - g - r - 1))))
    drop = draw(st.lists(st.integers(0, g * r - 1), min_size=n_drop, max_size=n_drop, unique=True))
    out = df.drop(index=drop)
    if out.g.nunique() < g or out.b.nunique() < r:
        out = df
    if out["y"].std() < 1e-6:  # constant response: nothing to partition
        out = out.assign(y=out["y"] + np.arange(len(out)))
    return out.reset_index(drop=True)


@st.composite
def aug_data(draw):
    b = draw(st.integers(2, 5))
    c = draw(st.integers(2, 4))
    t = draw(st.integers(2, 12))
    rows = [(f"B{j}", f"C{i}", "check") for j in range(b) for i in range(c)]
    blocks = draw(st.lists(st.integers(0, b - 1), min_size=t, max_size=t))
    rows += [(f"B{blocks[k]}", f"T{k}", "test") for k in range(t)]
    vals = draw(st.lists(st.floats(-500, 500, allow_nan=False), min_size=len(rows), max_size=len(rows)))
    df = pd.DataFrame(rows, columns=["b", "e", "k"]).assign(y=vals)
    return df.assign(y=df.y + np.arange(len(df)) * 1e-3)


def _close(a, b, scale):
    return abs(a - b) <= 1e-8 * max(1.0, scale)


@SETTINGS
@given(rcbd_data())
def test_rcbd_ss_partition(df):
    res = analyse_rcbd(df, RSPEC)["y"]
    for tab in res.anova:
        total = tab.row("Total").ss
        parts = sum(r.ss for r in tab.rows if r.source != "Total")
        assert _close(parts, total, total)
        assert sum(r.df for r in tab.rows if r.source != "Total") == tab.row("Total").df


@SETTINGS
@given(rcbd_data(), st.floats(-100, 100), st.floats(0.1, 10))
def test_rcbd_affine_invariance(df, a, s):
    """y -> a + s*y: SS scale by s^2, F and p unchanged."""
    r1 = analyse_rcbd(df, RSPEC)["y"]
    r2 = analyse_rcbd(df.assign(y=a + s * df.y), RSPEC)["y"]
    g1, g2 = r1.anova[0].rows[1], r2.anova[0].rows[1]
    assert g2.ss == pytest.approx(s**2 * g1.ss, rel=1e-6, abs=1e-6)
    if g1.f is not None and r1.error_ms > 1e-6 * max(1, abs(df.y).max()) ** 2:
        assert g2.f == pytest.approx(g1.f, rel=1e-6)


@SETTINGS
@given(rcbd_data(), st.randoms(use_true_random=False))
def test_rcbd_permutation_and_relabel_invariance(df, rnd):
    r1 = analyse_rcbd(df, RSPEC)["y"]
    perm = df.sample(frac=1, random_state=rnd.randint(0, 10**6))
    relabel = perm.assign(g="X" + perm.g, b="Z" + perm.b)
    r2 = analyse_rcbd(relabel, RSPEC)["y"]
    for x, y in zip(r1.anova[0].rows, r2.anova[0].rows):
        assert _close(x.ss, y.ss, abs(x.ss))
    assert _close(r1.variance_components[0].sigma2_g, r2.variance_components[0].sigma2_g,
                  abs(r1.variance_components[0].sigma2_g))


@SETTINGS
@given(aug_data())
def test_augmented_partitions(df):
    res = analyse_augmented_rcbd(df, ASPEC)["y"]
    t1, t2 = res.anova
    total = t1.row("Total").ss
    trt1 = t1.row("Treatment (eliminating blocks)")
    sub1 = [t1.row("  Check"), t1.row("    Test vs Check (elim. blocks, checks)"),
            t1.row("    Test (elim. blocks, checks, test vs check)")]
    assert _close(sum(r.ss for r in sub1), trt1.ss, total)
    assert _close(t1.row("Block (ignoring treatments)").ss + trt1.ss + res.error_ms * res.error_df,
                  total, total)
    trt2 = t2.row("Treatment (ignoring blocks)")
    sub2 = [t2.row("  Check"), t2.row("  Test"), t2.row("  Test vs Check")]
    assert _close(sum(r.ss for r in sub2), trt2.ss, total)
    assert _close(trt2.ss + t2.row("Block (eliminating treatments)").ss
                  + res.error_ms * res.error_df, total, total)
    b, c = df.b.nunique(), df[df.k == "check"].e.nunique()
    assert res.error_df == (b - 1) * (c - 1)


@SETTINGS
@given(aug_data())
def test_augmented_adjusted_means_are_federer(df):
    """Adjusted test mean = y - (block check mean - overall check mean), for any layout."""
    res = analyse_augmented_rcbd(df, ASPEC)["y"]
    chk = df[df.k == "check"]
    rj = chk.groupby("b").y.mean() - chk.y.mean()
    m = res.means.set_index("entry")
    for _, row in df[df.k == "test"].iterrows():
        expected = row.y - rj[row.b]
        assert _close(m.loc[row.e, "adjusted_mean"], expected, abs(df.y).max())
