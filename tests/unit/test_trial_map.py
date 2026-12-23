"""The trial map shows every plot exactly once, whatever the design."""

import numpy as np
import pytest

from breederlab.simulation.synthetic import simulate_alpha_lattice, simulate_augmented, simulate_crd, simulate_rcbd
from breederlab.visualization.plots import trial_map_figure


@pytest.mark.parametrize("design", ["crd", "rcbd", "augmented", "augmented_wide", "alpha"])
def test_every_plot_is_drawn_once(design):
    kw, ent = {}, "genotype"
    if design == "crd":
        df, _ = simulate_crd(7, 5, seed=1)
    elif design == "rcbd":
        df, _ = simulate_rcbd(9, 3, seed=1)
        kw = dict(block="block")
    elif design == "alpha":
        df, _ = simulate_alpha_lattice(60, 5, 3, seed=1)
        kw = dict(block="block", replication="rep")
    else:  # blocks of 104 plots need several rows
        df, _ = simulate_augmented(4, 24 if design == "augmented" else 300, 3, seed=1)
        ent, kw = "entry", dict(block="block", checks=df["type"] == "check")
    df = df.copy()
    df.iloc[0, df.columns.get_loc("yield")] = np.nan
    fig = trial_map_figure(df, ent, "yield", **kw)
    z = np.array(fig.data[0].z, dtype=float)
    np.testing.assert_allclose(np.sort(z[np.isfinite(z)]), np.sort(df["yield"].dropna()))
    assert np.sum(np.array(fig.data[0].text, dtype=object) != "") == len(df)
    n_checks = int(kw["checks"].sum()) if "checks" in kw else 0
    assert len(fig.layout.shapes) - n_checks in (0, 1)  # one outline per check, one for the missing plot
    if "block" in kw:
        bands = df[kw.get("replication", "block")].astype(str).unique()
        assert list(fig.layout.yaxis.ticktext) == list(bands)
