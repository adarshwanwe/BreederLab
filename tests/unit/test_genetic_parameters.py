"""Genetic parameters: formulas by hand, selection intensity, refusal rules, design wiring."""

import numpy as np
import pandas as pd
import pytest

from breederlab.core.results import VarianceComponents
from breederlab.genetic_parameters import variability as gp
from breederlab.services import analysis as svc


def _vc(s2g, s2e, s2p=None):
    return VarianceComponents(s2g, s2e, s2g + s2e if s2p is None else s2p, "plot", 3.0, "x", "test method")


def test_formulas_by_hand():
    r, flags = gp.compute("y", _vc(16.0, 4.0), mean=50.0, mean_basis="m", k=2.06)
    assert r.gcv == pytest.approx(100 * 4 / 50)
    assert r.pcv == pytest.approx(100 * np.sqrt(20) / 50)
    assert r.ecv == pytest.approx(100 * 2 / 50)
    assert r.h2 == pytest.approx(0.8)
    assert r.ga == pytest.approx(2.06 * np.sqrt(20) * 0.8)
    assert r.gam == pytest.approx(100 * r.ga / 50)
    assert flags == []


def test_selection_intensity_values():
    assert gp.selection_intensity(0.05) == pytest.approx(2.0627, abs=1e-4)
    assert gp.selection_intensity(0.10) == pytest.approx(1.7550, abs=1e-4)
    assert gp.selection_intensity_finite(1, 2) == pytest.approx(1 / np.sqrt(np.pi), rel=1e-10)  # E[max of 2]
    assert gp.selection_intensity_finite(1, 3) == pytest.approx(3 / (2 * np.sqrt(np.pi)), rel=1e-9)
    assert gp.selection_intensity_finite(50, 1000) < gp.selection_intensity(0.05)
    assert gp.selection_intensity_finite(5000, 100000) == pytest.approx(gp.selection_intensity(0.05), abs=1e-3)


def test_finite_intensity_monte_carlo():
    rng = np.random.default_rng(1)
    x = np.sort(rng.normal(size=(100000, 12)), axis=1)[:, -2:].mean(1)
    se = x.std() / np.sqrt(len(x))
    assert abs(x.mean() - gp.selection_intensity_finite(2, 12)) < 4 * se


def test_negative_sigma2_g_truncated_with_flag():
    r, flags = gp.compute("y", _vc(-1.0, 4.0), 50.0, "m")
    assert r.sigma2_g == -1.0 and r.h2 == 0.0 and r.gcv == 0.0 and r.ga == 0.0
    assert any(f.code == "GP_SIGMA2_G_SET_TO_ZERO" for f in flags)


def test_nonpositive_phenotypic_variance_refused():
    r, flags = gp.compute("y", _vc(-5.0, 4.0, s2p=-1.0), 50.0, "m")
    assert not r.computed and np.isnan(r.h2) and np.isnan(r.gcv)
    assert any(f.code == "GP_NOT_COMPUTED" and f.severity.value == "blocking" for f in flags)


def test_nonpositive_mean():
    r, flags = gp.compute("y", _vc(16.0, 4.0), -3.0, "m")
    assert np.isnan(r.gcv) and np.isnan(r.gam) and r.h2 == pytest.approx(0.8)
    assert any(f.code == "GP_MEAN_NOT_POSITIVE" for f in flags)


@pytest.mark.parametrize("value,kind,label", [(9.99, "cv", "low"), (10, "cv", "moderate"), (20, "cv", "moderate"),
                                              (20.01, "cv", "high"), (0.29, "h2", "low"), (0.6, "h2", "moderate"),
                                              (0.61, "h2", "high"), (25, "gam", "high")])
def test_classification(value, kind, label):
    assert gp.classify(value, kind) == label


def test_rcbd_wiring_matches_hand_calculation():
    t = {"G1": [20, 22, 25], "G2": [18, 19, 23], "G3": [25, 27, 26], "G4": [15, 18, 20]}
    df = pd.DataFrame([{"g": g, "b": f"R{j}", "y": float(v)} for g, vs in t.items() for j, v in enumerate(vs)])
    res = svc.run_analysis(df, "rcbd", svc.build_spec("rcbd", genotype="g", block="b", traits=["y"]))
    tab, _, rows = svc.genetic_parameters(res)
    tr = res["y"]
    msg = tr.anova[0].row("Genotype").ms
    s2g = (msg - tr.error_ms) / 3
    s2p = s2g + tr.error_ms
    assert rows[0].h2 == pytest.approx(s2g / s2p, rel=1e-12)
    assert rows[0].gcv == pytest.approx(100 * np.sqrt(s2g) / tr.grand_mean, rel=1e-12)
    assert tab.loc[0, "GA"] == pytest.approx(2.06 * np.sqrt(s2p) * s2g / s2p, rel=1e-12)


def test_augmented_uses_test_entry_mean_and_exact_k_vc():
    df = svc.example_dataset("augmented")
    res = svc.run_analysis(df, "augmented", svc.build_spec("augmented", entry="entry", block="block",
                                                           entry_type="type", traits=["seed_yield_per_plant"]))
    _, _, rows = svc.genetic_parameters(res)
    m = res["seed_yield_per_plant"].means
    assert rows[0].mean == pytest.approx(m[m.type == "test"].adjusted_mean.mean())
    assert "exact" in rows[0].vc_method


def test_alpha_default_is_adarsh_convention():
    """GCV/PCV/h²/GA exactly as AdarshAlphaLattice computes them (R/alpha_lattice.R)."""
    from breederlab.simulation.synthetic import simulate_alpha_lattice

    df, _ = simulate_alpha_lattice(seed=12)
    res = svc.run_analysis(df, "alpha", svc.build_spec("alpha", genotype="genotype", replication="rep",
                                                       block="block", traits=["yield"]))
    tr = res["yield"]
    _, _, rows = svc.genetic_parameters(res)
    vg = tr.variance_components[0].sigma2_g
    vp = vg + tr.extra["adarsh"]["error_ms"]  # Vg (REML) + MSE of the PBIB.test REML ANOVA
    h2 = vg / vp
    assert rows[0].h2 == pytest.approx(h2)
    assert rows[0].gcv == pytest.approx(np.sqrt(vg) / tr.grand_mean * 100)
    assert rows[0].pcv == pytest.approx(np.sqrt(vp) / tr.grand_mean * 100)
    assert rows[0].ga == pytest.approx(2.06 * np.sqrt(vp) * h2)


def test_degenerate_trait_not_computed():
    g = np.repeat(np.arange(4), 3)
    b = np.tile(np.arange(3), 4)
    df = pd.DataFrame({"g": [f"G{i}" for i in g], "b": [f"R{j}" for j in b], "y": 10.0 + g + 0.5 * b})
    res = svc.run_analysis(df, "rcbd", svc.build_spec("rcbd", genotype="g", block="b", traits=["y"]))
    _, _, rows = svc.genetic_parameters(res)
    assert not rows[0].computed
