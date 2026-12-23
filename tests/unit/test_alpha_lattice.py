"""Alpha lattice: validation, REML behaviour at boundaries, fallbacks, consistency."""

import numpy as np
import pandas as pd
import pytest

from breederlab.core.exceptions import DesignError, SpecificationError
from breederlab.experimental_designs import alpha_lattice as al
from breederlab.experimental_designs.alpha_lattice import AlphaLatticeSpec, analyse_alpha_lattice
from breederlab.simulation.synthetic import simulate_alpha_lattice
from breederlab.statistical_analysis import reml, reml_blocks

SPEC = AlphaLatticeSpec(genotype="genotype", replication="rep", block="block", traits=["yield"])


def test_duplicate_genotype_in_replication_rejected():
    df, _ = simulate_alpha_lattice(seed=1)
    df.loc[1, "genotype"] = df.loc[0, "genotype"]
    with pytest.raises(DesignError):
        analyse_alpha_lattice(df, SPEC)


def test_single_replication_rejected():
    df, _ = simulate_alpha_lattice(seed=1)
    with pytest.raises(DesignError):
        analyse_alpha_lattice(df[df.rep == "R1"], SPEC)


def test_roles_distinct():
    df, _ = simulate_alpha_lattice(seed=1)
    with pytest.raises(SpecificationError):
        analyse_alpha_lattice(df, AlphaLatticeSpec(genotype="genotype", replication="rep", block="rep",
                                                   traits=["yield"]))


def test_no_block_variance_gives_boundary_flag_and_equal_means():
    df, _ = simulate_alpha_lattice(sigma2_b=0.0, sigma2_r=0.0, seed=5)
    tr = analyse_alpha_lattice(df, SPEC)["yield"]
    if tr.extra["sigma2_block"] == 0.0:
        assert any(f.code == "REML_BLOCK_VARIANCE_ZERO" for f in tr.flags)
    assert tr.extra["efficiency_vs_rcbd"] == pytest.approx(1.0, abs=0.35)


def test_strong_blocks_make_lattice_more_efficient_than_rcbd():
    df, _ = simulate_alpha_lattice(sigma2_b=40.0, seed=6)
    tr = analyse_alpha_lattice(df, SPEC)["yield"]
    assert tr.extra["efficiency_vs_rcbd"] > 1.5
    assert tr.extra["efficiency_intra_vs_rcbd"] > 1.5


def test_zero_genetic_variance_boundary_flag():
    df, _ = simulate_alpha_lattice(sigma2_g=0.0, sigma2_e=9.0, seed=8)
    tr = analyse_alpha_lattice(df, SPEC)["yield"]
    if tr.variance_components[0].sigma2_g == 0.0:
        assert any(f.code == "REML_GENOTYPE_VARIANCE_ZERO" for f in tr.flags)
        assert tr.extra["h2_cullis"] == 0.0


def test_reml_unavailable_falls_back_to_intra_block(monkeypatch):
    monkeypatch.setattr(reml_blocks, "MAX_BLOCKS", 10)
    df, _ = simulate_alpha_lattice(seed=2)
    tr = analyse_alpha_lattice(df, SPEC)["yield"]
    assert any(f.code == "REML_UNAVAILABLE" for f in tr.flags)
    assert tr.variance_components[0].method.startswith("Henderson")  # REML rows absent
    np.testing.assert_allclose(tr.means["adjusted_mean"], tr.means["intra_block_mean"])


def test_block_labels_restarting_per_rep_are_nested():
    """B1 in R1 and B1 in R2 are different blocks."""
    df, _ = simulate_alpha_lattice(24, 4, 3, seed=3)
    tr = analyse_alpha_lattice(df, SPEC)["yield"]
    assert tr.extra["n_blocks"] == 18 and tr.anova[0].row(
        "Block within replication (ignoring genotypes)").df == 18 - 3


def test_genotype_without_data_flagged():
    df, _ = simulate_alpha_lattice(seed=4)
    df.loc[df.genotype == "G002", "yield"] = np.nan
    tr = analyse_alpha_lattice(df, SPEC)["yield"]
    assert any(f.code == "GENOTYPE_NO_DATA" for f in tr.flags)
    assert "G002" not in set(tr.means["genotype"])


def test_reml_matches_anova_for_balanced_rcbd_case():
    """One block per replication = RCBD: REML s2_g equals the ANOVA estimator when positive."""
    from breederlab.experimental_designs.rcbd import RCBDSpec, analyse_rcbd
    from breederlab.simulation.synthetic import simulate_rcbd

    df, _ = simulate_rcbd(10, 3, seed=9)
    y = df["yield"].to_numpy()
    G = pd.get_dummies(df.genotype).to_numpy(float)
    X = np.hstack([np.ones((len(y), 1)), pd.get_dummies(df.block).to_numpy(float)])
    fit = reml.fit_reml(y, X, {"genotype": G})
    anova = analyse_rcbd(df, RCBDSpec(genotype="genotype", block="block", traits=["yield"]))["yield"]
    assert fit.sigma2["genotype"] == pytest.approx(anova.variance_components[0].sigma2_g, rel=1e-6)
    assert fit.sigma2["residual"] == pytest.approx(anova.error_ms, rel=1e-6)
