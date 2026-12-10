"""BreederLab vs Adarsh's AdarshAlphaLattice R package (github.com/adarshwanwe/AdarshAlphaLattice).

The package has been used for M.Sc. thesis analyses and is BreederLab's reference
implementation for alpha lattice trials. CI installs it from GitHub, runs it through
tests/r_reference/adarsh_reference.R (it needs agricolae from CRAN), and points
$ADARSH_REF_DIR at the outputs. Locally the tests skip if that variable is not set.

Tolerance: REML optima from nlme (inside PBIB.test) and lme4 agree with BreederLab to
about 1e-6 relative, limited by those optimisers' stopping rules, hence rel = 1e-5.
The package's published tables are rounded (3 or 2 decimals) and are compared at
that precision.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from breederlab.experimental_designs.alpha_lattice import AlphaLatticeSpec, analyse_alpha_lattice
from breederlab.services import analysis as svc

HERE = Path(__file__).parent
REF = os.environ.get("ADARSH_REF_DIR")
pytestmark = pytest.mark.skipif(not REF, reason="ADARSH_REF_DIR not set (AdarshAlphaLattice outputs come from CI)")
REL = 1e-5

SETS = {
    "adarsh_alpha_trial": ("Rep", "Block", "Genotype",
                           ["DaysToFlowering", "PlantHeight_cm", "PodsPerPlant", "SeedYield_g"]),
    "alpha_complete": ("rep", "block", "genotype", ["yield"]),
    "alpha_missing": ("rep", "block", "genotype", ["yield"]),
}
CASES = [(n, t) for n, (_, _, _, ts) in SETS.items() for t in ts]


@pytest.fixture(scope="module")
def results():
    out = {}
    for name, (rep, blk, geno, traits) in SETS.items():
        data = pd.read_csv(HERE / "data" / f"{name}.csv")
        ref = json.loads((Path(REF) / f"{name}.json").read_text(encoding="utf-8"))
        res = analyse_alpha_lattice(data, AlphaLatticeSpec(genotype=geno, replication=rep, block=blk, traits=traits))
        out[name] = (res, ref, data)
    return out


def _row(tab, pattern):
    return next(r for r in tab if pattern.lower() in r["source"].lower())


@pytest.mark.parametrize("name,trait", CASES)
def test_pbib_anova_error_and_genotype(results, name, trait):
    res, ref, _ = results[name]
    tr, rt = res[trait], ref["traits"][trait]
    a = tr.extra["adarsh"]
    err, geno = _row(rt["pbib_anova"], "resid"), _row(rt["pbib_anova"], "genotype")
    assert a["error_df"] == err["df"]
    assert a["error_ms"] == pytest.approx(err["ms"], rel=REL)
    assert a["genotype_df"] == geno["df"]
    assert a["genotype_F"] == pytest.approx(geno["f"], rel=REL)
    assert a["genotype_ms"] == pytest.approx(geno["ms"], rel=REL)
    assert a["genotype_p"] == pytest.approx(geno["p"], rel=1e-3, abs=1e-12)
    assert a["cv_percent"] == pytest.approx(rt["statistics"]["CV"], rel=REL)
    assert tr.grand_mean == pytest.approx(rt["statistics"]["Mean"], rel=1e-12)


@pytest.mark.parametrize("name,trait", CASES)
def test_classical_anova_rep_and_block_ms(results, name, trait):
    res, ref, _ = results[name]
    tr = res[trait]
    aov = {r["source"]: r for r in ref["traits"][trait]["aov"]}
    t = tr.anova[0]
    assert t.row("Replication").ms == pytest.approx(aov["Rep"]["ms"], rel=1e-10)
    assert t.row("Block within replication (ignoring genotypes)").ms == pytest.approx(aov["Block_uid"]["ms"], rel=1e-10)
    assert t.row("Block within replication (ignoring genotypes)").df == aov["Block_uid"]["df"]


@pytest.mark.parametrize("name,trait", CASES)
def test_adjusted_means_blues_blups(results, name, trait):
    res, ref, _ = results[name]
    tr, rt = res[trait], ref["traits"][trait]
    m = tr.means.set_index("genotype")
    pm = pd.DataFrame(rt["means"]).set_index("genotype")
    np.testing.assert_allclose(m.loc[pm.index, "adjusted_mean"], pm["adjusted"], rtol=REL)  # PBIB y.adj
    np.testing.assert_allclose(m.loc[pm.index, "se_mean"], pm["se"], rtol=1e-4)
    bl = pd.DataFrame(rt["blues"]).set_index("Genotype")
    np.testing.assert_allclose(m.loc[bl.index, "blue"], bl["BLUE"], rtol=REL)  # lmerTest + emmeans
    np.testing.assert_allclose(m.loc[bl.index, "blue_se"], bl["SE"], rtol=1e-4)
    # BLUPs: the package fits lme4 with its default stopping tolerance; refitting that model with
    # rhoend = 1e-12 reproduces BreederLab's BLUPs and gives a better REML criterion (verified:
    # DaysToFlowering G02 0.0292312 default vs 0.0291834 tight). Differences are <= ~1e-4.
    bp = pd.DataFrame(rt["blups"]).set_index("Genotype")
    np.testing.assert_allclose(m.loc[bp.index, "blup"], bp["BLUP"], rtol=1e-4, atol=2e-4)
    assert tr.extra["adarsh"]["sed"] == pytest.approx(float(np.mean(rt["comparison_stderr"])), rel=1e-4)
    # Vg: same lme4 default-tolerance effect as the BLUPs (verified: SeedYield_g default
    # 3.62692106, rhoend=1e-12 3.62651129 = BreederLab, with a better REML criterion).
    vg = next(v["vcov"] for v in rt["vc_random"] if v["grp"] == "Genotype")
    assert tr.variance_components[0].sigma2_g == pytest.approx(vg, rel=5e-4)


@pytest.mark.parametrize("name", list(SETS))
def test_summary_and_genetic_parameter_tables(results, name):
    """The package's published tables, at their printed precision."""
    res, ref, data = results[name]
    gp_tab, _, rows = svc.genetic_parameters(res)
    ours = gp_tab.set_index("Trait")
    for s in ref["summary"]:
        t = s["Trait"]
        tr, a = res[t], res[t].extra["adarsh"]
        y = data[t].dropna()
        for key, val in (("GrandMean", tr.grand_mean), ("SD", y.std(ddof=1)), ("SEm", a["sem"]), ("SEd", a["sed"]),
                         ("CD_5pct", a["cd"]), ("CV_pct", a["cv_percent"]), ("ErrorMSE", a["error_ms"]),
                         ("Vg", tr.variance_components[0].sigma2_g), ("Ve", tr.variance_components[0].sigma2_e),
                         ("H2_broad", ours.loc[t, "h² (broad sense)"])):
            assert round(val, 3) == pytest.approx(s[key], abs=1.01e-3), (t, key, val, s[key])
        assert s["ErrorDF"] == a["error_df"]
    for g in ref["genetic_parameters"]:
        t = g["Trait"]
        assert round(ours.loc[t, "GCV (%)"], 2) == pytest.approx(g["GCV (%)"], abs=0.0101), (t, "GCV")
        assert round(ours.loc[t, "PCV (%)"], 2) == pytest.approx(g["PCV (%)"], abs=0.0101), (t, "PCV")
        assert round(ours.loc[t, "h² (broad sense)"], 3) == pytest.approx(g["h2 (broad sense)"], abs=1.01e-3)
        assert round(ours.loc[t, "GA"], 3) == pytest.approx(g["Genetic Advance"], abs=1.01e-3), (t, "GA")
        assert round(ours.loc[t, "GAM (%)"], 2) == pytest.approx(g["GAM (%)"], abs=0.0101), (t, "GAM")


@pytest.mark.parametrize("name", list(SETS))
def test_thesis_anova_table(results, name):
    res, ref, _ = results[name]
    rows = {r["Trait"]: r for r in ref["anova"]}
    for t, tr in res.traits.items():
        th = next(tab for tab in tr.anova if "thesis" in tab.title)
        assert f"{th.row('Replication').ms:.3f}" == rows[t]["Replication"]
        assert f"{th.row('Blocks within replication').ms:.3f}" == rows[t]["Blocks"]
        g = th.row("Genotype (adjusted, REML)")
        stars = "**" if g.p < 0.01 else "*" if g.p < 0.05 else ""
        assert f"{g.ms:.3f}{stars}" == rows[t]["Genotype"]
        assert f"{th.row('Error (REML)').ms:.3f}" == rows[t]["Error"]
