"""BreederLab vs Adarsh's AdarshAlphaLattice R package (github.com/adarshwanwe/AdarshAlphaLattice).

The package has been used for M.Sc. thesis analyses and is BreederLab's reference
implementation for alpha lattice trials. Its outputs are produced in CI by
tests/r_reference/adarsh_reference.R (the package needs agricolae from CRAN) and
read from $ADARSH_REF_DIR; locally the tests skip if that is not set.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from breederlab.experimental_designs.alpha_lattice import AlphaLatticeSpec, analyse_alpha_lattice

HERE = Path(__file__).parent
REF = os.environ.get("ADARSH_REF_DIR")
pytestmark = pytest.mark.skipif(not REF, reason="ADARSH_REF_DIR not set (AdarshAlphaLattice outputs come from CI)")

SETS = {
    "adarsh_alpha_trial": ("Rep", "Block", "Genotype",
                           ["DaysToFlowering", "PlantHeight_cm", "PodsPerPlant", "SeedYield_g"]),
    "alpha_complete": ("rep", "block", "genotype", ["yield"]),
    "alpha_missing": ("rep", "block", "genotype", ["yield"]),
}


def _cases():
    for name, (rep, blk, geno, traits) in SETS.items():
        for t in traits:
            yield name, rep, blk, geno, t


@pytest.fixture(scope="module")
def results():
    out = {}
    for name, (rep, blk, geno, traits) in SETS.items():
        data = pd.read_csv(HERE / "data" / f"{name}.csv")
        ref = json.loads((Path(REF) / f"{name}.json").read_text())
        res = analyse_alpha_lattice(data, AlphaLatticeSpec(genotype=geno, replication=rep, block=blk, traits=traits))
        out[name] = (res, ref)
    return out


def _row(tab, pattern):
    for r in tab:
        if pattern.lower() in r["source"].lower():
            return r
    raise KeyError(pattern)


@pytest.mark.parametrize("name,rep,blk,geno,trait", list(_cases()))
def test_core_quantities_match(results, name, rep, blk, geno, trait):
    res, ref = results[name]
    tr, rt = res[trait], ref["traits"][trait]
    pa = rt["pbib_anova"]
    print(f"\n[{name}/{trait}] PBIB ANOVA rows:", [(r["source"], r["df"], round(r["ms"], 6)) for r in pa])
    print("BreederLab table I:", [(r.source, r.df, round(r.ms, 6) if r.ms else None) for r in tr.anova[0].rows])
    print("BreederLab table II:", [(r.source, r.df, round(r.ms, 6) if r.ms else None) for r in tr.anova[1].rows])
    err = _row(pa, "resid")
    assert tr.error_df == err["df"]
    assert tr.error_ms == pytest.approx(err["ms"], rel=1e-8)
    assert tr.grand_mean == pytest.approx(rt["statistics"]["Mean"], rel=1e-10)
    assert tr.cv_percent == pytest.approx(rt["statistics"]["CV"], rel=1e-6)
    aov = {r["source"]: r for r in rt["aov"]}
    assert tr.anova[0].row("Replication").ms == pytest.approx(aov["Rep"]["ms"], rel=1e-8)
    assert tr.anova[0].row("Block within replication (ignoring genotypes)").ms == pytest.approx(
        aov["Block_uid"]["ms"], rel=1e-8)
    vg = [v["vcov"] for v in rt["vc_random"] if v["grp"] == "Genotype"][0]
    assert tr.variance_components[0].sigma2_g == pytest.approx(vg, rel=1e-4)
    m = tr.means.set_index("genotype")
    bl = pd.DataFrame(rt["blues"]).set_index("Genotype")
    np.testing.assert_allclose(m.loc[bl.index, "adjusted_mean"], bl["BLUE"], rtol=1e-6)
    bp = pd.DataFrame(rt["blups"]).set_index("Genotype")
    np.testing.assert_allclose(m.loc[bp.index, "blup"], bp["BLUP"], rtol=1e-4, atol=1e-5)
    pm = pd.DataFrame(rt["means"]).set_index("genotype")
    for col in ("adjusted_mean", "intra_block_mean"):
        dev = float(np.max(np.abs(m.loc[pm.index, col] - pm["adjusted"])))
        print(f"max |BreederLab {col} - PBIB y.adj| = {dev:.3e}")
    print("PBIB mean SE(m) =", float(np.mean(pm["se"])), " mean pairwise stderr =",
          float(np.mean(rt["comparison_stderr"])))
    print("BreederLab SE table:\n", tr.standard_errors.to_string())
    print("Adarsh summary:", [s for s in ref["summary"] if s["Trait"] == trait])
    print("Adarsh genetic parameters:", [g for g in ref["genetic_parameters"] if g["Trait"] == trait])
