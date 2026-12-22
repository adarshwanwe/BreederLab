"""BreederLab vs independent R calculations (tests/r_reference/reference.R).

R reference: base lm()/anova(), emmeans (LS means, pairwise SEs), lme4 (REML),
plus Federer's hand formulas. Expected values are committed as JSON so the
tests do not require R; `test_r_fixtures_reproducible` regenerates them when
Rscript is available.
"""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import r_reference_available

from breederlab.experimental_designs.augmented_rcbd import AugmentedRCBDSpec, analyse_augmented_rcbd
from breederlab.experimental_designs.crd import CRDSpec, analyse_crd
from breederlab.experimental_designs.rcbd import RCBDSpec, analyse_rcbd
from breederlab.statistical_analysis.diagnostics import residual_diagnostics

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
RTOL = 1e-9


def load(name):
    return (pd.read_csv(HERE / "data" / f"{name}.csv"),
            json.loads((HERE / "expected" / f"{name}.json").read_text(encoding="utf-8")))


def ref_rows(rows):
    return {r["source"]: r for r in rows}


# ------------------------------------------------------------------- CRD
@pytest.mark.parametrize("name", ["crd_balanced", "crd_unequal", "crd_lowvar"])
def test_crd_against_r(name):
    data, ref = load(name)
    res = analyse_crd(data, CRDSpec(genotype="genotype", replication="replication", traits=["yield"]))["yield"]
    a, tab = ref_rows(ref["anova"]), res.anova[0]
    assert tab.row("Genotype").ss == pytest.approx(a["genotype"]["ss"], rel=RTOL)
    assert tab.row("Genotype").df == a["genotype"]["df"]
    assert tab.row("Genotype").f == pytest.approx(a["genotype"]["f"], rel=RTOL)
    assert tab.row("Genotype").p == pytest.approx(ref["p"], rel=1e-7)
    assert tab.row("Error").ss == pytest.approx(a["Residuals"]["ss"], rel=RTOL)
    assert res.error_df == ref["df_error"]
    assert res.cv_percent == pytest.approx(ref["cv"], rel=RTOL)
    # means and every pairwise SE (emmeans)
    lsm = pd.DataFrame(ref["ls_means"]).set_index("genotype")
    ours = res.means.set_index("genotype")
    np.testing.assert_allclose(ours.loc[lsm.index, "ls_mean"], lsm["ls_mean"], rtol=RTOL)
    np.testing.assert_allclose(ours.loc[lsm.index, "se_mean"], lsm["se"], rtol=1e-8)
    pairs, sp = pd.DataFrame(ref["pairs"]), res.extra["se_d_pairs"]
    look = {frozenset((x, y)): s for x, y, s in zip(sp.g1, sp.g2, sp.se_d)}
    np.testing.assert_allclose([look[frozenset((x, y))] for x, y in zip(pairs.a, pairs.b)], pairs.se, rtol=1e-8)
    se = res.standard_errors
    np.testing.assert_allclose(se["cd"], ref["t05"] * se["se_d"], rtol=1e-9)
    assert se["se_d"].iloc[0] == pytest.approx(pairs.se.mean(), rel=1e-8)
    # variance components
    vc = res.variance_components[0]
    assert vc.ems_coefficient == pytest.approx(ref["k"], rel=RTOL)
    assert vc.sigma2_g == pytest.approx(ref["sigma2_g_anova"], rel=1e-8)
    if res.extra["balanced"] and ref["sigma2_g_anova"] > 0:
        assert vc.sigma2_g == pytest.approx(ref["sigma2_g_reml"], rel=1e-5)
        assert vc.sigma2_e == pytest.approx(ref["sigma2_e_reml"], rel=1e-5)
    # diagnostics
    rf = res.extra["residuals"]
    r_stud = np.array([np.nan if v in ("NA", "NaN", None) else v for v in ref["studentized"]], float)
    ok = rf["informative"].to_numpy()
    np.testing.assert_allclose(rf["studentized"].to_numpy()[ok], r_stud[ok], rtol=1e-7, atol=1e-12)
    sw, bf = residual_diagnostics(rf)
    assert (sw.statistic, sw.p) == (pytest.approx(ref["shapiro_w"], rel=1e-7), pytest.approx(ref["shapiro_p"], rel=1e-5))
    assert (bf.statistic, bf.p) == (pytest.approx(ref["bf_f"], rel=1e-7), pytest.approx(ref["bf_p"], rel=1e-6))
    assert "genotypes" in bf.name


# ------------------------------------------------------------------ RCBD
@pytest.mark.parametrize("name", ["rcbd_balanced", "rcbd_missing", "rcbd_lowvar"])
def test_rcbd_against_r(name):
    data, ref = load(name)
    res = analyse_rcbd(data, RCBDSpec(genotype="genotype", block="block", traits=["yield"]))["yield"]
    balanced = res.extra["balanced"]
    a1 = ref_rows(ref["anova_block_first"])
    t1 = res.anova[0]
    g_lab = "Genotype" if balanced else "Genotype (eliminating blocks)"
    b_lab = "Block" if balanced else "Block (ignoring genotypes)"
    for ours, theirs in ((g_lab, "genotype"), (b_lab, "block")):
        assert t1.row(ours).ss == pytest.approx(a1[theirs]["ss"], rel=RTOL)
        assert t1.row(ours).df == a1[theirs]["df"]
        assert t1.row(ours).f == pytest.approx(a1[theirs]["f"], rel=RTOL)
    assert res.error_ms == pytest.approx(ref["mse"], rel=RTOL)
    assert res.error_df == ref["df_error"]
    assert res.cv_percent == pytest.approx(ref["cv"], rel=RTOL)
    if not balanced:
        a2 = ref_rows(ref["anova_genotype_first"])
        t2 = res.anova[1]
        assert t2.row("Genotype (ignoring blocks)").ss == pytest.approx(a2["genotype"]["ss"], rel=RTOL)
        assert t2.row("Block (eliminating genotypes)").ss == pytest.approx(a2["block"]["ss"], rel=RTOL)

    lsm = pd.DataFrame(ref["ls_means"]).set_index("genotype")
    ours = res.means.set_index("genotype")
    np.testing.assert_allclose(ours.loc[lsm.index, "ls_mean"], lsm["ls_mean"], rtol=RTOL)
    np.testing.assert_allclose(ours.loc[lsm.index, "se_mean"], lsm["se"], rtol=1e-8)

    pairs = pd.DataFrame(ref["pairs"])
    sp = res.extra["se_d_pairs"]
    look = {frozenset((a, b)): s for a, b, s in zip(sp.g1, sp.g2, sp.se_d)}
    ours_se = np.array([look[frozenset((a, b))] for a, b in zip(pairs.a, pairs.b)])
    np.testing.assert_allclose(ours_se, pairs.se, rtol=1e-8)

    if balanced:
        se = res.standard_errors.iloc[0]
        assert se.se_d == pytest.approx(ref["sed"], rel=RTOL)
        assert se.cd == pytest.approx(ref["cd05"], rel=1e-8)
        vc = res.variance_components[0]
        assert vc.sigma2_g == pytest.approx(ref["sigma2_g_anova"], rel=RTOL)
        if ref["sigma2_g_anova"] > 0:  # REML = ANOVA estimator when balanced & positive
            assert vc.sigma2_g == pytest.approx(ref["sigma2_g_reml"], rel=1e-5)
            assert vc.sigma2_e == pytest.approx(ref["sigma2_e_reml"], rel=1e-5)


# ------------------------------------------------------------ Augmented RCBD
SPEC = AugmentedRCBDSpec(entry="entry", block="block", traits=["yield"], entry_type="type")


@pytest.mark.parametrize("name", ["aug_standard", "aug_large", "aug_missing_check"])
def test_augmented_against_r(name):
    data, ref = load(name)
    res = analyse_augmented_rcbd(data, SPEC)["yield"]
    t1, t2 = res.anova
    aT, aB, aS = (ref_rows(ref[k]) for k in ("anova_treat_adjusted", "anova_block_adjusted", "anova_split"))

    assert res.error_df == ref["df_error"]
    assert res.error_ms == pytest.approx(ref["mse"], rel=RTOL)
    # Table I
    assert t1.row("Block (ignoring treatments)").ss == pytest.approx(aT["block"]["ss"], rel=RTOL)
    assert t1.row("Treatment (eliminating blocks)").ss == pytest.approx(aT["entry"]["ss"], rel=RTOL)
    assert t1.row("Treatment (eliminating blocks)").f == pytest.approx(aT["entry"]["f"], rel=RTOL)
    assert t1.row("  Check").ss == pytest.approx(ref["ss_check_elim_blocks"], rel=RTOL)
    assert t1.row("    Test (elim. blocks, checks, test vs check)").ss == pytest.approx(aS["tst"]["ss"], rel=RTOL)
    tvc = aS["grp"]["ss"] - ref["ss_check_elim_blocks"]
    assert t1.row("    Test vs Check (elim. blocks, checks)").ss == pytest.approx(tvc, rel=1e-8, abs=1e-9)
    # Table II
    assert t2.row("Treatment (ignoring blocks)").ss == pytest.approx(aB["entry"]["ss"], rel=RTOL)
    assert t2.row("Block (eliminating treatments)").ss == pytest.approx(aB["block"]["ss"], rel=RTOL)
    assert t2.row("Block (eliminating treatments)").f == pytest.approx(aB["block"]["f"], rel=RTOL)
    assert t2.row("  Check").ss == pytest.approx(ref["ss_check_ign_blocks"], rel=RTOL)
    assert t2.row("  Test").ss == pytest.approx(ref["ss_test_ign_blocks"], rel=RTOL)
    assert t2.row("  Test vs Check").ss == pytest.approx(ref["ss_tvc_ign_blocks"], rel=1e-8, abs=1e-9)

    # LS (adjusted) means and SEs vs emmeans
    lsm = pd.DataFrame(ref["ls_means"]).set_index("entry")
    ours = res.means.set_index("entry")
    np.testing.assert_allclose(ours.loc[lsm.index, "adjusted_mean"], lsm["ls_mean"], rtol=RTOL)
    np.testing.assert_allclose(ours.loc[lsm.index, "se_mean"], lsm["se"], rtol=1e-8)
    # four comparison types vs emmeans pairwise SEs
    rse = pd.DataFrame(ref["se_by_type"]).set_index("type")["se"]
    se = res.standard_errors.set_index("comparison")["se_d"]
    np.testing.assert_allclose(se.loc[rse.index], rse, rtol=1e-8)

    if name != "aug_missing_check":  # Federer hand formulas: standard layout only
        assert res.error_df == (ref["b"] - 1) * (ref["c"] - 1)
        assert t1.row("Error").ss == pytest.approx(ref["ss_error_check_interaction"], rel=RTOL)
        fed = pd.DataFrame(ref["federer_adj_test"]).set_index("entry")["adj"]
        np.testing.assert_allclose(ours.loc[fed.index, "adjusted_mean"], fed, rtol=RTOL)
        for chk, v in ref["federer_check_means"].items():
            assert ours.loc[chk, "adjusted_mean"] == pytest.approx(v, rel=RTOL)
        for k, v in ref["federer_se"].items():
            assert se.loc[k] == pytest.approx(v, rel=1e-10)


@pytest.mark.skipif(not r_reference_available(), reason="R or its reference packages not installed")
def test_r_fixtures_reproducible(tmp_path):
    """Re-run the R script into a temporary directory and compare with the committed
    fixtures. The committed files are never rewritten by the test suite (audit D13)."""
    subprocess.run(["Rscript", "tests/r_reference/reference.R", str(tmp_path)], cwd=ROOT, check=True,
                   capture_output=True)
    committed = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in (HERE / "expected").glob("*.json")}
    fresh = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in tmp_path.glob("*.json")}
    assert set(fresh) == set(committed)
    for name in committed:
        assert_same_json(fresh[name], committed[name], name)


def assert_same_json(a, b, where=""):
    """Equal up to rounding: another BLAS changes the last digits of R's own output."""
    if isinstance(b, dict):
        assert set(a) == set(b), where
        for k in b:
            assert_same_json(a[k], b[k], f"{where}.{k}")
    elif isinstance(b, list):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same_json(x, y, f"{where}[{i}]")
    elif isinstance(b, (int, float)) and not isinstance(b, bool):
        assert a == pytest.approx(b, rel=1e-8, abs=1e-9), where
    else:
        assert a == b, where


@pytest.mark.parametrize("name", ["augflex_uneven", "augflex_linked", "augflex_single", "augflex_noblocks"])
def test_flexible_augmented_against_r(name):
    """Unequal blocks, checks missing / repeated / different by block, one check, no blocks."""
    data, ref = load(name)
    hb = "block" in data
    res = analyse_augmented_rcbd(data, AugmentedRCBDSpec(entry="entry", block="block" if hb else None,
                                                         traits=["yield"], entry_type="type"))["yield"]
    t1 = res.anova[0]
    assert (res.error_df, res.error_ms) == (ref["df_error"], pytest.approx(ref["mse"], rel=RTOL))
    trt = t1.row("Treatment (eliminating blocks)" if hb else "Treatment")
    assert (trt.df, trt.ss) == (ref["df_entry"], pytest.approx(ref["ss_entry_adj"], rel=RTOL))
    tst = t1.row("    Test (elim. blocks, checks, test vs check)" if hb else "    Test")
    assert (tst.df, tst.ss) == (ref["df_test"], pytest.approx(ref["ss_test"], rel=RTOL))
    vc = res.variance_components[0]
    assert vc.ems_coefficient == pytest.approx(ref["k"], rel=1e-9)
    assert vc.sigma2_g == pytest.approx(ref["sigma2_g"], rel=1e-8)
    if hb:
        assert res.anova[1].row("Block (eliminating treatments)").ss == pytest.approx(ref["ss_block_elim"], rel=RTOL)
        tk = res.extra["tukey_nonadditivity"]
        if name == "augflex_single":  # one check: no check x block table, so the test does not exist
            assert tk is None
        else:
            assert tk.statistic == pytest.approx(ref["tukey_f"], rel=1e-6)
    else:
        assert len(res.anova) == 1 and "block_effects" not in res.extra
    lsm = pd.DataFrame(ref["ls_means"]).set_index("entry")
    ours = res.means.set_index("entry").loc[lsm.index]
    np.testing.assert_allclose(ours["adjusted_mean"], lsm["ls_mean"], rtol=1e-9)
    np.testing.assert_allclose(ours["se_mean"], lsm["se"], rtol=1e-8)
    rse = pd.DataFrame(ref["se_d"]).set_index("type")
    se = res.standard_errors.set_index("comparison").loc[rse.index]
    for a, b in (("se_d", "mean"), ("se_d_min", "min"), ("se_d_max", "max"), ("n_pairs", "n")):
        np.testing.assert_allclose(se[a], rse[b], rtol=1e-8)


# ------------------------------------------------------------ Diagnostics

@pytest.mark.parametrize("name, design", [("rcbd_balanced", "rcbd"), ("rcbd_missing", "rcbd"),
                                          ("aug_standard", "aug")])
def test_diagnostics_against_r(name, design):
    data = pd.read_csv(HERE / "data" / f"{name}.csv")
    ref = json.loads((HERE / "expected" / f"diag_{name}.json").read_text(encoding="utf-8"))
    if design == "rcbd":
        res = analyse_rcbd(data, RCBDSpec(genotype="genotype", block="block", traits=["yield"]))["yield"]
    else:
        res = analyse_augmented_rcbd(data, SPEC)["yield"]
    tk = res.extra["tukey_nonadditivity"]
    assert tk.statistic == pytest.approx(ref["tukey_f"], rel=1e-7)
    assert tk.p == pytest.approx(ref["tukey_p"], rel=1e-6)
    assert tk.df == f"1, {ref['tukey_df2']}"
    rf = res.extra["residuals"]
    r_stud = np.array([np.nan if v in ("NA", "NaN", None) else v for v in ref["studentized"]], float)
    ok = rf["informative"].to_numpy()
    np.testing.assert_allclose(rf["studentized"].to_numpy()[ok], r_stud[ok], rtol=1e-7)
    sw, bf = residual_diagnostics(rf)
    assert sw.statistic == pytest.approx(ref["shapiro_w"], rel=1e-7)
    assert sw.p == pytest.approx(ref["shapiro_p"], rel=1e-5)
    assert bf.statistic == pytest.approx(ref["bf_f"], rel=1e-7)
    assert bf.p == pytest.approx(ref["bf_p"], rel=1e-6)


# ------------------------------------------------------------ Alpha lattice
from breederlab.experimental_designs.alpha_lattice import AlphaLatticeSpec, analyse_alpha_lattice  # noqa: E402

ASPEC_AL = AlphaLatticeSpec(genotype="genotype", replication="rep", block="block", traits=["yield"])


@pytest.mark.parametrize("name", ["alpha_complete", "alpha_missing"])
def test_alpha_lattice_against_r(name):
    data, ref = load(name)
    tr = analyse_alpha_lattice(data, ASPEC_AL)["yield"]
    t1, t2 = tr.anova[:2]
    a1, a2 = ref_rows(ref["anova_rep_block_geno"]), ref_rows(ref["anova_rep_geno_block"])
    # intra-block ANOVA, both orders (R lm/anova)
    assert t1.row("Replication").ss == pytest.approx(a1["rep"]["ss"], rel=RTOL)
    assert t1.row("Block within replication (ignoring genotypes)").ss == pytest.approx(a1["rb"]["ss"], rel=RTOL)
    assert t1.row("Genotype (adjusted for blocks)").ss == pytest.approx(a1["genotype"]["ss"], rel=RTOL)
    assert t1.row("Genotype (adjusted for blocks)").f == pytest.approx(a1["genotype"]["f"], rel=RTOL)
    assert t1.row("Genotype (adjusted for blocks)").df == a1["genotype"]["df"]
    assert t2.row("Genotype (ignoring blocks)").ss == pytest.approx(a2["genotype"]["ss"], rel=RTOL)
    assert t2.row("Block within replication (eliminating genotypes)").ss == pytest.approx(a2["rb"]["ss"], rel=RTOL)
    assert tr.error_ms == pytest.approx(a1["Residuals"]["ms"], rel=RTOL)
    assert tr.error_df == a1["Residuals"]["df"]
    assert tr.extra["ms_e_rcbd"] == pytest.approx(ref["mse_rcbd"], rel=RTOL)
    m = tr.means.set_index("genotype")
    # intra-block LS means (emmeans, blocks nested in reps)
    im = pd.DataFrame(ref["intra_means"]).set_index("genotype")
    np.testing.assert_allclose(m.loc[im.index, "intra_block_mean"], im["mean"], rtol=1e-9)
    np.testing.assert_allclose(m.loc[im.index, "intra_block_se"], im["se"], rtol=1e-8)
    # REML variance components (lme4), both models
    vc = next(v for v in tr.variance_components if v.method.startswith("REML, σ²e = REML residual"))
    assert tr.variance_components[0].sigma2_e == tr.extra["adarsh"]["error_ms"]  # default: AdarshAlphaLattice
    rr = ref["reml_random"]
    assert vc.sigma2_g == pytest.approx(rr["genotype"], rel=1e-5)
    assert vc.sigma2_e == pytest.approx(rr["residual"], rel=1e-5)
    assert tr.extra["sigma2_block"] == pytest.approx(rr["block"], rel=1e-5)
    # BLUEs and SEs (emmeans on lmer, genotypes fixed, blocks random)
    bl = pd.DataFrame(ref["blue"]).set_index("genotype")
    np.testing.assert_allclose(m.loc[bl.index, "blue"], bl["mean"], rtol=1e-6)
    np.testing.assert_allclose(m.loc[bl.index, "blue_se"], bl["se"], rtol=1e-4)
    # BLUPs (lme4 ranef) and heritabilities (PEV from Henderson's MME, computed in R)
    bp = pd.DataFrame(ref["blup"]).set_index("genotype")
    np.testing.assert_allclose(m.loc[bp.index, "blup"], bp["blup"], rtol=1e-4, atol=1e-5)
    assert tr.extra["vbar_blue"] == pytest.approx(ref["vbar_blue"], rel=1e-4)
    assert tr.extra["vbar_blup"] == pytest.approx(ref["vbar_blup"], rel=1e-4)
    assert tr.extra["h2_cullis"] == pytest.approx(ref["h2_cullis"], rel=1e-4)
    assert tr.extra["h2_piepho_mohring"] == pytest.approx(ref["h2_pm"], rel=1e-4)
    assert tr.extra["efficiency_vs_rcbd"] == pytest.approx(
        (2 * ref["mse_rcbd"] / ref["n_reps"]) / ref["vbar_blue"], rel=1e-4)


# ------------------------------------------------------- Association and multivariate
from breederlab.association.correlation import correlations  # noqa: E402
from breederlab.association.covariance import analyse as cov_analyse  # noqa: E402
from breederlab.association.path_analysis import path_analysis  # noqa: E402
from breederlab.multivariate import divergence as dv  # noqa: E402
from breederlab.multivariate.pca import pca  # noqa: E402

MULTI = {
    "crd_multitrait": ("crd", dict(genotype="genotype", replication="replication"), ["DFF", "PH", "PPP", "SYP"],
                       "genotype"),
    "rcbd_multitrait": ("rcbd", dict(genotype="genotype", block="block"), ["DFF", "PH", "PPP", "SYP"], "genotype"),
    "aug_multitrait": ("augmented", dict(entry="Entry", block="Block", entry_type="Type"),
                       ["DFF", "DTM", "PH_cm", "PPP", "HSW_g", "SYP_g"], "entry"),
}


def _same_partition(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return all(len(set(b[a == v])) == 1 for v in set(a)) and len(set(a)) == len(set(b))


@pytest.mark.parametrize("name", list(MULTI))
def test_association_and_multivariate_against_r(name):
    from breederlab.services import analysis as svc

    design, roles, traits, lab = MULTI[name]
    data = pd.read_csv(HERE / "data" / f"{name}.csv")
    ref = json.loads((HERE / "expected" / f"multi_{name}.json").read_text(encoding="utf-8"))
    spec = svc.build_spec(design, traits=traits, **roles)
    cov = cov_analyse(data, design, spec, traits)
    # analysis of covariance (R manova SSP matrices; k from projection matrices in R)
    assert cov.k == pytest.approx(ref["k"], rel=1e-10)
    assert (cov.df_g, cov.df_e) == (ref["df_g"], ref["df_e"])
    np.testing.assert_allclose(cov.MG, ref["MG"], rtol=1e-9)
    np.testing.assert_allclose(cov.ME, ref["ME"], rtol=1e-9)
    np.testing.assert_allclose(cov.Sg, ref["Sg"], rtol=1e-8, atol=1e-10)
    res = svc.run_analysis(data, design, spec)
    means = svc.adjusted_means_matrix(res, traits)
    rm = pd.DataFrame(ref["means"]).set_index("genotype")[traits]
    assert set(means.index) == set(rm.index)
    means = means.loc[rm.index]
    np.testing.assert_allclose(means.to_numpy(), rm.to_numpy(), rtol=1e-9)
    c = correlations(cov, means)
    np.testing.assert_allclose(c.rg.to_numpy(), ref["rg"], rtol=1e-8)
    np.testing.assert_allclose(c.rp.to_numpy(), ref["rp"], rtol=1e-8)
    np.testing.assert_allclose(c.re.to_numpy(), ref["re"], rtol=1e-8)
    np.testing.assert_allclose(c.means_r.to_numpy(), ref["cor_means"], rtol=1e-9)
    assert c.means_p.loc[traits[0], traits[-1]] == pytest.approx(ref["cor_test"]["p"], rel=1e-8)
    # path analysis (solve in R)
    for mat, R_, key in (("genotypic", c.rg, "g"), ("phenotypic", c.rp, "p")):
        pr = path_analysis(R_, traits[-1], traits[:-1], mat)
        assert pr.computed
        np.testing.assert_allclose(pr.direct.to_numpy(), [ref[f"path_{key}"][t] for t in traits[:-1]], rtol=1e-9)
        assert pr.residual == pytest.approx(ref[f"resid_{key}"], rel=1e-9)
        np.testing.assert_allclose(pr.effects.iloc[:, -1].to_numpy(), R_.loc[traits[:-1], traits[-1]], rtol=1e-9)
    # PCA (prcomp, scaled): eigenvalues, |loadings|
    p = pca(means, scale=True)
    np.testing.assert_allclose(p.eigenvalues, ref["pca_ev"], rtol=1e-9)
    np.testing.assert_allclose(np.abs(p.loadings.to_numpy()), ref["pca_abs_rot"], rtol=1e-7, atol=1e-10)
    # Mahalanobis D² (R mahalanobis with the error dispersion matrix)
    D2 = dv.mahalanobis_d2(means, cov.ME)
    np.testing.assert_allclose(D2.to_numpy(), ref["d2"], rtol=1e-8, atol=1e-9)
    # Ward clusters (hclust ward.D2): same partitions
    w, _ = dv.ward(means, 5)
    assert _same_partition(w.to_numpy(), ref["ward_std5"])
    wd, _ = dv.ward_on_d2(D2, 5)
    assert _same_partition(wd.to_numpy(), ref["ward_d2_5"])
