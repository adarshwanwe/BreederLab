r"""Alpha lattice (resolvable incomplete block) design (Patterson & Williams 1976).

Layout
------
r replications. Each replication contains every genotype once and is split into
s incomplete blocks of size k (v = s k genotypes). Blocks are nested within
replications. The analysis identifies a block by the pair (replication, block),
so block labels may restart in each replication.

Model
-----
    y_ijk = mu + rho_j + beta_k(j) + g_i + e_ijk

* Replications rho_j: FIXED.
* Incomplete blocks beta_k(j): FIXED in the intra-block analysis; RANDOM,
  beta ~ N(0, s2_b), in the REML analysis, which recovers inter-block
  information (Patterson & Thompson 1971).
* Genotypes g_i: FIXED for F-tests, adjusted means and comparisons; RANDOM,
  g ~ N(0, s2_g), for variance components and heritability.

Analyses
--------
1. Intra-block ANOVA (least squares; blocks fixed). Two sequential tables:
   I.  Replication, Block(rep) ignoring genotypes, Genotype adjusted for reps and
       blocks, Error.  The genotype F-test uses MS_E on the intra-block error df.
   II. Replication, Genotype unadjusted, Block(rep) eliminating genotypes, Error.
       The block F-test of table II is the valid test of block effects.
2. REML, genotypes fixed, blocks random: BLUEs of genotype means (the default
   adjusted means) and their standard errors and SE(d).
3. REML, genotypes and blocks random: s2_g, s2_b, s2_e, and BLUPs with their
   prediction error variances.

Heritability (entry-mean basis, generalised)
    Cullis et al. (2006):     H2_C  = 1 - vbar_BLUP / (2 s2_g)
    Piepho & Mohring (2007):  H2_PM = s2_g / (s2_g + vbar_BLUE / 2)
vbar = mean variance of a difference between two genotypes (pairwise mean).

Efficiency relative to an RCBD:
    E = [2 MS_E(RCBD) / r] / vbar
MS_E(RCBD) comes from the model ignoring blocks (rep + genotype).
E > 1 means the incomplete blocks reduced error.

Variance components reported (genotypes random)
    AdarshAlphaLattice convention (default): s2_g from REML (analysis 3: reps fixed, blocks
                         random); s2_e = error variance of agricolae::PBIB.test(method="REML"),
                         i.e. lme(y ~ genotype, random = ~1 | replication/block);
                         s2_p = s2_g + s2_e. This is exactly what the AdarshAlphaLattice R package
                         computes; its CV, SE(m), SE(d), CD and adjusted means come from the same
                         PBIB.test model and are reported in extra["adarsh"] and the default means.
    REML:                s2_g, s2_e from analysis 3;  s2_p = s2_g + s2_e (plot basis)
    REML, entry mean:    s2_p = s2_g + vbar_BLUE / 2   (Piepho & Mohring basis)
    Henderson Method III: s2_g = (MS_G,adj - MS_E) / k from the intra-block table,
                          with k exact.

F-tests are taken only from the intra-block least-squares ANOVA, because REML
Wald tests would need approximate denominator df (Kenward-Roger), which the
engine does not compute.

References: Patterson & Williams (1976) Biometrika 63:83-92; Patterson &
Thompson (1971) Biometrika 58:545-554; Cullis, Smith & Coombes (2006)
JABES 11:381-393; Piepho & Mohring (2007) Genetics 177:1881-1888;
Henderson (1953, 1975).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator

from breederlab.core.exceptions import DesignError, EstimationError
from breederlab.core.flags import Flag, Severity
from breederlab.core.provenance import Provenance, dataframe_hash
from breederlab.core.results import AnovaRow, AnovaTable, DesignResult, TraitResult, VarianceComponents
from breederlab.experimental_designs import base
from breederlab.statistical_analysis.diagnostics import tukey_nonadditivity
from breederlab.statistical_analysis.linear import LeastSquaresFit, SequentialDecomposition, indicator_matrix
from breederlab.statistical_analysis.reml import fit_reml, mean_pairwise_diff_variance

MODEL = "y_ijk = mu + rho_j + beta_k(j) + g_i + e_ijk   (blocks k nested in replications j)"
ASSUMPTIONS = (
    "Resolvable layout: each genotype at most once per replication; incomplete blocks "
    "nested within replications.",
    "Additivity: no genotype x block or genotype x replication interaction.",
    "Errors independent, normal, with constant variance.",
    "REML analysis: block effects are independent draws from N(0, s2_b), which is what "
    "justifies recovering inter-block information.",
    "Variance components and heritability: genotypes are a random sample of a reference "
    "population; single-environment estimates include genotype x environment variance.",
)
EFFECTS = {
    "Replication": "fixed",
    "Block(replication)": "fixed in the intra-block ANOVA; random in REML",
    "Genotype": "fixed for F-tests and adjusted means (BLUEs); random for variance components, BLUPs and H²",
}


class AlphaLatticeSpec(BaseModel):
    genotype: str
    replication: str
    block: str
    traits: list[str] = Field(min_length=1)
    alpha: float = Field(0.05, gt=0, lt=1)

    @field_validator("traits")
    @classmethod
    def _unique(cls, v):
        if len(set(v)) != len(v):
            raise ValueError("trait names must be unique")
        return v


def _validate_layout(df: pd.DataFrame, spec: AlphaLatticeSpec) -> list[Flag]:
    flags: list[Flag] = []
    g, rep = spec.genotype, spec.replication
    dup = df.groupby([g, rep]).size()
    if (dup > 1).any():
        raise DesignError(f"Genotype(s) occurring more than once in a replication (first: "
                          f"{dup[dup > 1].index.tolist()[:5]}). An alpha lattice has each genotype "
                          "once per replication.")
    r = df[rep].nunique()
    if r < 2:
        raise DesignError("At least two replications are required.")
    if df[g].nunique() < 2:
        raise DesignError("At least two genotypes are required.")
    per_rep = df.groupby(rep)[g].nunique()
    if per_rep.nunique() > 1 or per_rep.iloc[0] != df[g].nunique():
        flags.append(Flag("INCOMPLETE_REPLICATIONS", Severity.WARNING,
                          "Not every genotype occurs in every replication; the analysis is by least "
                          "squares / REML and remains valid, but the layout is not a complete alpha design."))
    key = df[rep].astype(str) + "::" + df[spec.block].astype(str)
    sizes = key.value_counts()
    if sizes.nunique() > 1:
        flags.append(Flag("UNEQUAL_BLOCK_SIZES", Severity.INFO,
                          f"Incomplete-block sizes range from {sizes.min()} to {sizes.max()} plots."))
    if df.groupby(rep).apply(lambda x: x[spec.block].nunique(), include_groups=False).min() < 2:
        flags.append(Flag("SINGLE_BLOCK_PER_REP", Severity.WARNING,
                          "Some replication has only one block: that replication is a complete block and "
                          "contributes no incomplete-block information."))
    return flags


def _ls_mean_rows(n_g: int, rep_codes, rb_codes, n_rep: int, n_rb: int, with_blocks: bool) -> np.ndarray:
    """Estimable 'mean' functions: intercept + average replication (+ block) effect + g_i."""
    rep_w = np.full(n_rep, 1.0 / n_rep)
    parts = [np.ones((n_g, 1)), np.tile(rep_w, (n_g, 1))]
    if with_blocks:
        # blocks weighted equally within each replication, replications equally
        rb_rep = pd.Series(rep_codes).groupby(rb_codes).first().reindex(range(n_rb)).to_numpy()
        blocks_per_rep = np.bincount(rb_rep, minlength=n_rep)
        w = (1.0 / n_rep) / blocks_per_rep[rb_rep]
        parts.append(np.tile(w, (n_g, 1)))
    parts.append(np.eye(n_g))
    return np.hstack(parts)


def _analyse_trait(df: pd.DataFrame, spec: AlphaLatticeSpec, trait: str) -> TraitResult:
    d, flags = base.drop_missing_trait(df, trait)
    y = d[trait].to_numpy(float)
    n = len(y)
    rc, rlev = base.encode(d[spec.replication])
    rbkey = d[spec.replication].astype(str) + "::" + d[spec.block].astype(str)
    bc, blev = base.encode(rbkey)
    gc, glev = base.encode(d[spec.genotype])
    nr, nb, ng = len(rlev), len(blev), len(glev)
    lost = sorted(set(df[spec.genotype]) - set(glev), key=str)
    if lost:
        flags.append(Flag("GENOTYPE_NO_DATA", Severity.WARNING,
                          f"Genotype(s) with no observations for this trait (excluded): {lost}", trait))
    R, Bk, G = indicator_matrix(rc, nr), indicator_matrix(bc, nb), indicator_matrix(gc, ng)

    d1 = SequentialDecomposition.build([("Rep", R), ("Block", Bk), ("Genotype", G)])
    d2 = SequentialDecomposition.build([("Rep", R), ("Genotype", G), ("Block", Bk)])
    d3 = SequentialDecomposition.build([("Rep", R), ("Genotype", G)])  # RCBD ignoring blocks
    err_df = d1.residual_df
    if err_df <= 0:
        raise EstimationError(f"[{trait}] No error degrees of freedom remain.")
    if d1.dfs[2] != ng - 1:
        flags.append(Flag("NOT_CONNECTED", Severity.BLOCKING,
                          "Not all genotype contrasts are estimable after adjusting for blocks.", trait))
    flags += base.low_df_flag(err_df, trait)
    floor = base.rounding_floor(y)
    ss_e, ss_tot = d1.residual_ss(y), d1.total_ss(y)
    degenerate = base.degenerate_variation_flags(ss_e, ss_tot, floor, trait)
    flags += degenerate
    clean = lambda v: np.where(np.asarray(v) <= floor, 0.0, v)  # noqa: E731
    ss_e, ss_tot = float(clean(ss_e)), float(clean(ss_tot))
    ms_e = ss_e / err_df
    s1, s2 = clean(d1.ss(y)), clean(d2.ss(y))
    f = lambda name, dfx, ss: base.f_row(name, dfx, ss, ms_e, err_df)  # noqa: E731
    t1 = AnovaTable(
        "ANOVA I: intra-block analysis, genotypes adjusted for blocks",
        (f("Replication", d1.dfs[0], s1[0]),
         f("Block within replication (ignoring genotypes)", d1.dfs[1], s1[1]),
         f("Genotype (adjusted for blocks)", d1.dfs[2], s1[2]),
         AnovaRow("Error (intra-block)", err_df, ss_e, ms_e), AnovaRow("Total", n - 1, ss_tot)),
        "sequential: Replication, Block(rep), Genotype")
    t2 = AnovaTable(
        "ANOVA II: blocks adjusted for genotypes",
        (f("Replication", d2.dfs[0], s2[0]),
         f("Genotype (ignoring blocks)", d2.dfs[1], s2[1]),
         f("Block within replication (eliminating genotypes)", d2.dfs[2], s2[2]),
         AnovaRow("Error (intra-block)", err_df, ss_e, ms_e), AnovaRow("Total", n - 1, ss_tot)),
        "sequential: Replication, Genotype, Block(rep)",
        "The block F-test in this table is the valid test of incomplete-block effects.")
    ms_e_rcbd = d3.residual_ss(y) / d3.residual_df if d3.residual_df > 0 else float("nan")

    # ---- intra-block least squares (blocks fixed): LS means, residuals
    Xi = np.hstack([np.ones((n, 1)), R, Bk, G])
    fit_i = LeastSquaresFit.fit(Xi, y)
    Li = _ls_mean_rows(ng, rc, bc, nr, nb, with_blocks=True)
    est_i = fit_i.estimable(Li)
    Vi = fit_i.variance(Li, ms_e if ms_e > 0 else np.nan)
    m_intra = np.where(est_i, fit_i.estimate(Li).ravel(), np.nan)
    se_intra = np.where(est_i, np.sqrt(np.clip(np.diag(Vi), 0, None)), np.nan)
    vbar_intra = mean_pairwise_diff_variance(Vi[np.ix_(est_i, est_i)])

    # ---- REML analyses
    reml = {}
    if not degenerate:
        try:
            Xf = np.hstack([np.ones((n, 1)), R, G])
            fit_f = fit_reml(y, Xf, {"block": Bk})
            Lf = _ls_mean_rows(ng, rc, bc, nr, nb, with_blocks=False)
            est_f = fit_f.estimable(Lf)
            Vf = fit_f.variance(Lf)
            reml["blue"] = np.where(est_f, fit_f.estimate(Lf).ravel(), np.nan)
            reml["blue_se"] = np.where(est_f, np.sqrt(np.clip(np.diag(Vf), 0, None)), np.nan)
            reml["vbar_blue"] = mean_pairwise_diff_variance(Vf[np.ix_(est_f, est_f)])
            reml["Vf"] = Vf
            reml["fixed"] = fit_f
            Xr = np.hstack([np.ones((n, 1)), R])
            fit_r = fit_reml(y, Xr, {"block": Bk, "genotype": G})
            reml["random"] = fit_r
            u, pev = fit_r.blup("genotype")
            reml["blup"] = u
            reml["vbar_blup"] = mean_pairwise_diff_variance(pev)
            for fr, label in ((fit_f, "genotypes fixed"), (fit_r, "genotypes random")):
                if not fr.converged:
                    flags.append(Flag("REML_NOT_CONVERGED", Severity.WARNING,
                                      f"REML ({label}) optimiser reported non-convergence; estimates may "
                                      "be imprecise.", trait))
                if "block" in fr.boundary:
                    flags.append(Flag("REML_BLOCK_VARIANCE_ZERO", Severity.INFO,
                                      f"REML ({label}): block variance estimated at 0, so no inter-block "
                                      "information is recovered and the intra-block and REML genotype "
                                      "means coincide up to the treatment of blocks.", trait))
            # AdarshAlphaLattice / agricolae::PBIB.test(method = "REML") model:
            #   lme(y ~ genotype, random = ~1 | replication/block)  (replications ALSO random)
            Xp = np.hstack([np.ones((n, 1)), G])
            fit_p = fit_reml(y, Xp, {"replication": R, "block": Bk})
            Lp = np.hstack([np.ones((ng, 1)), np.eye(ng)])
            est_p = fit_p.estimable(Lp)
            Vp = fit_p.variance(Lp)
            reml["pbib_mean"] = np.where(est_p, fit_p.estimate(Lp).ravel(), np.nan)
            reml["pbib_se"] = np.where(est_p, np.sqrt(np.clip(np.diag(Vp), 0, None)), np.nan)
            ok = np.flatnonzero(est_p)
            Vpe = Vp[np.ix_(ok, ok)]
            dd = np.diag(Vpe)
            iu = np.triu_indices(len(ok), 1)
            reml["pbib_pair_se"] = np.sqrt(np.clip(dd[iu[0]] + dd[iu[1]] - 2 * Vpe[iu], 0, None))
            C = Lp[ok[:-1]] - Lp[ok[-1]]  # genotype contrasts
            cb = C @ fit_p.beta
            F_w = float(cb @ np.linalg.solve(C @ fit_p.XtViX_pinv @ C.T, cb) / C.shape[0])
            reml["pbib"] = fit_p
            reml["pbib_F"] = F_w
            reml["pbib_q"] = C.shape[0]
            if "genotype" in fit_r.boundary:
                flags.append(Flag("REML_GENOTYPE_VARIANCE_ZERO", Severity.WARNING,
                                  "REML estimate of the genotypic variance is 0 (boundary). Heritability "
                                  "is 0 and genotypic correlations are undefined.", trait))
        except EstimationError as exc:
            flags.append(Flag("REML_UNAVAILABLE", Severity.WARNING,
                              f"REML not computed ({exc}). Intra-block (blocks fixed) results only.", trait))
            reml = {}

    # ---- variance components
    k_h = d1.ems_coefficient("Genotype", G)
    ms_g_adj = s1[2] / d1.dfs[2] if d1.dfs[2] else float("nan")
    s2g_h = (ms_g_adj - ms_e) / k_h
    vcs = []
    extra = {}
    if "random" in reml:
        fr = reml["random"]
        s2g, s2e, s2b = fr.sigma2["genotype"], fr.sigma2["residual"], fr.sigma2["block"]
        # Default = AdarshAlphaLattice convention (validated in thesis use): REML s2_g with the
        # intra-block error MS, so CV, CD, GCV, PCV, h2 and GA share one error variance.
        s2e_p = reml["pbib"].sigma2["residual"]
        vcs.append(VarianceComponents(s2g, s2e_p, s2g + s2e_p, "plot (single observation)", float("nan"),
                                      "REML σ²g (rep fixed, blocks random); σ²e = PBIB.test REML error "
                                      "(reps and blocks random)", "AdarshAlphaLattice convention (default)"))
        vcs.append(VarianceComponents(s2g, s2e, s2g + s2e, "plot (single observation)", float("nan"),
                                      "REML (genotypes and blocks random)", "REML, σ²e = REML residual"))
        vcs.append(VarianceComponents(s2g, s2e, s2g + reml["vbar_blue"] / 2,
                                      "entry mean (Piepho & Möhring: σ²g + v̄_BLUE/2)", float("nan"),
                                      "REML (genotypes and blocks random)", "REML, entry-mean basis"))
        h2_c = 1 - reml["vbar_blup"] / (2 * s2g) if s2g > 0 else 0.0
        h2_pm = s2g / (s2g + reml["vbar_blue"] / 2) if s2g > 0 else 0.0
        extra.update(sigma2_block=s2b, h2_cullis=float(h2_c), h2_piepho_mohring=float(h2_pm),
                     vbar_blue=reml["vbar_blue"], vbar_blup=reml["vbar_blup"],
                     efficiency_vs_rcbd=(2 * ms_e_rcbd / nr) / reml["vbar_blue"],
                     loglik_random=fr.loglik)
    anova_tables = [t1, t2]
    if "pbib" in reml:
        from scipy import stats as _st

        s2e_p = reml["pbib"].sigma2["residual"]
        q, F_w = reml["pbib_q"], reml["pbib_F"]
        p_w = float(_st.f.sf(F_w, q, err_df))
        sem = float(np.nanmean(reml["pbib_se"]))
        sed = float(np.mean(reml["pbib_pair_se"]))
        gm_ = float(y.mean())
        extra["adarsh"] = {
            "error_ms": s2e_p, "error_df": err_df, "cv_percent": 100 * np.sqrt(s2e_p) / gm_ if gm_ > 0 else np.nan,
            "genotype_ms": F_w * s2e_p, "genotype_df": q, "genotype_F": F_w, "genotype_p": p_w,
            "sem": sem, "sed": sed, "cd": base.critical_difference(sed, err_df, spec.alpha),
            "sigma2_rep": reml["pbib"].sigma2["replication"], "sigma2_block": reml["pbib"].sigma2["block"],
        }
        anova_tables.append(AnovaTable(
            "ANOVA (AdarshAlphaLattice thesis format)",
            (AnovaRow("Replication", d1.dfs[0], s1[0], s1[0] / d1.dfs[0]),
             AnovaRow("Blocks within replication", d1.dfs[1], s1[1], s1[1] / d1.dfs[1] if d1.dfs[1] else None),
             AnovaRow("Genotype (adjusted, REML)", q, F_w * s2e_p * q, F_w * s2e_p, F_w, p_w, "Error (REML)"),
             AnovaRow("Error (REML)", err_df, s2e_p * err_df, s2e_p)),
            "Replication and block MS: sequential least squares (aov); genotype and error: REML with "
            "replications and blocks random (agricolae PBIB.test), F = Wald F on (q, intra-block error df)",
            "Reproduces AdarshAlphaLattice::alpha_lattice() (agricolae::PBIB.test, method = 'REML')."))
    vcs.append(VarianceComponents(s2g_h, ms_e, s2g_h + ms_e, "plot (single observation)", k_h,
                                  "Genotype (adjusted for blocks), intra-block",
                                  "Henderson Method III, intra-block ANOVA (exact k)"))
    extra["efficiency_intra_vs_rcbd"] = (2 * ms_e_rcbd / nr) / vbar_intra if vbar_intra > 0 else float("nan")
    extra["ms_e_rcbd"] = ms_e_rcbd
    flags += base.variance_component_flags(tuple(vcs), trait, degenerate)

    # ---- means table (default adjusted mean = REML BLUE when available)
    raw = d.groupby(spec.genotype)[trait].agg(["mean", "count"]).reindex(glev)
    means = pd.DataFrame({
        "genotype": glev, "n": raw["count"].to_numpy(), "raw_mean": raw["mean"].to_numpy(),
        # default adjusted mean = AdarshAlphaLattice / PBIB.test (REML, reps and blocks random)
        "adjusted_mean": reml.get("pbib_mean", reml.get("blue", m_intra)),
        "se_mean": reml.get("pbib_se", reml.get("blue_se", se_intra)),
        "blue": reml.get("blue", m_intra), "blue_se": reml.get("blue_se", se_intra),
        "intra_block_mean": m_intra, "intra_block_se": se_intra,
    })
    if "blup" in reml:
        means["blup"] = reml["blup"]

    # ---- SE(d) and CD
    def _pair_stats(V, est):
        Vs = V[np.ix_(est, est)]
        dd = np.diag(Vs)
        S = np.sqrt(np.clip(dd[:, None] + dd[None, :] - 2 * Vs, 0, None))[np.triu_indices(len(dd), 1)]
        return float(np.sqrt(mean_pairwise_diff_variance(Vs))), float(S.min()), float(S.max())

    rows = []
    if "adarsh" in extra:
        a = extra["adarsh"]
        rows.append({"comparison": "two genotypes (AdarshAlphaLattice / PBIB.test: mean pairwise SE)",
                     "se_d": a["sed"], "se_d_min": float(reml["pbib_pair_se"].min()),
                     "se_d_max": float(reml["pbib_pair_se"].max()), "cd": a["cd"], "alpha": spec.alpha})
    if "Vf" in reml:
        a, lo, hi = _pair_stats(reml["Vf"], np.isfinite(reml["blue"]))
        rows.append({"comparison": "two genotypes (REML BLUEs, blocks random)", "se_d": a, "se_d_min": lo,
                     "se_d_max": hi, "cd": base.critical_difference(a, err_df, spec.alpha), "alpha": spec.alpha})
    if ms_e > 0:
        a, lo, hi = _pair_stats(Vi, est_i)
        rows.append({"comparison": "two genotypes (intra-block, blocks fixed)", "se_d": a, "se_d_min": lo,
                     "se_d_max": hi, "cd": base.critical_difference(a, err_df, spec.alpha), "alpha": spec.alpha})
    se_tab = pd.DataFrame(rows, columns=["comparison", "se_d", "se_d_min", "se_d_max", "cd", "alpha"])
    flags.append(Flag("SED_IS_RMS", Severity.INFO,
                      "SE(d) is the root mean pairwise variance of differences (pairs differ in "
                      "precision in incomplete blocks); CD uses the intra-block error df.", trait))

    gm = float(y.mean())
    cv = 100 * np.sqrt(ms_e) / gm if gm > 0 else float("nan")
    if not gm > 0:
        flags.append(Flag("CV_UNDEFINED", Severity.INFO, "CV% undefined (grand mean <= 0).", trait))
    extra.update(
        tukey_nonadditivity=None if degenerate else tukey_nonadditivity(y, [("Rep", R), ("Block", Bk), ("Genotype", G)],
                                                                         fit_i.X @ fit_i.beta),
        residuals=base.residual_frame(fit_i, d.index, ms_e, {"genotype": d[spec.genotype].to_numpy(),
                                                             "block": rbkey.to_numpy()}),
        n_reps=nr, n_blocks=nb,
    )
    return TraitResult(trait=trait, n_obs=n, grand_mean=gm, anova=tuple(anova_tables), means=means,
                       standard_errors=se_tab, variance_components=tuple(vcs), cv_percent=float(cv),
                       error_df=err_df, error_ms=float(ms_e), flags=tuple(flags), extra=extra)


def analyse_alpha_lattice(data: pd.DataFrame, spec: AlphaLatticeSpec) -> DesignResult:
    """Analyse one or more traits from an alpha lattice. `data` is not modified."""
    base.require_distinct({"genotype": spec.genotype, "replication": spec.replication, "block": spec.block},
                          spec.traits)
    cols = [spec.genotype, spec.replication, spec.block, *spec.traits]
    base.require_columns(data, cols)
    base.check_numeric(data, spec.traits)
    base.factor_missing(data, [spec.genotype, spec.replication, spec.block])
    df = data[cols].copy()
    design_flags = _validate_layout(df, spec)
    traits = {t: _analyse_trait(df, spec, t) for t in spec.traits}
    return DesignResult(design="Alpha lattice", model=MODEL, effects=EFFECTS, assumptions=ASSUMPTIONS,
                        traits=traits, flags=tuple(design_flags),
                        provenance=Provenance(dataframe_hash(data), spec.model_dump()))
