r"""Randomized Complete Block Design (RCBD).

Model
-----
    y_ij = mu + g_i + b_j + e_ij,    i = 1..g genotypes, j = 1..r blocks
    e_ij ~ iid N(0, sigma2_e)

* Blocks b_j: FIXED in all analyses here.
* Genotypes g_i: FIXED for the ANOVA F-test, means, SE(d) and CD;
  RANDOM, g_i ~ iid N(0, sigma2_g) independent of e, for variance components.
  (The F-test of H0: all g_i equal is identical to the test of H0: sigma2_g = 0.)

ANOVA (balanced: every genotype exactly once in every block)

    Source     df              E(MS)  [genotype random]
    Block      r - 1
    Genotype   g - 1           sigma2_e + r sigma2_g
    Error      (g - 1)(r - 1)  sigma2_e
    Total      gr - 1

F(Genotype) = MS_G / MS_E on (g-1, (g-1)(r-1)) df; F(Block) = MS_B / MS_E.

Unbalanced data (missing plots) are analysed by least squares; the
Genotype SS is adjusted for blocks (sequential Block -> Genotype), and the
table with the reverse order is also reported. The EMS coefficient k for
genotypes is computed exactly by Henderson's Method III (not assumed = r).

Variance components (genotype random)
    sigma2_e = MS_E
    sigma2_g = (MS_G - MS_E) / k       (k = r when balanced)
    sigma2_p = sigma2_g + sigma2_e         plot (single-observation) basis
    sigma2_p = sigma2_g + sigma2_e / r     entry-mean basis
Negative sigma2_g is reported unaltered and flagged.

Means and comparisons (genotype fixed)
    LS mean of genotype i, SE(m) = sqrt(MS_E / r), SE(d) = sqrt(2 MS_E / r),
    CD(alpha) = t_{alpha/2, df_E} * SE(d), CV% = 100 sqrt(MS_E) / grand mean.

References: Fisher (1935); Cochran & Cox (1957) ch. 4; Gomez & Gomez (1984)
ch. 2; Steel, Torrie & Dickey (1997); Henderson (1953).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator

from breederlab.core.exceptions import DesignError, EstimationError
from breederlab.core.flags import Flag, Severity
from breederlab.core.provenance import Provenance, dataframe_hash
from breederlab.core.results import (
    AnovaRow,
    AnovaTable,
    DesignResult,
    TraitResult,
    VarianceComponents,
)
from breederlab.experimental_designs import base
from breederlab.statistical_analysis.diagnostics import tukey_nonadditivity
from breederlab.statistical_analysis.linear import (
    LeastSquaresFit,
    SequentialDecomposition,
    indicator_matrix,
)

MODEL = "y_ij = mu + g_i + b_j + e_ij"
ASSUMPTIONS = (
    "Each genotype occurs at most once per block; blocks are complete in the layout.",
    "Additivity: no genotype x block interaction (it is confounded with error).",
    "Errors are independent, normally distributed, with constant variance.",
    "Randomisation of genotypes within each block.",
    "For variance components: genotypes are a random sample from a reference "
    "population; variance components are single-environment estimates and are "
    "inflated by genotype x environment interaction.",
)
EFFECTS = {
    "Block": "fixed (all analyses)",
    "Genotype": "fixed for ANOVA/means/CD; random for variance components",
}


class RCBDSpec(BaseModel):
    genotype: str
    block: str
    traits: list[str] = Field(min_length=1)
    alpha: float = Field(0.05, gt=0, lt=1)

    @field_validator("traits")
    @classmethod
    def _unique(cls, v):
        if len(set(v)) != len(v):
            raise ValueError("trait names must be unique")
        return v


def _validate_layout(df: pd.DataFrame, spec: RCBDSpec) -> list[Flag]:
    flags: list[Flag] = []
    cell = df.groupby([spec.genotype, spec.block]).size()
    if (cell > 1).any():
        dup = cell[cell > 1].index.tolist()[:5]
        raise DesignError(
            f"Genotype x block combinations occurring more than once (first: {dup}). "
            "An RCBD has one plot per genotype per block; resolve duplicates in data "
            "processing."
        )
    g = df[spec.genotype].nunique()
    r = df[spec.block].nunique()
    if g < 2:
        raise DesignError("At least two genotypes are required.")
    if r < 2:
        raise DesignError("At least two blocks (replications) are required for an error estimate.")
    if len(df) < g * r:
        flags.append(
            Flag(
                "INCOMPLETE_LAYOUT",
                Severity.WARNING,
                f"Layout has {len(df)} plots, a complete RCBD with {g} genotypes and "
                f"{r} blocks has {g * r}. Analysis uses least squares (adjusted SS).",
            )
        )
    return flags


def _analyse_trait(df: pd.DataFrame, spec: RCBDSpec, trait: str) -> TraitResult:
    d, flags = base.drop_missing_trait(df, trait)
    y = d[trait].to_numpy(float)
    gc, glev = base.encode(d[spec.genotype])
    bc, blev = base.encode(d[spec.block])
    G, B = indicator_matrix(gc, len(glev)), indicator_matrix(bc, len(blev))
    ng, nb, n = len(glev), len(blev), len(y)
    if ng < len(df[spec.genotype].unique()):
        lost = sorted(set(df[spec.genotype]) - set(glev), key=str)
        flags.append(Flag("GENOTYPE_NO_DATA", Severity.WARNING,
                          f"Genotype(s) with no observations for this trait: {lost}", trait))

    balanced = n == ng * nb  # duplicates already excluded, so n == g*r <=> complete
    dec_gb = SequentialDecomposition.build([("Block", B), ("Genotype", G)])
    dec_bg = SequentialDecomposition.build([("Genotype", G), ("Block", B)])
    err_df = dec_gb.residual_df
    if err_df <= 0:
        raise EstimationError(f"[{trait}] No error degrees of freedom remain.")
    if dec_gb.dfs[1] != ng - 1:
        flags.append(Flag("NOT_CONNECTED", Severity.BLOCKING,
                          "Genotype effects are not all estimable after adjusting for blocks "
                          "(design disconnected by missing plots).", trait))
    ss_err = dec_gb.residual_ss(y)
    ss_tot = dec_gb.total_ss(y)
    flags += base.low_df_flag(err_df, trait)
    # sums of squares at rounding-noise level are exactly zero (audit D1)
    floor = base.rounding_floor(y)
    degenerate = base.degenerate_variation_flags(ss_err, ss_tot, floor, trait)
    flags += degenerate

    def clean(v):
        return np.where(np.asarray(v) <= floor, 0.0, v)

    ss_err, ss_tot = float(clean(ss_err)), float(clean(ss_tot))
    ms_err = ss_err / err_df
    ss_gb = clean(dec_gb.ss(y))
    rows_adj = (
        base.f_row("Block" if balanced else "Block (ignoring genotypes)", dec_gb.dfs[0], ss_gb[0], ms_err, err_df),
        base.f_row("Genotype" if balanced else "Genotype (eliminating blocks)", dec_gb.dfs[1], ss_gb[1], ms_err, err_df),
        AnovaRow("Error", err_df, ss_err, ms_err),
        AnovaRow("Total", n - 1, ss_tot),
    )
    tables = [AnovaTable("ANOVA" if balanced else "ANOVA (genotypes adjusted for blocks)",
                         rows_adj, "sequential: Block, Genotype" + (" (= orthogonal; all types agree)" if balanced else ""))]
    if not balanced:
        ss_bg = clean(dec_bg.ss(y))
        tables.append(AnovaTable(
            "ANOVA (blocks adjusted for genotypes)",
            (
                base.f_row("Genotype (ignoring blocks)", dec_bg.dfs[0], ss_bg[0], ms_err, err_df),
                base.f_row("Block (eliminating genotypes)", dec_bg.dfs[1], ss_bg[1], ms_err, err_df),
                AnovaRow("Error", err_df, ss_err, ms_err),
                AnovaRow("Total", n - 1, ss_tot),
            ),
            "sequential: Genotype, Block",
        ))

    # ---- variance components (Henderson III; genotype random, block fixed)
    ms_g = rows_adj[1].ms
    k = dec_gb.ems_coefficient("Genotype", G)
    s2g = (ms_g - ms_err) / k
    reps_per_g = np.bincount(gc, minlength=ng)
    r_entry = float(nb if balanced else ng / np.sum(1.0 / reps_per_g))  # harmonic mean
    method = "ANOVA / Henderson Method III" + ("" if balanced else " (unbalanced: exact EMS coefficient)")
    vcs = (
        VarianceComponents(s2g, ms_err, s2g + ms_err, "plot (single observation)", k,
                           rows_adj[1].source, method),
        VarianceComponents(s2g, ms_err, s2g + ms_err / r_entry,
                           f"entry mean (r = {r_entry:g}{'' if balanced else ', harmonic mean'})",
                           k, rows_adj[1].source, method),
    )
    flags += base.variance_component_flags(vcs, trait, degenerate)

    # ---- LS means (genotype fixed)
    X = np.hstack([np.ones((n, 1)), B, G])
    fit = LeastSquaresFit.fit(X, y)
    L = np.hstack([np.ones((ng, 1)), np.full((ng, nb), 1.0 / nb), np.eye(ng)])
    est = fit.estimate(L).ravel()
    V = fit.variance(L, ms_err if ms_err > 0 else np.nan)
    estimable = fit.estimable(L)
    raw = d.groupby(spec.genotype)[trait].agg(["mean", "count"]).reindex(glev)
    means = pd.DataFrame({
        "genotype": glev,
        "n": raw["count"].to_numpy(),
        "raw_mean": raw["mean"].to_numpy(),
        "ls_mean": np.where(estimable, est, np.nan),
        "se_mean": np.where(estimable, np.sqrt(np.diag(V)), np.nan),
    })
    iu = np.triu_indices(ng, 1)
    se_pairs = np.sqrt(np.diag(V)[iu[0]] + np.diag(V)[iu[1]] - 2 * V[iu])
    if balanced:
        se_d = float(np.sqrt(2 * ms_err / nb)) if ms_err > 0 else float("nan")
        se_tab = pd.DataFrame([{
            "comparison": "between two genotypes", "se_d": se_d,
            "cd": base.critical_difference(se_d, err_df, spec.alpha), "alpha": spec.alpha,
        }])
    else:
        se_tab = pd.DataFrame([
            {"comparison": f"between two genotypes ({lab} over all pairs)", "se_d": v,
             "cd": base.critical_difference(v, err_df, spec.alpha), "alpha": spec.alpha}
            for lab, v in ((("mean", float(np.mean(se_pairs))), ("min", float(np.min(se_pairs))),
                            ("max", float(np.max(se_pairs)))) if ms_err > 0 else
                           (("mean", np.nan), ("min", np.nan), ("max", np.nan)))
        ])
        flags.append(Flag("UNEQUAL_SED", Severity.INFO,
                          "Unbalanced data: SE(d) differs between pairs; pair-specific values "
                          "are available in extra['se_d_pairs'].", trait))

    gm = float(y.mean())
    cv = 100 * np.sqrt(ms_err) / gm if gm > 0 else float("nan")
    if not gm > 0:
        flags.append(Flag("CV_UNDEFINED", Severity.INFO, "CV% undefined (grand mean <= 0).", trait))

    return TraitResult(
        trait=trait, n_obs=n, grand_mean=gm, anova=tuple(tables), means=means,
        standard_errors=se_tab, variance_components=vcs, cv_percent=float(cv),
        error_df=err_df, error_ms=float(ms_err), flags=tuple(flags),
        extra={"balanced": balanced,
               "tukey_nonadditivity": None if degenerate else
               tukey_nonadditivity(y, [("Block", B), ("Genotype", G)], fit.X @ fit.beta),
               "residuals": base.residual_frame(
                   fit, d.index, ms_err,
                   {"genotype": d[spec.genotype].to_numpy(), "block": d[spec.block].to_numpy()}),
               "se_d_pairs": pd.DataFrame({"g1": np.array(glev, dtype=object)[iu[0]],
                                           "g2": np.array(glev, dtype=object)[iu[1]],
                                           "se_d": se_pairs})},
    )


def analyse_rcbd(data: pd.DataFrame, spec: RCBDSpec) -> DesignResult:
    """Analyse one or more traits from an RCBD. `data` is not modified."""
    base.require_distinct({"genotype": spec.genotype, "block": spec.block}, spec.traits)
    base.require_columns(data, [spec.genotype, spec.block, *spec.traits])
    base.check_numeric(data, spec.traits)
    base.factor_missing(data, [spec.genotype, spec.block])
    df = data[[spec.genotype, spec.block, *spec.traits]].copy()
    design_flags = _validate_layout(df, spec)
    traits = {t: _analyse_trait(df, spec, t) for t in spec.traits}
    return DesignResult(
        design="RCBD", model=MODEL, effects=EFFECTS, assumptions=ASSUMPTIONS,
        traits=traits, flags=tuple(design_flags),
        provenance=Provenance(dataframe_hash(data), spec.model_dump()),
    )
