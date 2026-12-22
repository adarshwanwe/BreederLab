r"""Completely Randomized Design (CRD).

Model
-----
    y_ij = mu + g_i + e_ij,    i = 1..g genotypes, j = 1..r_i plots
    e_ij ~ iid N(0, sigma2_e)

There is no blocking: genotypes are allotted to the experimental units (plots, pots,
plates) completely at random. Replication numbers only label the units and are not in
the model. If the replications were laid out as field blocks, the design is an RCBD.

* Genotypes g_i: FIXED for the ANOVA F-test, means, SE(d) and CD;
  RANDOM, g_i ~ iid N(0, sigma2_g) independent of e, for variance components.

ANOVA (N = sum r_i units; equal or unequal replication)

    Source     df       E(MS)  [genotype random]
    Genotype   g - 1    sigma2_e + k sigma2_g
    Error      N - g    sigma2_e
    Total      N - 1

F(Genotype) = MS_G / MS_E on (g - 1, N - g) df.
k = (N - sum r_i^2 / N) / (g - 1), which is r when every genotype has r units. It is
obtained from the same Henderson Method III code as the other designs.

Variance components (genotype random)
    sigma2_e = MS_E
    sigma2_g = (MS_G - MS_E) / k
    sigma2_p = sigma2_g + sigma2_e         plot (single-observation) basis
    sigma2_p = sigma2_g + sigma2_e / r     entry-mean basis (harmonic mean r if unequal)
Negative sigma2_g is reported unaltered and flagged.

Means and comparisons (genotype fixed)
    mean of genotype i, SE(m_i) = sqrt(MS_E / r_i),
    SE(d_ij) = sqrt(MS_E (1/r_i + 1/r_j)), which is sqrt(2 MS_E / r) with equal replication,
    CD(alpha) = t_{alpha/2, N - g} * SE(d), CV% = 100 sqrt(MS_E) / grand mean.

References: Fisher (1935); Cochran & Cox (1957) ch. 4; Gomez & Gomez (1984)
ch. 2; Steel, Torrie & Dickey (1997); Searle, Casella & McCulloch (1992) ch. 3.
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
from breederlab.statistical_analysis.linear import (
    LeastSquaresFit,
    SequentialDecomposition,
    indicator_matrix,
)

MODEL = "y_ij = mu + g_i + e_ij"
ASSUMPTIONS = (
    "Genotypes were allotted to the experimental units completely at random, with no blocking.",
    "Experimental units are homogeneous: any gradient among them goes into the error.",
    "Errors are independent, normally distributed, with the same variance for every genotype.",
    "For variance components: genotypes are a random sample from a reference "
    "population; variance components are single-environment estimates and are "
    "inflated by genotype x environment interaction.",
)
EFFECTS = {"Genotype": "fixed for ANOVA/means/CD; random for variance components"}


class CRDSpec(BaseModel):
    genotype: str
    traits: list[str] = Field(min_length=1)
    replication: str | None = None  # label of the unit within a genotype; never in the model
    alpha: float = Field(0.05, gt=0, lt=1)

    @field_validator("traits")
    @classmethod
    def _unique(cls, v):
        if len(set(v)) != len(v):
            raise ValueError("trait names must be unique")
        return v


def _validate_layout(df: pd.DataFrame, spec: CRDSpec) -> list[Flag]:
    if spec.replication:
        cell = df.groupby([spec.genotype, spec.replication]).size()
        if (cell > 1).any():
            raise DesignError(
                f"Genotype x replication combinations occurring more than once (first: "
                f"{cell[cell > 1].index.tolist()[:5]}). Each experimental unit needs one row; resolve "
                "duplicates in data processing, or leave the replication column out if it does not "
                "number the units within a genotype.")
    reps = df[spec.genotype].value_counts()
    if len(reps) < 2:
        raise DesignError("At least two genotypes are required.")
    if reps.max() < 2:
        raise DesignError("No genotype is replicated, so the error variance cannot be estimated.")
    if reps.nunique() > 1:
        return [Flag("UNEQUAL_REPLICATION", Severity.INFO,
                     f"Genotypes have between {reps.min()} and {reps.max()} units. The CRD analysis is "
                     "valid with unequal replication; standard errors and CDs depend on the pair compared.")]
    return []


def _analyse_trait(df: pd.DataFrame, spec: CRDSpec, trait: str) -> TraitResult:
    d, flags = base.drop_missing_trait(df, trait)
    y = d[trait].to_numpy(float)
    gc, glev = base.encode(d[spec.genotype])
    G = indicator_matrix(gc, len(glev))
    ng, n = len(glev), len(y)
    if ng < df[spec.genotype].nunique():
        lost = sorted(set(df[spec.genotype]) - set(glev), key=str)
        flags.append(Flag("GENOTYPE_NO_DATA", Severity.WARNING,
                          f"Genotype(s) with no observations for this trait: {lost}", trait))
    if ng < 2:
        raise EstimationError(f"[{trait}] Fewer than two genotypes have observations.")

    dec = SequentialDecomposition.build([("Genotype", G)])
    err_df = dec.residual_df
    if err_df <= 0:
        raise EstimationError(f"[{trait}] No error degrees of freedom remain.")
    reps = np.bincount(gc, minlength=ng)
    balanced = bool(reps.min() == reps.max())
    if reps.min() == 1:
        flags.append(Flag("SINGLE_UNIT_GENOTYPES", Severity.WARNING,
                          f"{int((reps == 1).sum())} genotype(s) have a single observation. They add nothing to "
                          "the error estimate, and their means have the largest standard errors.", trait))
    flags += base.low_df_flag(err_df, trait)

    ss_err, ss_tot = dec.residual_ss(y), dec.total_ss(y)
    # sums of squares at rounding-noise level are exactly zero (audit D1)
    floor = base.rounding_floor(y)
    degenerate = base.degenerate_variation_flags(ss_err, ss_tot, floor, trait)
    flags += degenerate
    ss_g, ss_err, ss_tot = (0.0 if v <= floor else float(v) for v in (dec.ss(y)[0], ss_err, ss_tot))
    ms_err = ss_err / err_df
    g_row = base.f_row("Genotype", dec.dfs[0], ss_g, ms_err, err_df)
    table = AnovaTable("ANOVA", (g_row, AnovaRow("Error", err_df, ss_err, ms_err),
                                 AnovaRow("Total", n - 1, ss_tot)),
                       "between and within genotypes (one factor: all types agree)")

    # ---- variance components (genotype random)
    k = dec.ems_coefficient("Genotype", G)
    s2g = (g_row.ms - ms_err) / k
    r_entry = float(reps[0]) if balanced else float(ng / np.sum(1.0 / reps))  # harmonic mean
    method = "ANOVA / Henderson Method III" + ("" if balanced else " (unequal replication: exact EMS coefficient)")
    vcs = (
        VarianceComponents(s2g, ms_err, s2g + ms_err, "plot (single observation)", k, "Genotype", method),
        VarianceComponents(s2g, ms_err, s2g + ms_err / r_entry,
                           f"entry mean (r = {r_entry:g}{'' if balanced else ', harmonic mean'})",
                           k, "Genotype", method),
    )
    flags += base.variance_component_flags(vcs, trait, degenerate)

    # ---- means (genotype fixed); in a CRD the least-squares mean is the arithmetic mean
    fit = LeastSquaresFit.fit(np.hstack([np.ones((n, 1)), G]), y)
    L = np.hstack([np.ones((ng, 1)), np.eye(ng)])
    V = fit.variance(L, ms_err if ms_err > 0 else np.nan)
    means = pd.DataFrame({
        "genotype": glev,
        "n": reps,
        "raw_mean": d.groupby(spec.genotype)[trait].mean().reindex(glev).to_numpy(),
        "ls_mean": fit.estimate(L).ravel(),
        "se_mean": np.sqrt(np.diag(V)),
    })
    iu = np.triu_indices(ng, 1)
    v = np.diag(V)
    se_pairs = np.sqrt(v[iu[0]] + v[iu[1]] - 2 * V[iu])
    if balanced:
        rows = [("between two genotypes", float(np.sqrt(2 * ms_err / reps[0])) if ms_err > 0 else np.nan)]
    else:
        rows = [(f"between two genotypes ({lab} over all pairs)", float(fn(se_pairs)))
                for lab, fn in (("mean", np.mean), ("min", np.min), ("max", np.max))]
        flags.append(Flag("UNEQUAL_SED", Severity.INFO,
                          "Unequal replication: SE(d) differs between pairs; pair-specific values "
                          "are available in extra['se_d_pairs'].", trait))
    se_tab = pd.DataFrame([{"comparison": lab, "se_d": se,
                            "cd": base.critical_difference(se, err_df, spec.alpha), "alpha": spec.alpha}
                           for lab, se in rows])

    gm = float(y.mean())
    cv = 100 * np.sqrt(ms_err) / gm if gm > 0 else float("nan")
    if not gm > 0:
        flags.append(Flag("CV_UNDEFINED", Severity.INFO, "CV% undefined (grand mean <= 0).", trait))

    labels = {"genotype": d[spec.genotype].to_numpy()}
    if spec.replication:
        labels["replication"] = d[spec.replication].to_numpy()
    names = np.array(glev, dtype=object)
    return TraitResult(
        trait=trait, n_obs=n, grand_mean=gm, anova=(table,), means=means, standard_errors=se_tab,
        variance_components=vcs, cv_percent=float(cv), error_df=err_df, error_ms=float(ms_err),
        flags=tuple(flags),
        # Tukey's non-additivity test needs two factors, so it does not exist for a CRD
        extra={"balanced": balanced, "tukey_nonadditivity": None,
               "residuals": base.residual_frame(fit, d.index, ms_err, labels),
               "se_d_pairs": pd.DataFrame({"g1": names[iu[0]], "g2": names[iu[1]], "se_d": se_pairs})},
    )


def analyse_crd(data: pd.DataFrame, spec: CRDSpec) -> DesignResult:
    """Analyse one or more traits from a CRD. `data` is not modified."""
    design_cols = [spec.genotype] + ([spec.replication] if spec.replication else [])
    base.require_distinct({"genotype": spec.genotype, "replication": spec.replication}, spec.traits)
    base.require_columns(data, [*design_cols, *spec.traits])
    base.check_numeric(data, spec.traits)
    base.factor_missing(data, design_cols)
    df = data[[*design_cols, *spec.traits]].copy()
    design_flags = _validate_layout(df, spec)
    traits = {t: _analyse_trait(df, spec, t) for t in spec.traits}
    return DesignResult(
        design="CRD", model=MODEL, effects=EFFECTS, assumptions=ASSUMPTIONS,
        traits=traits, flags=tuple(design_flags),
        provenance=Provenance(dataframe_hash(data), spec.model_dump()),
    )
