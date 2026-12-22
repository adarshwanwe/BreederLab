r"""Multivariate analysis of covariance: genotypic, phenotypic and environmental
(co)variance matrices for a set of traits.

For traits y_1..y_t (plots with all t traits observed: listwise deletion), let Q_G be
the orthonormal basis of the genotype term in the design's sequential decomposition
(the same term used for the variance components) and R the residual projector:

    M_G = (Q_G' Y)'(Q_G' Y) / df_G          mean cross-products, genotypes
    M_E = (R Y)'(R Y) / df_E                mean cross-products, error

With E(M_G) = Sigma_e + k Sigma_g (Henderson Method III, k exact as for the variances):

    Sigma_g = (M_G - M_E) / k,   Sigma_e = M_E,   Sigma_p = Sigma_g + Sigma_e   (plot basis)

and the correlations
    r_g = s_g(ij) / sqrt(s2_g(i) s2_g(j)),  r_p likewise from Sigma_p,  r_e from Sigma_e
(Searle 1961; Johnson, Robinson & Comstock 1955; Singh & Chaudhary 1985). The
diagonals of Sigma_g, Sigma_e and Sigma_p equal the ANOVA variance components of
each trait on the same rows.

Genotype term per design
    CRD             Genotype (the only term)
    RCBD            Genotype after Block
    Augmented RCBD  Test entries, after Block, checks and test-vs-check (tests random)
    Alpha lattice   Genotype after Replication and Block(rep) (intra-block analysis;
                    the univariate default there is REML, so the diagonal differs
                    slightly from the REML variances, which is stated in the output)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from breederlab.core.exceptions import EstimationError
from breederlab.core.flags import Flag, Severity
from breederlab.experimental_designs import base
from breederlab.statistical_analysis.linear import SequentialDecomposition, indicator_matrix


@dataclass(frozen=True)
class CovarianceAnalysis:
    traits: list
    n_plots: int
    df_g: int
    df_e: int
    k: float
    MG: np.ndarray
    ME: np.ndarray
    Sg: np.ndarray
    Se: np.ndarray
    Sp: np.ndarray
    basis: str
    flags: tuple


def _design_terms(design: str, d: pd.DataFrame, spec):
    if design == "crd":
        gc, _ = base.encode(d[spec.genotype])
        G = indicator_matrix(gc, gc.max() + 1)
        return [("Genotype", G)], "Genotype", G, "CRD: between and within genotypes"
    if design == "rcbd":
        gc, _ = base.encode(d[spec.genotype])
        bc, _ = base.encode(d[spec.block])
        G = indicator_matrix(gc, gc.max() + 1)
        return [("Block", indicator_matrix(bc, bc.max() + 1)), ("Genotype", G)], "Genotype", G, \
            "RCBD: genotypes after blocks"
    if design == "alpha":
        rc, _ = base.encode(d[spec.replication])
        key = d[spec.replication].astype(str) + "::" + d[spec.block].astype(str)
        kc, _ = base.encode(key)
        gc, _ = base.encode(d[spec.genotype])
        G = indicator_matrix(gc, gc.max() + 1)
        return [("Rep", indicator_matrix(rc, rc.max() + 1)), ("Block", indicator_matrix(kc, kc.max() + 1)),
                ("Genotype", G)], "Genotype", G, "alpha lattice: genotypes after replications and blocks (intra-block)"
    raise ValueError(design)


def _augmented_matrices(d: pd.DataFrame, spec, Y: np.ndarray):
    """(df_g, df_e, M_G, M_E, k, basis) for test entries, by the partition used in the univariate analysis."""
    from breederlab.experimental_designs.augmented_rcbd import AugmentedPartition, _codes, _is_check

    is_chk = _is_check(d, spec).to_numpy()
    chk, tst, ec, bc, blev = _codes(d, spec, is_chk)
    if not chk or not tst:
        raise EstimationError("No checks or no test entries remain with all selected traits recorded.")
    part = AugmentedPartition.build(ec, bc, is_chk, len(chk), len(tst), len(blev))
    df_g, df_e = part.df_adjusted, part.model.residual_df
    if df_e < 1 or df_g < 1:
        raise EstimationError("Not enough degrees of freedom for covariance analysis.")
    G, E = part.test_adjusted(Y), part.model.residuals(Y)
    basis = ("augmented design: test entries after checks and test-vs-check (no blocks)" if spec.block is None
             else "augmented RCBD: test entries after blocks, checks and test-vs-check")
    return df_g, df_e, G.T @ G / df_g, E.T @ E / df_e, part.k(), basis


def _factor_cols(design: str, spec) -> list[str]:
    cols = {"crd": ["genotype"], "rcbd": ["genotype", "block"], "augmented": ["entry", "block", "entry_type"],
            "alpha": ["genotype", "replication", "block"]}[design]
    return [getattr(spec, c) for c in cols if getattr(spec, c, None)]


def analyse(data: pd.DataFrame, design: str, spec, traits: list[str]) -> CovarianceAnalysis:
    if len(traits) < 2:
        raise EstimationError("At least two traits are needed for correlations.")
    flags: list[Flag] = []
    cols = _factor_cols(design, spec)
    d = data[cols + traits].copy()
    complete = d[traits].notna().all(axis=1) & np.isfinite(d[traits].astype(float)).all(axis=1)
    if (~complete).any():
        flags.append(Flag("LISTWISE_DELETION", Severity.INFO,
                          f"{int((~complete).sum())} plot(s) with a missing value in any selected trait are "
                          "excluded from the multi-trait analysis (listwise), so every (co)variance uses the "
                          "same plots."))
    d = d.loc[complete]
    Y = d[traits].to_numpy(float)
    if design == "augmented":
        df_g, df_e, MG, ME, k, basis = _augmented_matrices(d, spec, Y)
    else:
        terms, gterm, Z, basis = _design_terms(design, d, spec)
        dec = SequentialDecomposition.build(terms)
        Q = dec.bases[dec.names.index(gterm)]
        df_g, df_e = Q.shape[1], dec.residual_df
        if df_e < 1 or df_g < 1:
            raise EstimationError("Not enough degrees of freedom for covariance analysis.")
        QY = Q.T @ Y
        MG = QY.T @ QY / df_g
        Qall = np.hstack([np.ones((len(Y), 1)) / np.sqrt(len(Y))] + dec.bases)
        Res = Y - Qall @ (Qall.T @ Y)
        ME = Res.T @ Res / df_e
        k = dec.ems_coefficient(gterm, Z)
    Sg = (MG - ME) / k
    Sp = Sg + ME
    if df_e < len(traits):
        flags.append(Flag("ERROR_MATRIX_SINGULAR", Severity.BLOCKING,
                          f"Error df ({df_e}) < number of traits ({len(traits)}): the error (co)variance "
                          "matrix is singular; Mahalanobis D² and genotypic path analysis are not possible."))
    elif df_e < 3 * len(traits):
        flags.append(Flag("FEW_ERROR_DF_FOR_TRAITS", Severity.WARNING,
                          f"Error df ({df_e}) is small relative to the number of traits ({len(traits)}): "
                          "genotypic correlations and matrices derived from them are imprecise."))
    return CovarianceAnalysis(traits, len(Y), df_g, df_e, k, MG, ME, Sg, ME, Sp, basis, tuple(flags))


def to_correlation(S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Correlation matrix; entries with a non-positive variance are NaN. Returns (R, valid)."""
    v = np.diag(S).copy()
    ok = v > 0
    sd = np.sqrt(np.where(ok, v, np.nan))
    with np.errstate(invalid="ignore", divide="ignore"):
        R = S / np.outer(sd, sd)
    np.fill_diagonal(R, np.where(ok, 1.0, np.nan))
    return R, ok
