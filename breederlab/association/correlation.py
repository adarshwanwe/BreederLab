r"""Correlations among traits.

1. Genotypic (r_g), phenotypic (r_p) and environmental (r_e) correlations from the
   analysis of covariance (see covariance.py).
   * r_p is tested with t = r sqrt(n_g - 2) / sqrt(1 - r^2) on n_g - 2 df, n_g =
     number of genotypes (the common convention; it treats genotype-level variation as
     the sampling unit).
   * r_g has no exact sampling distribution. No p-value is given (Robertson 1959).
     |r_g| > 1 or an undefined r_g (a non-positive genotypic variance) is flagged and
     shown, never clipped.
2. Pearson correlations of adjusted genotype means, with the usual t-test on
   n_g - 2 df. For augmented designs, test entries only.

Significance stars, where shown: * p < 0.05, ** p < 0.01.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from breederlab.association.covariance import CovarianceAnalysis, to_correlation
from breederlab.core.flags import Flag, Severity


@dataclass(frozen=True)
class CorrelationResult:
    traits: list
    rg: pd.DataFrame
    rp: pd.DataFrame
    re: pd.DataFrame
    rp_p: pd.DataFrame
    n_genotypes: int
    means_r: pd.DataFrame
    means_p: pd.DataFrame
    flags: tuple
    basis: str


def r_test(r: np.ndarray, n: int) -> np.ndarray:
    df = n - 2
    with np.errstate(divide="ignore", invalid="ignore"):
        t = r * np.sqrt(df) / np.sqrt(np.clip(1 - r * r, 0, None))
    p = 2 * stats.t.sf(np.abs(t), df)
    p = np.where(np.isclose(np.abs(r), 1.0), 0.0, p)
    np.fill_diagonal(p, np.nan)
    return p


def correlations(cov: CovarianceAnalysis, means: pd.DataFrame) -> CorrelationResult:
    """`means`: one row per genotype, one column per trait (adjusted means)."""
    tr = cov.traits
    flags = list(cov.flags)
    Rg, okg = to_correlation(cov.Sg)
    Rp, _ = to_correlation(cov.Sp)
    Re, _ = to_correlation(cov.Se)
    for i, t in enumerate(tr):
        if not okg[i]:
            flags.append(Flag("RG_UNDEFINED", Severity.WARNING,
                              "Genotypic variance ≤ 0 in the covariance analysis: genotypic correlations "
                              "with this trait are undefined.", t))
    iu = np.triu_indices(len(tr), 1)
    out = [(tr[i], tr[j], Rg[i, j]) for i, j in zip(*iu) if np.isfinite(Rg[i, j]) and abs(Rg[i, j]) > 1]
    if out:
        flags.append(Flag("RG_OUT_OF_RANGE", Severity.WARNING,
                          "Genotypic correlation outside [-1, 1] (sampling error of the variance components): "
                          + "; ".join(f"{a}–{b}: {v:.3f}" for a, b, v in out)
                          + ". Reported as estimated; such matrices are not valid for path analysis."))
    m = means[tr].dropna()
    n_g = len(m)
    Rm = np.corrcoef(m.to_numpy(float), rowvar=False)
    f = lambda M: pd.DataFrame(M, index=tr, columns=tr)  # noqa: E731
    return CorrelationResult(tr, f(Rg), f(Rp), f(Re), f(r_test(Rp, n_g)), n_g, f(Rm), f(r_test(Rm, n_g)),
                             tuple(flags), cov.basis)


def stars(p: float) -> str:
    if p is None or not np.isfinite(p):
        return ""
    return "**" if p < 0.01 else "*" if p < 0.05 else ""
