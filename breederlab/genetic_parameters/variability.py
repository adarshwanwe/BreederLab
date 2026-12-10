r"""Genetic variability parameters.

Inputs (from the design analysis, genotypes random)
    s2_g genotypic variance, s2_e error variance, s2_p phenotypic variance on a stated
    basis, and the mean x on which the coefficients of variation are expressed.

Formulas
    GCV  = 100 sqrt(s2_g) / x                      (Burton 1952; Burton & DeVane 1953)
    PCV  = 100 sqrt(s2_p) / x
    ECV  = 100 sqrt(s2_e) / x
    h2   = s2_g / s2_p                             broad sense (Lush 1940; Hanson et al. 1956)
    GA   = k sqrt(s2_p) h2                         expected genetic advance (Johnson et al. 1955)
    GAM  = 100 GA / x                              GA as % of mean

Selection intensity k
    Infinite population:  k = phi(z) / p,  z = Phi^-1(1 - p);  k(5%) = 2.0627.
    By convention, k = 2.06 is used for 5% selection (as in AdarshAlphaLattice).
    Finite population (exact): k_N = expected mean of the largest m = round(pN) of N
    independent N(0,1) variables,
        k_N = (N/m) * integral x phi(x) P[Bin(N-1, Phi(x)) >= N-m] dx.
    This is smaller than the infinite-population value when N is small (Burrows 1972).

Classification (reported as labels; thresholds as published)
    GCV, PCV: <10 low, 10-20 moderate, >20 high   (Sivasubramanian & Madhavamenon 1973)
    h2:       <30 low, 30-60 moderate, >60 high   (% scale; Robinson et al. 1949)
    GAM:      <10 low, 10-20 moderate, >20 high   (Johnson et al. 1955)

Rules (never fabricate)
    * s2_p <= 0 (e.g. NEGATIVE_SIGMA2_P): nothing is computed and the row is marked.
    * s2_g < 0: the estimate is reported, but GCV, h2, GA and GAM use s2_g = 0, with a flag.
    * x <= 0: GCV, PCV, ECV and GAM are undefined (h2 and GA are still reported).
    * Degenerate traits (ZERO_ERROR_VARIANCE / CONSTANT_TRAIT): not computed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import integrate, stats

from breederlab.core.flags import Flag, Severity

DEFAULT_K = 2.06


def selection_intensity(p: float) -> float:
    """Infinite-population standardised selection differential for proportion p."""
    if not 0 < p < 1:
        raise ValueError("selection proportion must be in (0, 1)")
    z = stats.norm.ppf(1 - p)
    return float(stats.norm.pdf(z) / p)


def selection_intensity_finite(m: int, N: int) -> float:
    """Exact expected standardised mean of the best m of N (normal order statistics)."""
    if not (1 <= m <= N):
        raise ValueError("need 1 <= m <= N")
    if m == N:
        return 0.0

    def integrand(x):
        return x * stats.norm.pdf(x) * stats.binom.sf(N - m - 1, N - 1, stats.norm.cdf(x))

    val, _ = integrate.quad(integrand, -12, 12, limit=400, epsabs=1e-12, epsrel=1e-12)
    return float(N / m * val)


def classify(value: float, kind: str) -> str:
    if value is None or not np.isfinite(value):
        return ""
    v = value * 100 if kind == "h2" else value
    lo, hi = (30, 60) if kind == "h2" else (10, 20)
    return "low" if v < lo else ("moderate" if v <= hi else "high")


@dataclass(frozen=True)
class GeneticParameters:
    trait: str
    mean: float
    mean_basis: str
    sigma2_g: float
    sigma2_e: float
    sigma2_p: float
    gcv: float
    pcv: float
    ecv: float
    h2: float
    ga: float
    gam: float
    k: float
    vc_method: str
    vc_basis: str
    computed: bool
    note: str = ""


def compute(trait: str, vc, mean: float, mean_basis: str, k: float = DEFAULT_K,
            degenerate: bool = False) -> tuple[GeneticParameters, list[Flag]]:
    flags: list[Flag] = []
    nan = float("nan")
    s2g, s2e, s2p = vc.sigma2_g, vc.sigma2_e, vc.sigma2_p
    base = dict(trait=trait, mean=mean, mean_basis=mean_basis, sigma2_g=s2g, sigma2_e=s2e, sigma2_p=s2p,
                k=k, vc_method=vc.method, vc_basis=vc.basis)
    if degenerate:
        return GeneticParameters(**base, gcv=nan, pcv=nan, ecv=nan, h2=nan, ga=nan, gam=nan, computed=False,
                                 note="not computed: no residual or no total variation"), flags
    if not s2p > 0:
        flags.append(Flag("GP_NOT_COMPUTED", Severity.BLOCKING,
                          f"Phenotypic variance is {s2p:.6g} (not positive); genetic parameters are not "
                          "computed for this trait.", trait))
        return GeneticParameters(**base, gcv=nan, pcv=nan, ecv=nan, h2=nan, ga=nan, gam=nan, computed=False,
                                 note="not computed: σ²p ≤ 0"), flags
    note = ""
    g = s2g
    if s2g < 0:
        g = 0.0
        note = "σ²g < 0 estimated; GCV, h², GA computed with σ²g = 0"
        flags.append(Flag("GP_SIGMA2_G_SET_TO_ZERO", Severity.WARNING,
                          f"σ²g estimated as {s2g:.6g} < 0; GCV, h², GA and GAM are computed with σ²g = 0.",
                          trait))
    h2 = g / s2p
    ga = k * np.sqrt(s2p) * h2
    if mean > 0:
        gcv, pcv = 100 * np.sqrt(g) / mean, 100 * np.sqrt(s2p) / mean
        ecv = 100 * np.sqrt(max(s2e, 0.0)) / mean
        gam = 100 * ga / mean
    else:
        gcv = pcv = ecv = gam = nan
        flags.append(Flag("GP_MEAN_NOT_POSITIVE", Severity.INFO,
                          "Mean ≤ 0: GCV, PCV, ECV and GAM are undefined.", trait))
    return GeneticParameters(**base, gcv=float(gcv), pcv=float(pcv), ecv=float(ecv), h2=float(h2),
                             ga=float(ga), gam=float(gam), computed=True, note=note), flags


def table(rows: list[GeneticParameters]) -> pd.DataFrame:
    out = []
    for r in rows:
        out.append({
            "Trait": r.trait, "Mean": r.mean, "σ²g": r.sigma2_g, "σ²e": r.sigma2_e, "σ²p": r.sigma2_p,
            "GCV (%)": r.gcv, "GCV class": classify(r.gcv, "cv"),
            "PCV (%)": r.pcv, "PCV class": classify(r.pcv, "cv"),
            "ECV (%)": r.ecv, "h² (broad sense)": r.h2, "h² class": classify(r.h2, "h2"),
            "GA": r.ga, "GAM (%)": r.gam, "GAM class": classify(r.gam, "gam"),
            "k": r.k, "Variance components": r.vc_method, "Basis": r.vc_basis,
            "Mean basis": r.mean_basis, "Note": r.note,
        })
    return pd.DataFrame(out)
