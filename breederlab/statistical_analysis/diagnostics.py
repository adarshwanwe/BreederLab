r"""Model diagnostics on residuals.

Tukey's one-degree-of-freedom test for non-additivity (Tukey 1949)
    The squared fitted values q = \hat{y}^2 are added as a regressor after all
    model terms. SS_N = SS(q | model) has 1 df, and
        F = SS_N / [(SS_E - SS_N) / (df_E - 1)]  on (1, df_E - 1).
    For a balanced RCBD this equals Tukey's classical formula. A significant
    result suggests multiplicative block x genotype effects, which a
    transformation such as log may remove.

Shapiro-Wilk normality test on internally studentized residuals of
informative plots (Shapiro & Wilk 1965). Unreplicated test entries in an
augmented design have leverage 1 and are excluded automatically.

Brown-Forsythe test of equal residual variance across blocks: Levene's test
with median centring (Brown & Forsythe 1974). A CRD has no blocks, so there the
groups are the genotypes, and only genotypes with at least 3 plots are used: with 2
plots both absolute deviations from the median are always equal, so the test would
see no within-group variation and reject every time.

All three are screening tools. With few error df they have low power, and
"not significant" does not show that an assumption holds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from breederlab.statistical_analysis.linear import SequentialDecomposition


@dataclass(frozen=True)
class TestResult:
    name: str
    statistic: float
    df: str
    p: float
    n: int
    note: str = ""


def tukey_nonadditivity(y: np.ndarray, terms: list[tuple[str, np.ndarray]],
                        fitted: np.ndarray) -> TestResult | None:
    q = (fitted - fitted.mean()) ** 2  # centring changes nothing in the span; improves conditioning
    dec = SequentialDecomposition.build(terms + [("nonadd", q[:, None])])
    if dec.dfs[-1] != 1 or dec.residual_df < 1:
        return None
    ss_n = float(dec.ss(y)[-1])
    ss_r = dec.residual_ss(y)
    df_r = dec.residual_df
    if ss_r <= 0:
        return None
    f = ss_n / (ss_r / df_r)
    return TestResult("Tukey 1-df non-additivity", f, f"1, {df_r}",
                      float(stats.f.sf(f, 1, df_r)), len(y))


def tukey_nonadditivity_absorbed(model, y: np.ndarray, fitted: np.ndarray) -> TestResult | None:
    """The same test for an EntryBlockModel (absorption); identical statistic."""
    q = (fitted - fitted.mean()) ** 2
    qr, yr = model.residuals(q), model.residuals(y)
    qq, df_r = float(qr @ qr), model.residual_df - 1
    if df_r < 1 or model.block_rank == 0 or qq <= (1e-10 * max(1.0, float(np.max(np.abs(q))))) ** 2 * len(q):
        return None
    ss_n = float(qr @ yr) ** 2 / qq
    ss_r = float(np.sum((yr - qr * (float(qr @ yr) / qq)) ** 2))
    if ss_r <= 0:
        return None
    f = ss_n / (ss_r / df_r)
    return TestResult("Tukey 1-df non-additivity", f, f"1, {df_r}", float(stats.f.sf(f, 1, df_r)), len(y))


def shapiro_wilk(studentized: pd.Series) -> TestResult | None:
    x = studentized.dropna().to_numpy()
    if len(x) < 3 or np.ptp(x) == 0:
        return None
    note = "n > 5000: p-value approximate" if len(x) > 5000 else ""
    w, p = stats.shapiro(x)
    return TestResult("Shapiro-Wilk (studentized residuals)", float(w), "-", float(p), len(x), note)


def brown_forsythe(residuals: pd.Series, groups: pd.Series, across: str = "blocks",
                   min_size: int = 2) -> TestResult | None:
    ok = residuals.notna()
    samples = [g.to_numpy() for _, g in residuals[ok].groupby(groups[ok]) if len(g) >= min_size]
    if len(samples) < 2:
        return None
    stat, p = stats.levene(*samples, center="median")
    n = sum(len(s) for s in samples)
    return TestResult(f"Brown-Forsythe (equal variance across {across})", float(stat),
                      f"{len(samples) - 1}, {n - len(samples)}", float(p), n)


def residual_diagnostics(resid: pd.DataFrame) -> list[TestResult]:
    if "block" in resid:
        bf = brown_forsythe(resid["residual"], resid["block"])
    else:  # no blocks: compare the replicated genotypes (checks, in an augmented design)
        g, across = ("genotype", "genotypes") if "genotype" in resid else ("entry", "checks")
        bf = brown_forsythe(resid["residual"], resid[g], across=across, min_size=3)
    out = [shapiro_wilk(resid["studentized"]), bf]
    return [t for t in out if t is not None]
