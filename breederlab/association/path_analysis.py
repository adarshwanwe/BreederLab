r"""Path coefficient analysis (Wright 1921; Dewey & Lu 1959).

For a dependent trait y and causal traits x_1..x_q with correlation matrix R_xx and
correlations r_xy with y, the direct effects p solve R_xx p = r_xy. The decomposition is

    r_iy = p_i + sum_{j != i} r_ij p_j        (direct + indirect via each x_j)
    residual effect  P_R = sqrt(1 - sum_i p_i r_iy) = sqrt(1 - R^2)

Diagnostics (refusal rules)
    * R_xx not positive definite (minimum eigenvalue <= 1e-10): BLOCKING. No path
      coefficients are computed. This is common with genotypic correlations when error df
      are few or |r_g| > 1.
    * Any |r| > 1 or undefined r: BLOCKING (the matrix is not a correlation matrix).
    * Condition number > 30 or VIF > 10: WARNING (multicollinearity, unstable direct
      effects; Belsley et al. 1980; Marquardt 1970).
    * 1 - R^2 < 0: residual undefined, BLOCKING.
    * Direct effects with |p| > 1 are flagged (a symptom of collinearity).
Magnitude classes (Lenka & Mishra 1973): <0.10 negligible, 0.10-0.19 low, 0.20-0.29
moderate, 0.30-0.99 high, >=1 very high.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from breederlab.core.flags import Flag, Severity


@dataclass(frozen=True)
class PathResult:
    dependent: str
    predictors: list
    effects: pd.DataFrame  # rows: predictor i; columns: via each predictor j (diagonal = direct); + total r
    direct: pd.Series
    residual: float
    r_squared: float
    condition_number: float
    vif: pd.Series
    computed: bool
    flags: tuple
    matrix: str


def lenka_mishra(p: float) -> str:
    a = abs(p)
    return ("negligible" if a < 0.10 else "low" if a < 0.20 else "moderate" if a < 0.30
            else "high" if a < 1.0 else "very high")


def path_analysis(R: pd.DataFrame, dependent: str, predictors: list[str], matrix: str) -> PathResult:
    flags: list[Flag] = []
    preds = [p for p in predictors if p != dependent]
    Rxx = R.loc[preds, preds].to_numpy(float)
    rxy = R.loc[preds, dependent].to_numpy(float)
    nan_series = pd.Series(np.nan, index=preds)

    def refused(msg):
        flags.append(Flag("PATH_NOT_COMPUTED", Severity.BLOCKING, msg))
        empty = pd.DataFrame(np.nan, index=preds, columns=preds + ["Total (r with " + dependent + ")"])
        return PathResult(dependent, preds, empty, nan_series, np.nan, np.nan, np.nan, nan_series, False,
                          tuple(flags), matrix)

    if len(preds) < 1:
        return refused("At least one causal (independent) trait is needed.")
    allr = np.concatenate([Rxx.ravel(), rxy])
    if not np.all(np.isfinite(allr)):
        return refused(f"The {matrix} correlation matrix has undefined entries (a trait with non-positive "
                       "variance); path coefficients are not computed.")
    if np.any(np.abs(allr) > 1 + 1e-12):
        return refused(f"The {matrix} correlation matrix has entries outside [-1, 1]; it is not a valid "
                       "correlation matrix, so path coefficients are not computed.")
    ev = np.linalg.eigvalsh(Rxx)
    if ev.min() <= 1e-10:
        return refused(f"The {matrix} correlation matrix of the causal traits is not positive definite "
                       f"(smallest eigenvalue {ev.min():.3g}); path coefficients would be meaningless.")
    p = np.linalg.solve(Rxx, rxy)
    r2 = float(p @ rxy)
    cond = float(ev.max() / ev.min())
    vif = pd.Series(np.diag(np.linalg.inv(Rxx)), index=preds)
    if 1 - r2 < -1e-12:
        return refused(f"R² = {r2:.4f} > 1: the residual effect is undefined; the {matrix} correlation "
                       "matrix is internally inconsistent.")
    resid = float(np.sqrt(max(0.0, 1 - r2)))
    if cond > 30 or (vif > 10).any():
        flags.append(Flag("PATH_MULTICOLLINEARITY", Severity.WARNING,
                          f"Multicollinearity among causal traits (condition number {cond:.1f}; max VIF "
                          f"{vif.max():.1f}): direct effects are unstable and should be interpreted cautiously."))
    big = [t for t, v in zip(preds, p) if abs(v) > 1]
    if big:
        flags.append(Flag("PATH_DIRECT_EFFECT_GT_1", Severity.WARNING,
                          "Direct effect(s) with |p| > 1 (" + ", ".join(big) + "), a sign of collinearity."))
    M = Rxx * p[None, :]  # M[i, j] = r_ij p_j: effect of x_i on y via x_j (diagonal = p_i)
    eff = pd.DataFrame(M, index=preds, columns=preds)
    eff["Total (r with " + dependent + ")"] = M.sum(axis=1)
    return PathResult(dependent, preds, eff, pd.Series(p, index=preds), resid, r2, cond, vif, True,
                      tuple(flags), matrix)
