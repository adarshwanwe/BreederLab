"""Shared helpers for design analyses.

Data contract: long format, one row per plot. The input DataFrame is never
modified; all work is done on copies, and every row excluded from an
analysis is reported in a flag.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from breederlab.core.exceptions import SpecificationError
from breederlab.core.flags import LOW_ERROR_DF, Flag, Severity
from breederlab.core.results import AnovaRow


def require_columns(df: pd.DataFrame, cols: list[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SpecificationError(f"Columns not found in data: {missing}")


def check_numeric(df: pd.DataFrame, traits: list[str]) -> None:
    bad = [t for t in traits if not pd.api.types.is_numeric_dtype(df[t])]
    if bad:
        raise SpecificationError(
            f"Trait columns must be numeric (non-numeric entries must be resolved "
            f"explicitly in data processing, not coerced here): {bad}"
        )


def factor_missing(df: pd.DataFrame, cols: list[str]) -> None:
    for c in cols:
        if df[c].isna().any():
            raise SpecificationError(
                f"Design column '{c}' has {int(df[c].isna().sum())} missing value(s); "
                "design factors must be complete."
            )


def encode(series: pd.Series) -> tuple[np.ndarray, list]:
    """Integer codes and level labels, levels in sorted order (reproducible)."""
    levels = sorted(series.unique(), key=lambda v: (str(type(v)), v))
    lookup = {lv: i for i, lv in enumerate(levels)}
    return series.map(lookup).to_numpy(dtype=int), levels


def drop_missing_trait(df: pd.DataFrame, trait: str) -> tuple[pd.DataFrame, list[Flag]]:
    flags = []
    mask = df[trait].notna() & np.isfinite(df[trait].astype(float))
    n_drop = int((~mask).sum())
    if n_drop:
        flags.append(
            Flag(
                "MISSING_TRAIT_VALUES",
                Severity.INFO,
                f"{n_drop} plot(s) with missing/non-finite values excluded from this "
                "trait's analysis (original data unchanged).",
                trait,
            )
        )
    return df.loc[mask].copy(), flags


def f_row(source: str, df: int, ss: float, err_ms: float, err_df: int,
          err_name: str = "Error") -> AnovaRow:
    ms = ss / df if df > 0 else float("nan")
    if df > 0 and err_df > 0 and err_ms > 0:
        f = ms / err_ms
        p = float(stats.f.sf(f, df, err_df))
    else:
        f, p = None, None
    return AnovaRow(source, int(df), float(ss), float(ms), f, p, err_name if f is not None else None)


def low_df_flag(err_df: int, trait: str) -> list[Flag]:
    if err_df < LOW_ERROR_DF:
        return [
            Flag(
                "LOW_ERROR_DF",
                Severity.WARNING,
                f"Error degrees of freedom = {err_df} (< {LOW_ERROR_DF}). Tests have low "
                "power and variance estimates are imprecise.",
                trait,
            )
        ]
    return []


def critical_difference(se_d: float, err_df: int, alpha: float) -> float:
    if err_df <= 0 or not np.isfinite(se_d):
        return float("nan")
    return float(stats.t.ppf(1 - alpha / 2, err_df) * se_d)


def residual_frame(fit, index: pd.Index, ms_err: float, labels: dict) -> pd.DataFrame:
    """Fitted values, raw and internally studentized residuals, leverage per plot.

    r*_i = e_i / sqrt(MS_E (1 - h_ii)), h_ii = diag(X X^+). Plots with h_ii ~ 1
    (e.g. unreplicated test entries in an augmented design) carry no residual
    information; their studentized residual is NaN and `informative` is False.
    """
    fitted = fit.X @ fit.beta
    resid = fit.y - fitted
    h = np.einsum("ij,ji->i", fit.X, fit.X_pinv)
    informative = h < 1 - 1e-8
    with np.errstate(divide="ignore", invalid="ignore"):
        stud = np.where(informative, resid / np.sqrt(ms_err * (1 - h)), np.nan)
    out = pd.DataFrame({"row": index.to_numpy() + 2, **labels, "fitted": fitted,
                        "residual": np.where(informative, resid, np.nan),
                        "studentized": stud, "leverage": h, "informative": informative})
    return out
