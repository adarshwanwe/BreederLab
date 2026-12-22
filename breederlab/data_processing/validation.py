"""Dataset validation report. It flags problems and never fixes them.

Checks
------
* missing values per column (after explicit missing-code conversion);
* invalid observations (non-numeric text in a trait column);
* exact duplicate rows;
* duplicated design cells (the same genotype/entry more than once in a block,
  which is not allowed for checks in an augmented RCBD or for any entry in an RCBD);
* constant traits (zero variance: nothing to analyse);
* screening outliers: robust z = 0.6745 (x - median) / MAD, |z| > 3.5
  (Iglewicz & Hoaglin 1993). This screen ignores the design. Values are
  flagged for the user to check against field records and are never removed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from breederlab.core.flags import Flag, Severity

ROBUST_Z_LIMIT = 3.5


@dataclass(frozen=True)
class ValidationReport:
    n_rows: int
    n_columns: int
    columns: pd.DataFrame  # per-column summary
    flags: tuple[Flag, ...]
    duplicate_rows: pd.DataFrame
    duplicate_cells: pd.DataFrame
    invalid_cells: pd.DataFrame
    outliers: pd.DataFrame
    extra: dict = field(default_factory=dict)

    @property
    def blocking(self) -> list[Flag]:
        return [f for f in self.flags if f.severity == Severity.BLOCKING]


def robust_z(x: pd.Series) -> pd.Series:
    med = x.median()
    mad = (x - med).abs().median()
    if not mad > 0:
        return pd.Series(np.nan, index=x.index)
    return 0.6745 * (x - med) / mad


def validate_dataset(df: pd.DataFrame, *, genotype: str | None = None, block: str | None = None,
                     traits: list[str] | None = None, invalid_cells: pd.DataFrame | None = None,
                     missing_code_counts: dict | None = None, allow_repeats: bool = False) -> ValidationReport:
    """`allow_repeats`: an entry may occur more than once in a block (checks of an augmented design)."""
    traits = traits or []
    flags: list[Flag] = []
    cols = []
    for c in df.columns:
        s = df[c]
        cols.append({
            "column": c,
            "type": "numeric" if pd.api.types.is_numeric_dtype(s) else "text",
            "role": ("genotype/entry" if c == genotype else "block" if c == block
                     else "trait" if c in traits else ""),
            "n_missing": int(s.isna().sum()),
            "missing_codes_converted": int((missing_code_counts or {}).get(c, 0)),
            "n_unique": int(s.nunique(dropna=True)),
        })
    colsum = pd.DataFrame(cols)

    dup_mask = df.duplicated(keep=False)
    dup_rows = df.loc[dup_mask].assign(row=lambda d: d.index + 2)
    if dup_mask.any():
        flags.append(Flag("DUPLICATE_ROWS", Severity.WARNING,
                          f"{int(df.duplicated().sum())} row(s) exactly duplicate another row."))

    dup_cells = pd.DataFrame()
    if genotype and block:
        for c in (genotype, block):
            if df[c].isna().any():
                flags.append(Flag("MISSING_DESIGN_FACTOR", Severity.BLOCKING,
                                  f"Column '{c}' has {int(df[c].isna().sum())} missing value(s); "
                                  "every plot needs its genotype and block."))
        cnt = df.groupby([genotype, block], dropna=True).size().rename("count").reset_index()
        dup_cells = cnt[cnt["count"] > 1]
        if len(dup_cells):
            flags.append(Flag("REPEATED_DESIGN_CELLS", Severity.INFO,
                              f"{len(dup_cells)} entry x block combination(s) occur more than once. This is "
                              "correct for checks repeated within a block; otherwise look for a double entry.")
                         if allow_repeats else
                         Flag("DUPLICATE_DESIGN_CELLS", Severity.BLOCKING,
                              f"{len(dup_cells)} genotype x block combination(s) occur more than once."))

    inv = invalid_cells if invalid_cells is not None else pd.DataFrame(columns=["row", "column", "value"])
    inv_traits = inv[inv["column"].isin(traits)] if len(inv) else inv
    if len(inv_traits):
        flags.append(Flag("INVALID_OBSERVATIONS", Severity.BLOCKING,
                          f"{len(inv_traits)} non-numeric entr(y/ies) in trait columns. Correct "
                          "them in the source file, or explicitly convert them to missing."))
    for t in traits:
        if t not in df.columns:
            continue
        s = df[t]
        if not pd.api.types.is_numeric_dtype(s):
            continue
        n_miss = int(s.isna().sum())
        if n_miss:
            flags.append(Flag("MISSING_VALUES", Severity.INFO,
                              f"{n_miss} missing value(s).", t))
        if s.dropna().nunique() <= 1:
            flags.append(Flag("CONSTANT_TRAIT", Severity.BLOCKING, "Trait has no variation.", t))

    out_rows = []
    for t in traits:
        if t in df.columns and pd.api.types.is_numeric_dtype(df[t]):
            z = robust_z(df[t].dropna())
            for idx in z.index[z.abs() > ROBUST_Z_LIMIT]:
                out_rows.append({"row": int(idx) + 2, "trait": t, "value": df.at[idx, t],
                                 "robust_z": float(z[idx]),
                                 **({genotype: df.at[idx, genotype]} if genotype else {}),
                                 **({block: df.at[idx, block]} if block else {})})
    outliers = pd.DataFrame(out_rows)
    if len(outliers):
        flags.append(Flag("POSSIBLE_OUTLIERS", Severity.INFO,
                          f"{len(outliers)} value(s) with |robust z| > {ROBUST_Z_LIMIT}. Check "
                          "them against field records; they are not removed."))
    return ValidationReport(len(df), df.shape[1], colsum, tuple(flags), dup_rows, dup_cells,
                            inv, outliers)
