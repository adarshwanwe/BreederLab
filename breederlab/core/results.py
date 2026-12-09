"""Immutable result containers shared by all designs."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from breederlab.core.flags import Flag
from breederlab.core.provenance import Provenance


@dataclass(frozen=True)
class AnovaRow:
    source: str
    df: int
    ss: float
    ms: float | None = None
    f: float | None = None
    p: float | None = None
    error_term: str | None = None  # name of the row used as F denominator


@dataclass(frozen=True)
class AnovaTable:
    title: str
    rows: tuple[AnovaRow, ...]
    ss_type: str  # e.g. "sequential (Type I), order: Block, Treatment"
    note: str = ""

    def row(self, source: str) -> AnovaRow:
        for r in self.rows:
            if r.source == source:
                return r
        raise KeyError(source)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "Source": r.source,
                    "df": r.df,
                    "SS": r.ss,
                    "MS": r.ms,
                    "F": r.f,
                    "p": r.p,
                    "Error term": r.error_term,
                }
                for r in self.rows
            ]
        )


@dataclass(frozen=True)
class VarianceComponents:
    """Variance components with the basis they are expressed on.

    sigma2_g   genotypic variance (genotype treated as RANDOM)
    sigma2_e   error (plot-level residual) variance
    sigma2_p   phenotypic variance on `basis`
    ems_coefficient  k in E(MS_G) = sigma2_e + k * sigma2_g
    """

    sigma2_g: float
    sigma2_e: float
    sigma2_p: float
    basis: str
    ems_coefficient: float
    ms_genotype_source: str
    method: str
    sigma2_g_truncated: float = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "sigma2_g_truncated", max(self.sigma2_g, 0.0))


@dataclass(frozen=True)
class TraitResult:
    """Everything computed for one trait under one design."""

    trait: str
    n_obs: int
    grand_mean: float
    anova: tuple[AnovaTable, ...]
    means: pd.DataFrame  # one row per genotype/treatment
    standard_errors: pd.DataFrame  # comparison type, SE(d), CD
    variance_components: tuple[VarianceComponents, ...]
    cv_percent: float
    error_df: int
    error_ms: float
    flags: tuple[Flag, ...]
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class DesignResult:
    design: str
    model: str
    effects: dict  # term -> "fixed" / "random" and in which analysis
    assumptions: tuple[str, ...]
    traits: dict  # trait -> TraitResult
    flags: tuple[Flag, ...]
    provenance: Provenance

    def __getitem__(self, trait: str) -> TraitResult:
        return self.traits[trait]

    def all_flags(self) -> list[Flag]:
        out = list(self.flags)
        for t in self.traits.values():
            out.extend(t.flags)
        return out


def safe_ratio(num: float, den: float) -> float:
    return float(num / den) if den > 0 else float("nan")


def nan_if_none(x):
    return np.nan if x is None else x
