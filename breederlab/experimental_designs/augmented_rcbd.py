r"""Augmented Randomized Complete Block Design (Federer 1956, 1961).

Layout
------
b blocks; c check (standard) entries, each appearing once in EVERY block;
t test entries, each appearing ONCE in the whole trial (unreplicated).
Only the checks are replicated, so the experimental error is estimated
from the checks alone.

Model
-----
    y_ij = mu + tau_i + beta_j + e_ij,   e_ij ~ iid N(0, sigma2_e)

tau_i is the effect of entry i (check or test), beta_j of block j.
The treatment space is partitioned into
    checks           (c - 1 df)
    tests            (t - 1 df)
    tests vs checks  (1 df)

* Blocks: FIXED.
* Checks: FIXED (always - they are chosen, not sampled).
* Tests: FIXED for adjusted means / comparisons; RANDOM,
  tau_test ~ iid N(0, sigma2_g), for genetic variance components.

Error degrees of freedom (standard layout)
    df_E = N - b - (c + t) + 1 = (b - 1)(c - 1)
Equivalently the error is the Block x Check interaction. Tests
contribute no error df because they are unreplicated.

Two ANOVA tables (both by least squares, sequential sums of squares)
    I.  Treatment-adjusted table: Block (ignoring treatments), Treatment
        (eliminating blocks), split into Check, Test vs Check, and Test,
        where Test is adjusted for blocks, checks and the test-vs-check
        contrast.
    II. Block-adjusted table: Treatment (ignoring blocks), split into Check,
        Test and Test vs Check, all ignoring blocks; then Block (eliminating
        treatments).
All F-tests use the check-based error MS_E on df_E.

Adjusted means (LS means). With complete checks, the block effect estimated
from the checks is
    r_j = (mean of checks in block j) - (mean of all check plots),
and the adjusted value of a test in block j is y_tj - r_j. Check means
are unchanged (checks are balanced over blocks). The engine computes these
as least-squares means. The closed form above is used in the tests as an
independent check.

Standard errors of differences (complete standard layout; Federer 1956)
    two checks                  sqrt(2 MS_E / b)
    two tests, same block       sqrt(2 MS_E)
    two tests, different blocks sqrt(2 MS_E (1 + 1/c))
    test vs check               sqrt(MS_E (1 + 1/b + 1/c - 1/(b c)))
The engine computes them from the least-squares covariance of the LS
means. These also hold, pair by pair, when the layout is irregular.

Genetic variance components of TEST entries (tests random)
    default ("adjusted, exact k"): MS_T = MS for Test eliminating blocks,
        checks and test-vs-check, and E(MS_T) = sigma2_e + k sigma2_g, with k
        computed exactly by Henderson Method III:
        sigma2_g = (MS_T - MS_E) / k,  sigma2_p = sigma2_g + sigma2_e.
        k is < 1, NOT 1. Fitting blocks first absorbs part of the
        test-to-test variation into the block SS, because each block holds
        only some of the tests. Example: b = 6, c = 3, t = 30 gives k = 0.892.
        Monte Carlo (tests/simulation) confirms this estimator is unbiased.
    conventional ("adjusted, k = 1"): sigma2_g = MS_T - MS_E. It is reported
        for comparison with hand or software calculations that assume k = 1.
        It underestimates sigma2_g by a factor of about k.
    alternative ("unadjusted"): MS for Test ignoring blocks (raw variance
        among test values). It is reported for comparison with software that
        uses it. Under fixed block effects its expectation includes a block
        term, so it overstates sigma2_p when block effects exist.

References: Federer (1956, 1961); Federer & Raghavarao (1975);
Henderson (1953); Searle (1971) ch. 7.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator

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

MODEL = "y_ij = mu + tau_i + beta_j + e_ij  (tau partitioned: checks, tests, tests vs checks)"
ASSUMPTIONS = (
    "Every check appears in every block; each test entry appears once.",
    "Error is estimated from the checks only (Block x Check), with "
    "df = (b-1)(c-1) in the standard layout.",
    "Additivity: block effects are the same for checks and tests (no block x "
    "entry interaction). This cannot be tested for tests.",
    "Errors are independent, normal, and have equal variance for checks and tests. "
    "Error variance among tests cannot be estimated separately.",
    "Test-entry variance components assume tests are a random sample of a "
    "reference population; single-environment estimates include genotype x "
    "environment variance.",
)
EFFECTS = {
    "Block": "fixed",
    "Check": "fixed",
    "Test": "fixed for adjusted means/comparisons; random for variance components",
}


class AugmentedRCBDSpec(BaseModel):
    entry: str
    block: str
    traits: list[str] = Field(min_length=1)
    checks: list[str] | None = None  # explicit check labels, or …
    entry_type: str | None = None  # … a column whose value `check_value` marks checks
    check_value: str = "check"
    alpha: float = Field(0.05, gt=0, lt=1)

    @model_validator(mode="after")
    def _one_check_source(self):
        if (self.checks is None) == (self.entry_type is None):
            raise ValueError("Give exactly one of `checks` (list) or `entry_type` (column).")
        if len(set(self.traits)) != len(self.traits):
            raise ValueError("trait names must be unique")
        return self


def _is_check(df: pd.DataFrame, spec: AugmentedRCBDSpec) -> pd.Series:
    if spec.checks is not None:
        absent = set(map(str, spec.checks)) - set(df[spec.entry].astype(str))
        if absent:
            raise DesignError(f"Check(s) not found in entry column: {sorted(absent)}")
        return df[spec.entry].astype(str).isin(set(map(str, spec.checks)))
    is_chk = df[spec.entry_type].astype(str) == spec.check_value
    incons = df.groupby(spec.entry)[spec.entry_type].nunique()
    if (incons > 1).any():
        raise DesignError(
            f"Entries labelled both check and test: {incons[incons > 1].index.tolist()[:5]}"
        )
    return is_chk


def _validate_layout(df: pd.DataFrame, spec: AugmentedRCBDSpec, is_chk: pd.Series) -> list[Flag]:
    flags: list[Flag] = []
    checks = sorted(df.loc[is_chk, spec.entry].unique(), key=str)
    tests = sorted(df.loc[~is_chk, spec.entry].unique(), key=str)
    blocks = df[spec.block].unique()
    c, t, b = len(checks), len(tests), len(blocks)
    if b < 2:
        raise DesignError("At least two blocks are required.")
    if c < 2:
        raise DesignError(
            f"{c} check(s) found. At least two checks are required: error df = (b-1)(c-1)."
        )
    if t < 1:
        raise DesignError("No test entries found.")
    tab = pd.crosstab(df.loc[is_chk, spec.entry], df.loc[is_chk, spec.block])
    tab = tab.reindex(columns=blocks, fill_value=0)
    if (tab == 0).any().any():
        miss = [(ch, bl) for ch in tab.index for bl in tab.columns if tab.loc[ch, bl] == 0]
        flags.append(Flag("CHECK_MISSING_IN_BLOCK", Severity.WARNING,
                          f"{len(miss)} check x block cell(s) empty (first: {miss[:5]}). "
                          "The standard Federer formulas no longer apply. The least-squares "
                          "analysis is used, and SE(d) values are pair-specific."))
    if (tab > 1).any().any():
        flags.append(Flag("CHECK_REPEATED_IN_BLOCK", Severity.WARNING,
                          "Some checks occur more than once in a block. The analysis is still "
                          "least squares, but this is not the standard augmented layout."))
    no_chk_blocks = [bl for bl in blocks if bl not in set(df.loc[is_chk, spec.block])]
    if no_chk_blocks:
        flags.append(Flag("BLOCK_WITHOUT_CHECKS", Severity.BLOCKING,
                          f"Block(s) {no_chk_blocks} contain no checks: their block effects, and "
                          "the adjusted means of tests in them, cannot be estimated."))
    rep = df.loc[~is_chk, spec.entry].value_counts()
    if (rep > 1).any():
        flags.append(Flag("REPLICATED_TEST", Severity.WARNING,
                          f"{int((rep > 1).sum())} test entr(y/ies) occur more than once. The "
                          "analysis remains valid by least squares, but the layout is not "
                          "the standard augmented design."))
    sizes = df.loc[~is_chk].groupby(spec.block).size().reindex(blocks, fill_value=0)
    if sizes.max() - sizes.min() > 1:
        flags.append(Flag("UNEVEN_TESTS_PER_BLOCK", Severity.INFO,
                          f"Tests per block range from {sizes.min()} to {sizes.max()}."))
    return flags


def _contrasts(codes: np.ndarray, mask: np.ndarray, n_levels: int) -> np.ndarray:
    """Columns spanning contrasts among `n_levels` levels, nonzero only on rows in `mask`."""
    Z = indicator_matrix(codes[mask], n_levels)
    full = np.zeros((mask.size, max(n_levels - 1, 0)))
    if n_levels > 1:
        full[mask] = Z[:, :-1] - Z[:, [-1]]
    return full


def _analyse_trait(df: pd.DataFrame, spec: AugmentedRCBDSpec, trait: str,
                   check_labels: set) -> TraitResult:
    d, flags = base.drop_missing_trait(df, trait)
    is_chk = d[spec.entry].isin(check_labels).to_numpy()
    y = d[trait].to_numpy(float)
    n = len(y)
    bc, blev = base.encode(d[spec.block])
    chk_lev = sorted(d.loc[is_chk, spec.entry].unique(), key=str)
    tst_lev = sorted(d.loc[~is_chk, spec.entry].unique(), key=str)
    elev = chk_lev + tst_lev  # checks first, then tests
    emap = {e: i for i, e in enumerate(elev)}
    ec = d[spec.entry].map(emap).to_numpy(int)
    c, t, b, v = len(chk_lev), len(tst_lev), len(blev), len(elev)
    if c < 2 or t < 1:
        raise EstimationError(f"[{trait}] After removing missing values: {c} checks, {t} tests.")

    B = indicator_matrix(bc, b)
    T = indicator_matrix(ec, v)
    Ccon = _contrasts(ec, is_chk, c)  # check contrasts
    Tcon = _contrasts(ec - c, ~is_chk, t)  # test contrasts
    TvC = (~is_chk).astype(float)[:, None]  # tests-vs-checks indicator

    # Table I: Block, then [Check, Test vs Check, Test] all eliminating blocks
    d1 = SequentialDecomposition.build([("Block", B), ("Check", Ccon), ("TvC", TvC), ("Test", Tcon)])
    # Table II: treatments ignoring blocks, then Block
    # Test-vs-check first: then Check and Test are the classical within-group SS, and the
    # three parts are orthogonal even when check plots are missing (unequal check counts).
    d2 = SequentialDecomposition.build([("TvC", TvC), ("Check", Ccon), ("Test", Tcon), ("Block", B)])

    err_df = d1.residual_df
    if err_df <= 0:
        raise EstimationError(f"[{trait}] No error degrees of freedom remain (check-based error).")
    std_df = (b - 1) * (c - 1)
    if err_df != std_df:
        flags.append(Flag("NONSTANDARD_ERROR_DF", Severity.INFO,
                          f"Error df = {err_df}. The standard layout would give (b-1)(c-1) = {std_df}.",
                          trait))
    if sum(d1.dfs[1:]) != v - 1:
        flags.append(Flag("NOT_CONNECTED", Severity.BLOCKING,
                          "Not all treatment effects are estimable after adjusting for blocks.",
                          trait))
    flags += base.low_df_flag(err_df, trait)
    # sums of squares at rounding-noise level are exactly zero (audit D1)
    floor = base.rounding_floor(y)
    ss_e, ss_tot = d1.residual_ss(y), d1.total_ss(y)
    degenerate = base.degenerate_variation_flags(ss_e, ss_tot, floor, trait)
    flags += degenerate
    ss_e = 0.0 if ss_e <= floor else ss_e
    ss_tot = 0.0 if ss_tot <= floor else ss_tot
    ms_e = ss_e / err_df
    s1 = np.where(d1.ss(y) <= floor, 0.0, d1.ss(y))
    s2 = np.where(d2.ss(y) <= floor, 0.0, d2.ss(y))
    df1, df2 = d1.dfs, d2.dfs
    f = lambda name, dfx, ss: base.f_row(name, dfx, ss, ms_e, err_df)  # noqa: E731

    table1 = AnovaTable(
        "ANOVA I: treatments adjusted for blocks",
        (
            f("Block (ignoring treatments)", df1[0], s1[0]),
            f("Treatment (eliminating blocks)", sum(df1[1:]), s1[1:].sum()),
            f("  Check", df1[1], s1[1]),
            f("  Test and Test vs Check", df1[2] + df1[3], s1[2] + s1[3]),
            f("    Test vs Check (elim. blocks, checks)", df1[2], s1[2]),
            f("    Test (elim. blocks, checks, test vs check)", df1[3], s1[3]),
            AnovaRow("Error", err_df, ss_e, ms_e),
            AnovaRow("Total", n - 1, ss_tot),
        ),
        "sequential: Block, Check, Test vs Check, Test",
        "Indented rows partition the row above them.",
    )
    table2 = AnovaTable(
        "ANOVA II: blocks adjusted for treatments",
        (
            f("Treatment (ignoring blocks)", sum(df2[:3]), s2[:3].sum()),
            f("  Check", df2[1], s2[1]),
            f("  Test", df2[2], s2[2]),
            f("  Test vs Check", df2[0], s2[0]),
            f("Block (eliminating treatments)", df2[3], s2[3]),
            AnovaRow("Error", err_df, ss_e, ms_e),
            AnovaRow("Total", n - 1, ss_tot),
        ),
        "sequential: Test vs Check, Check, Test, Block",
        "Indented rows partition the row above them. Without blocks, these "
        "partitions are orthogonal.",
    )

    # ---- variance components of tests (tests random)
    Ztest = T[:, c:]
    vcs = []
    if t >= 2:
        ms_t_adj = s1[3] / df1[3] if df1[3] else float("nan")
        k_adj = d1.ems_coefficient("Test", Ztest)
        s2g = (ms_t_adj - ms_e) / k_adj
        vcs.append(VarianceComponents(
            s2g, ms_e, s2g + ms_e, "plot (single observation) - test entries", k_adj,
            table1.rows[5].source,
            "Henderson Method III, tests adjusted for blocks, exact EMS coefficient (default)"))
        s2g_k1 = ms_t_adj - ms_e
        vcs.append(VarianceComponents(
            s2g_k1, ms_e, s2g_k1 + ms_e, "plot (single observation) - test entries", 1.0,
            table1.rows[5].source,
            "Conventional: tests adjusted for blocks, EMS coefficient assumed = 1 "
            f"(exact k = {k_adj:.4f}; biased downward by about that factor)"))
        ms_t_raw = s2[2] / df2[2] if df2[2] else float("nan")
        k_raw = d2.ems_coefficient("Test", Ztest)
        s2g_raw = (ms_t_raw - ms_e) / k_raw
        vcs.append(VarianceComponents(
            s2g_raw, ms_e, s2g_raw + ms_e, "plot (single observation) - test entries", k_raw,
            table2.rows[2].source,
            "Unadjusted convention (tests ignoring blocks). Biased upward when block effects exist."))
        flags += base.variance_component_flags(vcs, trait, degenerate)
    else:
        flags.append(Flag("SINGLE_TEST", Severity.INFO,
                          "Only one test entry: test variance cannot be estimated.", trait))

    # ---- adjusted (LS) means
    X = np.hstack([np.ones((n, 1)), B, T])
    fit = LeastSquaresFit.fit(X, y)
    L = np.hstack([np.ones((v, 1)), np.full((v, b), 1.0 / b), np.eye(v)])
    est = fit.estimate(L).ravel()
    V = fit.variance(L, ms_e if ms_e > 0 else np.nan)
    estimable = fit.estimable(L)
    first_block = d.groupby(spec.entry)[spec.block].first().reindex(elev)
    raw = d.groupby(spec.entry)[trait].agg(["mean", "count"]).reindex(elev)
    means = pd.DataFrame({
        "entry": elev,
        "type": ["check"] * c + ["test"] * t,
        "block": [first_block[e] if e in tst_lev else "all" for e in elev],
        "n": raw["count"].to_numpy(),
        "raw_mean": raw["mean"].to_numpy(),
        "adjusted_mean": np.where(estimable, est, np.nan),
        "se_mean": np.where(estimable, np.sqrt(np.clip(np.diag(V), 0, None)), np.nan),
    })

    # block effects (sum-to-zero) from the same fit
    Lb = np.hstack([np.zeros((b, 1)), np.eye(b) - 1.0 / b, np.zeros((b, v))])
    block_eff = pd.DataFrame({"block": blev, "effect": fit.estimate(Lb).ravel()})

    # ---- comparison types, from LS covariance (vectorised; audit D4/D12)
    # Unreplicated tests are classified by their block. A test occurring more than once has no
    # single block, so every pair involving one is reported in its own class.
    n_rep = raw["count"].to_numpy()
    est_idx = np.flatnonzero(estimable)
    dV = np.diag(V)[est_idx]
    Vs = V[np.ix_(est_idx, est_idx)]
    S = np.sqrt(np.clip(dV[:, None] + dV[None, :] - 2 * Vs, 0, None))
    upper = np.triu(np.ones_like(S, dtype=bool), 1)
    is_check_e = est_idx < c
    is_rep_e = (~is_check_e) & (n_rep[est_idx] > 1)
    is_utest_e = (~is_check_e) & ~is_rep_e
    blk_e = np.array([str(first_block[elev[i]]) for i in est_idx], dtype=object)
    same_blk = blk_e[:, None] == blk_e[None, :]
    both = lambda a, b_: (a[:, None] & b_[None, :]) | (b_[:, None] & a[None, :])  # noqa: E731
    masks = {
        "two checks": both(is_check_e, is_check_e),
        "two tests, same block": both(is_utest_e, is_utest_e) & same_blk,
        "two tests, different blocks": both(is_utest_e, is_utest_e) & ~same_blk,
        "test vs check": both(is_utest_e, is_check_e),
    }
    if is_rep_e.any():
        masks["pairs involving replicated tests"] = is_rep_e[:, None] | is_rep_e[None, :]
    rows = []
    for name, mask in masks.items():
        vals = S[upper & mask] if ms_e > 0 else np.array([np.nan] * int((upper & mask).sum()))
        npairs = int((upper & mask).sum())
        mean = float(vals.mean()) if npairs else float("nan")
        rows.append({"comparison": name, "se_d": mean,
                     "se_d_min": float(vals.min()) if npairs else float("nan"),
                     "se_d_max": float(vals.max()) if npairs else float("nan"),
                     "n_pairs": npairs, "cd": base.critical_difference(mean, err_df, spec.alpha),
                     "alpha": spec.alpha})
    se_tab = pd.DataFrame(rows)
    spread = (se_tab["se_d_max"] - se_tab["se_d_min"]).abs().dropna()
    if len(spread) and spread.max() > 1e-9 * max(1.0, ms_e):
        flags.append(Flag("UNEQUAL_SED", Severity.INFO,
                          "SE(d) varies within a comparison type (irregular layout). The table "
                          "reports the mean, min and max.", trait))

    gm = float(y.mean())
    cv = 100 * np.sqrt(ms_e) / gm if gm > 0 else float("nan")
    if not gm > 0:
        flags.append(Flag("CV_UNDEFINED", Severity.INFO, "CV% undefined (grand mean <= 0).", trait))
    return TraitResult(
        trait=trait, n_obs=n, grand_mean=gm, anova=(table1, table2), means=means,
        standard_errors=se_tab, variance_components=tuple(vcs), cv_percent=float(cv),
        error_df=err_df, error_ms=float(ms_e), flags=tuple(flags),
        extra={"block_effects": block_eff,
               "tukey_nonadditivity": None if degenerate else
               tukey_nonadditivity(y, [("Block", B), ("Treatment", T)], fit.X @ fit.beta),
               "residuals": base.residual_frame(
                   fit, d.index, ms_e,
                   {"entry": d[spec.entry].to_numpy(), "block": d[spec.block].to_numpy(),
                    "type": np.where(is_chk, "check", "test")}), "n_checks": c, "n_tests": t, "n_blocks": b,
               "check_mean": float(y[is_chk].mean())},
    )


def analyse_augmented_rcbd(data: pd.DataFrame, spec: AugmentedRCBDSpec) -> DesignResult:
    """Analyse one or more traits from an augmented RCBD. `data` is not modified."""
    cols = [spec.entry, spec.block, *spec.traits] + ([spec.entry_type] if spec.entry_type else [])
    base.require_distinct({"entry": spec.entry, "block": spec.block, "entry_type": spec.entry_type},
                          spec.traits)
    base.require_columns(data, cols)
    base.check_numeric(data, spec.traits)
    base.factor_missing(data, [c for c in cols if c not in spec.traits])
    df = data[cols].copy()
    is_chk = _is_check(df, spec)
    flags = _validate_layout(df, spec, is_chk)
    check_labels = set(df.loc[is_chk, spec.entry])
    traits = {t: _analyse_trait(df, spec, t, check_labels) for t in spec.traits}
    return DesignResult(
        design="Augmented RCBD", model=MODEL, effects=EFFECTS, assumptions=ASSUMPTIONS,
        traits=traits, flags=tuple(flags),
        provenance=Provenance(dataframe_hash(data), spec.model_dump()),
    )
