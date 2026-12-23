r"""Augmented Randomized Complete Block Design (Federer 1956, 1961).

Standard layout
---------------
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

Flexible layouts
----------------
Nothing above depends on what the entries are (germplasm accessions, breeding
lines, mutants, hybrids, clones). The least-squares analysis also covers:
* any number of test entries per block, equal or not;
* any number of checks from one upwards. The error df is always
      df_E = N - (c + t) - b + (number of connected groups of blocks),
  which is (b-1)(c-1) in the standard layout. One check grown once per block
  leaves df_E = 0: it must be repeated within blocks, or blocks dropped;
* checks repeated within a block, missing from a block, or different checks in
  different blocks, provided shared checks link the blocks;
* blocks without checks: their tests stay in the analysis of variance, but their
  adjusted means are not estimable and are reported as missing;
* no blocks at all (`block=None`, an augmented CRD): error is the variation
  between plots of the same check, and nothing is adjusted.
Computation is by absorption (statistical_analysis/absorption.py), which gives the
dense least-squares results exactly and handles thousands of entries.

References: Federer (1956, 1961); Federer & Raghavarao (1975);
Henderson (1953); Searle (1971) ch. 7.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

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
from breederlab.statistical_analysis.absorption import EntryBlockModel, entry_block_model
from breederlab.statistical_analysis.diagnostics import tukey_nonadditivity_absorbed
from breederlab.statistical_analysis.linear import SequentialDecomposition, indicator_matrix

MODEL = "y_ij = mu + tau_i + beta_j + e_ij  (tau partitioned: checks, tests, tests vs checks)"
ASSUMPTIONS = (
    "Standard layout: every check appears in every block and each test entry appears once. "
    "Other layouts are analysed by least squares and flagged.",
    "Error is estimated from replicated entries only (normally the checks: Block x Check), "
    "with df = (b-1)(c-1) in the standard layout.",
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


MODEL_NO_BLOCKS = "y_ij = mu + tau_i + e_ij  (tau partitioned: checks, tests, tests vs checks; no blocks)"


class AugmentedRCBDSpec(BaseModel):
    entry: str
    block: str | None  # None: no blocks (augmented CRD)
    traits: list[str] = Field(min_length=1)
    checks: list[str] | None = None  # explicit check labels, or …
    entry_type: str | None = None  # … a column whose value(s) `check_value` mark checks
    check_value: str | list[str] = "check"
    alpha: float = Field(0.05, gt=0, lt=1)

    @model_validator(mode="after")
    def _one_check_source(self):
        if (self.checks is None) == (self.entry_type is None):
            raise ValueError("Give exactly one of `checks` (list) or `entry_type` (column).")
        if len(set(self.traits)) != len(self.traits):
            raise ValueError("trait names must be unique")
        return self

    @property
    def check_values(self) -> set[str]:
        v = [self.check_value] if isinstance(self.check_value, str) else self.check_value
        return {str(x).strip() for x in v}


def detect_checks(entries: pd.Series) -> list[str]:
    """Entries grown on more than one plot, sorted. In an augmented design these are the checks."""
    cnt = entries.dropna().astype(str).value_counts()
    return sorted(cnt.index[cnt > 1])


def _is_check(df: pd.DataFrame, spec: AugmentedRCBDSpec) -> pd.Series:
    if spec.checks is not None:
        absent = set(map(str, spec.checks)) - set(df[spec.entry].astype(str))
        if absent:
            raise DesignError(f"Check(s) not found in entry column: {sorted(absent)}")
        return df[spec.entry].astype(str).isin(set(map(str, spec.checks)))
    # a blank type means "not marked as a check"
    is_chk = df[spec.entry_type].map(lambda v: False if pd.isna(v) else str(v).strip() in spec.check_values).astype(bool)
    incons = is_chk.groupby(df[spec.entry]).nunique()
    if (incons > 1).any():
        raise DesignError(
            f"Entries labelled both check and test: {incons[incons > 1].index.tolist()[:5]}"
        )
    return is_chk


def _codes(d: pd.DataFrame, spec: AugmentedRCBDSpec, is_chk: np.ndarray):
    """Entry codes with checks first, then tests; block codes (one block if there are none)."""
    chk = sorted(d.loc[is_chk, spec.entry].unique(), key=str)
    tst = sorted(d.loc[~is_chk, spec.entry].unique(), key=str)
    lookup = {e: i for i, e in enumerate(chk + tst)}
    ec = d[spec.entry].map(lookup).to_numpy(int)
    if spec.block is None:
        return chk, tst, ec, np.zeros(len(d), int), ["(none)"]
    bc, blev = base.encode(d[spec.block])
    return chk, tst, ec, bc, blev


def _error_df_problem(model: EntryBlockModel, c: int, b: int) -> str | None:
    """Why the layout has no error estimate, and what the user can do about it."""
    if model.residual_df >= 1:
        return None
    if (model.r[:c] <= 1).all():
        hint = "Each check is grown only once, so nothing estimates the error."
    elif c == 1 and b > 1:
        hint = ("With a single check grown once per block, block differences and error cannot be separated. "
                "Either analyse without blocks (choose no block column; block differences then go into the "
                "error), or use two or more checks, or repeat the check within blocks.")
    else:
        hint = ("More check plots are needed: at least two checks in at least two blocks, or checks repeated "
                "within blocks.")
    return f"No error degrees of freedom ({c} check(s), {b} block(s)). {hint}"


def layout_summary(df: pd.DataFrame, spec: AugmentedRCBDSpec) -> dict:
    """Counts and the exact error df of any augmented layout (before looking at a trait)."""
    is_chk = _is_check(df, spec).to_numpy()
    chk, tst, ec, bc, blev = _codes(df, spec, is_chk)
    per_block = np.bincount(bc[~is_chk], minlength=len(blev))
    model = EntryBlockModel(ec, len(chk) + len(tst), bc, len(blev))
    return {"checks": [str(x) for x in chk], "n_checks": len(chk), "n_tests": len(tst),
            "n_blocks": 0 if spec.block is None else len(blev), "n_plots": len(df),
            "tests_per_block": (int(per_block.min()), int(per_block.max())),
            "error_df": model.residual_df,
            "problem": _error_df_problem(model, len(chk), len(blev)) if chk else "No checks found."}


def _similar_labels(entries: pd.Series) -> list[list[str]]:
    """Groups of labels that differ only in case, spaces or punctuation."""
    labs = pd.Series(sorted(entries.astype(str).unique()))
    key = labs.str.casefold().str.replace(r"[\s_\-./]+", "", regex=True)
    return [g.tolist() for _, g in labs.groupby(key) if len(g) > 1]


def _first(items, n=5) -> str:
    items = [str(x) for x in items]
    return ", ".join(items[:n]) + (f" and {len(items) - n} more" if len(items) > n else "")


def _validate_layout(df: pd.DataFrame, spec: AugmentedRCBDSpec, is_chk: pd.Series) -> list[Flag]:
    flags: list[Flag] = []
    checks, tests, ec, bc, blocks = _codes(df, spec, is_chk.to_numpy())
    c, t, b = len(checks), len(tests), len(blocks)
    if c < 1:
        raise DesignError("No checks found. An augmented design needs at least one check that is grown on "
                          "several plots: the error is estimated from the checks.")
    if t < 1:
        raise DesignError("No test entries found.")
    model = EntryBlockModel(ec, c + t, bc, b)
    problem = _error_df_problem(model, c, b)
    if problem:
        raise DesignError(problem)
    similar = _similar_labels(df[spec.entry])
    if similar:
        flags.append(Flag("SIMILAR_ENTRY_NAMES", Severity.WARNING,
                          f"{len(similar)} group(s) of entry names differ only in capitals, spaces or "
                          f"punctuation (e.g. {' / '.join(similar[0])}). They are treated as different "
                          "entries. If they are the same, correct the file."))
    if spec.block is None:
        flags.append(Flag("NO_BLOCK_ADJUSTMENT", Severity.INFO,
                          "Analysed without blocks (augmented CRD): entry values are not adjusted, and field "
                          "variation between check plots is part of the error."))
    else:
        tab = pd.crosstab(ec[is_chk.to_numpy()], bc[is_chk.to_numpy()]).reindex(
            index=range(c), columns=range(b), fill_value=0).to_numpy()
        no_chk = [blocks[j] for j in np.flatnonzero(tab.sum(axis=0) == 0)]
        miss = [(checks[i], blocks[j]) for i, j in np.argwhere(tab == 0) if blocks[j] not in no_chk]
        if miss:
            flags.append(Flag("CHECK_MISSING_IN_BLOCK", Severity.WARNING,
                              f"{len(miss)} check x block cell(s) empty (first: {miss[:5]}). "
                              "The standard Federer formulas no longer apply. The least-squares "
                              "analysis is used, and SE(d) values are pair-specific."))
        if (tab > 1).any():
            flags.append(Flag("CHECK_REPEATED_IN_BLOCK", Severity.INFO,
                              "Some checks occur more than once in a block. This is valid: the error pools "
                              "variation within blocks with the block x check variation."))
        comp = model.components()
        with_chk = {comp[j] for j in range(b) if tab[:, j].sum()}
        if no_chk:
            linked = [x for j, x in enumerate(blocks) if tab[:, j].sum() == 0 and comp[j] in with_chk]
            lost = [x for x in no_chk if x not in linked]
            msg = f"Block(s) without checks: {_first(no_chk)}."
            if lost:
                msg += (f" In {_first(lost)} the block effect cannot be estimated, so adjusted means of "
                        "those tests are reported as missing (raw values are shown).")
            if linked:
                msg += f" {_first(linked)}: adjusted through entries shared with other blocks."
            flags.append(Flag("BLOCK_WITHOUT_CHECKS", Severity.WARNING, msg))
        if len(with_chk) > 1:
            flags.append(Flag("NOT_CONNECTED", Severity.BLOCKING,
                              f"The blocks form {len(with_chk)} separate groups with no check in common, so "
                              "entries cannot be compared across groups. Analyse each group on its own, or "
                              "check the names of the common checks."))
        sizes = np.bincount(bc[~is_chk.to_numpy()], minlength=b)
        if sizes.max() - sizes.min() > 1:
            flags.append(Flag("UNEVEN_TESTS_PER_BLOCK", Severity.INFO,
                              f"Tests per block range from {sizes.min()} to {sizes.max()}."))
    rep = int((model.r[c:] > 1).sum())
    if rep:
        flags.append(Flag("REPLICATED_TEST", Severity.WARNING,
                          f"{rep} test entr(y/ies) occur more than once. The "
                          "analysis remains valid by least squares, but the layout is not "
                          "the standard augmented design. If they are checks, mark them as checks."))
    return flags


def _contrasts(codes: np.ndarray, mask: np.ndarray, n_levels: int) -> np.ndarray:
    """Columns spanning contrasts among `n_levels` levels, nonzero only on rows in `mask`."""
    Z = indicator_matrix(codes[mask], n_levels)
    full = np.zeros((mask.size, max(n_levels - 1, 0)))
    if n_levels > 1:
        full[mask] = Z[:, :-1] - Z[:, [-1]]
    return full


@dataclass
class AugmentedPartition:
    """Sums of squares (or cross-products) of the test entries, by absorption.

    SS(Test | terms before) = ||(M_before - M_full) y||^2, a difference of nested residual
    vectors, so nothing is lost to cancellation. For Z the test incidence matrix, which lies
    in the full model space, tr(Z'(P_full - P_before)Z) = tr(Z'Z) - ||Q_before' Z||^2.
    """

    model: EntryBlockModel
    before: SequentialDecomposition  # Block, Check, TvC
    ignoring: SequentialDecomposition  # TvC, Check
    is_chk: np.ndarray
    c: int

    @classmethod
    def build(cls, ec, bc, is_chk, c, t, b):
        Ccon = _contrasts(ec, is_chk, c)
        TvC = (~is_chk).astype(float)[:, None]
        B = indicator_matrix(bc, b)
        return cls(entry_block_model(ec, c + t, bc, b),
                   SequentialDecomposition.build([("Block", B), ("Check", Ccon), ("TvC", TvC)]),
                   SequentialDecomposition.build([("TvC", TvC), ("Check", Ccon)]), is_chk, c)

    @staticmethod
    def _resid(dec, Y):
        Q = np.hstack([np.ones((dec.n, 1)) / np.sqrt(dec.n)] + dec.bases)
        for _ in range(2):
            Y = Y - Q @ (Q.T @ Y)
        return Y

    def test_adjusted(self, Y):
        return self._resid(self.before, Y) - self.model.residuals(Y)

    def test_ignoring_blocks(self, Y):
        return self._resid(self.ignoring, Y) - self.model.sweep_entries(Y)

    @property
    def df_adjusted(self) -> int:
        return self.model.rank - self.before.model_rank

    @property
    def df_ignoring(self) -> int:
        return self.model.v - self.ignoring.model_rank

    def k(self, adjusted: bool = True) -> float:
        dec, df = (self.before, self.df_adjusted) if adjusted else (self.ignoring, self.df_ignoring)
        if df < 1:
            return float("nan")
        tst = ~self.is_chk
        codes, nt = self.model.entry[tst] - self.c, self.model.v - self.c
        Q = np.hstack([np.ones((dec.n, 1)) / np.sqrt(dec.n)] + dec.bases)[tst]
        inside = sum(float(np.sum(np.bincount(codes, q, minlength=nt) ** 2)) for q in Q.T)
        return (float(tst.sum()) - inside) / df


@lru_cache(maxsize=2)
def _partition(ec: bytes, bc: bytes, is_chk: bytes, c: int, t: int, b: int) -> AugmentedPartition:
    """Traits recorded on the same plots share one partition."""
    return AugmentedPartition.build(np.frombuffer(ec, np.int64), np.frombuffer(bc, np.int64),
                                    np.frombuffer(is_chk, bool), c, t, b)


def _sed_table(r, A, sigma2, est, is_check, blk, has_blocks, err_df, alpha) -> pd.DataFrame:
    """SE(d) by comparison type over all pairs of estimable means. Unreplicated tests of one block
    have identical variances and covariances, so each block's tests form one group with a count."""
    idx = np.flatnonzero(est)
    unrep = idx[~is_check[idx] & (r[idx] == 1)]
    single = np.setdiff1d(idx, unrep)
    ub, first, cnt = np.unique(blk[unrep], return_index=True, return_counts=True)
    g = np.concatenate([single, unrep[first]]).astype(int)
    m = np.concatenate([np.ones(len(single)), cnt])
    kind = np.array(["check" if is_check[i] else "rep" for i in single] + ["test"] * len(ub), dtype=object)
    Ag = A[g]
    d2 = np.maximum(np.sum(Ag ** 2, 1)[:, None] + np.sum(Ag ** 2, 1)[None, :] - 2 * Ag @ Ag.T, 0)
    S = np.sqrt(sigma2 * (1 / r[g][:, None] + 1 / r[g][None, :] + d2))
    pairs = np.outer(m, m)
    np.fill_diagonal(pairs, m * (m - 1) / 2)
    np.fill_diagonal(S, np.sqrt(2 * sigma2 / r[g]))
    up = np.triu(np.ones_like(S, dtype=bool))
    diag = np.eye(len(g), dtype=bool)
    chk, tst, rep = kind == "check", kind == "test", kind == "rep"
    either = lambda a, b_: (a[:, None] & b_[None, :]) | (b_[:, None] & a[None, :])  # noqa: E731
    tt = either(tst, tst)
    masks = {"two checks": either(chk, chk)}
    if has_blocks:
        masks |= {"two tests, same block": tt & diag, "two tests, different blocks": tt & ~diag}
    else:
        masks["two tests"] = tt
    masks["test vs check"] = either(tst, chk)
    if rep.any():
        masks["pairs involving replicated tests"] = rep[:, None] | rep[None, :]
    nan, rows = float("nan"), []
    for name, mask in masks.items():
        sel = mask & up & (pairs > 0)
        n = float(pairs[sel].sum())
        ok = n > 0 and sigma2 > 0
        mean = float((S[sel] * pairs[sel]).sum() / n) if ok else nan
        rows.append({"comparison": name, "se_d": mean, "se_d_min": float(S[sel].min()) if ok else nan,
                     "se_d_max": float(S[sel].max()) if ok else nan, "n_pairs": int(round(n)),
                     "cd": base.critical_difference(mean, err_df, alpha), "alpha": alpha})
    return pd.DataFrame(rows)


def _analyse_trait(df: pd.DataFrame, spec: AugmentedRCBDSpec, trait: str,
                   check_labels: set) -> TraitResult:
    d, flags = base.drop_missing_trait(df, trait)
    is_chk = d[spec.entry].isin(check_labels).to_numpy()
    y = d[trait].to_numpy(float)
    n = len(y)
    has_blocks = spec.block is not None
    chk_lev, tst_lev, ec, bc, blev = _codes(d, spec, is_chk)
    elev = chk_lev + tst_lev  # checks first, then tests
    c, t, b, v = len(chk_lev), len(tst_lev), len(blev), len(elev)
    if c < 1 or t < 1:
        raise EstimationError(f"[{trait}] After removing missing values: {c} checks, {t} tests.")

    part = _partition(ec.astype(np.int64).tobytes(), bc.astype(np.int64).tobytes(), is_chk.tobytes(), c, t, b)
    model, d1, d2 = part.model, part.before, part.ignoring
    err_df = model.residual_df
    if err_df <= 0:
        raise EstimationError(f"[{trait}] No error degrees of freedom remain (check-based error).")
    std_df = (b - 1) * (c - 1)
    if has_blocks and err_df != std_df:
        flags.append(Flag("NONSTANDARD_ERROR_DF", Severity.INFO,
                          f"Error df = {err_df}. The standard layout would give (b-1)(c-1) = {std_df}.",
                          trait))

    # blocks linked to each other through shared entries; means refer to the group holding the checks
    comp = model.components()
    chk_comps, counts = np.unique(comp[bc[is_chk]], return_counts=True)
    main = comp == chk_comps[np.argmax(counts)]
    if len(chk_comps) > 1:
        flags.append(Flag("NOT_CONNECTED", Severity.BLOCKING,
                          "Not all treatment effects are estimable after adjusting for blocks: "
                          f"{len(chk_comps)} groups of blocks share no check. Adjusted means are given only "
                          "for the group with the most check plots.", trait))
    flags += base.low_df_flag(err_df, trait)

    # sums of squares at rounding-noise level are exactly zero (audit D1)
    floor = base.rounding_floor(y)
    clean = lambda x: np.where(np.asarray(x, float) <= floor, 0.0, x)  # noqa: E731
    resid = model.residuals(y)
    ss_e, ss_tot = float(resid @ resid), float(np.sum((y - y.mean()) ** 2))
    degenerate = base.degenerate_variation_flags(ss_e, ss_tot, floor, trait)
    flags += degenerate
    ss_e, ss_tot = float(clean(ss_e)), float(clean(ss_tot))
    ms_e = ss_e / err_df
    s_blk, s_chk, s_tvc = clean(d1.ss(y))
    s_tst = float(clean(np.sum(part.test_adjusted(y) ** 2)))
    df_blk, df_chk, df_tvc = d1.dfs
    df_tst = part.df_adjusted
    u_tvc, u_chk = clean(d2.ss(y))
    u_tst = float(clean(np.sum(part.test_ignoring_blocks(y) ** 2)))
    u_blk = float(clean(np.sum(model.block_component(y) ** 2)))
    f = lambda name, dfx, ss: base.f_row(name, dfx, float(ss), ms_e, err_df)  # noqa: E731
    keep = lambda rows: tuple(r for r in rows if r is not None)  # noqa: E731
    tail = (AnovaRow("Error", err_df, ss_e, ms_e), AnovaRow("Total", n - 1, ss_tot))
    chk_row = lambda dfx, ss: f("  Check", dfx, ss) if c > 1 else None  # noqa: E731  (one check: no such row)

    test_adj_name = "    Test (elim. blocks, checks, test vs check)" if has_blocks else "    Test"
    table1 = AnovaTable(
        "ANOVA I: treatments adjusted for blocks" if has_blocks else "ANOVA (no blocks)",
        keep((
            f("Block (ignoring treatments)", df_blk, s_blk) if has_blocks else None,
            f("Treatment (eliminating blocks)" if has_blocks else "Treatment",
              df_chk + df_tvc + df_tst, s_chk + s_tvc + s_tst),
            chk_row(df_chk, s_chk),
            f("  Test and Test vs Check", df_tvc + df_tst, s_tvc + s_tst),
            f("    Test vs Check (elim. blocks, checks)" if has_blocks else "    Test vs Check", df_tvc, s_tvc),
            f(test_adj_name, df_tst, s_tst),
        )) + tail,
        "sequential: " + ("Block, " if has_blocks else "") + "Check, Test vs Check, Test",
        "Indented rows partition the row above them.",
    )
    tables = [table1]
    if has_blocks:
        # Test vs Check first: then Check and Test are the classical within-group SS, and the three
        # parts are orthogonal even when check plots are missing (unequal check counts).
        tables.append(AnovaTable(
            "ANOVA II: blocks adjusted for treatments",
            keep((
                f("Treatment (ignoring blocks)", v - 1, u_tvc + u_chk + u_tst),
                chk_row(d2.dfs[1], u_chk),
                f("  Test", part.df_ignoring, u_tst),
                f("  Test vs Check", d2.dfs[0], u_tvc),
                f("Block (eliminating treatments)", model.block_rank, u_blk),
            )) + tail,
            "sequential: Test vs Check, Check, Test, Block",
            "Indented rows partition the row above them. Without blocks, these "
            "partitions are orthogonal.",
        ))

    # ---- variance components of tests (tests random)
    vcs = []
    basis = "plot (single observation) - test entries"
    if df_tst >= 1:
        ms_t, k_adj = s_tst / df_tst, part.k()
        s2g = (ms_t - ms_e) / k_adj
        if has_blocks:
            vcs.append(VarianceComponents(
                s2g, ms_e, s2g + ms_e, basis, k_adj, test_adj_name,
                "Henderson Method III, tests adjusted for blocks, exact EMS coefficient (default)"))
            vcs.append(VarianceComponents(
                ms_t - ms_e, ms_e, ms_t - ms_e + ms_e, basis, 1.0, test_adj_name,
                "Conventional: tests adjusted for blocks, EMS coefficient assumed = 1 "
                f"(exact k = {k_adj:.4f}; biased downward by about that factor)"))
            ms_raw = u_tst / part.df_ignoring
            k_raw = part.k(adjusted=False)
            raw = (ms_raw - ms_e) / k_raw
            vcs.append(VarianceComponents(
                raw, ms_e, raw + ms_e, basis, k_raw, "  Test",
                "Unadjusted convention (tests ignoring blocks). Biased upward when block effects exist."))
        else:
            vcs.append(VarianceComponents(
                s2g, ms_e, s2g + ms_e, basis, k_adj, test_adj_name,
                "Method of moments, no blocks: (MS_Test - MS_E) / k (default)"))
        flags += base.variance_component_flags(vcs, trait, degenerate)
    else:
        flags.append(Flag("SINGLE_TEST", Severity.INFO,
                          "Test variance cannot be estimated: there are not two test entries that can be "
                          "compared.", trait))

    # ---- adjusted (LS) means over the connected blocks
    est, A, estimable = model.ls_means(y, main / main.sum())
    n_lost = int((~estimable).sum())
    if n_lost and len(chk_comps) == 1:
        flags.append(Flag("MEANS_NOT_ESTIMABLE", Severity.WARNING,
                          f"{n_lost} entr(y/ies) have no adjusted mean, because their block has no usable check "
                          f"plot for this trait: {_first(np.array(elev, dtype=object)[~estimable])}.", trait))
    se = np.sqrt(ms_e * (1 / model.r + np.sum(A ** 2, axis=1))) if ms_e > 0 else np.full(v, np.nan)
    first_plot = np.full(v, -1)
    first_plot[ec[::-1]] = np.arange(n)[::-1]
    first_blk = bc[first_plot]
    means = pd.DataFrame({"entry": elev, "type": ["check"] * c + ["test"] * t})
    if has_blocks:
        n_blk = (model.W > 0).sum(axis=1)
        means["block"] = ["all" if i < c and n_blk[i] == b else blev[first_blk[i]] if n_blk[i] == 1
                          else "several" for i in range(v)]
    means["n"] = model.r.astype(int)
    means["raw_mean"] = model.entry_means(y)
    means["adjusted_mean"] = np.where(estimable, est, np.nan)
    means["se_mean"] = np.where(estimable, se, np.nan)

    se_tab = _sed_table(model.r, A, ms_e, estimable, np.arange(v) < c, first_blk, has_blocks, err_df, spec.alpha)
    spread = (se_tab["se_d_max"] - se_tab["se_d_min"]).abs().dropna()
    if len(spread) and spread.max() > 1e-9 * max(1.0, ms_e):
        flags.append(Flag("UNEQUAL_SED", Severity.INFO,
                          "SE(d) varies within a comparison type (irregular layout). The table "
                          "reports the mean, min and max.", trait))

    gm = float(y.mean())
    cv = 100 * np.sqrt(ms_e) / gm if gm > 0 else float("nan")
    if not gm > 0:
        flags.append(Flag("CV_UNDEFINED", Severity.INFO, "CV% undefined (grand mean <= 0).", trait))
    fitted = y - resid
    labels = {"entry": d[spec.entry].to_numpy()}
    if has_blocks:
        labels["block"] = d[spec.block].to_numpy()
    labels["type"] = np.where(is_chk, "check", "test")
    extra = {"tukey_nonadditivity": None if degenerate else tukey_nonadditivity_absorbed(model, y, fitted),
             "residuals": base.residual_table(fitted, resid, model.leverage(), d.index, ms_e, labels),
             "n_checks": c, "n_tests": t, "n_blocks": b if has_blocks else 0,
             "check_mean": float(y[is_chk].mean())}
    if has_blocks:  # sum to zero over the connected blocks
        g = model.block_solution(y)
        extra["block_effects"] = pd.DataFrame({"block": blev, "effect": np.where(main, g - g[main].mean(), np.nan)})
    return TraitResult(
        trait=trait, n_obs=n, grand_mean=gm, anova=tuple(tables), means=means,
        standard_errors=se_tab, variance_components=tuple(vcs), cv_percent=float(cv),
        error_df=err_df, error_ms=float(ms_e), flags=tuple(flags), extra=extra)


def analyse_augmented_rcbd(data: pd.DataFrame, spec: AugmentedRCBDSpec) -> DesignResult:
    """Analyse one or more traits from an augmented design. `data` is not modified."""
    cols = [c for c in (spec.entry, spec.block, spec.entry_type) if c] + list(spec.traits)
    base.require_distinct({"entry": spec.entry, "block": spec.block, "entry_type": spec.entry_type},
                          spec.traits)
    base.require_columns(data, cols)
    base.check_numeric(data, spec.traits)
    base.factor_missing(data, [c for c in (spec.entry, spec.block) if c])
    df = data[cols].copy()
    is_chk = _is_check(df, spec)
    flags = _validate_layout(df, spec, is_chk)
    check_labels = set(df.loc[is_chk, spec.entry])
    traits = {t: _analyse_trait(df, spec, t, check_labels) for t in spec.traits}
    no_blocks = spec.block is None
    return DesignResult(
        design="Augmented CRD (no blocks)" if no_blocks else "Augmented RCBD",
        model=MODEL_NO_BLOCKS if no_blocks else MODEL,
        effects={k: x for k, x in EFFECTS.items() if not (no_blocks and k == "Block")}, assumptions=ASSUMPTIONS,
        traits=traits, flags=tuple(flags),
        provenance=Provenance(dataframe_hash(data), spec.model_dump()),
    )
