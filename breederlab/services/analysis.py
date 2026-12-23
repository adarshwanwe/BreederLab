"""Service layer between the engine and any interface.

It dispatches to the design engines and assembles summary tables from
results the engine has already computed. It does no statistics of its own
beyond selecting and arranging values. The Streamlit app uses only this
module, `visualization` and `reporting`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from breederlab.core.results import DesignResult
from breederlab.experimental_designs.alpha_lattice import AlphaLatticeSpec, analyse_alpha_lattice
from breederlab.experimental_designs.augmented_rcbd import (
    AugmentedRCBDSpec,
    _is_check,
    analyse_augmented_rcbd,
    detect_checks,
    layout_summary,
)
from breederlab.experimental_designs.crd import CRDSpec, analyse_crd
from breederlab.experimental_designs.rcbd import RCBDSpec, analyse_rcbd
from breederlab.simulation.synthetic import simulate_augmented, simulate_crd, simulate_rcbd
from breederlab.statistical_analysis.diagnostics import residual_diagnostics


@dataclass(frozen=True)
class DesignInfo:
    key: str
    label: str
    spec_cls: type
    run: callable
    entity_col_field: str  # spec field naming the genotype/entry column
    effect_row: str  # ANOVA row used for the genotype/treatment F-test in summaries
    description: str


DESIGNS: dict[str, DesignInfo] = {
    "crd": DesignInfo(
        "crd", "Completely Randomized Design (CRD)", CRDSpec, analyse_crd, "genotype",
        "Genotype",
        "Genotypes are allotted to homogeneous units (pots, plates, a uniform plot) completely at "
        "random, with no blocks. Replication may be unequal. If your replications were field blocks, "
        "choose RBD / RCBD instead."),
    "rcbd": DesignInfo(
        "rcbd", "Randomized Complete Block Design (RBD / RCBD)", RCBDSpec, analyse_rcbd, "genotype",
        "Genotype",
        "All genotypes are replicated once in every block (replication)."),
    "augmented": DesignInfo(
        "augmented", "Augmented design (Federer)", AugmentedRCBDSpec, analyse_augmented_rcbd, "entry",
        "Treatment (eliminating blocks)",
        "For any unreplicated material: germplasm accessions, breeding lines, mutants, hybrids or clones. "
        "Test entries appear once; one or more checks are repeated. Blocks can be of any size, equal or "
        "not. Error is estimated from the checks."),
    "alpha": DesignInfo(
        "alpha", "Alpha lattice (resolvable incomplete blocks)", AlphaLatticeSpec, analyse_alpha_lattice,
        "genotype", "Genotype (adjusted for blocks)",
        "Every genotype is in every replication, and replications are split into incomplete "
        "blocks. Analysed by intra-block ANOVA and REML."),
}


def build_spec(design: str, **fields):
    return DESIGNS[design].spec_cls(**fields)


def run_analysis(data: pd.DataFrame, design: str, spec) -> DesignResult:
    return DESIGNS[design].run(data, spec)


def check_mask(data: pd.DataFrame, spec) -> pd.Series:
    """True for the check plots of an augmented design."""
    return _is_check(data, spec)


def spec_key(spec) -> str:
    """Stable string for caching."""
    return json.dumps(spec.model_dump(), sort_keys=True, default=str)


def _effect_row(result: DesignResult, trait: str):
    tab = result[trait].anova[0]
    for r in tab.rows:
        if r.source in ("Genotype", "Genotype (eliminating blocks)", "Treatment (eliminating blocks)",
                        "Treatment", "Genotype (adjusted for blocks)"):
            return r
    raise KeyError("no genotype/treatment row")


def default_vc(result: DesignResult, trait: str):
    vcs = result[trait].variance_components
    return vcs[0] if vcs else None


def trait_summary(result: DesignResult) -> pd.DataFrame:
    rows = []
    for t, tr in result.traits.items():
        er = _effect_row(result, t)
        vc = default_vc(result, t)
        rows.append({
            "Trait": t, "n": tr.n_obs, "Mean": tr.grand_mean, "CV %": tr.cv_percent,
            "Error df": tr.error_df, "MS error": tr.error_ms,
            "F (genotypes)": er.f, "p (genotypes)": er.p,
            "σ²g": vc.sigma2_g if vc else None, "σ²e": vc.sigma2_e if vc else None,
            "σ²p": vc.sigma2_p if vc else None,
            "Warnings": sum(f.severity.value != "info" for f in tr.flags),
        })
    return pd.DataFrame(rows)


def variance_components_table(result: DesignResult, trait: str) -> pd.DataFrame:
    return pd.DataFrame([{
        "Method": v.method, "Basis": v.basis, "σ²g": v.sigma2_g, "σ²e": v.sigma2_e,
        "σ²p": v.sigma2_p, "EMS coefficient k": v.ems_coefficient, "MS (genotype) from": v.ms_genotype_source,
    } for v in result[trait].variance_components])


def diagnostics_table(result: DesignResult, trait: str) -> pd.DataFrame:
    tr = result[trait]
    tests = []
    if not tr.error_ms > 0:  # exact fit / constant trait: residual tests are meaningless (D1)
        return pd.DataFrame(columns=["Test", "Statistic", "df", "p", "n", "Note"])
    tk = tr.extra.get("tukey_nonadditivity")
    if tk is not None:
        tests.append(tk)
    tests += residual_diagnostics(tr.extra["residuals"])
    return pd.DataFrame([{"Test": t.name, "Statistic": t.statistic, "df": t.df, "p": t.p,
                          "n": t.n, "Note": t.note} for t in tests],
                        columns=["Test", "Statistic", "df", "p", "n", "Note"])


def flags_table(result: DesignResult) -> pd.DataFrame:
    return pd.DataFrame([{"Severity": f.severity.value, "Code": f.code, "Trait": f.trait or "(design)",
                          "Message": f.message} for f in result.all_flags()],
                        columns=["Severity", "Code", "Trait", "Message"])


# ------------------------------------------------------------------ examples
EXAMPLE_NOTE = ("SIMULATED example data generated by BreederLab for demonstration. "
                "These are not real field observations.")


def example_dataset(design: str, seed: int = 7) -> pd.DataFrame:
    """Simulated multi-trait datasets, clearly marked as simulated."""
    if design == "alpha":
        from breederlab.simulation.synthetic import simulate_alpha_lattice

        df, truth = simulate_alpha_lattice(30, 5, 3, mu=14, sigma2_g=4, sigma2_b=1.5, sigma2_e=1.8, seed=seed,
                                           trait="seed_yield")
        rng = np.random.default_rng(seed + 50)
        z = truth["g"] / np.sqrt(4)  # standardised genotypic effects of seed yield
        gi = df["genotype"].str[1:].astype(int).to_numpy() - 1
        key = df["rep"] + "::" + df["block"]
        for tname, mu_, sg, sb, se, rho in (("plant_height", 65, 7.5, 3, 4, 0.45),
                                            ("pods_per_plant", 48, 9, 4, 5.5, 0.70)):
            g2 = sg * (rho * z + np.sqrt(1 - rho ** 2) * rng.normal(size=len(z)))
            blk = {k: rng.normal(0, sb) for k in key.unique()}
            df[tname] = mu_ + g2[gi] + key.map(blk).to_numpy() + rng.normal(0, se, len(df))
        df = _example_groups(df, "genotype", gi)
        return df[["rep", "block", "genotype", "treatment", "parent", "seed_yield", "plant_height",
                   "pods_per_plant"]].round(2)
    if design == "crd":
        specs = (("shoot_length", 24, 9, 3), ("root_length", 13, 4, 1.5), ("seedling_dry_weight", 0.85, 0.02, 0.008))
        frames = [simulate_crd(12, 4, mu=mu_, sigma2_g=sg, sigma2_e=se, seed=seed + i, trait=t)[0]
                  for i, (t, mu_, sg, se) in enumerate(specs)]
        out = frames[0]
        for f in frames[1:]:
            out = out.merge(f, on=["genotype", "replication"])
        return out.round(3)
    if design == "rcbd":
        df, _ = simulate_rcbd(20, 3, mu=45, sigma2_g=30, sigma2_b=6, sigma2_e=8, seed=seed,
                              trait="grain_yield")
        df2, _ = simulate_rcbd(20, 3, mu=95, sigma2_g=60, sigma2_b=4, sigma2_e=20, seed=seed + 1,
                               trait="plant_height")
        df3, _ = simulate_rcbd(20, 3, mu=42, sigma2_g=5, sigma2_b=1, sigma2_e=3, seed=seed + 2,
                               trait="days_to_flowering")
        keys = ["genotype", "block"]
        out = df.merge(df2, on=keys).merge(df3, on=keys)
        return out.round(2)
    df, _ = simulate_augmented(3, 60, 6, mu=18, sigma2_g=12, sigma2_b=5, sigma2_e=2, seed=seed,
                               trait="seed_yield_per_plant")
    # second trait on the SAME layout, with its own independent random effects
    rng = np.random.default_rng(seed + 100)
    entries = sorted(df["entry"].unique())
    blocks = sorted(df["block"].unique())
    g = dict(zip(entries, rng.normal(0, np.sqrt(40), len(entries))))
    b = dict(zip(blocks, rng.normal(0, np.sqrt(10), len(blocks))))
    df["plant_height"] = [60 + g[e] + b[bl] + rng.normal(0, np.sqrt(6))
                          for e, bl in zip(df["entry"], df["block"])]
    idx = {e: i for i, e in enumerate(entries)}
    i, chk = df["entry"].map(idx).to_numpy(), (df["type"] == "check").to_numpy()
    # simulated passport columns (no effect on the traits), so the group figures can be shown
    df["origin"] = np.where(chk, "Check", np.array(["South Asia", "East Africa", "West Africa"])[i % 3])
    df["material"] = np.where(chk, "Check", np.array(["Landrace", "Breeding line"])[(i // 3) % 2])
    df["entry"] = [e if c else f"ACC{e[1:]}" for e, c in zip(df["entry"], chk)]
    return df.round(2)


def _example_groups(df: pd.DataFrame, entity: str, index) -> pd.DataFrame:
    """Simulated grouping columns (one value per genotype) so the figure catalogue's group figures can be
    shown on the examples. They carry no effect on the simulated traits."""
    doses = np.array(["EMS 0.25%", "EMS 0.50%", "Gamma 300 Gy", "Gamma 400 Gy"])
    parents = np.array(["Parent A", "Parent B"])
    index = np.asarray(index)
    df = df.copy()
    df["treatment"] = doses[index % 4]
    df["parent"] = parents[(index // 4) % 2]
    return df


_FORMULA_PREFIX = ("=", "+", "-", "@", "\t", "\r")


def safe_csv(df: pd.DataFrame) -> str:
    """CSV text safe to open in spreadsheet software (audit D9).

    Text cells beginning with = + - @ tab or CR are prefixed with an apostrophe,
    so spreadsheet programs show them as text and never evaluate them as formulas
    (OWASP CSV-injection guidance). Numeric columns are untouched.
    """
    out = df.copy()
    for c in out.columns:
        if not pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].map(lambda v: "'" + v if isinstance(v, str) and v.startswith(_FORMULA_PREFIX) else v)
    return out.to_csv(index=False)


# ------------------------------------------------------------ genetic parameters
from breederlab.genetic_parameters import variability as gpmod  # noqa: E402

DEGENERATE_CODES = {"ZERO_ERROR_VARIANCE", "CONSTANT_TRAIT"}


def vc_method_labels(result: DesignResult) -> list[str]:
    """Variance-component estimators available (labels from the first trait that has them)."""
    for tr in result.traits.values():
        if tr.variance_components:
            return [v.method for v in tr.variance_components]
    return []


def gp_mean(result: DesignResult, trait: str) -> tuple[float, str]:
    """Mean on which GCV/PCV/GAM are expressed: the population whose σ²g was estimated."""
    tr = result[trait]
    if "type" in tr.means:  # augmented: σ²g refers to the test entries
        tests = tr.means[tr.means["type"] == "test"]["adjusted_mean"].dropna()
        return float(tests.mean()), "mean of adjusted test-entry means"
    return float(tr.grand_mean), "grand mean of analysed plots"


def genetic_parameters(result: DesignResult, k: float = gpmod.DEFAULT_K, vc_method: str | None = None):
    rows, flags = [], []
    for t, tr in result.traits.items():
        if not tr.variance_components:
            continue
        vcs = tr.variance_components
        vc = next((v for v in vcs if v.method == vc_method), vcs[0]) if vc_method else vcs[0]
        mean, basis = gp_mean(result, t)
        degenerate = any(f.code in DEGENERATE_CODES for f in tr.flags)
        gp, fl = gpmod.compute(t, vc, mean, basis, k=k, degenerate=degenerate)
        rows.append(gp)
        flags += fl
    return gpmod.table(rows), flags, rows


# ------------------------------------------------------------ multi-trait inputs
def mean_column(tr) -> str:
    return "adjusted_mean" if "adjusted_mean" in tr.means else "ls_mean"


def label_column(tr) -> str:
    return "entry" if "entry" in tr.means else "genotype"


def adjusted_means_matrix(result: DesignResult, traits: list[str], tests_only: bool = True) -> pd.DataFrame:
    """Genotype x trait matrix of adjusted means. For augmented designs, test entries only
    (the population whose genetic parameters are estimated) unless tests_only=False."""
    cols = {}
    for t in traits:
        tr = result[t]
        m = tr.means
        if tests_only and "type" in m:
            m = m[m["type"] == "test"]
        cols[t] = m.set_index(label_column(tr))[mean_column(tr)]
    return pd.DataFrame(cols)


# ------------------------------------------------------------ association & multivariate
from breederlab.association import correlation as _corr  # noqa: E402
from breederlab.association import covariance as _cov  # noqa: E402
from breederlab.association import path_analysis as _path  # noqa: E402
from breederlab.multivariate import divergence as _dv  # noqa: E402
from breederlab.multivariate import pca as _pca  # noqa: E402


def association(data: pd.DataFrame, design: str, spec, result: DesignResult, traits: list[str]):
    cov = _cov.analyse(data, design, spec, traits)
    means = adjusted_means_matrix(result, traits)
    return cov, _corr.correlations(cov, means)


def path(corr, dependent: str, predictors: list[str], matrix: str = "genotypic"):
    R = corr.rg if matrix == "genotypic" else corr.rp if matrix == "phenotypic" else corr.means_r
    return _path.path_analysis(R, dependent, predictors, matrix)


def correlation_table(corr, which: str) -> pd.DataFrame:
    """Lower-triangular table as text with stars where a test exists (rp, means)."""
    R = {"genotypic": corr.rg, "phenotypic": corr.rp, "environmental": corr.re, "means": corr.means_r}[which]
    P = {"phenotypic": corr.rp_p, "means": corr.means_p}.get(which)
    out = pd.DataFrame("", index=R.index, columns=R.columns)
    for i, a in enumerate(R.index):
        for j, b in enumerate(R.columns):
            if j < i:
                v = R.iloc[i, j]
                out.iloc[i, j] = "—" if not np.isfinite(v) else f"{v:.3f}" + (_corr.stars(P.iloc[i, j]) if P is not None else "")
            elif j == i:
                out.iloc[i, j] = "1"
    return out.reset_index().rename(columns={"index": "Trait"})


MAX_D2_MATRIX = 1000  # genotypes; the matrix has n² cells and is only for download


def multivariate(cov, result: DesignResult, traits: list[str], scale: bool = True, ward_k: int = 4,
                 ward_distance: str = "standardised Euclidean"):
    means = adjusted_means_matrix(result, traits).dropna()
    out = {"means": means, "pca": _pca.pca(means, scale=scale), "flags": []}
    d2_flags = _dv.check_error_matrix(cov.ME, cov.df_e, len(traits))
    out["flags"] += d2_flags
    if not d2_flags:
        rao = _dv.rao_transform(means, cov.ME)  # D² = squared distance between its rows
        toc = _dv.tocher_points(rao)
        if len(means) <= MAX_D2_MATRIX:
            out["D2"] = _dv.mahalanobis_d2(means, cov.ME)
        out.update(tocher=_dv.summarise_points("Tocher", toc, rao, means, "D²"), tocher_theta=toc.attrs["theta"],
                   contribution=_dv.trait_contribution(means, cov.ME))
    if ward_distance == "D²" and not d2_flags:
        lab, link = _dv.ward(rao, ward_k, standardise=False)
        points, dist = rao, "D²"
    else:
        lab, link = _dv.ward(means, ward_k)
        points = (means - means.mean()) / means.std(ddof=1)
        dist = "squared Euclidean (standardised means)"
    out["ward"] = _dv.summarise_points("Ward", lab, points, means, dist, link)
    return out


def report_extras(result: DesignResult, data: pd.DataFrame, design: str, spec, *, k: float = gpmod.DEFAULT_K,
                  vc_method: str | None = None, traits: list[str] | None = None, path_dependent: str | None = None,
                  path_predictors: list[str] | None = None, path_matrix: str = "genotypic", ward_k: int = 4,
                  ward_distance: str = "standardised Euclidean", scale: bool = True) -> dict:
    """Everything beyond single-trait results that the reports include. Parts that cannot be computed
    are recorded with the reason instead of being silently omitted."""
    out: dict = {"notes": []}
    # choices may come from an earlier dataset: keep only those valid for this result
    if vc_method not in vc_method_labels(result):
        vc_method = None
    traits = [t for t in (traits or []) if t in result.traits] or list(result.traits)
    if path_dependent not in traits:
        path_dependent = None
    if path_predictors:
        path_predictors = [t for t in path_predictors if t in traits and t != path_dependent] or None
    gp_tab, gp_flags, _ = genetic_parameters(result, k=k, vc_method=vc_method)
    out["gp"] = {"table": gp_tab, "flags": gp_flags, "k": k, "vc": vc_method or (vc_method_labels(result) or [""])[0]}
    if len(traits) < 2:
        out["notes"].append("Correlations, path and multivariate analyses need at least two traits.")
        return out
    try:
        cov, corr = association(data, design, spec, result, traits)
    except Exception as exc:  # recorded, not hidden
        out["notes"].append(f"Covariance analysis not possible: {exc}")
        return out
    out["cov"], out["corr"] = cov, corr
    dep = path_dependent or next((t for t in traits if "yield" in t.lower() or t.upper().startswith("SYP")),
                                 traits[-1])
    preds = path_predictors or [t for t in traits if t != dep]
    out["path"] = path(corr, dep, preds, path_matrix)
    try:
        out["mv"] = multivariate(cov, result, traits, scale=scale, ward_k=ward_k, ward_distance=ward_distance)
    except Exception as exc:
        out["notes"].append(f"Multivariate analysis not possible: {exc}")
    return out


# ---------------------------------------------------------------- publication figures
def group_columns(data: pd.DataFrame, entity: str, exclude: list[str]) -> list[str]:
    """Columns usable for grouping genotypes in figures: one value per genotype (e.g. treatment,
    mutagen dose, parent). Columns that vary within a genotype (plot-level) are not offered."""
    out = []
    for c in data.columns:
        if c == entity or c in exclude:
            continue
        g = data[[entity, c]].dropna()
        if g.empty:
            continue
        n_lv = g[c].nunique()
        if 1 < n_lv <= 30 and (g.groupby(entity)[c].nunique() <= 1).all():
            out.append(c)
    return out


def figure_data(result: DesignResult, data: pd.DataFrame, entity: str, cov, corr, mv: dict | None,
                groups: list[str] | None = None, simulated: bool = False):
    from breederlab.visualization.publication import FigureData

    traits = list(corr.traits) if corr is not None else list(result.traits)
    correlations = {}
    if corr is not None:
        n = corr.n_genotypes
        correlations = {"phenotypic": (corr.rp, corr.rp_p, n), "genotypic": (corr.rg, None, n),
                        "environmental": (corr.re, None, None), "adjusted means": (corr.means_r, corr.means_p, n)}
    means = mv["means"] if mv else None
    clusters = {}
    if mv:
        if "ward" in mv:
            clusters["Ward"] = mv["ward"]
        if "tocher" in mv:
            clusters["Tocher"] = mv["tocher"]
    gdf = None
    if groups and means is not None:
        g = data.dropna(subset=[entity]).copy()
        g[entity] = g[entity].astype(str)
        gdf = g.groupby(entity)[groups].first().reindex(means.index.astype(str))
        gdf.index = means.index
        # a column with one value among the genotypes drawn (e.g. entry type when only tests are shown)
        gdf = gdf.loc[:, gdf.nunique(dropna=True) > 1]
        if gdf.shape[1] == 0:
            gdf = None
    dep = next((t for t in traits if "yield" in t.lower() or t.upper().startswith("SYP")), traits[-1])
    return FigureData(traits=traits, means=means, correlations=correlations, pca=mv["pca"] if mv else None,
                      clusters=clusters, groups=gdf, dependent=dep, simulated=simulated)
