"""Export every BreederLab value compared with R in the paper.

Run from the validation/ folder inside the BreederLab repository:
    python breederlab_values.py            (writes breederlab_values.csv, bl_ward.csv)
Data: data/<name>.csv, written by get_data.R from the agridat package.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import pandas as pd  # noqa: E402

from breederlab.services import analysis as S  # noqa: E402

FACTORS = ("gen", "trt", "rate", "block", "rep", "env", "loc", "iblock")
rows = []


def load(name):
    d = pd.read_csv(HERE / "data" / f"{name}.csv")
    for c in FACTORS:
        if c in d:
            d[c] = d[c].astype(str)
    return d


def add(ds, trait, design, group, qty, label, val):
    if val is not None:
        rows.append((ds, trait, design, group, qty, str(label), float(val)))


def find_row(table, source):
    for r in table.rows:
        if r.source.strip() == source:
            return r
    raise KeyError(source)


TABLE1 = {"crd": [("Genotype", "geno")], "rcbd": [("Block", "block"), ("Genotype", "geno")],
          "augmented": [("Block (ignoring treatments)", "block_ign"), ("Treatment (eliminating blocks)", "trt_adj"),
                        ("Check", "check_adj"), ("Test vs Check (elim. blocks, checks)", "tvc_adj"),
                        ("Test (elim. blocks, checks, test vs check)", "test_adj")],
          "alpha": [("Replication", "rep"), ("Block within replication (ignoring genotypes)", "block_ign"),
                    ("Genotype (adjusted for blocks)", "geno_adj")]}
TABLE2 = {"augmented": [("Treatment (ignoring blocks)", "trt_ign"), ("Check", "check_ign"), ("Test", "test_ign"),
                        ("Test vs Check", "tvc_ign"), ("Block (eliminating treatments)", "block_adj")],
          "alpha": [("Genotype (ignoring blocks)", "geno_ign"),
                    ("Block within replication (eliminating genotypes)", "block_adj")]}
GP = (("gcv", "GCV (%)"), ("pcv", "PCV (%)"), ("ecv", "ECV (%)"), ("h2", "h² (broad sense)"), ("ga", "GA"),
      ("gam", "GAM (%)"))


def export(ds, d, design, **fields):
    spec = S.build_spec(design, **fields)
    res = S.run_analysis(d, design, spec)
    gp = S.genetic_parameters(res)[0].set_index("Trait")
    short = (lambda s: s.split(" (")[0]) if design in ("augmented", "rcbd") else (lambda s: s)
    for t in fields["traits"]:
        tr = res[t]

        def put(group, qty, label, val, t=t):
            add(ds, t, design, group, qty, label, val)

        for q, v in (("df_error", tr.error_df), ("ms_error", tr.error_ms), ("grand_mean", tr.grand_mean),
                     ("cv", tr.cv_percent)):
            put("ANOVA", q, "", v)
        for tab, spec_rows in ((tr.anova[0], TABLE1[design]), (tr.anova[1] if design in TABLE2 else None,
                                                             TABLE2.get(design, []))):
            for source, name in spec_rows:
                x = find_row(tab, source)
                for q, v in (("df", x.df), ("ss", x.ss), ("ms", x.ms), ("F", x.f), ("p", x.p)):
                    put("ANOVA", f"{q}_{name}", "", v)
        lab, mean_col = S.label_column(tr), S.mean_column(tr)
        for _, x in tr.means.iterrows():
            cols = ((("blue_reml", "blue"), ("blue_se", "blue_se"), ("mean_intra", "intra_block_mean"),
                     ("blup", "blup"), ("mean_pbib", "adjusted_mean")) if design == "alpha"
                    else (("mean", mean_col), ("se_mean", "se_mean")))
            for q, c in cols:
                put("Means", q, x[lab], x[c])
        for _, x in tr.standard_errors.iterrows():
            put("SE(d), CD", "sed", short(x["comparison"]), x["se_d"])
            put("SE(d), CD", "cd", short(x["comparison"]), x["cd"])
        vc = tr.variance_components
        if design == "alpha":
            for q, v in (("s2g_reml", vc[1].sigma2_g), ("s2e_reml", vc[1].sigma2_e),
                         ("s2b_reml", tr.extra["sigma2_block"]), ("s2g_h3", vc[3].sigma2_g),
                         ("k", vc[3].ems_coefficient), ("vbar_blue", tr.extra["vbar_blue"]),
                         ("vbar_blup", tr.extra["vbar_blup"])):
                put("Variance components", q, "", v)
            for q in ("h2_cullis", "h2_piepho_mohring"):
                put("Genetic parameters", q, "", tr.extra[q])
            for q in ("error_ms", "genotype_F", "sed", "cd", "cv_percent"):
                put("PBIB.test", q, "", tr.extra["adarsh"][q])
        else:
            put("Variance components", "s2g", "", vc[0].sigma2_g)
            put("Variance components", "k", "", vc[0].ems_coefficient)
        for q, c in GP:
            if pd.notna(gp.loc[t, c]):
                put("Genetic parameters", q, "", gp.loc[t, c])
    return spec, res


def main():
    export("cochran.crd", load("cochran.crd"), "crd", genotype="trt", traits=["inf"])
    export("gomez.seedrate", load("gomez.seedrate"), "rcbd", genotype="rate", block="rep", traits=["yield"])
    traits = ["yield", "height", "lodging", "size", "protein", "oil"]
    soy, AS, six = load("australia.soybean"), "australia.soybean", "six traits"
    spec, res = export(AS, soy, "rcbd", genotype="gen", block="env", traits=traits)
    export("kling.augmented", load("kling.augmented"), "augmented", entry="gen", block="block", traits=["tsw"],
           checks=["G89", "G90", "G91"])
    wheat = load("belamkar.augmented")
    for loc in sorted(wheat["loc"].unique()):
        if loc != "Alliance":  # two replicates there, so it is not an augmented block design
            export(f"belamkar:{loc}", wheat[wheat["loc"] == loc], "augmented", entry="gen", block="iblock",
                   traits=["yield"], checks=["Camelot", "Freeman", "GOODSTREAK"])
    for name in ("john.alpha", "burgueno.alpha"):
        export(name, load(name), "alpha", genotype="gen", replication="rep", block="block", traits=["yield"])

    cov, corr = S.association(soy, "rcbd", spec, res, traits)
    for m, q in ((corr.rg, "rg"), (corr.rp, "rp"), (corr.re, "re"), (corr.means_r, "r_means"), (corr.rp_p, "p_rp")):
        for i in range(6):
            for j in range(i):
                add(AS, six, "rcbd", "Correlations", q, f"{traits[j]}-{traits[i]}", m.iloc[i, j])
    for matrix in ("genotypic", "phenotypic"):
        p = S.path(corr, "yield", traits[1:], matrix)
        for t in traits[1:]:
            add(AS, six, "rcbd", "Path analysis", f"direct_{matrix}", t, p.direct[t])
        add(AS, six, "rcbd", "Path analysis", f"residual_{matrix}", "", p.residual)
    mv = S.multivariate(cov, res, traits, ward_k=5)
    for i, e in enumerate(mv["pca"].eigenvalues):
        add(AS, six, "rcbd", "PCA", "eigenvalue", i + 1, e)
    load_ = mv["pca"].loadings
    for t in traits:
        for i, c in enumerate(load_.columns):
            add(AS, six, "rcbd", "PCA", "abs_loading", f"{t}:{i + 1}", abs(load_.loc[t, c]))
    d2 = mv["D2"]
    g = list(d2.index)
    for i in range(len(g)):
        for j in range(i):
            add(AS, six, "rcbd", "Mahalanobis D2", "D2", f"{min(g[i], g[j])}-{max(g[i], g[j])}", d2.iloc[i, j])
    mv["ward"].membership.rename("cluster").to_csv(HERE / "bl_ward.csv")
    out = pd.DataFrame(rows, columns=["dataset", "trait", "design", "group", "quantity", "label", "breederlab"])
    out.to_csv(HERE / "breederlab_values.csv", index=False, float_format="%.17g")
    print(len(out), "values written")


if __name__ == "__main__":
    main()
