"""Regenerate the output gallery shown in the README.

    python docs/gallery/make_gallery.py

Everything is produced by BreederLab's own engine from a SIMULATED trial, so the
gallery shows exactly what users get and contains no real (unpublished) data.
Every figure carries the "SIMULATED EXAMPLE DATA" stamp, as in the app.

Trial: alpha lattice, 72 genotypes x 3 replications, incomplete blocks of 6,
seven soybean-like traits with correlated genetic effects, genotypes grouped by
mutagen dose (EMS / gamma series) and parent variety.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from breederlab.reporting.context import ReportContext  # noqa: E402
from breederlab.reporting.pdf import build_pdf  # noqa: E402
from breederlab.services import analysis as svc  # noqa: E402
from breederlab.visualization import publication as pub  # noqa: E402

OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"
DPI = 150

TRAITS = ["DFF", "DTM", "PH", "PPP", "SPP", "HSW", "SYP"]
LABELS = {"DFF": "Days to 50% flowering", "DTM": "Days to maturity", "PH": "Plant height (cm)",
          "PPP": "Pods per plant", "SPP": "Seeds per pod", "HSW": "100-seed weight (g)",
          "SYP": "Seed yield per plant (g)"}
MEANS = np.array([42, 98, 58, 48, 2.6, 11.5, 14.0])
SD_G = np.array([2.5, 4.0, 7.0, 9.0, 0.25, 1.4, 2.6])   # genetic SDs
SD_E = np.array([1.8, 3.0, 5.0, 7.0, 0.22, 0.9, 2.0])   # plot error SDs
R_G = np.array([  # genetic correlations (positive definite)
    [1.00, 0.75, 0.40, 0.10, -0.05, 0.05, 0.05],
    [0.75, 1.00, 0.45, 0.20, 0.00, 0.10, 0.15],
    [0.40, 0.45, 1.00, 0.35, 0.05, 0.10, 0.30],
    [0.10, 0.20, 0.35, 1.00, 0.20, -0.25, 0.70],
    [-0.05, 0.00, 0.05, 0.20, 1.00, -0.10, 0.40],
    [0.05, 0.10, 0.10, -0.25, -0.10, 1.00, 0.35],
    [0.05, 0.15, 0.30, 0.70, 0.40, 0.35, 1.00]])
DOSES = ["EMS 0.2%", "EMS 0.4%", "EMS 0.6%", "Gamma 200 Gy", "Gamma 300 Gy", "Gamma 400 Gy"]


def simulate(n_gen=72, n_rep=3, block=6, seed=2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(R_G)
    g = (rng.standard_normal((n_gen, len(TRAITS))) @ L.T) * SD_G
    dose = np.array(DOSES)[np.arange(n_gen) % len(DOSES)]
    parent = np.where((np.arange(n_gen) // len(DOSES)) % 2 == 0, "JS 335", "NRC 37")
    # simulated mutagen effects: higher dose -> earlier flowering, shorter, lower yield
    level = np.array([int(d.split()[1].rstrip("%Gy").split(".")[-1]) if "EMS" in d else int(d.split()[1]) // 100
                      for d in dose], float)
    shift = np.outer(level - level.mean(), np.array([-0.4, -0.6, -1.2, -1.0, -0.02, 0.1, -0.5]))
    shift += np.outer(parent == "NRC 37", np.array([2.0, 3.0, 4.0, -3.0, 0.0, 1.2, 0.3]))
    rows = []
    s = n_gen // block
    for r in range(n_rep):
        rep_eff = rng.normal(0, 0.5, len(TRAITS)) * SD_E
        perm = rng.permutation(n_gen)
        for b in range(s):
            blk_eff = rng.normal(0, 0.6, len(TRAITS)) * SD_E
            for i in perm[b * block:(b + 1) * block]:
                y = MEANS + g[i] + shift[i] + rep_eff + blk_eff + rng.standard_normal(len(TRAITS)) * SD_E
                rows.append({"rep": f"R{r + 1}", "block": f"B{b + 1}", "genotype": f"M{i + 1:03d}",
                             "treatment": dose[i], "parent": parent[i], **dict(zip(TRAITS, y))})
    df = pd.DataFrame(rows)
    df[TRAITS] = df[TRAITS].round(2)
    df.loc[rng.choice(len(df), 4, replace=False), "SYP"] = np.nan  # a few missing plots, as in real trials
    return df


OPTS = {
    "corr_mixed": {"matrix": "phenotypic"},
    "corr_triangle": {"matrix": "phenotypic"},
    "corr_dependent": {"matrix": "phenotypic", "dependent": "SYP"},
    "corr_pairs": {"traits": ["PH", "PPP", "SPP", "HSW", "SYP"], "colour_by": "parent"},
    "pca_biplot": {"label_mode": "top by trait", "label_trait": "SYP", "label_n": 8},
    "pca_biplot_groups": {"colour_by": "treatment", "shape_by": "parent", "ellipse_by": "shape groups",
                          "label_mode": "none"},
    "pca_biplot_clusters": {"shape_by": "parent"},
    "cluster_heatmap": {"colour_by": "treatment"},
    "cluster_distances": {"cluster_method": "Tocher"},
    "trait_by_group": {"traits": ["DFF", "PH", "PPP", "SYP"], "colour_by": "treatment"},
}


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    df = simulate()
    df.to_csv(OUT / "gallery_trial_SIMULATED.csv", index=False)
    spec = svc.build_spec("alpha", genotype="genotype", replication="rep", block="block", traits=TRAITS)
    res = svc.run_analysis(df, "alpha", spec)
    cov, corr = svc.association(df, "alpha", spec, res, TRAITS)
    mv = svc.multivariate(cov, res, TRAITS, ward_k=4)
    fd = svc.figure_data(res, df, "genotype", cov, corr, mv, groups=["treatment", "parent"], simulated=True)
    style = pub.Style(width_mm=0)  # auto journal column width per figure

    made = []
    for spec_f in pub.CATALOGUE:
        try:
            fig, _ = pub.render(spec_f.key, fd, style, OPTS.get(spec_f.key, {}))
        except ValueError as exc:
            print(f"skip {spec_f.key}: {exc}")
            continue
        (FIG / f"{spec_f.key}.png").write_bytes(pub.export(fig, "png", DPI))
        made.append(spec_f.key)
    print(f"{len(made)} figures -> {FIG}")

    # first pages of the PDF report
    extras = svc.report_extras(res, df, "alpha", spec, path_dependent="SYP")
    ctx = ReportContext("Gallery trial (simulated)", "alpha", res, df, {"filename": "gallery_trial_SIMULATED.csv"},
                        is_example=True, extras=extras)
    pdf = build_pdf(ctx)
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(io.BytesIO(pdf))
    texts = [doc[i].get_textpage().get_text_range() for i in range(len(doc))]

    def page_with(heading: str) -> int:  # a numbered section heading, so the choice survives layout changes
        import re

        pat = re.compile(rf"^\d+\. {re.escape(heading)}$")
        return next(i for i, t in enumerate(texts) if any(pat.match(ln.strip()) for ln in t.splitlines()))

    for old in OUT.glob("report_*.png"):
        old.unlink()
    pages = {"summary": 0, "anova": page_with("SYP"), "genetic_parameters": page_with("Genetic parameters"),
             "correlations": page_with("Correlations"), "pca": page_with("Principal component analysis")}
    for name, i in pages.items():
        doc[i].render(scale=110 / 72).to_pil().convert("RGB").save(OUT / f"report_{name}.png")
    print(f"report: {len(doc)} pages; saved pages {[i + 1 for i in pages.values()]}")


if __name__ == "__main__":
    main()
