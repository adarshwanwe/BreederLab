"""Service layer, figures and report builders: structure and consistency with the engine."""

import io

import numpy as np
import openpyxl
import pandas as pd
import pypdf
import pytest

from breederlab.reporting.context import ReportContext
from breederlab.reporting.excel import build_workbook
from breederlab.reporting.pdf import build_pdf, interpretation
from breederlab.services import analysis as svc
from breederlab.visualization import plots


def _run(design):
    df = svc.example_dataset(design)
    if design == "crd":
        spec = svc.build_spec("crd", genotype="genotype", replication="replication",
                              traits=["shoot_length", "root_length", "seedling_dry_weight"])
    elif design == "rcbd":
        spec = svc.build_spec("rcbd", genotype="genotype", block="block",
                              traits=["grain_yield", "plant_height", "days_to_flowering"])
    else:
        spec = svc.build_spec("augmented", entry="entry", block="block", entry_type="type",
                              traits=["seed_yield_per_plant", "plant_height"])
    return df, spec, svc.run_analysis(df, design, spec)


@pytest.fixture(scope="module", params=["crd", "rcbd", "augmented"])
def run(request):
    return request.param, *_run(request.param)


def test_example_traits_not_identical(run):
    design, df, spec, res = run
    corr = df[spec.traits].corr().to_numpy()
    assert np.all(np.abs(corr[np.triu_indices(len(spec.traits), 1)]) < 0.95)


def test_summary_values_come_from_engine(run):
    design, df, spec, res = run
    s = svc.trait_summary(res).set_index("Trait")
    for t, tr in res.traits.items():
        assert s.loc[t, "MS error"] == tr.error_ms
        assert s.loc[t, "σ²g"] == tr.variance_components[0].sigma2_g
        assert s.loc[t, "F (genotypes)"] == tr.anova[0].rows[0 if design == "crd" else 1].f


def test_spec_key_stable(run):
    design, df, spec, res = run
    assert svc.spec_key(spec) == svc.spec_key(svc.build_spec(design, **spec.model_dump()))


def test_figures_build(run):
    design, df, spec, res = run
    tr = res[spec.traits[0]]
    figs = [plots.ranking_figure(tr, design), plots.ranking_figure(tr, design, top_n=10),
            plots.distribution_figure(df, spec.traits[0]),
            plots.by_block_figure(df, spec.traits[0], "genotype" if design == "crd" else "block",
                                  svc.check_mask(df, spec) if design == "augmented" else None),
            plots.residual_figures(tr), plots.variance_components_figure(res)]
    if design == "augmented":
        figs.append(plots.block_effects_figure(tr))
    for f in figs:
        assert len(f.data) >= 1
    # ranking plot shows every estimable entry, checks in their own trace
    mean_col = "adjusted_mean" if design == "augmented" else "ls_mean"
    assert sum(len(t.x) for t in figs[0].data) == tr.means[mean_col].notna().sum()


def test_top_n_keeps_checks():
    _, spec, res = _run("augmented")
    fig = plots.ranking_figure(res[spec.traits[0]], "augmented", top_n=5)
    names = {t.name for t in fig.data}
    assert "Checks" in names and sum(len(t.x) for t in fig.data) <= 5 + 3


def test_excel_workbook_contents(run):
    design, df, spec, res = run
    ctx = ReportContext("Test project", design, res, df, {"filename": "x.csv", "file_sha256": "abc"},
                        transform_log=[{"action": "invalid_to_missing", "detail": "PH", "n_affected": 1}],
                        is_example=True)
    wb = openpyxl.load_workbook(io.BytesIO(build_workbook(ctx)))
    assert {"Summary", "Methods", "Settings & provenance", "Analysed data"} <= set(wb.sheetnames)
    for t in spec.traits:
        assert t[:31] in wb.sheetnames
    # numeric cells stay numeric, values equal the engine's
    ws = wb[spec.traits[0][:31]]
    ms_err = [r for r in ws.iter_rows(values_only=True) if r and r[0] == "Error"][0]
    assert isinstance(ms_err[3], float)
    assert ms_err[3] == pytest.approx(res[spec.traits[0]].error_ms, rel=1e-12)
    text = " ".join(str(c) for r in wb["Summary"].iter_rows(values_only=True) for c in r if c)
    assert "SIMULATED" in text
    means = pd.read_excel(io.BytesIO(build_workbook(ctx)), sheet_name=f"Means {spec.traits[0]}"[:31],
                          nrows=len(res[spec.traits[0]].means))
    assert len(means) == len(res[spec.traits[0]].means)


def test_pdf_builds_and_contains_key_content(run):
    design, df, spec, res = run
    ctx = ReportContext("Test project", design, res, df, {"filename": "x.csv"}, is_example=True)
    pdf = build_pdf(ctx)
    assert pdf[:4] == b"%PDF"
    reader = pypdf.PdfReader(io.BytesIO(pdf))
    text = " ".join(p.extract_text() for p in reader.pages)
    for needle in ("Methods", "Assumptions", "SIMULATED", "Appendix B", spec.traits[0]):
        assert needle in text
    assert len(reader.pages) >= 2 + len(spec.traits)


def test_interpretation_is_conditional_on_alpha(run):
    design, df, spec, res = run
    ctx = ReportContext("p", design, res, df)
    lines = interpretation(ctx, spec.traits[0])
    row = res[spec.traits[0]].anova[0].rows[0 if design == "crd" else 1]
    expect = "not statistically significant" if row.p >= 0.05 else "statistically significant"
    assert any(expect in ln for ln in lines)
    assert not any("prove" in ln.lower() for ln in lines)


def test_pdf_formatter_only_treats_p_columns_as_p_values():
    from breederlab.reporting.pdf import _fmt

    assert _fmt(0.00001, "p") == "<0.0001"
    assert _fmt(0.00001, "p (genotypes)") == "<0.0001"
    assert _fmt(0.00001, "PC2") != "<0.0001"  # PCA loadings are not p-values
    assert _fmt(0.5, "PC1") == "0.5"


@pytest.mark.parametrize("design", ["alpha", "augmented", "rcbd"])
def test_reports_include_multitrait_sections(design):
    df = svc.example_dataset(design)
    traits = {"rcbd": ["grain_yield", "plant_height", "days_to_flowering"],
              "augmented": ["seed_yield_per_plant", "plant_height"],
              "alpha": ["seed_yield", "plant_height", "pods_per_plant"]}[design]
    roles = {"rcbd": dict(genotype="genotype", block="block"),
             "augmented": dict(entry="entry", block="block", entry_type="type"),
             "alpha": dict(genotype="genotype", replication="rep", block="block")}[design]
    spec = svc.build_spec(design, traits=traits, **roles)
    res = svc.run_analysis(df, design, spec)
    ex = svc.report_extras(res, df, design, spec)
    ctx = ReportContext("p", design, res, df, is_example=True, extras=ex)
    wb = openpyxl.load_workbook(io.BytesIO(build_workbook(ctx)))
    assert {"Genetic parameters", "Correlations", "Path analysis", "PCA", "Clusters"} <= set(wb.sheetnames)
    text = " ".join(pg.extract_text() for pg in pypdf.PdfReader(io.BytesIO(build_pdf(ctx))).pages)
    for needle in ("Genetic parameters", "Correlations", "Path coefficient analysis", "Principal component",
                   "Genetic divergence"):
        assert needle in text, needle
    # the workbook's GP numbers are the service's numbers
    ws = wb["Genetic parameters"]
    hdr = [c.value for c in ws[4]]
    col = hdr.index("h² (broad sense)") + 1
    vals = [ws.cell(r, col).value for r in range(5, 5 + len(traits))]
    assert vals == pytest.approx(list(ex["gp"]["table"]["h² (broad sense)"]))


def test_pdf_table_columns_fit_numbers_without_wrapping():
    """Regression: the trait summary used a fixed 30 % first column, squeezing numbers onto two
    lines ("42.391 / 5", "<0.00 / 01")."""
    from reportlab.pdfbase.pdfmetrics import stringWidth

    from breederlab.reporting.pdf import WIDTH, _auto_widths, _fmt

    df = svc.example_dataset("alpha")
    spec = svc.build_spec("alpha", genotype="genotype", replication="rep", block="block",
                          traits=["seed_yield", "plant_height", "pods_per_plant"])
    summ = svc.trait_summary(svc.run_analysis(df, "alpha", spec))
    header = [str(c) for c in summ.columns]
    cells = [[_fmt(v, c) for v, c in zip(r, header)] for r in summ.itertuples(index=False)]
    widths = _auto_widths(header, cells)
    assert sum(widths) == pytest.approx(WIDTH)
    for j, w in enumerate(widths):
        widest = max(stringWidth(row[j], "DejaVu", 7.2) for row in cells)
        assert widest + 6 <= w, (header[j], widest, w)


def test_report_biplot_shows_every_trait_arrow():
    """Regression: arrows longer than the score cloud were cut off and their labels drawn outside the chart."""
    import matplotlib

    matplotlib.use("Agg")
    from breederlab.reporting import figures as F

    rng = np.random.default_rng(0)
    scores = pd.DataFrame(rng.normal(0, 1, (30, 2)), columns=["PC1", "PC2"])
    loadings = pd.DataFrame([[0.1, 0.9], [0.9, 0.1], [-0.2, 0.95]], index=["A", "B", "C"], columns=["PC1", "PC2"])
    captured = {}
    orig = F._png

    def grab(fig):
        captured["ax"] = fig.axes[0]
        return orig(fig)

    F._png = grab
    try:
        F.biplot_png(scores, loadings, [0.5, 0.3])
    finally:
        F._png = orig
    ax = captured["ax"]
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    sc = 0.85 * np.abs(scores.to_numpy()).max() / np.abs(loadings.to_numpy()).max()
    for x, y in loadings.to_numpy() * sc * 1.08:  # every label position is inside the axes
        assert x0 <= x <= x1 and y0 <= y <= y1
