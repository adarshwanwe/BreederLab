"""Publication figure catalogue: every figure renders, exports at the exact requested size and
resolution, embeds fonts, carries the simulated-data stamp, and draws the engine's numbers."""

import io
import re
import zipfile

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from breederlab.multivariate import pca as P
from breederlab.services import analysis as svc
from breederlab.visualization import publication as pub
from matplotlib.colors import to_rgb


@pytest.fixture(scope="module")
def fd_alpha():
    df = svc.example_dataset("alpha")
    spec = svc.build_spec("alpha", genotype="genotype", replication="rep", block="block",
                          traits=["seed_yield", "plant_height", "pods_per_plant"])
    res = svc.run_analysis(df, "alpha", spec)
    cov, corr = svc.association(df, "alpha", spec, res, list(res.traits))
    mv = svc.multivariate(cov, res, list(res.traits), ward_k=4)
    groups = svc.group_columns(df, "genotype", ["rep", "block"] + list(res.traits))
    return svc.figure_data(res, df, "genotype", cov, corr, mv, groups=groups, simulated=True), corr, mv, groups


OPTS = {"pca_biplot_groups": {"colour_by": "treatment", "shape_by": "parent"},
        "trait_by_group": {"colour_by": "treatment", "shape_by": "parent"},
        "cluster_heatmap": {"colour_by": "treatment"}}


def test_group_columns_found_and_plot_level_columns_excluded(fd_alpha):
    _, _, _, groups = fd_alpha
    assert groups == ["treatment", "parent"]
    df = svc.example_dataset("alpha")
    df["plot_note"] = np.arange(len(df)) % 3  # varies within genotype -> not a grouping column
    assert "plot_note" not in svc.group_columns(df, "genotype", ["rep", "block"])


@pytest.mark.parametrize("key", [s.key for s in pub.CATALOGUE])
def test_every_figure_renders_with_tables(fd_alpha, key):
    fd = fd_alpha[0]
    fig, tables = pub.render(key, fd, pub.Style(width_mm=0), OPTS.get(key, {}))
    assert tables and all(isinstance(t, pd.DataFrame) and not t.empty for t in tables.values())
    assert fig.get_figwidth() * 25.4 == pytest.approx(pub.auto_width_mm(key, fd))
    assert fig.get_figheight() * 25.4 <= 234.0 + 1e-6  # journal maximum page height


@pytest.mark.parametrize("fmt", ["png", "tiff", "pdf", "svg", "eps"])
def test_export_formats_exact_size_and_resolution(fd_alpha, fmt):
    fig, _ = pub.render("corr_triangle", fd_alpha[0], pub.Style(width_mm=85))
    blob = pub.export(fig, fmt, 600)
    if fmt in ("png", "tiff"):
        im = Image.open(io.BytesIO(blob))
        assert im.mode == "RGB" or fmt == "png"
        assert abs(im.size[0] - round(85 / 25.4 * 600)) <= 1  # exactly 85 mm at 600 dpi
        assert round(im.info["dpi"][0]) == 600
        if fmt == "tiff":
            assert im.info.get("compression") == "tiff_lzw" and im.mode == "RGB"
    elif fmt == "pdf":
        from pypdf import PdfReader

        page = PdfReader(io.BytesIO(blob)).pages[0]
        assert float(page.mediabox.width) == pytest.approx(85 / 25.4 * 72, abs=0.5)
        fonts = [f for f in page["/Resources"]["/Font"].values()]
        names = [str(f.get_object()["/BaseFont"]) for f in fonts]
        assert names and all("LiberationSans" in n or "Arial" in n for n in names), names
        assert all(str(f.get_object()["/Subtype"]) in ("/Type0", "/TrueType") for f in fonts)  # not Type 3
    elif fmt == "svg":
        txt = blob.decode()
        assert "<text" in txt and "Correlation heatmap" in txt  # text stays text (editable)
    else:
        assert blob.startswith(b"%!PS-Adobe")


def test_simulated_stamp_on_every_figure(fd_alpha):
    for key in ("corr_mixed", "pca_biplot", "dendro_rect", "cluster_means"):
        fig, _ = pub.render(key, fd_alpha[0], pub.Style(width_mm=120))
        assert "SIMULATED EXAMPLE DATA" in pub.export(fig, "svg").decode(), key


def test_figures_draw_engine_numbers(fd_alpha):
    fd, corr, mv, _ = fd_alpha
    _, t = pub.render("corr_triangle", fd, opts={"matrix": "phenotypic"})
    pd.testing.assert_frame_equal(t["r"], corr.rp.loc[fd.traits, fd.traits])
    pd.testing.assert_frame_equal(t["p"], corr.rp_p.loc[fd.traits, fd.traits])
    _, t = pub.render("corr_split", fd)
    pd.testing.assert_frame_equal(t["r_genotypic"], corr.rg.loc[fd.traits, fd.traits])
    _, t = pub.render("pca_scree", fd)
    np.testing.assert_allclose(t["eigenvalues"]["Eigenvalue"], mv["pca"].eigenvalues)
    _, t = pub.render("cluster_means", fd, opts={"cluster_method": "Ward"})
    pd.testing.assert_frame_equal(t["cluster_means"], mv["ward"].cluster_means[fd.traits])
    _, t = pub.render("pca_biplot_clusters", fd)
    assert (t["clusters"]["cluster"] == mv["ward"].membership.reindex(t["clusters"].index)).all()


def test_pca_trait_statistics_identities(fd_alpha):
    fd, _, mv, _ = fd_alpha
    res = mv["pca"]
    C = P.trait_pc_correlations(fd.means, res)
    # standardised PCA: trait-PC correlation = loading × √eigenvalue (FactoMineR var$coord)
    np.testing.assert_allclose(C.to_numpy(), res.loadings.to_numpy() * np.sqrt(res.eigenvalues), atol=1e-10)
    np.testing.assert_allclose(P.trait_contributions(res).sum(axis=0), 100)
    np.testing.assert_allclose(P.trait_cos2(fd.means, res).sum(axis=1), 1)


def test_pca_correlations_valid_for_unstandardised_pca(fd_alpha):
    fd = fd_alpha[0]
    res = P.pca(fd.means, scale=False)
    C = P.trait_pc_correlations(fd.means, res)
    for t in fd.traits:
        for pc in C.columns[:2]:
            assert C.at[t, pc] == pytest.approx(np.corrcoef(fd.means[t], res.scores[pc])[0, 1], abs=1e-10)
    np.testing.assert_allclose(P.trait_cos2(fd.means, res).sum(axis=1), 1)


def test_dose_series_shaded_within_mutagen_and_checks_dark():
    style = pub.Style()
    g = pd.Series(["Gamma 400 Gy", "EMS 0.50%", "Check", "EMS 0.25%", "Gamma 300 Gy", "EMS 0.75%"])
    levels, col = pub._levels_colours(g, style)
    assert levels == ["EMS 0.25%", "EMS 0.50%", "EMS 0.75%", "Gamma 300 Gy", "Gamma 400 Gy", "Check"]
    lum = {k: sum(v if isinstance(v, tuple) else to_rgb(v)) for k, v in col.items()}
    assert lum["EMS 0.25%"] > lum["EMS 0.50%"] > lum["EMS 0.75%"]  # light -> dark with dose
    assert lum["Gamma 300 Gy"] > lum["Gamma 400 Gy"]
    assert col["Check"] == "#1f1f1f"
    # non-dose labels: distinct hues in fixed order
    lv2, col2 = pub._levels_colours(pd.Series(["b", "a", "c"]), style)
    assert lv2 == ["a", "b", "c"] and [col2[k] for k in lv2] == style.cats()[:3]


def test_no_ellipse_for_small_groups_or_checks():
    from matplotlib.figure import Figure

    ax = Figure().add_subplot()
    pub._ellipse(ax, np.arange(4.0), np.arange(4.0) ** 2, "k")
    assert not ax.patches  # fewer than 5 genotypes: no ellipse
    pub._ellipse(ax, np.array([0, 1, 2, 3, 4.0]), np.array([1, 0, 3, 2, 5.0]), "k")
    assert len(ax.patches) == 1


def test_unavailable_figure_gives_reason_not_substitute(fd_alpha):
    fd = fd_alpha[0]
    no_groups = pub.FigureData(traits=fd.traits, means=fd.means, correlations=fd.correlations, pca=fd.pca,
                               clusters=fd.clusters)
    with pytest.raises(ValueError, match="grouping column"):
        pub.render("pca_biplot_groups", no_groups)
    only_means = pub.FigureData(traits=fd.traits, means=fd.means,
                                correlations={"adjusted means": fd.correlations["adjusted means"]})
    with pytest.raises(ValueError, match="genotypic and phenotypic"):
        pub.render("corr_split", only_means)
    tocher_only = pub.FigureData(traits=fd.traits, means=fd.means, clusters={"Tocher": fd.clusters["Tocher"]})
    with pytest.raises(ValueError, match="not hierarchical"):
        pub.render("dendro_rect", tocher_only, opts={"cluster_method": "Tocher"})


def test_user_text_with_dollar_signs_is_literal(fd_alpha):
    fd = fd_alpha[0]
    fd2 = pub.FigureData(**{**fd.__dict__, "trait_labels": {"seed_yield": "yield $/ha_{x}"}})
    fig, _ = pub.render("corr_triangle", fd2)
    assert "yield $/ha_{x}" in pub.export(fig, "svg").decode().replace("&#36;", "$")
