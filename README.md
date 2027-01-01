# BreederLab (v0.8.0)

[![Open the app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://breederlab-adarsh.streamlit.app/)

**Use it online, nothing to install: https://breederlab-adarsh.streamlit.app/**
(upload your trial file in any browser; the first visit after a quiet period takes about a minute to wake the app).

A locally run dashboard and statistical engine for analysing plant breeding
field trials.

## What you get

Real output from BreederLab (simulated trial, hence the stamp). **[See the full gallery →](docs/gallery/README.md)**: all 18 figure styles, PDF report pages and app screenshots.

<p>
<img src="docs/gallery/figures/corr_split.png" width="32%" alt="Genotypic and phenotypic correlations">
<img src="docs/gallery/figures/pca_biplot_clusters.png" width="32%" alt="PCA biplot with clusters">
<img src="docs/gallery/figures/cluster_heatmap.png" width="32%" alt="Clustered heatmap">
</p>
<p>
<img src="docs/gallery/figures/corr_mixed.png" width="32%" alt="Correlation matrix (corrplot style)">
<img src="docs/gallery/figures/dendro_circular.png" width="32%" alt="Circular dendrogram">
<img src="docs/gallery/report_anova.png" width="32%" alt="PDF report: ANOVA page">
</p>

**Implemented:** data upload and validation; CRD (equal or unequal replication);
RBD / RCBD; augmented designs (Federer) for any unreplicated material (germplasm accessions,
breeding lines, mutants, hybrids), with any number of entries, blocks of any size, and one or
more checks;
alpha lattice (intra-block ANOVA and REML; reproduces the AdarshAlphaLattice
R package); residual diagnostics; genetic parameters (GCV, PCV, ECV, h², GA,
GAM); genotypic, phenotypic and environmental correlations; path analysis;
PCA; Mahalanobis D² with Tocher and Ward clustering; interactive plots;
Excel and PDF reports covering all of the above; a publication figure catalogue
(18 journal-quality figure styles exported as PNG/TIFF/PDF/SVG/EPS).

**Large trials:** tested in the app with 10,000 augmented entries × 10 traits, 2,000 alpha-lattice
genotypes × 3 replications, 2,000 CRD genotypes and 40 traits at once. The analysis takes seconds, and pages
then respond in under a second. Results are exact, not approximated.

**Scope limits:** single location, single season. Multi-environment (G×E,
stability) analysis is not implemented.

## Windows app (no Python needed)

1. Open the repository's **Releases** page on GitHub and download `BreederLab-Setup-<version>.exe`.
2. Double-click it. If Windows shows "Windows protected your PC", click **More info → Run anyway**
   (the installer is not code-signed). No administrator rights are needed.
3. Start **BreederLab** from the Start Menu or the desktop icon. It opens in its own window.
   "BreederLab (open in web browser)" in the Start Menu opens it in your browser instead.

Everything runs on your PC. The program listens only on 127.0.0.1, so it is never
reachable from the network, and no data leave the computer. Logs are kept in
`%LOCALAPPDATA%\BreederLab\logs`. Uninstall via Windows Settings → Apps.

Every installer is built on GitHub's Windows machines by `.github/workflows/windows-build.yml`.
Before it is released, the workflow runs the test suite, a self-test of the packaged program, and a
silent install with a self-test of the installed copy (`BreederLab.exe --selftest log.txt`).

## Run from source (developers)

```bash
cd breederlab
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py     # opens http://localhost:8501
```

To run the tests as well:

```bash
pip install -r requirements-dev.txt
pytest                                 # 266 tests (the R ones skip without R), about 3 min
pytest -m "not slow"                   # skip the Monte Carlo tests
```

Tested with Python 3.13, Streamlit 1.68, NumPy 2.5, SciPy 1.18, pandas 3.0
and Plotly 7.2. The target is Python 3.11 or later.

## Using the dashboard

1. **Data.** Upload a CSV or Excel file with one row per plot, or load a
   simulated example. Simulated data are labelled as such on every page and
   in every report. The Data checks tab lists missing values, duplicates,
   non-numeric entries and possible outliers. Nothing is changed unless you
   explicitly convert invalid entries to missing, and that change is logged.
2. **Design & analysis.** Choose CRD, RBD / RCBD, augmented RCBD or alpha lattice, map
   the genotype (or entry), replication, block and check columns, pick traits
   and α, review the layout check, then run. For an augmented design, checks can be
   marked by a column (one or several words), picked from a list, or found
   automatically as the entries grown more than once; the block column is optional.
3. **Results.** A summary across traits; for each trait: ANOVA tables,
   adjusted means, SE(d)/CD, variance components (with method and basis),
   diagnostics and warnings.
4. **Plots.** Ranking of adjusted means ± SE (checks highlighted),
   distributions, values by block (by genotype for a CRD), block effects, residual plots and
   variance components.
5. **Genetic parameters.** GCV, PCV, ECV, h², GA and GAM with their
   classes; choose the variance-component method and selection intensity.
6. **Association.** r_g, r_p (with t-tests), r_e, correlations of adjusted
   means, and path analysis (direct and indirect effects, residual, VIF).
7. **Multivariate.** PCA (scree, biplot, loadings), D² with Tocher clusters
   and trait contributions, Ward clustering with a dendrogram.
8. **Figures.** A catalogue of publication figures in alternative styles:
   correlation (corrplot circles, lower-triangle heatmap, genotypic-above /
   phenotypic-below, lollipop with yield, scatter-plot matrix), PCA (scree,
   biplot, biplot by group with 95% ellipses, biplot by cluster with hulls,
   correlation circle, contributions, cos²), clustering (dendrogram, circular
   dendrogram, clustered heatmap, cluster means, intra/inter-cluster
   distances) and box plots by group. Choose a grouping column (e.g. mutagen
   dose, parent): dose series such as "EMS 0.25% … Gamma 400 Gy" get one hue
   per mutagen shaded by dose. Export at the exact journal column width
   (85/120/175 mm or custom), 300–1200 dpi, fonts embedded as TrueType, with
   the numbers behind each figure as CSV. Tick several figures and download
   them as one ZIP.
9. **Reports.** An Excel workbook (numeric values, sortable means, methods,
   provenance, change log) and a PDF report (methods, per-trait
   interpretation and tables, figures, appendix). Both include the genetic
   parameter, association and multivariate results, using the choices made
   on those pages.

If you change the data or settings after a run, the results are marked as
out of date, and exports are blocked until you re-run.

## Architecture

```
app/                       presentation only (Streamlit)
  streamlit_app.py         entry point, navigation, sidebar status
  state.py                 session state; the analysis dataset is always rebuilt
                           from the untouched upload plus logged changes
  ui.py, views/*.py        pages: Data, Design & analysis, Results, Genetic parameters,
                           Association, Multivariate, Plots, Reports, Methods
breederlab/
  core/                    result types, warnings, provenance, exceptions
  data_processing/         reading files without silent conversion, validation, change log
  experimental_designs/    crd.py, rcbd.py, augmented_rcbd.py, alpha_lattice.py
  statistical_analysis/    least-squares engine, REML, diagnostics
  genetic_parameters/      GCV, PCV, h², GA, selection intensity
  association/             analysis of covariance, correlations, path analysis
  multivariate/            PCA, Mahalanobis D², Tocher, Ward
  services/                the only layer the app calls; arranges engine output
  visualization/           Plotly figures built from results (no statistics)
  reporting/               Excel, PDF, methods text, static figures
desktop/launcher.py        Windows app entry point (local server + native window, --selftest)
packaging/                 PyInstaller spec, Inno Setup installer script, icon
docs/statistical_methods.md, docs/AUDIT.md
tests/                     unit, golden (vs R), property, simulation, app (AppTest)
```

`tests/unit/test_architecture.py` enforces the layer rule: the engine
modules import nothing from Streamlit, Plotly, matplotlib, ReportLab,
openpyxl, services, visualization or reporting.

## How results are verified

| Suite | What it checks |
|---|---|
| `tests/unit` | Exact hand calculations (textbook CRD and RCBD, Federer's augmented formulas); validation, data reading, reports, layer rules |
| `tests/golden` | Independent R 4.3.3 (`lm`/`anova`, `emmeans`, `lme4`, `car`): ANOVA, LS means, every pairwise SE, Tukey non-additivity, studentized residuals, Shapiro–Wilk, Brown–Forsythe |
| `tests/property` | Hypothesis-generated datasets: SS partitions, invariance to affine transforms, row order and relabelling |
| `tests/simulation` | Monte Carlo: unbiased variance components, nominal F-test size |
| `tests/golden/test_adarsh_alpha_lattice.py` | In CI (`validate-adarsh.yml`): the AdarshAlphaLattice R package is installed and run on three datasets; BreederLab must reproduce its ANOVA, adjusted means, SE(m)/SE(d)/CD, CV and GCV/PCV/h²/GA/GAM |
| `tests/app` | Headless end-to-end runs of the dashboard; displayed numbers equal the engine's |

To regenerate the R reference values (requires R with jsonlite, emmeans, lme4 and car):

```bash
python tests/golden/make_data.py
Rscript tests/r_reference/reference.R
```

## Authorship and use of AI

BreederLab was planned, directed and validated by Adarsh Wanwe. Claude (Anthropic) was used as an
assistive tool to write the program code. The author takes full responsibility for the software.

## License and citation

BreederLab is released under the [MIT License](LICENSE) (bundled Liberation Sans
font: SIL Open Font License 1.1). If you use it in published work, please cite it;
GitHub's "Cite this repository" button gives the reference from
[CITATION.cff](CITATION.cff):

> Wanwe, A. (2026). *BreederLab: a statistical analysis platform for plant breeding
> field trials* (Version 0.8.0) [Computer software].
> https://github.com/adarshwanwe/BreederLab

