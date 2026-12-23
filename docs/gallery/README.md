# BreederLab output gallery

Everything on this page was produced by BreederLab itself from a **simulated** alpha-lattice trial
(72 genotypes × 3 replications, incomplete blocks of 6, seven soybean-like traits, genotypes grouped
by mutagen dose and parent). That is why every figure carries the *SIMULATED EXAMPLE DATA* stamp; with
your own data the stamp does not appear.

Regenerate it after changes with `python docs/gallery/make_gallery.py`. The simulated trial is in
[`gallery_trial_SIMULATED.csv`](gallery_trial_SIMULATED.csv), so you can upload it to the
[online app](https://breederlab-adarsh.streamlit.app/) and reproduce every figure.

Figures are shown here as 150 dpi PNG previews. In the app each one downloads as PNG or TIFF (300–1200 dpi)
or vector PDF, SVG or EPS, at single (85 mm), 1.5 (120 mm) or double (175 mm) journal-column width, with
a CSV of the numbers it shows.

## The app

<img src="app_design.png" width="32%" alt="Design page with the trial map"> <img src="app_results.png" width="32%" alt="Results page"> <img src="app_figures.png" width="32%" alt="Figures page">

## Correlation figures

Five ways to show trait associations; choose the phenotypic, genotypic, environmental or genotype-mean matrix.

| | |
| --- | --- |
| <img src="figures/corr_mixed.png" alt="Circles and coefficients (corrplot style)"><br>**Circles and coefficients (corrplot style)**: Circles above the diagonal, sized and coloured by r and left blank when not significant; coefficients below. | <img src="figures/corr_triangle.png" alt="Lower-triangle heatmap with stars"><br>**Lower-triangle heatmap with stars**: Coloured tiles with r and significance stars. |
| <img src="figures/corr_split.png" alt="Genotypic above, phenotypic below"><br>**Genotypic above, phenotypic below**: One matrix with both estimates: r_g in the upper triangle, r_p in the lower. | <img src="figures/corr_dependent.png" alt="Association with one trait (lollipop)"><br>**Association with one trait (lollipop)**: Each trait's correlation with a dependent trait such as seed yield, sorted. |
| <img src="figures/corr_pairs.png" alt="Scatter-plot matrix"><br>**Scatter-plot matrix**: Pairwise scatter of genotype means, distributions and r; up to 8 traits. |  |

## PCA figures

Principal component analysis of adjusted genotype means.

| | |
| --- | --- |
| <img src="figures/pca_scree.png" alt="Scree plot"><br>**Scree plot**: Eigenvalues with the share of variation and the Kaiser line. | <img src="figures/pca_biplot.png" alt="Biplot"><br>**Biplot**: Genotype scores with trait vectors. |
| <img src="figures/pca_biplot_groups.png" alt="Biplot by group with 95% ellipses"><br>**Biplot by group with 95% ellipses**: Colour and shape by grouping columns (e.g. mutagen dose and parent), with ellipses. | <img src="figures/pca_biplot_clusters.png" alt="Biplot by cluster with hulls"><br>**Biplot by cluster with hulls**: Genotypes coloured by cluster, convex hulls and labelled cluster centres. |
| <img src="figures/pca_circle.png" alt="Correlation circle"><br>**Correlation circle**: Traits as vectors of their correlation with the components, coloured by contribution. | <img src="figures/pca_contrib.png" alt="Trait contributions"><br>**Trait contributions**: Contribution of each trait to the leading components. |
| <img src="figures/pca_cos2.png" alt="Quality of representation (cos²)"><br>**Quality of representation (cos²)**: Squared trait–component correlations. |  |

## Clustering figures

Ward and Tocher (Mahalanobis D²) clustering of genotypes.

| | |
| --- | --- |
| <img src="figures/dendro_rect.png" alt="Dendrogram"><br>**Dendrogram**: Ward tree coloured by cluster. | <img src="figures/dendro_circular.png" alt="Circular dendrogram"><br>**Circular dendrogram**: Ward tree drawn around a circle; suits many genotypes. |
| <img src="figures/cluster_heatmap.png" alt="Clustered heatmap"><br>**Clustered heatmap**: Standardised genotype means, rows grouped by cluster, with cluster and group annotations. | <img src="figures/cluster_means.png" alt="Cluster-mean heatmap"><br>**Cluster-mean heatmap**: Cluster means, coloured by standardised deviation. |
| <img src="figures/cluster_distances.png" alt="Intra- and inter-cluster distances"><br>**Intra- and inter-cluster distances**: Average distances within (diagonal) and between clusters (Tocher D² table as a figure). |  |

## Groups figures

Genotype means by any grouping column, such as mutagen dose.

| | |
| --- | --- |
| <img src="figures/trait_by_group.png" alt="Traits by group (box plots)"><br>**Traits by group (box plots)**: Distribution of genotype means per group, e.g. mutagen dose, split by a second column. |  |

## PDF report

A complete written report (about 30 pages for this trial): data identity, methods with references,
and for every trait the interpretation, ANOVA tables, comparisons and variance components; then genetic
parameters, correlations, path analysis, PCA, clustering and all warnings. A matching Excel workbook holds
every table.

| | | |
| --- | --- | --- |
| <img src="report_summary.png" alt="Summary page"><br>Summary and methods | <img src="report_anova.png" alt="ANOVA page"><br>One trait: interpretation, ANOVA, SE and CD | <img src="report_genetic_parameters.png" alt="Genetic parameters page"><br>Genetic parameters |
| <img src="report_correlations.png" alt="Correlations page"><br>Correlations | <img src="report_pca.png" alt="PCA page"><br>PCA with biplot | |

