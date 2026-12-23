# BreederLab — statistical methods (engine v0.8.0)

This document covers what is implemented and tested so far: the
least-squares engine, the **CRD**, the **RCBD** (also called RBD), the
**augmented RCBD** and the **alpha lattice**. Each
formula below is implemented in the module named, and the tests listed
check it.

---

## 1. Least-squares engine — `statistical_analysis/linear.py`

**Sequential (Type I) sums of squares.** For ordered terms T₁…Tₘ, let Pₖ
be the orthogonal projector onto col(1, X₁, …, Xₖ). Then

    SS(Tₖ | 1, T₁…Tₖ₋₁) = y′(Pₖ − Pₖ₋₁)y,   df = rank(Pₖ) − rank(Pₖ₋₁)

Each Xₖ is orthogonalised against the current basis (twice), and an
orthonormal basis Qₖ comes from an SVD with a rank tolerance. So
SSₖ = ‖Qₖ′y‖². The engine never forms X′X and never uses the
correction-factor formula Σy² − (Σy)²/N, so there is no catastrophic
cancellation. "Adjusted" SS for a term are its sequential SS when it is
entered last.

**Henderson Method III EMS coefficient.** If a term has random effects
u ~ (0, σ²ᵤI) with incidence matrix Z, then

    E(MSₖ) = σ²ₑ + kσ²ᵤ,   k = ‖Qₖ′Z‖²_F / dfₖ

This holds provided all fixed effects are fitted before term k
(Henderson 1953; Searle, Casella & McCulloch 1992 §5.5).
Tests: `k = r` for a balanced RCBD, and Searle's one-way closed form
k = (N − Σnᵢ²/N)/(a − 1).

**LS means.** An over-parameterised X is used with b = X⁺y. For estimable L,
L b and σ²L(X′X)⁺L′ do not depend on which g-inverse is used.
Estimability is checked numerically (‖L − LX⁺X‖ ≈ 0). A quantity that
is not estimable is reported as NaN, never as a number.

---

## 2. CRD — `experimental_designs/crd.py`

**Layout.** g genotypes allotted completely at random to N homogeneous units
(pots, plates, plots). Genotype i has rᵢ units; the rᵢ may differ. There are no
blocks. A replication or pot number is optional: it is used only to detect
duplicated rows and never enters the model. If the replications were field
blocks, the design is an RCBD (section 3).

**Model.** yᵢⱼ = μ + gᵢ + eᵢⱼ, with eᵢⱼ ~ iid N(0, σ²ₑ). Genotypes are fixed for
the ANOVA, means and CD, and random for variance components.

| Source | df | E(MS), genotype random |
|---|---|---|
| Genotype | g − 1 | σ²ₑ + kσ²g |
| Error | N − g | σ²ₑ |
| Total | N − 1 | |

F(Genotype) = MS_G/MS_E on (g − 1, N − g) df, and
k = (N − Σrᵢ²/N)/(g − 1), which is r with equal replication.

**Variance components.** σ²ₑ = MS_E; σ²g = (MS_G − MS_E)/k; σ²p = σ²g + σ²ₑ (plot
basis) or σ²g + σ²ₑ/r (entry-mean basis; harmonic-mean r if unequal). A negative
σ²g is reported unaltered and flagged.

**Means.** SE(mᵢ) = √(MS_E/rᵢ), SE(d) = √(MS_E(1/rᵢ + 1/rⱼ)) = √(2MS_E/r) with
equal replication, CD = t(α/2, N − g)·SE(d), CV% = 100√MS_E / grand mean. With
unequal replication the mean, minimum and maximum SE(d) and CD are tabulated.

**Diagnostics.** Shapiro–Wilk as for the other designs. Brown–Forsythe compares
genotypes instead of blocks and uses only genotypes with rᵢ ≥ 3: with two units
both absolute deviations from the median are equal, so the statistic is
meaningless. Tukey's non-additivity test needs two factors and does not apply.

**Tests.**
- Exact rational hand calculation, equal and unequal replication.
- R `lm`/`anova`, `emmeans` (means, SEs and every pairwise SE), `rstandard`,
  `shapiro.test`, `car::leveneTest`; `lme4` REML when balanced and positive;
  `manova` for the multi-trait analysis.
- SS_E(CRD) = SS_E(RCBD) + SS_Block on the same table.
- Monte Carlo unbiasedness of σ²g and σ²ₑ and nominal 5% size of the F-test, equal
  and unequal replication.

---

## 3. RCBD (RBD) — `experimental_designs/rcbd.py`

**Model.** yᵢⱼ = μ + gᵢ + bⱼ + eᵢⱼ, with eᵢⱼ ~ iid N(0, σ²ₑ).

| Effect | ANOVA, means, CD | Variance components |
|---|---|---|
| Block | fixed | fixed |
| Genotype | fixed | random, gᵢ ~ iid N(0, σ²g) |

**ANOVA** (balanced; g genotypes, r blocks)

| Source | df | E(MS), genotype random |
|---|---|---|
| Block | r − 1 | — |
| Genotype | g − 1 | σ²ₑ + rσ²g |
| Error | (g − 1)(r − 1) | σ²ₑ |
| Total | gr − 1 | |

F(Genotype) = MS_G/MS_E on (g − 1, (g − 1)(r − 1)) df. Its error term is
always the plot residual.

**Unbalanced (missing plots).** Least squares is used. Genotype is reported
eliminating blocks, and the reverse order is reported as well. k comes from
Henderson III, not from assuming k = r. A design that becomes disconnected
gets a BLOCKING flag, and its non-estimable means are reported as NaN.

**Variance components**

    σ²ₑ = MS_E
    σ²g = (MS_G − MS_E)/k
    σ²p = σ²g + σ²ₑ        (plot basis, Burton & DeVane 1953)
    σ²p = σ²g + σ²ₑ/r      (entry-mean basis; harmonic-mean r if unbalanced)

Both bases are returned, each labelled. A negative σ²g is reported
unaltered and flagged. Its truncated value (0) is stored separately.

**Means.** SE(m) = √(MS_E/r), SE(d) = √(2MS_E/r),
CD = t(α/2, df_E)·SE(d), and CV% = 100√MS_E / grand mean.

**Assumptions.** One plot per genotype per block. Additivity (G×B is
confounded with error). Independent, normal, homoscedastic errors.
Randomisation within blocks. Single-environment σ²g includes σ²GE.

**Tests.**
- Exact rational hand calculation (Gomez & Gomez 1984 correction-factor method).
- R `lm`/`anova`, both orders.
- `emmeans` LS means, SEs and every pairwise SE.
- `lme4` REML (equals the ANOVA estimator for balanced, positive cases).
- Monte Carlo unbiasedness of σ²g and σ²ₑ, balanced and unbalanced.
- Nominal 5% size of the genotype F-test.
- Hypothesis invariants (SS partition, affine, permutation and relabelling).

---

## 4. Augmented RCBD — `experimental_designs/augmented_rcbd.py`

**Standard layout.** b blocks. c checks, each once in every block. t tests, each
once in total. The tests can be any unreplicated material: germplasm accessions,
breeding lines, mutants, hybrids, clones.

**Other layouts.** The same least-squares analysis covers them, and each departure is
flagged. The error df is always N − (c + t) − b + (number of connected groups of blocks).
- Blocks with any number of tests, equal or not.
- Any number of checks from one upwards. One check grown once per block leaves no error
  df; the app says so and offers the remedies (no blocks, more checks, or repetition
  within blocks). With checks repeated in a block, MS_E pools within-block variation
  with Block × Check.
- Checks missing from some blocks, or different checks in different blocks, as long as
  shared checks link the blocks. Unlinked groups are BLOCKING (NOT_CONNECTED).
- Blocks without checks: their tests stay in the ANOVA, but their adjusted means are not
  estimable and are reported as missing. LS means average over the linked blocks.
- No blocks (augmented CRD): one-way model. MS_E is the variation between plots of the
  same check, adjusted means equal raw means, and field trends go into the error.

**Computation.** Entries are absorbed (`statistical_analysis/absorption.py`): sweeping out
entry means leaves information only in replicated entries, so the cost is O(n b²) instead of
O(n v²). 5,000 accessions take well under a second. SS(Test) = ‖(M₀ − M₁)y‖², where M₀ and
M₁ are the residual projections before and after tests; tr(Z′(P₁ − P₀)Z) = tr(Z′Z) − ‖Q₀′Z‖²
gives the exact k. Checked against a dense fit on 60 random irregular layouts and against
R `lm`/`emmeans` on four (`tests/golden/data/augflex_*.csv`).

**Model.** yᵢⱼ = μ + τᵢ + βⱼ + eᵢⱼ. τ is split into checks (c − 1 df),
tests (t − 1) and tests vs checks (1).
Blocks and checks are fixed. Tests are fixed for adjusted means and random
for variance components.

**Error.** It comes from the checks only (Block × Check):
df_E = N − b − (c + t) + 1 = (b − 1)(c − 1).
Tests are unreplicated and are never used as replicates.

**ANOVA I (treatments adjusted).** Sequential order: Block → Check →
Test vs Check → Test.
- Block (ignoring treatments)
- Treatment (eliminating blocks), split into:
  - Check
  - Test vs Check
  - Test (eliminating blocks, checks and test-vs-check)
- Error, Total

**ANOVA II (blocks adjusted).** Sequential order: Test vs Check → Check →
Test → Block.
- Treatment (ignoring blocks), split into Check, Test and Test vs Check.
  These are orthogonal, classical between- and within-group SS, and stay
  orthogonal even when check plots are missing.
- Block (eliminating treatments)
- Error, Total

Every F-test uses MS_E on df_E.

**Adjusted means.** These are LS means. With complete checks they equal
Federer's form:

    r̂ⱼ = (mean of checks in block j) − (mean of all check plots)
    adjusted test value = yₜⱼ − r̂ⱼ
    check means are unchanged

**SE of differences** (standard layout; Federer 1956)

| Comparison | SE(d) |
|---|---|
| two checks | √(2MS_E/b) |
| two tests, same block | √(2MS_E) |
| two tests, different blocks | √(2MS_E(1 + 1/c)) |
| test vs check | √(MS_E(1 + 1/b + 1/c − 1/(bc))) |

The engine computes them pair by pair from the LS covariance. This stays
valid for irregular layouts, where the mean, min and max are reported.

**Variance components of tests.** Three conventions are returned, each
labelled:

1. **Default: adjusted, exact k.** MS_T is Test (eliminating blocks, checks
   and TvC), and σ²g = (MS_T − MS_E)/k, with k from Henderson III.
   **k < 1**, because fitting blocks first absorbs part of the test-to-test
   variation. Examples: b = 6, c = 3, t = 30 gives k = 0.892, and
   b = 12, c = 3, t = 144 gives k = 0.9385. Monte Carlo confirms this
   estimator is unbiased.
2. **Conventional: adjusted, k = 1.** σ²g = MS_T − MS_E. This is kept for
   comparison with calculations that assume k = 1. Its expectation is
   k·σ²g, so it is biased downward. Monte Carlo confirms this.
3. **Unadjusted.** MS among raw test values (ignoring blocks). Its
   expectation includes fixed block effects, so it is upwardly biased when
   blocks differ.

In all three, σ²p = σ²g + σ²ₑ (single-plot basis).

**Validation flags**

| Condition | Result |
|---|---|
| Fewer than 2 checks, fewer than 2 blocks, or no tests | error raised |
| Check missing from a block | WARNING; least squares used, pair-specific SEs |
| Block with no checks | BLOCKING; its tests are not estimable, reported as NaN |
| Replicated test, or check repeated within a block | WARNING |
| Error df < 10 | WARNING |

**Tests.**
- Federer hand formulas (error = Block × Check interaction, block effects,
  adjusted means, four SEs).
- R `lm`/`anova` in both orders, classical partitions and `emmeans` pairwise
  SEs on three layouts: standard, thesis-sized (3 × 144 × 12) and a missing
  check plot.
- Hypothesis invariants.
- Monte Carlo bias of all variance-component conventions.

---

## 5. Numerical and reporting safeguards (added after the v0.2.1 audit; see AUDIT.md)

* **Rounding floor.** Any sum of squares ≤ n(10³ ε max|y|)² is set to exactly 0, where
  ε = 2.2·10⁻¹⁶. If the residual SS is at this floor, the trait is flagged
  ZERO_ERROR_VARIANCE (BLOCKING). If the total SS is at it, the trait is flagged
  CONSTANT_TRAIT. In either case F-tests, SE(d), CD and residual diagnostics are not
  reported, and sign-of-noise "negative variance" flags are suppressed. Real variation
  down to about 10⁻⁹ max|y| per plot lies far above the floor.
* **Negative phenotypic variance.** With the exact coefficient k < 1 (augmented tests),
  σ²p = σ²g + σ²e can be negative. This is flagged NEGATIVE_SIGMA2_P (BLOCKING): no
  heritability, PCV or genetic advance may be derived from it.
* **Replicated test entries** (non-standard augmented layout) have no single block.
  Every pair involving one is reported as a separate class, "pairs involving replicated
  tests", and never as a same-block or different-block pair.
* **Report interpretation** states only tests of adjusted effects. A row "ignoring" other
  terms still contains their effects, so it is never interpreted. For blocks, the
  interpretation uses Block (eliminating treatments/genotypes).
* **Estimability** is checked for all LS means in one batch (X⁺X formed once).

## 6. Alpha lattice — `experimental_designs/alpha_lattice.py`, `statistical_analysis/reml_blocks.py`

Resolvable incomplete-block design: r replications, each split into incomplete blocks;
every genotype once per replication. Single location.

* **Intra-block analysis** (Henderson Method III by sequential least squares): Rep → Block(Rep)
  → Genotype (genotypes adjusted for blocks) and Rep → Genotype → Block(Rep). Exact EMS
  coefficient k = ‖Q′Z‖²_F / df for σ²g.
* **REML** (profile likelihood; genotypes are absorbed, so the matrices have the size of the number of
  incomplete blocks, up to 2,500; same likelihood as the dense `reml.py`, which the tests compare it with):
  genotypes fixed (BLUEs and their
  covariance) and genotypes random (σ²g, BLUPs, PEV). Block variance on the boundary (0) is flagged.
  Cullis H² = 1 − v̄_BLUP/(2σ²g); Piepho–Möhring H² = σ²g/(σ²g + v̄_BLUE/2). Efficiency
  relative to RCBD = (2·MSE_RCBD/r) / v̄_BLUE, where v̄_BLUE is the mean variance of a BLUE difference.
* **Default output = the AdarshAlphaLattice convention**, which follows agricolae
  `PBIB.test(method = "REML")`: `lme(y ~ genotype, random = ~1 | rep/block)` (replications
  random). Adjusted means = genotype fixed effects of that model; SE(d) = mean of all pairwise
  SEs; CD = t(α/2; intra-block error df) × SE(d); Error MS = σ²e of that model; Genotype MS =
  Wald F × σ²e. σ²g comes from `lmer(y ~ rep + (1|genotype) + (1|rep:block))`; H² = σ²g/(σ²g + σ²e);
  GA = k·√σ²p·H². Agreement with the package is checked in CI to 1e-5 relative (BLUPs and σ²g
  to the stopping tolerance of lme4's default optimiser, which the package uses; BreederLab
  optimises further and reaches an equal or higher REML likelihood).
* Alternatives offered: REML residual σ²e, entry-mean basis, and intra-block ANOVA (exact k).

## 7. Genetic parameters — `genetic_parameters/variability.py`

From the selected variance-component row (default: first listed for the design), using its
σ²g, σ²e and σ²p, whose basis (single plot or entry mean) is stated in the table;
GCV = 100√σ²g/x̄, PCV = 100√σ²p/x̄, ECV = 100√σ²e/x̄; h² = σ²g/σ²p; GA = k·√σ²p·h²;
GAM = 100·GA/x̄. k = 2.06 by default (5%, Lush); for another proportion p, k = φ(z_p)/p; optionally
the exact expected standardised mean of the best m of N normal order statistics (finite population).
x̄ is the trial mean (augmented: mean of adjusted test means). Classes: GCV, PCV and GAM (%) low < 10,
moderate 10–20, high > 20; h² low < 0.30, moderate 0.30–0.60, high > 0.60. Not computed when σ²p ≤ 0 or
x̄ ≤ 0; a negative σ²g is reported as estimated and set to 0 only with a flag.

## 8. Association — `association/`

Multivariate analysis of covariance with the same model and term order as the univariate
analysis (CRD: Genotype; RCBD: Genotype after Block; augmented: Test after Block, Check, Test vs check; alpha:
Genotype after Rep and Block(Rep)), on plots complete for all selected traits (listwise; flagged).
Mean cross-product matrices M_G and M_E; Σg = (M_G − M_E)/k with the same exact k; Σp = Σg + Σe.
r_g, r_p, r_e from these; |r_g| > 1 is flagged, not truncated; r_p tested by t on n_g − 2 df; no
exact test for r_g. Correlations of adjusted means are also given.
Path analysis (Dewey & Lu 1959): p = R_xx⁻¹ r_xy, indirect effects r_ij p_j, residual √(1 − R²).
Refused when R_xx is not positive definite or R² > 1; flagged when the condition number > 30 or
VIF > 10, or when a direct effect exceeds 1.

## 9. Multivariate — `multivariate/`

PCA of adjusted genotype means by SVD (standardised by default); signs fixed so the largest
|loading| of each PC is positive. Mahalanobis D² between genotype means with the error covariance
Σe (Rao's transformation via Cholesky), so D² is invariant to trait scale. Tocher: θ = the
largest nearest-neighbour D²; a genotype joins a cluster while the average D² within the cluster
stays ≤ θ. Ward (scipy, = R hclust ward.D2) on standardised Euclidean distance or on √D².
Trait contribution (Singh 1981): the share of genotype pairs for which each trait ranks first in
the transformed differences.

## 10. Quantities drawn in the publication figures — `multivariate/pca.py`, `visualization/publication.py`

* Trait–component correlation (correlation circle) = Pearson correlation of the trait means with the
  component scores; for a standardised PCA this equals loading × √eigenvalue (FactoMineR `var$coord`).
  cos² = its square (rows sum to 1 over all components). Contribution (%) = 100 × loading²
  (columns sum to 100; FactoMineR `var$contrib`). Checked against Adarsh's soybean M2 FactoMineR output
  (147 genotypes, 14 traits): eigenvalues, loadings, contributions and scores agree to the 3 decimals
  of the saved tables (scores after FactoMineR's n rather than n − 1 scaling); Ward k = 5 gives the
  identical partition to R `hclust(dist(scale(X)), "ward.D2")`.
* Biplot arrows are loadings scaled by 0.85 × min(max|score| / max|loading|) over the two axes (the
  factor is printed in the caption). Group ellipses: normal-theory 95% region, radius √(2 F₀.₉₅(2, n − 1))
  as ggplot2 `stat_ellipse(type = "norm")`; not drawn for checks or groups of fewer than 5 genotypes.
* Clustered heatmap: z = (mean − trait mean)/SD over genotypes, capped at ±3 for colour only (values
  in the exported CSV are not capped); rows grouped by cluster and ordered within cluster by Ward;
  traits ordered by Ward clustering of the z-score columns. Cluster-mean heatmap: colour = z of the
  cluster means across clusters, label = cluster mean.
* Scatter-plot matrix: r and its t-test (n − 2 df) are computed from the plotted genotype means.

## 11. Not implemented

Multi-environment trials (G×E, stability), row–column designs, spatial models, marker-based
analyses (GWAS, genomic prediction).

## References

- Burton, G.W. & DeVane, E.H. (1953). *Agron. J.* 45: 478–481.
- Cullis, B.R., Smith, A.B. & Coombes, N.E. (2006). *J. Agric. Biol. Environ. Stat.* 11: 381–393.
- Dewey, D.R. & Lu, K.H. (1959). *Agron. J.* 51: 515–518.
- Johnson, H.W., Robinson, H.F. & Comstock, R.E. (1955). *Agron. J.* 47: 314–318.
- Patterson, H.D. & Williams, E.R. (1976). *Biometrika* 63: 83–92.
- Piepho, H.-P. & Möhring, J. (2007). *Genetics* 177: 1881–1888.
- Rao, C.R. (1952). *Advanced Statistical Methods in Biometric Research*. Wiley.
- Singh, D. (1981). *Indian J. Genet.* 41: 237–245.
- Cochran, W.G. & Cox, G.M. (1957). *Experimental Designs*, 2nd ed. Wiley.
- Federer, W.T. (1956). Augmented (or hoonuiaku) designs. *Hawaiian Planters' Record* 55: 191–208.
- Federer, W.T. (1961). Augmented designs with one-way elimination of heterogeneity. *Biometrics* 17: 447–473.
- Gomez, K.A. & Gomez, A.A. (1984). *Statistical Procedures for Agricultural Research*, 2nd ed. Wiley.
- Henderson, C.R. (1953). Estimation of variance and covariance components. *Biometrics* 9: 226–252.
- Searle, S.R. (1971). *Linear Models*. Wiley.
- Searle, S.R., Casella, G. & McCulloch, C.E. (1992). *Variance Components*. Wiley.

## Large trials

The calculations are exact at every size; nothing is sampled or approximated. What changes is only how they
are organised:

* Genotypes are absorbed (swept out) in all four designs, instead of fitting one column per genotype.
  Traits recorded on the same plots share one decomposition.
* SE(d) over all pairs of genotypes (mean, minimum, maximum) is computed in slices of pairs. The table of
  every pair, `extra["se_d_pairs"]`, is kept for up to 200 genotypes.
* Tocher and Ward clustering work on coordinates, without the n × n distance matrix, and give the same
  clusters. The D² matrix itself is offered for up to 1,000 genotypes (300 in the Excel report).
* With more than 100 clusters, the table of inter-cluster distances holds the 100 largest.
* Figures change form when points or names could no longer be read, and say so.

`tests/unit/test_large_trials.py` checks each of these against the direct method on small random layouts.
