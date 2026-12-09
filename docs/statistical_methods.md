# BreederLab — statistical methods (engine v0.2.1)

This document covers what is implemented and tested so far: the
least-squares engine, the **RCBD**, and the **augmented RCBD**. Each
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

## 2. RCBD — `experimental_designs/rcbd.py`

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

## 3. Augmented RCBD — `experimental_designs/augmented_rcbd.py`

**Layout.** b blocks. c checks, each once in every block. t tests, each
once in total.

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

## 4. Numerical and reporting safeguards (added after the v0.2.1 audit; see AUDIT.md)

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

## 5. Not yet implemented

Genetic parameters (GCV, PCV, h², GA), association and path analysis,
alpha lattice, diagnostics, multivariate methods, reporting and the UI.

## References

- Burton, G.W. & DeVane, E.H. (1953). *Agron. J.* 45: 478–481.
- Cochran, W.G. & Cox, G.M. (1957). *Experimental Designs*, 2nd ed. Wiley.
- Federer, W.T. (1956). Augmented (or hoonuiaku) designs. *Hawaiian Planters' Record* 55: 191–208.
- Federer, W.T. (1961). Augmented designs with one-way elimination of heterogeneity. *Biometrics* 17: 447–473.
- Gomez, K.A. & Gomez, A.A. (1984). *Statistical Procedures for Agricultural Research*, 2nd ed. Wiley.
- Henderson, C.R. (1953). Estimation of variance and covariance components. *Biometrics* 9: 226–252.
- Searle, S.R. (1971). *Linear Models*. Wiley.
- Searle, S.R., Casella, G. & McCulloch, C.E. (1992). *Variance Components*. Wiley.
