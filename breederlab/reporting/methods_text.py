"""Methods text shared by the UI, the Excel "Methods" sheet and the PDF report.

There is one source of truth per design. Formulas are plain text so they
render identically everywhere. They mirror docs/statistical_methods.md and
the module docstrings.
"""

from breederlab.experimental_designs import alpha_lattice, augmented_rcbd, crd, rcbd

METHODS = {
    "crd": {
        "title": "Completely Randomized Design (CRD)",
        "model": "y_ij = μ + g_i + e_ij,   e_ij ~ iid N(0, σ²e)",
        "effects": [
            "Genotypes: fixed for the ANOVA F-test, means, SE(d) and CD; "
            "random, g_i ~ iid N(0, σ²g), for variance components.",
            "Replication numbers only label the units. They are not in the model.",
        ],
        "formulas": [
            "ANOVA by least squares: variation between genotypes and within genotypes (error).",
            "df: Genotype g−1; Error N−g; Total N−1, with N = Σr_i units.",
            "F(Genotype) = MS_G / MS_E on (g−1, N−g) df.",
            "E(MS_G) = σ²e + k σ²g, k = (N − Σr_i²/N) / (g−1); k = r with equal replication.",
            "σ²e = MS_E;  σ²g = (MS_G − MS_E) / k.",
            "σ²p (plot basis) = σ²g + σ²e;  σ²p (entry-mean basis) = σ²g + σ²e / r (harmonic mean r if unequal).",
            "SE(m_i) = √(MS_E / r_i);  SE(d) = √(MS_E (1/r_i + 1/r_j)) = √(2 MS_E / r) with equal replication;  "
            "CD = t(α/2, N−g) × SE(d).",
            "CV% = 100 √MS_E / grand mean.",
        ],
        "assumptions": list(crd.ASSUMPTIONS),
        "references": [
            "Cochran, W.G. & Cox, G.M. (1957). Experimental Designs, 2nd ed. Wiley.",
            "Gomez, K.A. & Gomez, A.A. (1984). Statistical Procedures for Agricultural Research, 2nd ed. Wiley.",
            "Searle, S.R., Casella, G. & McCulloch, C.E. (1992). Variance Components. Wiley.",
            "Burton, G.W. & DeVane, E.H. (1953). Agronomy Journal 45: 478–481.",
        ],
    },
    "rcbd": {
        "title": "Randomized Complete Block Design (RBD / RCBD)",
        "model": "y_ij = μ + g_i + b_j + e_ij,   e_ij ~ iid N(0, σ²e)",
        "effects": [
            "Blocks: fixed.",
            "Genotypes: fixed for the ANOVA F-test, least-squares means, SE(d) and CD; "
            "random, g_i ~ iid N(0, σ²g), for variance components.",
        ],
        "formulas": [
            "ANOVA by least squares (QR/SVD projections). Sequential SS: Block, then Genotype "
            "(both orders are reported for unbalanced data).",
            "df: Block r−1; Genotype g−1; Error (g−1)(r−1) when balanced.",
            "F(Genotype) = MS_G / MS_E;  F(Block) = MS_B / MS_E.",
            "E(MS_G) = σ²e + k σ²g, where k is computed exactly (Henderson Method III); k = r when balanced.",
            "σ²e = MS_E;  σ²g = (MS_G − MS_E) / k.",
            "σ²p (plot basis) = σ²g + σ²e;  σ²p (entry-mean basis) = σ²g + σ²e / r.",
            "SE(m) = √(MS_E / r);  SE(d) = √(2 MS_E / r);  CD = t(α/2, df_E) × SE(d).",
            "CV% = 100 √MS_E / grand mean.",
        ],
        "assumptions": list(rcbd.ASSUMPTIONS),
        "references": [
            "Cochran, W.G. & Cox, G.M. (1957). Experimental Designs, 2nd ed. Wiley.",
            "Gomez, K.A. & Gomez, A.A. (1984). Statistical Procedures for Agricultural Research, 2nd ed. Wiley.",
            "Henderson, C.R. (1953). Biometrics 9: 226–252.",
            "Burton, G.W. & DeVane, E.H. (1953). Agronomy Journal 45: 478–481.",
        ],
    },
    "augmented": {
        "title": "Augmented design (Federer): augmented RCBD, or augmented CRD without blocks",
        "model": "y_ij = μ + τ_i + β_j + e_ij;  τ split into checks (c−1 df), tests (t−1 df), "
                 "tests vs checks (1 df)",
        "effects": [
            "Blocks and checks: fixed.",
            "Test entries: fixed for adjusted means and comparisons; random, τ ~ iid N(0, σ²g), "
            "for variance components.",
        ],
        "formulas": [
            "Error is estimated from the checks only (Block × Check): df_E = (b−1)(c−1) in the "
            "standard layout. Unreplicated tests are never used as replicates.",
            "Any layout: blocks of unequal size, one or many checks, checks repeated in, missing from or "
            "differing between blocks. Least squares throughout, with df_E = N − entries − blocks + groups of "
            "connected blocks. Without blocks (augmented CRD) the block term is dropped, values are not "
            "adjusted, and MS_E is the variation between plots of the same check.",
            "ANOVA I (treatments adjusted): Block (ignoring treatments); Treatment (eliminating "
            "blocks) = Check + Test vs Check + Test (adjusted for blocks, checks, test-vs-check).",
            "ANOVA II (blocks adjusted): Treatment (ignoring blocks) = Check + Test + Test vs "
            "Check; Block (eliminating treatments).",
            "Every F-test uses MS_E on df_E.",
            "Standard layout: adjusted test mean = y − r_j, where r_j = (mean of checks in block j) − (mean of all check plots).",
            "Standard layout SE(d): two checks √(2MS_E/b); two tests, same block √(2MS_E); two tests, different "
            "blocks √(2MS_E(1+1/c)); test vs check √(MS_E(1+1/b+1/c−1/(bc))). The engine computes "
            "them pair by pair from the least-squares covariance.",
            "σ²g (tests, default) = (MS_T,adj − MS_E) / k, with k from Henderson Method III "
            "(k < 1). The k = 1 and unadjusted conventions are also reported for comparison.",
            "σ²p = σ²g + σ²e (single-plot basis).  CV% = 100 √MS_E / grand mean of all plots.",
        ],
        "assumptions": list(augmented_rcbd.ASSUMPTIONS),
        "references": [
            "Federer, W.T. (1956). Hawaiian Planters' Record 55: 191–208.",
            "Federer, W.T. (1961). Biometrics 17: 447–473.",
            "Henderson, C.R. (1953). Biometrics 9: 226–252.",
            "Searle, S.R. (1971). Linear Models. Wiley.",
        ],
    },
    "alpha": {
        "title": "Alpha lattice (resolvable incomplete block design)",
        "model": "y_ijk = μ + ρ_j + β_k(j) + g_i + e_ijk   (incomplete blocks k nested in replications j)",
        "effects": [
            "Replications: fixed (intra-block ANOVA and BLUEs); random in the AdarshAlphaLattice / "
            "agricolae PBIB.test REML model used for the default adjusted means and error variance.",
            "Incomplete blocks within replications: fixed in the intra-block ANOVA; random in REML "
            "(recovery of inter-block information).",
            "Genotypes: fixed for F-tests and adjusted means (BLUEs); random for σ²g, BLUPs and heritability.",
        ],
        "formulas": [
            "Intra-block ANOVA by least squares: Replication, Block(rep) ignoring genotypes, Genotype adjusted "
            "for blocks, Error; and the reverse order for Block(rep) eliminating genotypes.",
            "Default (AdarshAlphaLattice convention): adjusted means, their SE and the error variance σ²e from "
            "REML with replications and blocks random, i.e. lme(y ~ genotype, random = ~1 | replication/block). "
            "The genotype MS is the Wald F × σ²e. SE(m) is the mean SE of the adjusted means, SE(d) is the mean "
            "pairwise SE, and CD = t(α/2, intra-block error df) × SE(d).",
            "σ²g from REML with genotypes random (replications fixed, blocks random), and σ²p = σ²g + σ²e.",
            "BLUEs (replications fixed, blocks random) and BLUPs with prediction error variances are also given.",
            "Generalised heritability: Cullis et al. (2006) H² = 1 − v̄_BLUP/(2σ²g); Piepho & Möhring (2007) "
            "H² = σ²g/(σ²g + v̄_BLUE/2).",
            "Efficiency relative to RCBD = (2·MS_E(RCBD)/r) / v̄_BLUE.",
            "REML: profile restricted likelihood, maximised numerically; boundary estimates (variance = 0) are "
            "flagged. F-tests come from the least-squares intra-block ANOVA.",
        ],
        "assumptions": list(alpha_lattice.ASSUMPTIONS),
        "references": [
            "Patterson, H.D. & Williams, E.R. (1976). Biometrika 63: 83–92.",
            "Patterson, H.D. & Thompson, R. (1971). Biometrika 58: 545–554.",
            "Cullis, B.R., Smith, A.B. & Coombes, N.E. (2006). JABES 11: 381–393.",
            "Piepho, H.-P. & Möhring, J. (2007). Genetics 177: 1881–1888.",
            "de Mendiburu, F. agricolae: Statistical Procedures for Agricultural Research (PBIB.test).",
            "Wanwe, A. AdarshAlphaLattice R package (github.com/adarshwanwe/AdarshAlphaLattice), the reference "
            "implementation BreederLab is tested against.",
        ],
    },
}

GENETIC_PARAMETERS_TEXT = [
    "GCV = 100·√σ²g/x̄, PCV = 100·√σ²p/x̄, ECV = 100·√σ²e/x̄ (Burton 1952; Burton & DeVane 1953).",
    "Broad-sense heritability h² = σ²g/σ²p (Lush 1940; Hanson et al. 1956) on the basis stated in the table "
    "(plot or entry mean).",
    "Genetic advance GA = k·√σ²p·h² and GAM = 100·GA/x̄ (Johnson et al. 1955). k = 2.06 for 5% selection by "
    "convention; other proportions use k = φ(z)/p. The exact finite-population value from normal order "
    "statistics is available on request.",
    "x̄ = grand mean (CRD, RCBD, alpha lattice), or the mean of adjusted test-entry means (augmented RCBD), i.e. the "
    "population whose σ²g was estimated.",
    "Classes: GCV/PCV <10% low, 10–20% moderate, >20% high (Sivasubramanian & Madhavamenon 1973); h² <30% low, "
    "30–60% moderate, >60% high (Robinson et al. 1949); GAM <10% low, 10–20% moderate, >20% high (Johnson et al. 1955).",
    "A negative σ²g is reported but used as 0 in GCV, h² and GA. If σ²p ≤ 0, nothing is computed for the trait.",
]

ASSOCIATION_TEXT = [
    "Genotypic, phenotypic and environmental (co)variances come from a multivariate analysis of covariance "
    "on plots with all selected traits observed (listwise): Σg = (M_G − M_E)/k, Σe = M_E, Σp = Σg + Σe, with "
    "M = mean cross-product matrices of the genotype and error terms and k the exact EMS coefficient "
    "(Searle 1961; Johnson, Robinson & Comstock 1955).",
    "r_g = σg(ij)/√(σ²g(i)σ²g(j)), and likewise r_p and r_e. r_p is tested with t on n_g − 2 df. r_g has no exact "
    "test and is reported without a p-value. |r_g| > 1 is flagged, never clipped.",
    "Pearson correlations of adjusted genotype means are also given (test entries only in augmented designs).",
    "Path analysis (Wright 1921; Dewey & Lu 1959): direct effects p solve R_xx·p = r_xy, indirect effect of x_i "
    "via x_j = r_ij·p_j, residual = √(1 − Σ p_i·r_iy). It is refused for matrices that are not positive "
    "definite or have |r| > 1. Multicollinearity (condition number > 30, VIF > 10) is flagged.",
]

MULTIVARIATE_TEXT = [
    "PCA of adjusted genotype means, standardised (correlation matrix) by default; eigenvalues, % variance, "
    "loadings, scores and biplot (Gabriel 1971). The largest loading of each component is made positive.",
    "Mahalanobis D² between genotype means with the error dispersion matrix W (Mahalanobis 1936; Rao 1952). "
    "Requires error df ≥ number of traits.",
    "Tocher's clustering (Rao 1952): threshold θ = largest nearest-neighbour D²; a genotype joins a cluster while "
    "the average intra-cluster D² stays ≤ θ. Intra- and inter-cluster D² are averages over pairs.",
    "Ward's minimum-variance clustering (Ward 1963; = R hclust 'ward.D2') on standardised Euclidean distance or "
    "on D. Trait contribution to divergence by Singh's (1981) ranking on Rao-transformed variables.",
]

DIAGNOSTICS_TEXT = [
    "Tukey's one-degree-of-freedom test for non-additivity: squared fitted values are added "
    "after all model terms and tested on (1, df_E − 1) df (Tukey 1949). Not applicable to a CRD (one factor).",
    "Shapiro–Wilk test on internally studentized residuals r* = e / √(MS_E (1 − h)), using "
    "only plots with leverage h < 1 (Shapiro & Wilk 1965).",
    "Brown–Forsythe test of equal residual variance across blocks (median-centred Levene; "
    "Brown & Forsythe 1974). In a CRD: across genotypes with at least 3 observations.",
    "These are screening tests with limited power when error df are few. A non-significant "
    "result does not show that an assumption holds.",
]

DATA_HANDLING_TEXT = [
    "Uploaded files are read as text. Only the declared missing-value codes are treated as "
    "missing, and the number converted in each column is reported.",
    "A column is numeric only if every non-missing entry parses as a number. Non-numeric "
    "entries in trait columns are listed as invalid observations and are never coerced "
    "silently. Converting them to missing requires an explicit, logged action.",
    "For each trait, plots with a missing value are excluded from that trait's analysis "
    "only. The original data are never modified.",
    "Possible outliers (|robust z| > 3.5; Iglewicz & Hoaglin 1993) are flagged for checking "
    "and never removed.",
]
