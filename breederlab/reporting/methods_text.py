"""Methods text shared by the UI, the Excel "Methods" sheet and the PDF report.

There is one source of truth per design. Formulas are plain text so they
render identically everywhere. They mirror docs/statistical_methods.md and
the module docstrings.
"""

from breederlab.experimental_designs import augmented_rcbd, rcbd

METHODS = {
    "rcbd": {
        "title": "Randomized Complete Block Design (RCBD)",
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
        "title": "Augmented Randomized Complete Block Design (Federer)",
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
            "ANOVA I (treatments adjusted): Block (ignoring treatments); Treatment (eliminating "
            "blocks) = Check + Test vs Check + Test (adjusted for blocks, checks, test-vs-check).",
            "ANOVA II (blocks adjusted): Treatment (ignoring blocks) = Check + Test + Test vs "
            "Check; Block (eliminating treatments).",
            "Every F-test uses MS_E on df_E.",
            "Adjusted test mean = y − r_j, where r_j = (mean of checks in block j) − (mean of all check plots).",
            "SE(d): two checks √(2MS_E/b); two tests, same block √(2MS_E); two tests, different "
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
}

DIAGNOSTICS_TEXT = [
    "Tukey's one-degree-of-freedom test for non-additivity: squared fitted values are added "
    "after all model terms and tested on (1, df_E − 1) df (Tukey 1949).",
    "Shapiro–Wilk test on internally studentized residuals r* = e / √(MS_E (1 − h)), using "
    "only plots with leverage h < 1 (Shapiro & Wilk 1965).",
    "Brown–Forsythe test of equal residual variance across blocks (median-centred Levene; "
    "Brown & Forsythe 1974).",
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
