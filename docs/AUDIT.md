# BreederLab — independent audit report

**Audited version:** v0.2.0 (git baseline `04298e4`). **Fixed version:** v0.2.1.
**Date:** 2026-12-10.

## Method

Each area was probed with targeted scripts. A suspected defect was accepted only after it
reproduced. It was then captured as a regression test in `tests/audit/` and run against the
unmodified baseline to show it failing (`docs/audit_evidence/baseline_04298e4_audit_tests.txt`:
16 defect tests failed, 3 control tests passed). After the fixes, the same tests and the full
suite pass (`docs/audit_evidence/fixed_v0.2.1_audit_tests.txt`; full suite 120/120). Statistical
results are still checked against independent R 4.3.3 (`lm`/`anova`, `emmeans`, `lme4`, `car`),
which is re-run into a temporary directory during the test suite.

## Defects found and fixed

| ID | Area | Defect (demonstrated) | Fix |
|---|---|---|---|
| D1 | Numerical / statistical | Perfectly additive data: MS_E = 7.9e-30 (rounding noise) gave **F = 6.3e29, p = 7e-89, no warning**. A constant trait gave a meaningless F = 0.40 and a spurious NEGATIVE_SIGMA2_G (−2e-31). | SS below a rounding floor n(10³ε·max\|y\|)² are set to exactly 0. ZERO_ERROR_VARIANCE / CONSTANT_TRAIT (BLOCKING) are raised, and no F, SE, CD or diagnostics are reported. Control tests show real variation (sd 1e-6 at \|y\|≈12; sd 1e-3 at 1e6) is still analysed. |
| D2 | Statistical | Augmented tests with exact k < 1: σ²p = σ²g + σ²e was **negative (−0.067)** and only σ²g was flagged. Heritability built on it would be meaningless. | NEGATIVE_SIGMA2_P (BLOCKING) for any variance-component row with σ²p < 0. |
| D3 | Statistical interpretation | The PDF interpretation reported "Block (ignoring treatments): statistically significant". That row contains treatment effects and is not a test of blocks. The same applied to unbalanced RCBD. | Interpretation states only adjusted tests. Blocks use Block (eliminating treatments/genotypes). |
| D4 | Design / edge case | A test entry occurring in two blocks was classed by its first block. Pairs were mislabelled "same block" / "different blocks" (4 vs the correct 3 same-block pairs). | Replicated tests are excluded from the standard classes and reported as "pairs involving replicated tests". SEs are computed in vectorised form. |
| D5 | Validation | Using one column for two roles (genotype = block) crashed with a raw pandas `ValueError: Grouper ... not 1-dimensional`. | `require_distinct` raises a clear SpecificationError for duplicate roles and for trait/factor overlap (RCBD and augmented). |
| D6 | Data validation | Text entries "inf", "-Infinity" were **accepted as numbers**. They were not listed as invalid observations (only flagged as outliers) and were then dropped silently as "non-finite". | Non-finite parses count as invalid observations, listed for correction. Explicit conversion turns them into missing values. |
| D7 | Input | A single-column CSV was rejected with a misleading "Duplicate column names" error (free delimiter sniffing mis-split it). | Delimiter sniffed among `, ; tab \|` only, with fallback `,`. |
| D8 | Security | **Excel formula injection.** Labels or filenames beginning with "=" were written as live formulas (5 formula cells, including a DDE payload `=cmd\|' /C calc'!A0`). | All text cells are forced to string type. The test asserts zero formula cells and that labels are preserved verbatim. |
| D9 | Security | **CSV injection** in the means download (labels starting with `= + - @`). | `services.safe_csv` prefixes such text cells with an apostrophe (OWASP guidance). Numeric columns are untouched. |
| D10 | Security / robustness | **PDF build crashed** on a label "<b>bold" (ReportLab markup parsing). "&" and "<" in labels or project names could inject markup. "$...$" labels were parsed as TeX by matplotlib. | All user text is XML-escaped before entering Paragraphs. matplotlib `text.parse_math = False`. |
| D11 | Security | **HTML injection.** The uploaded filename was rendered unescaped inside `unsafe_allow_html` in the sidebar (`<img src=x onerror=...>`). User text in Markdown (captions, warnings) could embed remote images or links. | `html.escape` in every raw-HTML helper. Markdown escaping (`ui.md`) for filenames, sheet and column names, and warning text. |
| D12 | Numerical / scalability | `is_estimable` rebuilt X⁺X (p×p) once per entry: O(v·p³). An augmented trial with **1000 tests took 48 s; 2000 tests > 10 min**. | Batched estimability (X⁺X formed once). 1000 tests: 3.2 s; 2000 tests: 22.8 s. |
| D13 | Reproducibility / test integrity | The R reproducibility test **rewrote the committed reference fixtures in place**. Demonstrated: a tampered fixture failed once, then "healed" itself on the next run, so a wrong reference could slip in. | The R script takes an output directory. Tests write to a temp dir and compare, and a test asserts committed fixtures keep their mtime and hash. |

## Verified without defects (evidence)

| Check | Evidence |
|---|---|
| Shift invariance / large magnitudes | Relative SS error at offsets 1e6, 1e9, 1e12 = 1.8e-11, 3.1e-8, 2.5e-5. This equals the float representation limit of the data themselves (ulp at 1e9 ≈ 1.2e-7 versus sd ≈ 4). The engine adds no error beyond it. |
| Data hash | Same values hash identically under str, object and string dtypes. |
| Narrow uploads (1–2 columns) | Design page renders without exceptions (AppTest). |
| Numeric labels, empty Excel cells | Labels stay text ("1" not 1.0). Empty cells become missing and are counted. |
| Determinism | Bit-identical results across two processes with different `PYTHONHASHSEED`. Report content identical across rebuilds (`tests/audit/test_reproducibility.py`). |
| Statistical correctness | All golden comparisons with R pass after the fixes (ANOVA in both orders, LS means, every pairwise SE, diagnostics). Monte Carlo unbiasedness tests pass. |
| Dangerous constructs | No `eval`/`exec`/`pickle`/`shell=True`/network access in app or engine. `unsafe_allow_html` is used only for static strings or escaped text. |

## Residual risks (not fixed; documented)

* **Memory for very large trials:** resolved in v0.7.0 (no v×v matrix is formed). Trials with more than about
  12,000 plots or 600 blocks still need a minute or more, and the app says so before the run.
* **Malicious workbooks:** `.xlsx` zip bombs are not size-guarded beyond Streamlit's
  50 MB upload cap. This is acceptable for a locally run, single-user tool, but not for a
  public deployment.
* **`pd.util.hash_pandas_object`** (analysed-data hash) is not guaranteed stable across pandas
  versions. The file SHA-256 (raw bytes) is the version-independent identifier and is
  reported alongside.
* **Validation scope:** reference values come from base R and emmeans/lme4, not from the
  augmentedRCBD or agricolae packages, because CRAN was unreachable from the audit
  environment.
* **Self-audit:** this audit was carried out by the same assistant that wrote the code.
  The regression tests and R comparisons are reproducible evidence, but an independent
  human review of the statistical choices is still recommended before publication use.
