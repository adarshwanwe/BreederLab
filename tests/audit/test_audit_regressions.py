"""Regression tests from the independent audit (2026-12-10).

Each test reproduces one defect found in v0.2.0. All of them failed on
the baseline commit (04298e4) before the fixes; see docs/AUDIT.md.
"""

import hashlib
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pypdf
import pytest
from conftest import r_reference_available

from breederlab.core.exceptions import SpecificationError
from breederlab.data_processing.io import infer_types, read_table
from breederlab.experimental_designs.augmented_rcbd import AugmentedRCBDSpec, analyse_augmented_rcbd
from breederlab.experimental_designs.rcbd import RCBDSpec, analyse_rcbd
from breederlab.reporting.context import ReportContext
from breederlab.reporting.excel import build_workbook
from breederlab.reporting.pdf import build_pdf, interpretation

ROOT = Path(__file__).resolve().parents[2]
RSPEC = RCBDSpec(genotype="genotype", block="block", traits=["y"])
ASPEC = AugmentedRCBDSpec(entry="entry", block="block", traits=["y"], entry_type="type")


def _additive_rcbd(noise=None):
    g = np.repeat(np.arange(4), 3)
    b = np.tile(np.arange(3), 4)
    y = 10.0 + g * 1.0 + b * 0.5
    if noise is not None:
        y = y + noise
    return pd.DataFrame({"genotype": [f"G{i}" for i in g], "block": [f"R{j}" for j in b], "y": y})


# ---------------------------------------------------------------- D1
def test_D1_zero_error_variance_gives_no_f_test_and_is_flagged():
    """Perfectly additive data: MS_E is rounding noise (~1e-30). Before the fix the
    engine reported F ~ 6e29 and p ~ 1e-88 with no warning."""
    tr = analyse_rcbd(_additive_rcbd(), RSPEC)["y"]
    g = tr.anova[0].row("Genotype")
    assert g.f is None and g.p is None
    assert any(f.code == "ZERO_ERROR_VARIANCE" for f in tr.flags)


def test_D1_constant_trait_flagged_no_spurious_negative_variance():
    tr = analyse_rcbd(_additive_rcbd().assign(y=5.0), RSPEC)["y"]
    codes = {f.code for f in tr.flags}
    assert "CONSTANT_TRAIT" in codes
    assert "NEGATIVE_SIGMA2_G" not in codes  # -2e-31 was rounding noise, not an estimate
    assert all(r.f is None for r in tr.anova[0].rows)


def test_D1_small_but_real_error_still_tested():
    rng = np.random.default_rng(0)
    tr = analyse_rcbd(_additive_rcbd(rng.normal(0, 1e-6, 12)), RSPEC)["y"]
    assert tr.anova[0].row("Genotype").f is not None
    assert not any(f.code == "ZERO_ERROR_VARIANCE" for f in tr.flags)


# ---------------------------------------------------------------- D2
def _identical_adjusted_tests():
    rng = np.random.default_rng(1)
    be = [0, 3, -2, 1]
    rows = [(f"B{j}", c, "check", 50 + ce + be[j] + rng.normal(0, 1))
            for j in range(4) for c, ce in (("C1", 0), ("C2", 2), ("C3", -1))]
    chk = pd.DataFrame(rows, columns=["block", "entry", "type", "y"])
    rj = chk.groupby("block").y.mean() - chk.y.mean()
    rows += [(f"B{k % 4}", f"T{k}", "test", 55 + rj[f"B{k % 4}"]) for k in range(8)]
    return pd.DataFrame(rows, columns=["block", "entry", "type", "y"])


def test_D2_negative_phenotypic_variance_flagged():
    """With exact k < 1, sigma2_p = sigma2_g + sigma2_e can be negative. Before the fix
    only NEGATIVE_SIGMA2_G was raised, and the negative sigma2_p went unflagged."""
    tr = analyse_augmented_rcbd(_identical_adjusted_tests(), ASPEC)["y"]
    assert tr.variance_components[0].sigma2_p < 0
    assert any(f.code == "NEGATIVE_SIGMA2_P" for f in tr.flags)


# ---------------------------------------------------------------- D3
@pytest.mark.parametrize("design", ["rcbd_unbalanced", "augmented"])
def test_D3_interpretation_uses_adjusted_tests_only(design):
    """A block test 'ignoring treatments' contains treatment effects and is not a
    test of blocks. Before the fix the PDF interpretation stated it as one."""
    from breederlab.simulation.synthetic import simulate_augmented, simulate_rcbd

    if design == "augmented":
        df, _ = simulate_augmented(3, 20, 4, seed=3, trait="y")
        res, key = analyse_augmented_rcbd(df, ASPEC), "augmented"
    else:
        df, _ = simulate_rcbd(8, 3, missing=3, seed=3, trait="y")
        res, key = analyse_rcbd(df, RSPEC), "rcbd"
    lines = interpretation(ReportContext("p", key, res, df), "y")
    assert not any("ignoring" in ln for ln in lines), lines
    assert any(ln.startswith("Block (eliminating") for ln in lines), lines


# ---------------------------------------------------------------- D4
def test_D4_replicated_tests_not_classified_by_first_block():
    rng = np.random.default_rng(2)
    rows = [(f"B{j}", c, "check", 50 + j + rng.normal()) for j in range(4) for c in ("C1", "C2")]
    rows += [(f"B{j}", f"T{k}", "test", 55 + rng.normal()) for k, j in enumerate([0, 0, 1, 1, 2, 2, 3, 3])]
    rows.append(("B2", "T0", "test", 56.0))  # T0 in B0 and B2
    tr = analyse_augmented_rcbd(pd.DataFrame(rows, columns=["block", "entry", "type", "y"]), ASPEC)["y"]
    se = tr.standard_errors.set_index("comparison")
    # unreplicated tests: T1 (B0), T2,T3 (B1), T4,T5 (B2), T6,T7 (B3); T0 is replicated.
    # Baseline put T0 in B0 by its first occurrence -> 4 same-block pairs, 24 different.
    assert se.loc["two tests, same block", "n_pairs"] == 3
    assert se.loc["two tests, different blocks", "n_pairs"] == 21 - 3
    assert se.loc["test vs check", "n_pairs"] == 7 * 2
    assert se.loc["pairs involving replicated tests", "n_pairs"] == 7 + 2


# ---------------------------------------------------------------- D5
@pytest.mark.parametrize("spec", [
    RCBDSpec(genotype="genotype", block="genotype", traits=["y"]),
    RCBDSpec(genotype="genotype", block="block", traits=["genotype"]),
])
def test_D5_same_column_in_two_roles_is_a_specification_error(spec):
    with pytest.raises(SpecificationError):
        analyse_rcbd(_additive_rcbd(), spec)


def test_D5_augmented_roles_distinct():
    df = _identical_adjusted_tests()
    with pytest.raises(SpecificationError):
        analyse_augmented_rcbd(df, AugmentedRCBDSpec(entry="entry", block="block", traits=["y"],
                                                     entry_type="block"))


# ---------------------------------------------------------------- D6
def test_D6_infinity_text_is_an_invalid_observation():
    raw = read_table(b"genotype,block,y\nG1,R1,inf\nG2,R1,2\nG1,R2,3\nG2,R2,-Infinity\n", "a.csv")
    t = infer_types(raw, text_columns=("genotype", "block"))
    assert set(t.invalid_cells["value"]) == {"inf", "-Infinity"}
    assert not pd.api.types.is_numeric_dtype(t.data["y"])


# ---------------------------------------------------------------- D7
def test_D7_single_column_csv_reads():
    raw = read_table(b"y\n1\n2\n3\n", "a.csv")
    assert raw.text.columns.tolist() == ["y"] and len(raw.text) == 3


def test_D7_semicolon_csv_still_sniffed():
    raw = read_table(b"g;b;y\nG1;R1;12.5\nG2;R1;13.1\n", "a.csv")
    assert raw.text.columns.tolist() == ["g", "b", "y"]


# ---------------------------------------------------------------- D8-D10
MALICIOUS = ["=HYPERLINK(\"http://x\",\"a\")", "A & B", "<b>bold", "+1", "@SUM(1)", "-2+3", "G<1>", "ok",
             "$\\frac$"]


def _malicious_result():
    rows = [{"genotype": lab, "block": f"R{j}", "y": 10 + i + j * 0.3 + np.sin(i * j)}
            for j in range(3) for i, lab in enumerate(MALICIOUS)]
    df = pd.DataFrame(rows)
    res = analyse_rcbd(df, RSPEC)
    return df, res, ReportContext("Proj <x> & co", "rcbd", res, df, {"filename": "=cmd|' /C calc'!A0.csv"})


def test_D8_excel_contains_no_formula_cells_from_user_text():
    _, _, ctx = _malicious_result()
    wb = openpyxl.load_workbook(io.BytesIO(build_workbook(ctx)))
    formulas = [(ws.title, c.coordinate) for ws in wb for row in ws.iter_rows() for c in row
                if c.data_type == "f"]
    assert formulas == []
    texts = {c.value for ws in wb for row in ws.iter_rows() for c in row if isinstance(c.value, str)}
    assert MALICIOUS[0] in texts  # label preserved verbatim, as text


def test_D9_csv_export_neutralises_formula_prefixes():
    from breederlab.services.analysis import safe_csv

    _, res, _ = _malicious_result()
    out = pd.read_csv(io.StringIO(safe_csv(res["y"].means)))
    first = out["genotype"].astype(str)
    assert not any(s[:1] in "=+-@" for s in first)
    assert "'=HYPERLINK(\"http://x\",\"a\")" in set(first)


def test_D10_pdf_escapes_markup_in_user_text():
    _, _, ctx = _malicious_result()
    pdf = build_pdf(ctx)
    text = " ".join(p.extract_text() for p in pypdf.PdfReader(io.BytesIO(pdf)).pages)
    for s in ("A & B", "<b>bold", "G<1>", "Proj <x> & co", "$\\frac$"):
        assert s in text, s


# ---------------------------------------------------------------- D11
def test_D11_filename_not_rendered_as_html():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    at.file_uploader[0].upload("<img src=x onerror=alert(1)>.csv",
                               b"genotype,block,y\nG1,R1,1\nG2,R1,2\nG1,R2,3\nG2,R2,5\n", "text/csv").run()
    next(b for b in at.button if b.label == "Load data").click().run()
    assert not at.exception
    assert not any("<img src=x" in m.value for m in at.sidebar.markdown)


def test_D11_user_text_escaped_in_markdown():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    # Windows-legal filename (no / : < > " | ? *) that still carries markdown syntax
    at.file_uploader[0].upload("![t](p.png) A_B *x*.csv",
                               b"genotype,block,y\nG1,R1,1\nG2,R1,2\nG1,R2,3\nG2,R2,5\n", "text/csv").run()
    next(b for b in at.button if b.label == "Load data").click().run()
    assert not at.exception
    captions = [c.value for c in at.caption]
    assert any("\\!\\[t\\]" in c for c in captions)  # escaped markdown source
    assert not any("![t](" in c for c in captions)


# ---------------------------------------------------------------- D12
def test_D12_estimability_checked_in_one_batch(monkeypatch):
    """Before the fix is_estimable() was called once per entry and each call rebuilt
    X+X (p x p): O(v p^3). 1000 tests x 20 blocks took 48 s; 2000 tests > 10 min."""
    from breederlab.simulation.synthetic import simulate_augmented
    from breederlab.statistical_analysis.linear import LeastSquaresFit

    calls = {"n": 0}
    orig = LeastSquaresFit.is_estimable

    def spy(self, L, tol=1e-8):
        calls["n"] += 1
        return orig(self, L, tol)

    monkeypatch.setattr(LeastSquaresFit, "is_estimable", spy)
    df, _ = simulate_augmented(3, 60, 6, seed=1)
    analyse_augmented_rcbd(df, AugmentedRCBDSpec(entry="entry", block="block", entry_type="type",
                                                 traits=["yield"]))
    assert calls["n"] <= 2, calls  # one batched call (+ block effects), not one per entry
    rd, _ = __import__("breederlab.simulation.synthetic", fromlist=["x"]).simulate_rcbd(30, 3, seed=1)
    calls["n"] = 0
    analyse_rcbd(rd, RCBDSpec(genotype="genotype", block="block", traits=["yield"]))
    assert calls["n"] <= 1, calls


@pytest.mark.slow
def test_D12_large_augmented_trial_runtime():
    code = ("from breederlab.simulation.synthetic import simulate_augmented as s\n"
            "from breederlab.experimental_designs.augmented_rcbd import *\n"
            "df,_=s(4,2000,25,seed=1)\n"
            "r=analyse_augmented_rcbd(df,AugmentedRCBDSpec(entry='entry',block='block',"
            "entry_type='type',traits=['yield']))\n"
            "assert r['yield'].means['adjusted_mean'].notna().all()\n")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, timeout=120,
                   env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"})


# ---------------------------------------------------------------- D13
@pytest.mark.skipif(not r_reference_available(), reason="R or its reference packages not installed")
def test_D13_reference_script_does_not_touch_committed_fixtures(tmp_path):
    """Before the fix the reproducibility test rewrote tests/golden/expected in
    place, so a changed reference 'healed' itself on the next run."""
    exp = ROOT / "tests" / "golden" / "expected"
    before = {p.name: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for p in exp.glob("*.json")}
    subprocess.run(["Rscript", "tests/r_reference/reference.R", str(tmp_path)], cwd=ROOT, check=True,
                   capture_output=True, timeout=600)
    after = {p.name: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for p in exp.glob("*.json")}
    assert before == after
    assert {p.name for p in tmp_path.glob("*.json")} == set(before)
    for p in tmp_path.glob("*.json"):
        assert set(json.loads(p.read_text(encoding="utf-8"))) == set(
            json.loads((exp / p.name).read_text(encoding="utf-8"))), p.name  # values: tests/golden


@pytest.mark.parametrize("offset, sd", [(0.0, 1e-6), (1e6, 1e-3), (5e3, 1e-4)])
def test_D1_floor_does_not_flag_real_small_variation(offset, sd):
    """Control for the D1 fix: genuine small variation at realistic magnitudes is analysed."""
    rng = np.random.default_rng(7)
    df = _additive_rcbd(rng.normal(0, sd, 12))
    df["y"] += offset
    tr = analyse_rcbd(df, RSPEC)["y"]
    assert tr.anova[0].row("Genotype").f is not None
    assert not {f.code for f in tr.flags} & {"ZERO_ERROR_VARIANCE", "CONSTANT_TRAIT"}
