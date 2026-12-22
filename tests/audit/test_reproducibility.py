"""Reproducibility evidence: identical inputs give bit-identical numbers across processes."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

SCRIPT = r"""
import json, numpy as np
from breederlab.services import analysis as svc
out = {}
for design, spec in (
    ("crd", dict(genotype="genotype", replication="replication", traits=["shoot_length"])),
    ("rcbd", dict(genotype="genotype", block="block", traits=["grain_yield", "plant_height"])),
    ("augmented", dict(entry="entry", block="block", entry_type="type", traits=["seed_yield_per_plant"]))):
    df = svc.example_dataset(design)
    res = svc.run_analysis(df, design, svc.build_spec(design, **spec))
    for t, tr in res.traits.items():
        out[f"{design}/{t}"] = {
            "anova": [[r.source, r.df, repr(r.ss), repr(r.f)] for tab in tr.anova for r in tab.rows],
            "means": [repr(x) for x in tr.means.iloc[:, -2]],
            "se": [repr(x) for x in tr.standard_errors["se_d"]],
            "vc": [repr(v.sigma2_g) for v in tr.variance_components],
            "hash": res.provenance.data_sha256,
        }
print(json.dumps(out))
"""


def _run(seed: str) -> dict:
    env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=str(ROOT))
    p = subprocess.run([sys.executable, "-c", SCRIPT], cwd=ROOT, env=env, check=True,
                       capture_output=True, text=True, timeout=120)
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_bit_identical_across_processes_and_hash_seeds():
    a, b = _run("1"), _run("12345")
    assert a == b


def test_pdf_and_excel_deterministic_except_timestamps():
    """Two builds from the same result produce the same report text."""
    import io

    import openpyxl
    import pypdf

    from breederlab.reporting.context import ReportContext
    from breederlab.reporting.excel import build_workbook
    from breederlab.reporting.pdf import build_pdf
    from breederlab.services import analysis as svc

    df = svc.example_dataset("rcbd")
    res = svc.run_analysis(df, "rcbd", svc.build_spec("rcbd", genotype="genotype", block="block",
                                                      traits=["grain_yield"]))
    ctx = ReportContext("p", "rcbd", res, df)
    texts = [" ".join(pg.extract_text() for pg in pypdf.PdfReader(io.BytesIO(build_pdf(ctx))).pages)
             for _ in range(2)]
    assert texts[0] == texts[1]
    vals = [[c.value for ws in openpyxl.load_workbook(io.BytesIO(build_workbook(ctx)))
             for row in ws.iter_rows() for c in row] for _ in range(2)]
    assert vals[0] == vals[1]
