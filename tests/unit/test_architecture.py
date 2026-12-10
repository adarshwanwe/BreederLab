"""Layer boundaries: the statistical engine must not depend on the presentation layer."""

import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[2] / "breederlab"
ENGINE = ["core", "data_processing", "experimental_designs", "statistical_analysis", "simulation"]


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module.split(".")[0] if not node.module.startswith("breederlab") else node.module)
    return out


def test_no_streamlit_anywhere_in_package():
    for f in PKG.rglob("*.py"):
        assert "streamlit" not in _imports(f), f


def test_engine_does_not_import_presentation_or_reporting():
    banned_top = {"streamlit", "plotly", "matplotlib", "reportlab", "openpyxl"}
    for sub in ENGINE:
        for f in (PKG / sub).rglob("*.py"):
            imps = _imports(f)
            assert not (imps & banned_top), (f, imps & banned_top)
            assert not any(i.startswith(("breederlab.visualization", "breederlab.reporting",
                                         "breederlab.services")) for i in imps), f
