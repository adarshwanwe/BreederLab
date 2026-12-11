# PyInstaller spec for BreederLab (one-folder build; the installer wraps the folder).
#   pyinstaller packaging/breederlab.spec --noconfirm
# Run from the repository root.
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, copy_metadata

ROOT = Path(SPECPATH).parent
WIN = sys.platform.startswith("win")

datas = [
    (str(ROOT / "app"), "app"),                    # Streamlit executes these files from disk
    (str(ROOT / ".streamlit"), ".streamlit"),       # theme, upload limit
    (str(ROOT / "docs" / "statistical_methods.md"), "docs"),
    (str(ROOT / "docs" / "AUDIT.md"), "docs"),
    (str(ROOT / "LICENSE"), "."),
    (str(ROOT / "CITATION.cff"), "."),
    # bundled Liberation Sans (SIL OFL) for publication figures; read from disk at import
    (str(ROOT / "breederlab" / "visualization" / "fonts"), "breederlab/visualization/fonts"),
]
binaries = []
# All breederlab modules, listed from the source tree. The app/ page scripts import
# them, and PyInstaller cannot see those imports. collect_submodules() would need
# breederlab importable at build time, which fails when the build runs as the
# `pyinstaller` console script (the Windows CI case), silently returning nothing.
PKG = ROOT / "breederlab"
hiddenimports = sorted(
    ".".join(p.relative_to(ROOT).with_suffix("").parts).removesuffix(".__init__")
    for p in PKG.rglob("*.py") if "__pycache__" not in p.parts
)
for required in ("breederlab.data_processing.io", "breederlab.services.analysis",
                 "breederlab.experimental_designs.augmented_rcbd", "breederlab.reporting.pdf"):
    assert required in hiddenimports, f"spec: {required} missing from bundle list"

# loaded by name at savefig(format=...) / Image.save(format=...): invisible to PyInstaller's analysis
hiddenimports += ["matplotlib.backends.backend_agg", "matplotlib.backends.backend_pdf",
                  "matplotlib.backends.backend_svg", "matplotlib.backends.backend_ps",
                  "PIL.TiffImagePlugin", "PIL.PngImagePlugin"]
for pkg in ("streamlit", "plotly", "reportlab"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h
for pkg in ("streamlit", "plotly", "pandas", "numpy", "scipy", "pydantic", "openpyxl",
            "reportlab", "matplotlib", "pyarrow", "altair", "pillow"):
    try:
        datas += copy_metadata(pkg)
    except Exception:
        pass
hiddenimports += ["webview", "tkinter", "openpyxl.cell._writer"]
if WIN:
    hiddenimports += ["webview.platforms.edgechromium", "webview.platforms.winforms", "clr_loader", "pythonnet"]

a = Analysis(
    [str(ROOT / "desktop" / "launcher.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["statsmodels", "hypothesis", "pytest", "IPython", "jupyter", "notebook",
              "PyQt5", "PyQt6", "PySide2", "PySide6", "tests"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="BreederLab",
    console=False,            # no black console window
    icon=str(ROOT / "packaging" / "breederlab.ico"),
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="BreederLab")
