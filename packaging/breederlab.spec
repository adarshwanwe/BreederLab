# PyInstaller spec for BreederLab (one-folder build; the installer wraps the folder).
#   pyinstaller packaging/breederlab.spec --noconfirm
# Run from the repository root.
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).parent
WIN = sys.platform.startswith("win")

datas = [
    (str(ROOT / "app"), "app"),                    # Streamlit executes these files from disk
    (str(ROOT / ".streamlit"), ".streamlit"),       # theme, upload limit
    (str(ROOT / "docs" / "statistical_methods.md"), "docs"),
    (str(ROOT / "docs" / "AUDIT.md"), "docs"),
]
binaries = []
hiddenimports = collect_submodules("breederlab")   # imported by app/ scripts, invisible to analysis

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
hiddenimports += ["webview", "tkinter", "scipy.special._cdflib", "openpyxl.cell._writer"]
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
