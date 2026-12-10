"""Shared test helpers."""

import shutil
import subprocess
from functools import lru_cache

R_PACKAGES = ("jsonlite", "emmeans", "lme4", "car")


@lru_cache(maxsize=1)
def r_reference_available() -> bool:
    """True if Rscript AND the packages used by tests/r_reference/reference.R are installed.

    (GitHub's Windows runners ship R without these packages; the R comparison
    tests must skip there rather than fail.)"""
    if shutil.which("Rscript") is None:
        return False
    check = "for (p in c(%s)) if (!requireNamespace(p, quietly = TRUE)) quit(status = 3)" % (
        ", ".join(f'"{p}"' for p in R_PACKAGES))
    try:
        return subprocess.run(["Rscript", "-e", check], capture_output=True, timeout=120).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False
