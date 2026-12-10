"""Reload the statistics engine after the source code changes on disk.

Streamlit reloads only modules inside the folder of the entry script (app/).
The engine package (breederlab/) lives beside it, so after a `git pull` on a
running server (Streamlit Community Cloud updates the app this way) the new
pages would run against the old engine still held in sys.modules, e.g.
AttributeError: module 'breederlab.services.analysis' has no attribute ...

ensure_fresh() compares a fingerprint (path, size, mtime of every .py file)
with the one recorded when the package was last imported. If it differs, or
was never recorded, the package and the app modules that hold references to
it are removed from sys.modules, so the imports that follow load the new code.
"""

from __future__ import annotations

import sys
from pathlib import Path


def fingerprint(pkg_dir: Path) -> tuple:
    out = []
    for p in sorted(pkg_dir.rglob("*.py")):
        try:
            s = p.stat()
        except OSError:  # file replaced mid-update; next run sees it
            continue
        out.append((str(p.relative_to(pkg_dir)), s.st_size, s.st_mtime_ns))
    return tuple(out)


def ensure_fresh(pkg_name: str, pkg_dir: Path, dependents: tuple[str, ...] = ()) -> bool:
    """Return True if stale modules were evicted."""
    fp = fingerprint(pkg_dir)
    pkg = sys.modules.get(pkg_name)
    evicted = False
    if pkg is not None and getattr(pkg, "_source_fingerprint", None) != fp:
        for name in list(sys.modules):
            if name == pkg_name or name.startswith(pkg_name + ".") or name in dependents:
                sys.modules.pop(name, None)
        evicted = True
    __import__(pkg_name)
    sys.modules[pkg_name]._source_fingerprint = fp
    return evicted
