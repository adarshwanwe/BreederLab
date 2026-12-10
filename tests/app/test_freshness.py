"""Regression: after the engine source changes on a running server, the app must load the new engine.

Reproduces the Streamlit Cloud error after the v0.3.0 update:
AttributeError: module 'breederlab.services.analysis' has no attribute 'association'
(new pages were reloaded by Streamlit, the engine package outside app/ was not)."""

import importlib
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app"))
import freshness  # noqa: E402


def _write(pkg: Path, body: str):
    (pkg / "services.py").write_text(body, encoding="utf-8")
    t = time.time_ns() + 10**9 * len(body)  # guarantee a new mtime even on coarse file systems
    os.utime(pkg / "services.py", ns=(t, t))


def test_stale_engine_is_reloaded(tmp_path, monkeypatch):
    pkg = tmp_path / "fakeengine_bl"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    _write(pkg, "def analyse():\n    return 1\n")
    (tmp_path / "fakestate_bl.py").write_text(
        "from fakeengine_bl import services as svc\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        assert freshness.ensure_fresh("fakeengine_bl", pkg, ("fakestate_bl",)) is False  # first import
        st_mod = importlib.import_module("fakestate_bl")
        assert not hasattr(st_mod.svc, "association")

        # the "git pull": the engine gains a function, the page now calls it
        _write(pkg, "def analyse():\n    return 1\n\ndef association():\n    return 'new'\n")
        importlib.invalidate_caches()
        # without the guard the old module stays loaded: this is the bug
        assert not hasattr(sys.modules["fakeengine_bl.services"], "association")

        assert freshness.ensure_fresh("fakeengine_bl", pkg, ("fakestate_bl",)) is True
        st_mod = importlib.import_module("fakestate_bl")
        assert st_mod.svc.association() == "new"
        # unchanged source: nothing is evicted on later reruns
        assert freshness.ensure_fresh("fakeengine_bl", pkg, ("fakestate_bl",)) is False
    finally:
        for n in [n for n in sys.modules if n.startswith(("fakeengine_bl", "fakestate_bl"))]:
            sys.modules.pop(n)


def test_package_imported_before_guard_existed_counts_as_stale(tmp_path, monkeypatch):
    """The server that is running now loaded the engine without a fingerprint; the first rerun
    after this fix arrives must reload it."""
    pkg = tmp_path / "fakeengine2_bl"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        importlib.import_module("fakeengine2_bl")
        assert freshness.ensure_fresh("fakeengine2_bl", pkg) is True
    finally:
        sys.modules.pop("fakeengine2_bl", None)
