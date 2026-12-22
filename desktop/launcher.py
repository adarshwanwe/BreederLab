"""BreederLab desktop launcher (the entry point of BreederLab.exe).

How it works
------------
* The Streamlit server runs in a child process (the same executable started with
  ``--server PORT``), bound to 127.0.0.1 only, so the app is never exposed on the
  network.
* The main process opens a native window (pywebview, using Microsoft Edge WebView2 on
  Windows). If no native window can be created, it falls back to the default web
  browser, with a small control window that stops BreederLab when closed.
* ``--browser`` forces browser mode (also the "BreederLab (browser)" Start Menu
  shortcut).
* ``--selftest LOGFILE`` runs the statistical engine, both report builders and a
  full headless run of the dashboard inside the packaged program, then exits 0/1.
  The Windows build uses it to test the installer contents before release.

Logs go to %LOCALAPPDATA%\\BreederLab\\logs (Windows) or ~/.breederlab/logs.
"""

from __future__ import annotations

import argparse
import logging
import os
import socket
import subprocess
import sys
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path

FROZEN = getattr(sys, "frozen", False)
ROOT = Path(sys._MEIPASS) if FROZEN else Path(__file__).resolve().parent.parent  # type: ignore[attr-defined]
APP_SCRIPT = ROOT / "app" / "streamlit_app.py"
TITLE = "BreederLab"


def log_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    d = Path(base) / "BreederLab" / "logs" if base else Path.home() / ".breederlab" / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def setup_logging(name: str) -> logging.Logger:
    logging.basicConfig(filename=log_dir() / f"{name}.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", filemode="w")
    return logging.getLogger("breederlab.desktop")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def self_command(*args: str) -> list[str]:
    return [sys.executable, *args] if FROZEN else [sys.executable, str(Path(__file__).resolve()), *args]


# ---------------------------------------------------------------- server (child)
def run_server(port: int) -> None:
    os.chdir(ROOT)  # .streamlit/config.toml (theme, upload limit) is read from here
    sys.path.insert(0, str(ROOT))
    from streamlit.web import cli as stcli

    sys.argv = [
        "streamlit", "run", str(APP_SCRIPT),
        "--server.port", str(port),
        "--server.address", "127.0.0.1",
        "--server.headless", "true",
        "--server.fileWatcherType", "none",
        "--server.runOnSave", "false",
        "--global.developmentMode", "false",
        "--browser.gatherUsageStats", "false",
    ]
    sys.exit(stcli.main())


def wait_until_ready(port: int, proc: subprocess.Popen, timeout: float = 90.0) -> bool:
    url = f"http://127.0.0.1:{port}/_stcore/health"
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except OSError:
            time.sleep(0.4)
    return False


# ---------------------------------------------------------------- windows (parent)
def open_native_window(url: str, log: logging.Logger) -> bool:
    try:
        import webview

        webview.settings["ALLOW_DOWNLOADS"] = True  # Excel/PDF/CSV downloads from the app
        webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
        webview.create_window(TITLE, url, width=1440, height=920, min_size=(1000, 680))
        webview.start()
        return True
    except Exception:  # missing WebView2 runtime, no GUI backend, ...
        log.warning("native window unavailable, using browser:\n%s", traceback.format_exc())
        return False


def browser_mode(url: str, proc: subprocess.Popen) -> None:
    webbrowser.open(url)
    try:
        import tkinter as tk

        root = tk.Tk()
        root.title(TITLE)
        root.geometry("420x170")
        tk.Label(root, text="BreederLab is running in your web browser.",
                 font=("Segoe UI", 11)).pack(pady=(18, 4))
        link = tk.Label(root, text=url, fg="#1b64be", cursor="hand2", font=("Segoe UI", 10, "underline"))
        link.pack()
        link.bind("<Button-1>", lambda _e: webbrowser.open(url))
        tk.Label(root, text="Close this window to stop BreederLab.", fg="#555").pack(pady=(10, 4))
        tk.Button(root, text="Stop BreederLab", command=root.destroy).pack(pady=4)
        root.mainloop()
    except Exception:
        proc.wait()  # no GUI toolkit: keep serving until the process is killed


def run_desktop(force_browser: bool) -> int:
    log = setup_logging("launcher")
    port = free_port()
    server_log = open(log_dir() / "server.log", "w", encoding="utf-8")
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(self_command("--server", str(port)), stdout=server_log, stderr=subprocess.STDOUT,
                            creationflags=flags)
    log.info("server pid %s on port %s", proc.pid, port)
    try:
        if not wait_until_ready(port, proc):
            log.error("server did not start; see server.log")
            _error_box("BreederLab could not start.\n\nDetails are in:\n" + str(log_dir()))
            return 1
        url = f"http://127.0.0.1:{port}/"
        if force_browser or not open_native_window(url, log):
            browser_mode(url, proc)
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        server_log.close()


def _error_box(msg: str) -> None:
    try:
        import tkinter as tk
        from tkinter import messagebox

        r = tk.Tk()
        r.withdraw()
        messagebox.showerror(TITLE, msg)
        r.destroy()
    except Exception:
        print(msg, file=sys.stderr)


# ---------------------------------------------------------------- self-test
def selftest(logfile: Path) -> int:
    """Exercise the packaged program end to end; write a report to `logfile`."""
    lines, ok = [], True

    def check(name, fn):
        nonlocal ok
        t0 = time.time()
        try:
            detail = fn() or ""
            lines.append(f"PASS  {name}  ({time.time() - t0:.1f}s) {detail}")
        except Exception:
            ok = False
            lines.append(f"FAIL  {name}\n{traceback.format_exc()}")

    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)

    def engine():
        from breederlab.services import analysis as svc

        r = svc.run_analysis(svc.example_dataset("rcbd"), "rcbd",
                             svc.build_spec("rcbd", genotype="genotype", block="block", traits=["grain_yield"]))
        a = svc.run_analysis(svc.example_dataset("augmented"), "augmented",
                             svc.build_spec("augmented", entry="entry", block="block", entry_type="type",
                                            traits=["seed_yield_per_plant"]))
        c = svc.run_analysis(svc.example_dataset("crd"), "crd",
                             svc.build_spec("crd", genotype="genotype", traits=["shoot_length"]))
        assert c["shoot_length"].error_df == 36
        assert r["grain_yield"].error_df == 38 and a["seed_yield_per_plant"].error_df == 10
        return f"RCBD MSE={r['grain_yield'].error_ms:.4f}"

    def reference_value():
        # exact value from the correction-factor formula with fractions (tests/unit/test_rcbd.py)
        import pandas as pd

        from breederlab.experimental_designs.rcbd import RCBDSpec, analyse_rcbd
        t = {"G1": [20, 22, 25], "G2": [18, 19, 23], "G3": [25, 27, 26], "G4": [15, 18, 20]}
        df = pd.DataFrame([{"g": g, "b": f"R{j}", "y": float(v)} for g, vs in t.items() for j, v in enumerate(vs)])
        ss = analyse_rcbd(df, RCBDSpec(genotype="g", block="b", traits=["y"]))["y"].anova[0].row("Genotype").ss
        assert abs(ss - 341 / 3) < 1e-9, ss
        return f"SS_G={ss:.6f}"

    def reports():
        from breederlab.reporting.context import ReportContext
        from breederlab.reporting.excel import build_workbook
        from breederlab.reporting.pdf import build_pdf
        from breederlab.services import analysis as svc

        df = svc.example_dataset("augmented")
        res = svc.run_analysis(df, "augmented", svc.build_spec(
            "augmented", entry="entry", block="block", entry_type="type", traits=["seed_yield_per_plant"]))
        ctx = ReportContext("selftest", "augmented", res, df, is_example=True)
        x, p = build_workbook(ctx), build_pdf(ctx)
        assert x[:2] == b"PK" and p[:4] == b"%PDF"
        return f"xlsx {len(x)} B, pdf {len(p)} B"

    def figures():
        # the catalogue must find its bundled font in the packaged program and embed it in vector output
        from breederlab.services import analysis as svc
        from breederlab.visualization import publication as pub

        df = svc.example_dataset("alpha")
        spec = svc.build_spec("alpha", genotype="genotype", replication="rep", block="block",
                              traits=["seed_yield", "plant_height", "pods_per_plant"])
        res = svc.run_analysis(df, "alpha", spec)
        cov, corr = svc.association(df, "alpha", spec, res, list(res.traits))
        mv = svc.multivariate(cov, res, list(res.traits))
        fd = svc.figure_data(res, df, "genotype", cov, corr, mv, groups=["treatment", "parent"], simulated=True)
        fig, _ = pub.render("pca_biplot_groups", fd, opts={"colour_by": "treatment", "shape_by": "parent"})
        pdf, tif = pub.export(fig, "pdf"), pub.export(fig, "tiff", 300)
        svg, eps = pub.export(fig, "svg"), pub.export(fig, "eps")  # every format the page offers
        assert b"LiberationSans" in pdf or b"Arial" in pdf, "no embedded TrueType font"
        assert tif[:2] in (b"II", b"MM") and b"<svg" in svg and eps.startswith(b"%!PS")
        return f"{len(pub.CATALOGUE)} figure types; fonts {pub.FONTS['Arial / Liberation Sans']}"

    def dashboard():
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(APP_SCRIPT), default_timeout=120)
        at.run()

        def must_be_clean(where):
            if at.exception:
                raise AssertionError(f"{where}: " + " | ".join(str(e.value) for e in at.exception)
                                     + "\n" + "\n".join("".join(e.stack_trace or []) if isinstance(e.stack_trace, list)
                                                         else str(e.stack_trace) for e in at.exception))

        must_be_clean("landing page")
        at.segmented_control(key="data_source").set_value("Simulated example").run()
        next(b for b in at.button if b.label == "Load example").click().run()
        at.switch_page("views/design.py").run()
        next(b for b in at.button if b.label == "Run analysis").click().run()
        for page in ("views/results.py", "views/plots.py", "views/genetics.py", "views/association.py",
                     "views/multivariate.py", "views/figures.py", "views/reports.py", "views/methods.py"):
            at.switch_page(page).run()
            assert not at.exception, (page, [e.value for e in at.exception])
        assert at.session_state["result"] is not None
        return "all pages rendered"

    def server():
        port = free_port()
        proc = subprocess.Popen(self_command("--server", str(port)), stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        try:
            assert wait_until_ready(port, proc, timeout=120), "server not healthy"
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=10) as r:
                assert r.status == 200
            return f"healthy on 127.0.0.1:{port}"
        finally:
            proc.terminate()
            proc.wait(timeout=20)

    for name, fn in (("engine", engine), ("reference value", reference_value), ("reports", reports),
                     ("publication figures", figures), ("dashboard (headless)", dashboard), ("server", server)):
        check(name, fn)
    lines.append("RESULT: " + ("OK" if ok else "FAILED"))
    logfile.write_text("\n".join(lines), encoding="utf-8")
    return 0 if ok else 1


def _ensure_std_streams(name: str) -> None:
    """A windowed (no-console) Windows executable starts with sys.stdout/stderr = None;
    Streamlit and logging write to them and would crash. Send them to a log file."""
    if sys.stdout is None or sys.stderr is None:
        stream = open(log_dir() / f"{name}-console.log", "w", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = stream
        if sys.stderr is None:
            sys.stderr = stream


def main() -> int:
    ap = argparse.ArgumentParser(prog="BreederLab")
    ap.add_argument("--server", type=int, metavar="PORT", help=argparse.SUPPRESS)
    ap.add_argument("--browser", action="store_true", help="open in the web browser instead of a window")
    ap.add_argument("--selftest", metavar="LOGFILE", help="test the installed program and exit")
    args, _ = ap.parse_known_args()
    _ensure_std_streams("server" if args.server else "selftest" if args.selftest else "launcher")
    if args.server:
        run_server(args.server)
        return 0
    if args.selftest:
        return selftest(Path(args.selftest))
    return run_desktop(force_browser=args.browser)


if __name__ == "__main__":
    # child processes of a frozen app must not re-enter the launcher logic twice
    import multiprocessing

    multiprocessing.freeze_support()
    sys.exit(main())
