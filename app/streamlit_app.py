"""BreederLab dashboard entry point.

    streamlit run app/streamlit_app.py

Presentation only: every number shown comes from breederlab.services,
which calls the tested statistical engine.
"""

import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
APP = Path(__file__).resolve().parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import streamlit as st  # noqa: E402

import freshness  # noqa: E402

if freshness.ensure_fresh("breederlab", ROOT / "breederlab", dependents=("state", "ui")):
    st.cache_data.clear()  # cached results hold objects of the old classes

import state  # noqa: E402
import ui  # noqa: E402
from breederlab import __version__  # noqa: E402

st.set_page_config(page_title="BreederLab", page_icon="🌱", layout="wide",
                   initial_sidebar_state="expanded")
ui.inject_css()
state.init()

pages = {
    "Workflow": [
        st.Page("views/data.py", title="Data", icon=":material/table_view:", default=True),
        st.Page("views/design.py", title="Design & analysis", icon=":material/grid_view:"),
        st.Page("views/results.py", title="Results", icon=":material/functions:"),
        st.Page("views/genetics.py", title="Genetic parameters", icon=":material/genetics:"),
        st.Page("views/association.py", title="Association", icon=":material/hub:"),
        st.Page("views/multivariate.py", title="Multivariate", icon=":material/bubble_chart:"),
        st.Page("views/plots.py", title="Plots", icon=":material/scatter_plot:"),
        st.Page("views/figures.py", title="Figures", icon=":material/photo_library:"),
        st.Page("views/reports.py", title="Reports", icon=":material/description:"),
    ],
    "Reference": [st.Page("views/methods.py", title="Methods", icon=":material/menu_book:")],
}
st.logo(str(APP / "assets" / "logo.svg"), size="large")
nav = st.navigation(pages)

with st.sidebar:
    st.markdown(f'<div class="bl-tag">Plant breeding statistics · engine v{__version__}</div>',
                unsafe_allow_html=True)
    st.text_input("Project", key="project_name")
    raw = st.session_state.raw
    spec_ok = raw is not None and state.current_spec() is not None
    current = state.result_is_current()
    stale = st.session_state.result is not None and not current

    def mark(ok):
        return "●" if ok else "○"

    st.markdown(
        '<div class="bl-step">'
        # user-controlled text is escaped before entering raw HTML (audit D11)
        f"{mark(raw is not None)} <b>Data</b> {'· ' + html.escape(raw.filename) if raw is not None else ''}<br>"
        f"{mark(spec_ok)} <b>Design</b> {'· ' + html.escape(st.session_state.design.upper()) if spec_ok else ''}<br>"
        f"{mark(current)} <b>Analysis</b> {'· out of date, re-run' if stale else ''}"
        "</div>", unsafe_allow_html=True)
    if st.session_state.is_example:
        st.caption("⚠ Simulated example data loaded")

nav.run()
