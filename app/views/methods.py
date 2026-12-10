from pathlib import Path

import streamlit as st

import ui
from breederlab.reporting.methods_text import (ASSOCIATION_TEXT, DATA_HANDLING_TEXT, DIAGNOSTICS_TEXT,
                                               GENETIC_PARAMETERS_TEXT, METHODS, MULTIVARIATE_TEXT)

ui.page_header("Methods", "Statistical models, formulas, assumptions and references used by BreederLab.")

key = st.radio("Design", list(METHODS), horizontal=True, format_func=lambda k: METHODS[k]["title"],
               index=list(METHODS).index(st.session_state.get("design", "rcbd")))
m = METHODS[key]
st.subheader("Model")
ui.formula(m["model"])
st.subheader("Fixed and random effects")
st.markdown("\n".join(f"- {e}" for e in m["effects"]))
st.subheader("Formulas")
st.markdown("\n".join(f"- {f}" for f in m["formulas"]))
st.subheader("Assumptions")
st.markdown("\n".join(f"- {a}" for a in m["assumptions"]))
st.subheader("Genetic parameters")
st.markdown("\n".join(f"- {a}" for a in GENETIC_PARAMETERS_TEXT))
st.subheader("Association: correlations and path analysis")
st.markdown("\n".join(f"- {a}" for a in ASSOCIATION_TEXT))
st.subheader("Multivariate analysis")
st.markdown("\n".join(f"- {a}" for a in MULTIVARIATE_TEXT))
st.subheader("Diagnostics")
st.markdown("\n".join(f"- {a}" for a in DIAGNOSTICS_TEXT))
st.subheader("Data handling")
st.markdown("\n".join(f"- {a}" for a in DATA_HANDLING_TEXT))
st.subheader("References")
st.markdown("\n".join(f"- {r}" for r in m["references"]))

doc = Path(__file__).resolve().parents[2] / "docs" / "statistical_methods.md"
if doc.exists():
    with st.expander("Full technical documentation (docs/statistical_methods.md)"):
        st.markdown(doc.read_text(encoding="utf-8"))
