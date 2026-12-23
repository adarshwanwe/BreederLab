import json

import pandas as pd
import streamlit as st

import state
import ui
from breederlab.core.exceptions import BreederLabError
from breederlab.reporting.methods_text import METHODS
from breederlab.services import analysis as svc
from breederlab.visualization import plots

ui.page_header("Design & analysis", "Choose the experimental design, map the columns and run the analysis.")

if st.session_state.raw is None:
    st.info("Load data first.")
    st.page_link("views/data.py", label="Go to Data", icon=":material/arrow_back:")
    st.stop()
if st.session_state.is_example:
    ui.simulated_banner()

roles = st.session_state.roles
cols = list(state.typed().data.columns)


def guess(cands, exclude=()):
    low = {c.lower(): c for c in cols if c not in exclude}
    for cand in cands:
        for k, c in low.items():
            if k == cand or k.startswith(cand):
                return c
    return None


def idx(options, value):
    return options.index(value) if value in options else 0


design = st.radio("Experimental design", list(svc.DESIGNS), horizontal=True,
                  index=list(svc.DESIGNS).index(st.session_state.design),
                  format_func=lambda k: svc.DESIGNS[k].label)
if design != st.session_state.design:
    st.session_state.design = design
    st.rerun()
pic, about = st.columns([1, 4], gap="medium", vertical_alignment="center")
with pic:
    ui.plan(design, text=False)
with about:
    st.markdown(svc.DESIGNS[design].description)
    ui.formula(METHODS[design]["model"])
st.write("")

left, right = st.columns([1, 1], gap="large")
with left:
    st.subheader("Columns")
    ent_label = "Genotype / entry column (checks and tests together)" if design == "augmented" else "Genotype column"
    entity = st.selectbox(ent_label, cols, index=idx(cols, roles.get("entity") or guess(
        ["genotype", "entry", "geno", "line", "variety", "accession", "acc", "germplasm", "cultivar",
         "hybrid", "clone", "mutant", "treatment", "trt"])))
    if design == "alpha":
        rep_opts = [c for c in cols if c != entity]
        replication = st.selectbox("Replication column", rep_opts, index=idx(rep_opts, roles.get("replication") or guess(
            ["rep", "replication", "r"], exclude=(entity,))))
        blk_opts = [c for c in cols if c not in (entity, replication)]
        block = st.selectbox("Incomplete-block column (within replication)", blk_opts,
                             index=idx(blk_opts, roles.get("block") or guess(["block", "blk", "iblock", "b"],
                                                                             exclude=(entity, replication))),
                             help="Block labels may restart in every replication (B1, B2, … in each rep).")
        new = dict(roles, entity=entity, block=block, replication=replication)
    elif design == "crd":
        NONE = "(none)"
        rep_opts = [NONE] + [c for c in cols if c != entity]
        if "replication" in roles:  # chosen before (None = the user chose none)
            default = roles["replication"] or NONE
        else:
            default = next((c for c in rep_opts if c.lower().replace(" ", "_") in (
                "rep", "reps", "replication", "replicate", "r", "pot", "pot_no", "plot", "plot_no", "block")), NONE)
        picked = st.selectbox("Replication or pot-number column (optional)", rep_opts, index=idx(rep_opts, default),
                              help="Only used to find duplicate rows. A CRD has no replication effect in its model.")
        new = dict(roles, entity=entity, block=None, replication=None if picked == NONE else picked)
    elif design == "augmented":
        NONE = "(no blocks)"
        blk_opts = [c for c in cols if c != entity] + [NONE]
        if "block" in roles and roles.get("block_chosen"):
            default = roles["block"] or NONE
        else:
            default = roles.get("block") or guess(["block", "blk", "rep", "replication", "r"], exclude=(entity,)) or NONE
        picked = st.selectbox("Block column", blk_opts, index=idx(blk_opts, default),
                              help="Blocks may hold any number of entries. Choose (no blocks) if the field was not "
                                   "divided, or if a single check was grown only once in each block.")
        block = None if picked == NONE else picked
        new = dict(roles, entity=entity, block=block, block_chosen=True)
    else:
        block = st.selectbox("Block / replication column", [c for c in cols if c != entity],
                             index=idx([c for c in cols if c != entity], roles.get("block") or guess(
                                 ["block", "rep", "replication", "blk", "r"], exclude=(entity,))))
        new = dict(roles, entity=entity, block=block)
    if design == "augmented":
        CHECK_WORDS = {"check", "checks", "control", "controls", "standard", "std", "chk", "c", "yes", "true"}
        tdata = state.typed().data
        others = [c for c in cols if c not in (entity, block)]
        if "check_mode" in roles:
            mode0 = roles["check_mode"]
        else:  # a column that marks checks if there is one, otherwise find the repeated entries
            hit = next((c for c in others if tdata[c].nunique() <= 20 and
                        any(str(v).strip().casefold() in CHECK_WORDS - {"c", "yes", "true"}
                            for v in tdata[c].dropna().unique())), None)
            mode0 = "column" if hit else "auto"
            if hit:
                roles = dict(roles, entry_type=hit)
        modes = {"column": "A column marks them", "auto": "Find them: entries grown more than once",
                 "list": "I pick them from a list"}
        mode = st.radio("How are the checks identified?", list(modes), index=list(modes).index(mode0),
                        format_func=modes.get)
        new["check_mode"] = mode
        if mode == "column":
            if not others:
                st.error("No column left to mark checks. Choose another way.")
            else:
                tcol = st.selectbox("Column that marks checks", others, index=idx(others, roles.get("entry_type") or guess(
                    ["type", "check", "entry_type", "kind", "status"], exclude=(entity, block))))
                vals = sorted(tdata[tcol].dropna().astype(str).str.strip().unique())[:200]
                prev = roles.get("check_value", [])
                prev = [v for v in ([prev] if isinstance(prev, str) else prev) if v in vals]
                cv = st.multiselect("Value(s) that mean “check”", vals, key=f"check_values_{tcol}",
                                    default=prev or [v for v in vals if v.casefold() in CHECK_WORDS],
                                    help="Pick more than one if checks are written differently (Check, check, control). "
                                         "Rows left blank in this column count as test entries.")
                new.update(entry_type=tcol, check_value=cv)
        elif mode == "list":
            ents = sorted(tdata[entity].dropna().astype(str).unique())
            prev = [c for c in roles.get("checks", []) if c in ents]
            new["checks"] = st.multiselect("Check entries (one or more)", ents, default=prev)

with right:
    st.subheader("Traits and settings")
    if new != roles:  # role columns change typing (design columns are kept as text)
        st.session_state.roles = new
        st.rerun()
    df = state.analysis_data()
    used = set(state.role_columns())
    numeric = [c for c in state.numeric_columns(df) if c not in used]
    nonnum = [c for c in df.columns if c not in used and c not in numeric]
    traits = st.multiselect("Traits to analyse", numeric, default=[t for t in roles.get("traits", []) if t in numeric]
                            or numeric)
    if nonnum:
        st.caption("Not numeric, so not offered as traits: " + ", ".join(ui.md(c) for c in nonnum) +
                   ". See Data → Data checks if these should be numeric.")
    alpha = st.select_slider("Significance level α (tests and critical differences)", [0.01, 0.05, 0.10],
                             value=roles.get("alpha", 0.05))
    if traits != roles.get("traits") or alpha != roles.get("alpha"):
        st.session_state.roles = dict(new, traits=traits, alpha=alpha)
        st.rerun()

st.divider()
spec = state.current_spec()
if spec is None:
    st.warning("Complete the column mapping and choose at least one trait.")
    st.stop()

# ---- layout summary and validation
d = df
st.subheader("Layout check")
c = st.columns(5)
n_ent = d[entity].nunique()
n_blk = d[new["block"]].nunique() if new.get("block") else 0
if design == "augmented":
    try:
        lay = state.memo("layout", (state.data_key(), svc.spec_key(spec)), lambda: svc.layout_summary(d, spec))
    except BreederLabError as exc:
        st.error(str(exc))
        st.stop()
    if not lay["n_checks"]:
        st.error("No checks found. " + ("No entry is grown more than once, so nothing estimates the error."
                                        if new["check_mode"] == "auto" else "Say which entries are the checks."))
        st.stop()
    c[0].metric("Blocks", lay["n_blocks"] or "none")
    c[1].metric("Checks", lay["n_checks"])
    c[2].metric("Test entries", lay["n_tests"])
    c[3].metric("Plots", lay["n_plots"])
    c[4].metric("Error df", lay["error_df"],
                help="Exact for this layout. It is (b − 1)(c − 1) when every check is once in every block.")
    if lay["problem"]:
        st.error(lay["problem"])
        st.stop()
    lo, hi = lay["tests_per_block"]
    names = lay["checks"]
    st.caption("Checks: " + ", ".join(ui.md(x) for x in names[:15]) + (f" and {len(names) - 15} more" if len(names) > 15 else "")
               + (f". Test entries per block: {lo}" + (f" to {hi}" if hi != lo else "") if lay["n_blocks"] else "") + ".")
elif design == "alpha":
    rcol = spec.replication
    nrep = d[rcol].nunique()
    nib = (d[rcol].astype(str) + "::" + d[block].astype(str)).nunique()
    c[0].metric("Genotypes", n_ent)
    c[1].metric("Replications", nrep)
    c[2].metric("Incomplete blocks", nib, help="Counted within replications.")
    c[3].metric("Block size (typical)", int((d[rcol].astype(str) + "::" + d[block].astype(str)).value_counts().mode().iloc[0]))
    c[4].metric("Plots", len(d))
elif design == "crd":
    reps = d[entity].value_counts()
    lo, hi = int(reps.min()), int(reps.max())
    c[0].metric("Genotypes", n_ent)
    c[1].metric("Replications", str(lo) if lo == hi else f"{lo}–{hi}")
    c[2].metric("Units (plots)", len(d))
    c[3].metric("Equal replication", "yes" if lo == hi else "no")
    c[4].metric("Error df", max(len(d) - n_ent, 0), help="N − g, before removing any missing values.")
else:
    c[0].metric("Genotypes", n_ent)
    c[1].metric("Blocks", n_blk)
    c[2].metric("Plots", len(d))
    c[3].metric("Complete layout", "yes" if len(d) == n_ent * n_blk else "no")
    c[4].metric("Error df (if complete)", max((n_ent - 1) * (n_blk - 1), 0))

rep = state.validation(d)
vflags = list(rep.flags)
ui.flags(vflags, "Data checks passed for the selected columns.")
if len(rep.duplicate_cells):
    ui.table(rep.duplicate_cells)
blocking = rep.blocking

n_blocks = (d[new["replication"]].astype(str) + "::" + d[new["block"]].astype(str)).nunique() if design == "alpha" else n_blk
if len(d) > 12_000 or n_blocks > 600:
    st.info(f"Large trial: {len(d):,} plots" + (f" in {n_blocks:,} blocks" if n_blocks > 1 else "") + ". The analysis "
            "may take a minute or more. Online, memory is shared by all users, so the Windows app is the safer "
            "choice for trials of this size.", icon=":material/hourglass_top:")

run = st.button("Run analysis", type="primary", disabled=bool(blocking),
                help="Resolve blocking issues first." if blocking else None)
if run:
    with st.spinner("Fitting models…"):
        try:
            res = state.cached_run(d, design, json.dumps(spec.model_dump(), default=str))
        except BreederLabError as exc:
            st.error(f"{type(exc).__name__}: {exc}")
            st.stop()
    st.session_state.result = res
    st.session_state.result_key = state.current_key(d, spec)
    st.session_state.validation_flags = vflags
    st.rerun()

if state.result_is_current():
    res = st.session_state.result
    n_warn = sum(f.severity.value != "info" for f in res.all_flags())
    st.success(f"Analysis complete: {len(res.traits)} trait(s)"
               + (f", {n_warn} warning(s) to review." if n_warn else ", no warnings."), icon=":material/check_circle:")
    st.page_link("views/results.py", label="View results", icon=":material/arrow_forward:")
elif st.session_state.result is not None:
    st.warning("Settings or data changed since the last run. Re-run to update the results.")

# ---- the trial as a map of plots
if len(d) <= plots.MAP_MAX_PLOTS:
    st.divider()
    head, pick = st.columns([3, 1], vertical_alignment="bottom")
    head.subheader("Trial map")
    shown = pick.selectbox("Colour plots by", traits, key="map_trait")
    st.plotly_chart(plots.trial_map_figure(
        d, entity, shown, block=new.get("block"), replication=new.get("replication") if design == "alpha" else None,
        checks=svc.check_mask(d, spec) if design == "augmented" else None), width="stretch",
        config={"displaylogo": False})
    st.caption("One square is one plot. Darker is a higher value; an outlined empty square has no value. Plots follow "
               "the order of your file, which may differ from their position in the field."
               + (" Checks have a marigold border." if design == "augmented" else ""))
