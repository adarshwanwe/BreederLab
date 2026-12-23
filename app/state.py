"""Session state and cached calls into the service layer.

The analysis dataset is always rebuilt from the untouched upload
(RawTable) plus the logged transforms, so nothing a user does in the UI
can silently alter the original observations.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from breederlab.core.exceptions import BreederLabError
from breederlab.data_processing.io import (
    DEFAULT_MISSING_CODES,
    RawTable,
    infer_types,
    numeric_with_invalid_as_missing,
    read_table,
)
from breederlab.data_processing.transforms import TransformLog
from breederlab.data_processing.validation import validate_dataset
from breederlab.services import analysis as svc

DEFAULTS = {
    "project_name": "Untitled project",
    "author": "",
    "raw": None,  # RawTable
    "is_example": False,
    "missing_codes": list(DEFAULT_MISSING_CODES),
    "invalid_to_missing": [],  # columns explicitly converted
    "transform_log": None,
    "design": "rcbd",
    "roles": {},  # entity, block, entry_type, check_value, checks, traits, alpha, check_mode
    "result": None,
    "result_key": None,
}


def init() -> None:
    for k, v in DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = TransformLog() if k == "transform_log" else (
                v.copy() if isinstance(v, (list, dict)) else v)


def reset_data() -> None:
    st.session_state.pop("_memo", None)
    for k in ("raw", "result", "result_key"):
        st.session_state[k] = None
    st.session_state.invalid_to_missing = []
    st.session_state.transform_log = TransformLog()
    st.session_state.roles = {}
    st.session_state.is_example = False


def load_upload(content: bytes, name: str, sheet: str | None) -> None:
    raw = read_table(content, name, sheet)
    reset_data()
    st.session_state.raw = raw


def load_upload_cb(content: bytes, name: str, sheet: str | None) -> None:
    """Button callback (runs before widgets are drawn)."""
    try:
        load_upload(content, name, sheet)
        st.session_state.load_error = None
    except BreederLabError as exc:
        st.session_state.load_error = str(exc)


def load_example(design: str) -> None:
    """Button callback (runs before widgets are drawn, so it may rename the project)."""
    df = svc.example_dataset(design)
    content = df.to_csv(index=False).encode()
    reset_data()
    st.session_state.raw = read_table(content, f"example_{design}_SIMULATED.csv")
    st.session_state.is_example = True
    st.session_state.design = design
    if design == "crd":
        st.session_state.roles = dict(entity="genotype", replication="replication", traits=[
            "shoot_length", "root_length", "seedling_dry_weight"], alpha=0.05)
    elif design == "rcbd":
        st.session_state.roles = dict(entity="genotype", block="block", traits=[
            "grain_yield", "plant_height", "days_to_flowering"], alpha=0.05)
    elif design == "alpha":
        st.session_state.roles = dict(entity="genotype", replication="rep", block="block", traits=[
            "seed_yield", "plant_height", "pods_per_plant"], alpha=0.05)
    else:
        st.session_state.roles = dict(entity="entry", block="block", entry_type="type", check_value="check",
                                      check_mode="column", traits=["seed_yield_per_plant", "plant_height"],
                                      alpha=0.05)
    if st.session_state.project_name == DEFAULTS["project_name"]:
        st.session_state.project_name = "Example (" + {"crd": "CRD", "rcbd": "RCBD", "augmented": "augmented RCBD",
                                                       "alpha": "alpha lattice"}[design] + ")"


def role_columns() -> tuple[str, ...]:
    r = st.session_state.roles
    if st.session_state.design == "crd":
        return tuple(c for c in (r.get("entity"), r.get("replication")) if c)
    cols = [r.get("entity"), r.get("block")]
    if st.session_state.design == "alpha":
        cols.append(r.get("replication"))
    if st.session_state.design == "augmented" and r.get("check_mode", "column") == "column":
        cols.append(r.get("entry_type"))
    return tuple(c for c in cols if c)


def memo(name: str, key, compute):
    """Last value of a derived table for this session. Streamlit re-runs the whole page on every
    click; without this a large file would be parsed, checked and hashed again each time. Only the
    latest value per name is kept, so memory does not build up. Values must not be modified."""
    store = st.session_state.setdefault("_memo", {})
    if name not in store or store[name][0] != key:
        store[name] = (key, compute())
    return store[name][1]


def _typed_key() -> tuple:
    raw: RawTable = st.session_state.raw
    return (raw.sha256, raw.sheet, raw.filename, tuple(st.session_state.missing_codes), role_columns())


def data_key() -> tuple:
    """Identifies the analysis dataset: the file, the missing-value codes, column roles and conversions."""
    return _typed_key() + (tuple(st.session_state.invalid_to_missing),)


def typed():
    return memo("typed", _typed_key(), lambda: infer_types(
        st.session_state.raw, tuple(st.session_state.missing_codes), text_columns=role_columns()))


def analysis_data() -> pd.DataFrame:
    """Typed data + explicitly requested conversions (logged)."""
    t = typed()
    conv = [c for c in st.session_state.invalid_to_missing if c in t.data.columns]
    return memo("data", data_key(), lambda: numeric_with_invalid_as_missing(t, conv)) if conv else t.data


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def current_spec():
    r = st.session_state.roles
    d = st.session_state.design
    if not r.get("entity") or not r.get("traits") or (d not in ("crd", "augmented") and not r.get("block")):
        return None
    try:
        if d == "crd":
            return svc.build_spec("crd", genotype=r["entity"], replication=r.get("replication"), traits=r["traits"],
                                  alpha=r.get("alpha", 0.05))
        if d == "rcbd":
            return svc.build_spec("rcbd", genotype=r["entity"], block=r["block"], traits=r["traits"],
                                  alpha=r.get("alpha", 0.05))
        if d == "alpha":
            if not r.get("replication"):
                return None
            return svc.build_spec("alpha", genotype=r["entity"], replication=r["replication"], block=r["block"],
                                  traits=r["traits"], alpha=r.get("alpha", 0.05))
        common = dict(entry=r["entity"], block=r.get("block"), traits=r["traits"], alpha=r.get("alpha", 0.05))
        mode = r.get("check_mode", "column")
        if mode == "column":
            return svc.build_spec("augmented", **common, entry_type=r.get("entry_type"),
                                  check_value=r.get("check_value", "check"))
        checks = memo("checks", (data_key(), r["entity"]),
                      lambda: svc.detect_checks(analysis_data()[r["entity"]])) if mode == "auto" else r.get("checks", [])
        return svc.build_spec("augmented", **common, checks=[str(c) for c in checks])
    except (ValueError, BreederLabError):
        return None


def current_key(df: pd.DataFrame, spec) -> str:
    from breederlab.core.provenance import dataframe_hash

    # `df` is always analysis_data(), which data_key() identifies
    digest = memo("hash", data_key(), lambda: dataframe_hash(df))
    return f"{st.session_state.design}|{digest}|{svc.spec_key(spec)}"


CACHE = dict(show_spinner=False, max_entries=6, ttl=3600)  # shared by all visitors: keep it small


@st.cache_data(**CACHE)
def cached_run(df: pd.DataFrame, design: str, spec_json: str):
    import json

    spec = svc.DESIGNS[design].spec_cls(**json.loads(spec_json))
    return svc.run_analysis(df, design, spec)


def validation(df: pd.DataFrame):
    r = st.session_state.roles
    return memo("validation", (data_key(), st.session_state.design, r.get("entity"), r.get("block"),
                               r.get("replication"), tuple(r.get("traits", []))), lambda: _validate(df))


def _validate(df: pd.DataFrame):
    r = st.session_state.roles
    t = typed()
    # in a CRD the optional replication number identifies the unit within a genotype
    block = r.get("replication") if st.session_state.design == "crd" else r.get("block")
    if st.session_state.design == "alpha" and r.get("replication") and block:
        # incomplete-block labels restart in each replication: a block is (replication, block)
        df = df.assign(**{"block within replication": df[r["replication"]].astype(str) + " / " + df[block].astype(str)})
        block = "block within replication"
    return validate_dataset(df, genotype=r.get("entity"), block=block, traits=r.get("traits", []),
                            invalid_cells=t.invalid_cells if not st.session_state.invalid_to_missing else
                            t.invalid_cells[~t.invalid_cells["column"].isin(st.session_state.invalid_to_missing)],
                            missing_code_counts=t.missing_code_counts,
                            allow_repeats=st.session_state.design == "augmented")


def result_is_current() -> bool:
    if st.session_state.result is None or st.session_state.raw is None:
        return False
    spec = current_spec()
    if spec is None:
        return False
    try:
        return current_key(analysis_data(), spec) == st.session_state.result_key
    except Exception:
        return False


def source_info() -> dict:
    raw: RawTable = st.session_state.raw
    return {"filename": raw.filename, "sheet": raw.sheet, "file_sha256": raw.sha256,
            "rows": len(raw.text), "columns": raw.text.shape[1]}


# ------------------------------------------------------------ multi-trait (cached)
@st.cache_data(**CACHE)
def cached_association(key: str, traits: tuple, _df: pd.DataFrame, design: str, spec_json: str, _result):
    import json

    spec = svc.DESIGNS[design].spec_cls(**json.loads(spec_json))
    return svc.association(_df, design, spec, _result, list(traits))


@st.cache_data(**CACHE)
def cached_multivariate(key: str, traits: tuple, scale: bool, ward_k: int, ward_distance: str, _cov, _result):
    return svc.multivariate(_cov, _result, list(traits), scale=scale, ward_k=ward_k, ward_distance=ward_distance)


def remember(**choices) -> None:
    """Keep analysis choices for the report. Widget keys are cleared when the user leaves a page,
    so they are copied to a plain session entry that survives navigation."""
    st.session_state.setdefault("report_choices", {}).update(choices)


def choice(name: str, default=None):
    return st.session_state.get("report_choices", {}).get(name, default)


def current_spec_json() -> str:
    import json

    return json.dumps(current_spec().model_dump(), default=str)


@st.cache_data(**CACHE)
def cached_report_extras(key: str, traits: tuple, k: float, vc_method, path_dep, path_preds: tuple, path_matrix: str,
                         ward_k: int, ward_dist: str, scale: bool, *, _df, design: str, spec_json: str, _result):
    import json

    spec = svc.DESIGNS[design].spec_cls(**json.loads(spec_json))
    return svc.report_extras(_result, _df, design, spec, k=k, vc_method=vc_method, traits=list(traits),
                             path_dependent=path_dep, path_predictors=list(path_preds) or None,
                             path_matrix=path_matrix, ward_k=ward_k, ward_distance=ward_dist, scale=scale)


def require_current_result():
    """Stop the page unless a current analysis exists. Returns (result, data, spec_json)."""
    import json

    res = st.session_state.result
    if res is None:
        st.info("No analysis yet.")
        st.page_link("views/design.py", label="Go to Design & analysis", icon=":material/arrow_back:")
        st.stop()
    if not result_is_current():
        st.warning("The data or settings changed after the last run. Re-run the analysis first.", icon="⚠️")
        st.stop()
    return res, analysis_data(), json.dumps(current_spec().model_dump(), default=str)
