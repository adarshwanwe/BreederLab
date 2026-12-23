"""Headless end-to-end tests of the Streamlit app (streamlit.testing AppTest).

They walk the workflow: load data -> choose design -> run -> results/plots/reports.
They check that no page raises, and that numbers displayed equal the engine's.
"""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py")
TIMEOUT = 120


def _fresh():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, at.exception
    return at


def _load_example(at, design):
    at.segmented_control(key="data_source").set_value("Simulated example").run()
    at.selectbox[0].set_value(design).run()
    next(b for b in at.button if b.label == "Load example").click().run()
    assert not at.exception, at.exception
    assert at.session_state["raw"] is not None and at.session_state["is_example"]
    return at


def _run_analysis(at):
    at.switch_page("views/design.py").run()
    assert not at.exception, at.exception
    next(b for b in at.button if b.label == "Run analysis").click().run()
    assert not at.exception, at.exception
    assert at.session_state["result"] is not None
    return at


def test_landing_page_renders():
    at = _fresh()
    assert any("Data" == t.value for t in at.title)
    assert any("simulated trial" in s.value for s in at.subheader)  # the start page offers the four examples


@pytest.mark.parametrize("design", ["crd", "rcbd", "augmented", "alpha"])
def test_full_workflow(design):
    at = _run_analysis(_load_example(_fresh(), design))
    res = at.session_state["result"]

    at.switch_page("views/results.py").run()
    assert not at.exception, at.exception
    trait = list(res.traits)[0]
    shown = {m.label: m.value for m in at.metric}
    assert shown["Error df"] == str(res[trait].error_df)
    assert shown["Plots analysed"] == str(res[trait].n_obs)
    summary = at.dataframe[0].value
    assert list(summary["Trait"]) == list(res.traits)
    assert summary["MS error"].iloc[0] == pytest.approx(res[trait].error_ms)
    assert any("SIMULATED example data" in m.value for m in at.markdown)  # banner present

    for page in ("views/genetics.py", "views/association.py", "views/multivariate.py", "views/plots.py"):
        at.switch_page(page).run()
        assert not at.exception, (page, at.exception)
    # genetic parameters page shows the engine's numbers
    at.switch_page("views/genetics.py").run()
    gp_tab = at.dataframe[0].value
    from breederlab.services import analysis as svc

    expected, _, _ = svc.genetic_parameters(res)
    assert list(gp_tab["Trait"]) == list(expected["Trait"])
    assert gp_tab["h² (broad sense)"].to_numpy() == pytest.approx(expected["h² (broad sense)"].to_numpy())

    at.switch_page("views/reports.py").run()
    assert not at.exception, at.exception
    assert any(b.label == "Build PDF" for b in at.button)
    next(b for b in at.button if b.label == "Build PDF").click().run()
    assert not at.exception, at.exception

    at.switch_page("views/methods.py").run()
    assert not at.exception, at.exception


def test_switching_between_crd_and_rcbd_uses_the_right_columns():
    at = _load_example(_fresh(), "rcbd")
    at.switch_page("views/design.py").run()
    radio = next(r for r in at.radio if r.label == "Experimental design")
    radio.set_value("crd").run()
    assert not at.exception, at.exception
    roles = at.session_state["roles"]
    assert roles["block"] is None and roles["replication"] == "block"  # label only, not offered as a trait
    next(b for b in at.button if b.label == "Run analysis").click().run()
    assert not at.exception, at.exception
    assert at.session_state["result"].design == "CRD" and at.session_state["result"]["grain_yield"].error_df == 40
    at.switch_page("views/plots.py").run()
    assert not at.exception, at.exception
    at.switch_page("views/design.py").run()
    next(r for r in at.radio if r.label == "Experimental design").set_value("rcbd").run()
    assert at.session_state["roles"]["block"] == "block"
    _run_analysis(at)
    assert at.session_state["result"]["grain_yield"].error_df == 38


def test_crd_upload_without_replication_column():
    csv = "genotype,yield\n" + "\n".join(f"G{g},{10 + g + 0.3 * r * (-1) ** (g + r)}" for g in range(1, 5)
                                           for r in range(1, 3 + g % 3))
    at = _fresh()
    at.file_uploader[0].upload("pots.csv", csv.encode(), "text/csv").run()
    next(b for b in at.button if b.label == "Load data").click().run()
    at.switch_page("views/design.py").run()
    next(r for r in at.radio if r.label == "Experimental design").set_value("crd").run()
    _run_analysis(at)
    assert at.session_state["roles"]["replication"] is None
    for page in ("views/results.py", "views/plots.py", "views/reports.py"):
        at.switch_page(page).run()
        assert not at.exception, (page, at.exception)


def test_changing_settings_marks_results_stale():
    at = _run_analysis(_load_example(_fresh(), "rcbd"))
    at.select_slider[0].set_value(0.01).run()  # alpha changes -> result out of date
    assert not at.exception
    assert any("changed since the last run" in w.value for w in at.warning)
    at.switch_page("views/reports.py").run()
    assert any("Re-run the analysis before exporting" in e.value for e in at.error)


def test_upload_with_invalid_entries_requires_explicit_conversion(tmp_path):
    csv = ("genotype,block,yield\n" + "\n".join(
        f"G{g},R{r},{'bad' if (g, r) == (1, 1) else 10 + g + r * 0.5}" for g in range(1, 6) for r in range(1, 4)))
    at = _fresh()
    at.file_uploader[0].upload("trial.csv", csv.encode(), "text/csv").run()
    next(b for b in at.button if b.label == "Load data").click().run()
    assert not at.exception, at.exception
    assert at.session_state["raw"].filename == "trial.csv"
    # 'yield' is not numeric yet -> blocked; data-check tab lists the bad cell
    assert any("non-numeric" in e.value.lower() or "invalid" in e.value.lower() for e in list(at.error) + list(at.warning))
    form_ms = [m for m in at.multiselect if m.label == "Columns to convert"][0]
    form_ms.set_value(["yield"])
    [c for c in at.checkbox if c.label.startswith("I confirm")][0].check()
    at.form_submit_button[0].click().run()
    assert at.session_state["invalid_to_missing"] == ["yield"]
    log = at.session_state["transform_log"].as_records()
    assert log[-1]["action"] == "invalid_to_missing" and log[-1]["n_affected"] == 1
    _run_analysis(at)
    res = at.session_state["result"]
    assert res["yield"].n_obs == 14 and any(f.code == "MISSING_TRAIT_VALUES" for f in res["yield"].flags)


def test_report_uses_choices_made_on_analysis_pages():
    at = _run_analysis(_load_example(_fresh(), "alpha"))
    at.switch_page("views/multivariate.py").run()
    next(s for s in at.slider if s.label == "Ward clusters").set_value(3).run()
    assert not at.exception, at.exception
    at.switch_page("views/reports.py").run()  # the widget key is gone after leaving the page ...
    assert not at.exception, at.exception
    assert at.session_state["report_choices"]["ward_k"] == 3  # ... but the report still sees the choice
    assert not any("Not in report" in c.value for c in at.caption)


def _walk(node):
    yield node
    for ch in getattr(node, "children", {}).values():
        yield from _walk(ch)


@pytest.mark.parametrize("design", ["alpha", "augmented", "rcbd", "crd"])
def test_figure_catalogue_page(design):
    import io
    import zipfile

    at = _run_analysis(_load_example(_fresh(), design))
    at.switch_page("views/figures.py").run()
    assert not at.exception, at.exception
    for fam in ("Correlation", "PCA", "Clustering", "Groups"):
        at.button_group(key="fig_family").set_value(fam).run()
        assert not at.exception, (fam, at.exception)
        n_img = sum(1 for e in _walk(at._tree) if type(e).__name__ == "Image")
        n_na = sum(1 for i in at.info if "not available" in i.value or "Choose" in i.value or "Needs" in i.value)
        assert n_img + n_na >= 1, fam  # every figure is drawn or says why not
    # pick two figures from different families and build the set
    at.button_group(key="fig_family").set_value("Correlation").run()
    at.checkbox(key="fig_pick_corr_triangle").check().run()
    at.button_group(key="fig_family").set_value("PCA").run()
    at.checkbox(key="fig_pick_pca_scree").check().run()
    assert set(at.session_state["fig_chosen"]) == {"corr_triangle", "pca_scree"}
    next(b for b in at.button if b.label.startswith("Build ZIP")).click().run()
    assert not at.exception, at.exception
    z = zipfile.ZipFile(io.BytesIO(at.session_state["fig_zip"]))
    names = z.namelist()
    assert "README.txt" in names and any(n.endswith(".png") for n in names)
    assert any(n.startswith("tables/") and n.endswith(".csv") for n in names)
    assert "SIMULATED" in z.read("README.txt").decode()


# ------------------------------------------------------------ augmented design with any material and layout
def _with_table(df):
    from breederlab.data_processing.io import read_table

    at = _fresh()
    at.session_state["raw"] = read_table(df.to_csv(index=False).encode(), "germplasm.csv")
    at.session_state["design"] = "augmented"
    at.session_state["roles"] = {}
    at.switch_page("views/design.py").run()
    assert not at.exception, at.exception
    return at


def _all_pages(at):
    next(b for b in at.button if b.label == "Run analysis").click().run()
    assert not at.exception, at.exception
    for page in ("results", "genetics", "association", "multivariate", "plots", "figures", "reports"):
        at.switch_page(f"views/{page}.py").run()
        assert not at.exception, (page, at.exception)
    next(b for b in at.button if b.label == "Build PDF").click().run()
    assert not at.exception, at.exception
    return at.session_state["result"]


def _germplasm(tests, checks, seed=5):
    import numpy as np

    from breederlab.simulation.synthetic import simulate_augmented_flexible

    df, _ = simulate_augmented_flexible(tests, checks, seed=seed)
    rng = np.random.default_rng(seed)
    df["days_to_flower"] = (60 - 0.3 * df["yield"] + rng.normal(0, 2, len(df))).round(1)
    df["pods"] = (20 + 0.5 * df["yield"] + rng.normal(0, 3, len(df))).round(1)
    return df.rename(columns={"entry": "Accession No", "block": "Blk"})


def test_germplasm_file_without_a_check_column_finds_checks_by_itself():
    df = _germplasm([7, 20, 12, 15], [[0, 1, 2, 3, 3]] * 4).drop(columns="type")
    at = _with_table(df)
    roles = at.session_state["roles"]
    assert (roles["entity"], roles["block"], roles["check_mode"]) == ("Accession No", "Blk", "auto")
    shown = {m.label: m.value for m in at.metric}
    assert (shown["Checks"], shown["Test entries"], shown["Blocks"]) == ("4", "54", "4")
    res = _all_pages(at)
    assert shown["Error df"] == str(res["yield"].error_df)


def test_single_check_without_blocks_through_the_app():
    df = _germplasm([12] * 6, [[0]] * 6)
    at = _with_table(df)
    assert any("without blocks" in e.value for e in at.error)  # says what to do
    next(s for s in at.selectbox if s.label == "Block column").set_value("(no blocks)").run()
    assert not at.exception and not at.error
    assert _all_pages(at).design == "Augmented CRD (no blocks)"


def test_checks_written_in_different_ways_are_all_offered():
    df = _germplasm([10] * 5, [[0, 1, 2]] * 5)
    df["type"] = df["Accession No"].map({"Check1": "Check", "Check2": "check", "Check3": "Control"}).fillna("accession")
    at = _with_table(df)
    assert at.session_state["roles"]["check_value"] == ["Check", "Control", "check"]
    assert {m.label: m.value for m in at.metric}["Checks"] == "3"


def test_large_file_is_processed_once_not_on_every_click(monkeypatch):
    """Streamlit re-runs the page on each click; the file must not be parsed and checked again."""
    import state
    from breederlab.data_processing.io import read_table
    from breederlab.simulation.synthetic import simulate_augmented

    calls = {"types": 0, "checks": 0}
    real_types, real_checks = state.infer_types, state.validate_dataset
    monkeypatch.setattr(state, "infer_types", lambda *a, **k: calls.update(types=calls["types"] + 1) or real_types(*a, **k))
    monkeypatch.setattr(state, "validate_dataset",
                        lambda *a, **k: calls.update(checks=calls["checks"] + 1) or real_checks(*a, **k))
    df, _ = simulate_augmented(4, 6000, 60, seed=1)
    df["b"] = df["yield"] * 2 + 1
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.session_state["raw"] = read_table(df.to_csv(index=False).encode(), "big.csv")
    at.session_state["design"] = "augmented"
    at.session_state["roles"] = dict(entity="entry", block="block", block_chosen=True, entry_type="type",
                                     check_value=["check"], check_mode="column", traits=["yield"], alpha=0.05)
    at.switch_page("views/design.py").run()
    before = dict(calls)
    at.run()
    at.run()
    assert not at.exception and calls == before
    next(b for b in at.button if b.label == "Run analysis").click().run()
    assert not at.exception and "Analysis complete" in at.success[-1].value
    at.switch_page("views/plots.py").run()
    assert not at.exception and at.slider(key="rank_top").max == 200
    at.switch_page("views/reports.py").run()
    assert not at.exception


@pytest.mark.parametrize("design", ["crd", "rcbd", "augmented", "alpha"])
def test_start_page_example_leads_to_a_trial_map(design):
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.button(key=f"plan_{design}").click().run()
    assert not at.exception and at.session_state["design"] == design
    at.switch_page("views/design.py").run()
    assert not at.exception and any(s.value == "Trial map" for s in at.subheader)
    assert at.selectbox(key="map_trait").options
