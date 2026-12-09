import io

import numpy as np
import pandas as pd
import pytest

from breederlab.core.exceptions import SpecificationError
from breederlab.data_processing.io import (
    infer_types,
    list_sheets,
    numeric_with_invalid_as_missing,
    read_table,
)
from breederlab.data_processing.transforms import TransformLog
from breederlab.data_processing.validation import robust_z, validate_dataset

CSV = b"""genotype,block,yield,height
G1,R1,10.5,100
G2,R1,NA,98
G3,R1,12.25,abc
G1,R2,11.0,101
G2,R2,9.75,.
G3,R2,13.0,99
"""


def test_read_csv_as_text_and_hash():
    raw = read_table(CSV, "t.csv")
    assert not any(pd.api.types.is_numeric_dtype(raw.text[c]) for c in raw.text)  # nothing guessed
    assert raw.text.loc[1, "yield"] == "NA"  # not silently NaN
    assert len(raw.sha256) == 64 and raw.size_bytes == len(CSV)


def test_infer_types_explicit_missing_and_invalid():
    t = infer_types(read_table(CSV, "t.csv"), text_columns=("genotype", "block"))
    assert t.data["yield"].dtype == float
    assert np.isnan(t.data.loc[1, "yield"])
    assert t.missing_code_counts["yield"] == 1 and t.missing_code_counts["height"] == 1
    assert not pd.api.types.is_numeric_dtype(t.data["height"])  # 'abc' prevents numeric typing
    assert t.invalid_cells.to_dict("records") == [{"row": 4, "column": "height", "value": "abc"}]
    assert "height" not in t.numeric_columns


def test_numeric_genotype_labels_stay_text():
    raw = read_table(b"genotype,block,y\n1,1,2.0\n2,1,3.0\n1,2,2.5\n2,2,3.5\n", "n.csv")
    t = infer_types(raw, text_columns=("genotype", "block"))
    assert t.data["genotype"].tolist() == ["1", "2", "1", "2"]


def test_invalid_to_missing_is_explicit_and_returns_copy():
    t = infer_types(read_table(CSV, "t.csv"), text_columns=("genotype", "block"))
    before = t.data.copy()
    new = numeric_with_invalid_as_missing(t, ["height"])
    pd.testing.assert_frame_equal(t.data, before)
    assert new["height"].dtype == float and np.isnan(new.loc[2, "height"])
    log = TransformLog()
    log.add("invalid_to_missing", "height", 1)
    assert log.as_records()[0]["n_affected"] == 1


def test_excel_roundtrip_and_sheets():
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as xw:
        pd.DataFrame({"a": [1]}).to_excel(xw, sheet_name="notes", index=False)
        pd.DataFrame({"genotype": ["G1", "G2"], "block": ["R1", "R1"], "y": [1.5, 2.5]}).to_excel(
            xw, sheet_name="trial", index=False)
    content = buf.getvalue()
    assert list_sheets(content) == ["notes", "trial"]
    t = infer_types(read_table(content, "x.xlsx", sheet="trial"))
    assert t.data["y"].tolist() == [1.5, 2.5]


@pytest.mark.parametrize("content, name", [
    (b"a,b\n", "e.csv"),
    (b"a,a\n1,2\n", "d.csv"),
    (b"x", "f.json"),
])
def test_read_errors(content, name):
    with pytest.raises(SpecificationError):
        read_table(content, name)


def test_validation_report_flags():
    t = infer_types(read_table(CSV + b"G3,R2,13.0,99\n", "t.csv"), text_columns=("genotype", "block"))
    rep = validate_dataset(t.data, genotype="genotype", block="block", traits=["yield", "height"],
                           invalid_cells=t.invalid_cells, missing_code_counts=t.missing_code_counts)
    codes = {f.code for f in rep.flags}
    assert {"DUPLICATE_ROWS", "DUPLICATE_DESIGN_CELLS", "INVALID_OBSERVATIONS", "MISSING_VALUES"} <= codes
    assert len(rep.blocking) >= 2
    assert rep.columns.set_index("column").loc["yield", "missing_codes_converted"] == 1


def test_robust_z_outlier_flagged_not_removed():
    df = pd.DataFrame({"g": [f"G{i}" for i in range(20)], "b": "R1",
                       "y": [10.0 + 0.1 * i for i in range(19)] + [100.0]})
    rep = validate_dataset(df, genotype="g", block="b", traits=["y"])
    assert rep.outliers["value"].tolist() == [100.0]
    assert len(df) == 20
    assert robust_z(pd.Series([1.0, 1.0, 1.0])).isna().all()  # MAD = 0 -> undefined


def test_constant_trait_blocking():
    df = pd.DataFrame({"g": ["a", "b"], "b": ["1", "1"], "y": [3.0, 3.0]})
    rep = validate_dataset(df, genotype="g", block="b", traits=["y"])
    assert any(f.code == "CONSTANT_TRAIT" for f in rep.blocking)
