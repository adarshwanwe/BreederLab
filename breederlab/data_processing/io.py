"""Reading uploaded tables without silent conversion.

Every cell is first read as text, so pandas' own NA guessing is switched off.
`infer_types` then converts explicitly:

* cells that exactly match one of the declared missing-value codes become
  missing, and the count for each column is recorded;
* a column becomes numeric only if every non-missing cell parses as a
  number. Otherwise it stays text, and the cells that don't parse are listed
  as invalid observations (see validation.py).

The original bytes and their SHA-256 hash are kept, so the uploaded file
can always be reproduced.
"""

from __future__ import annotations

import csv
import hashlib
import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from breederlab.core.exceptions import SpecificationError

DEFAULT_MISSING_CODES = ("", "NA", "N/A", "na", "n/a", "NaN", "nan", ".", "-", "*")


@dataclass(frozen=True)
class RawTable:
    """The uploaded file, read as text and never modified."""

    text: pd.DataFrame
    filename: str
    sheet: str | None
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class TypedTable:
    data: pd.DataFrame
    missing_codes: tuple[str, ...]
    missing_code_counts: dict = field(default_factory=dict)  # column -> n cells converted
    invalid_cells: pd.DataFrame = field(default_factory=pd.DataFrame)  # row, column, value
    numeric_columns: tuple[str, ...] = ()


def list_sheets(content: bytes) -> list[str]:
    return pd.ExcelFile(io.BytesIO(content)).sheet_names


def read_table(content: bytes, filename: str, sheet: str | None = None) -> RawTable:
    name = filename.lower()
    buf = io.BytesIO(content)
    try:
        if name.endswith((".xlsx", ".xlsm", ".xls")):
            sheet = sheet if sheet is not None else list_sheets(content)[0]
            df = pd.read_excel(buf, sheet_name=sheet, dtype=str, keep_default_na=False, header=None)
        elif name.endswith((".csv", ".txt", ".tsv")):
            df = pd.read_csv(buf, dtype=str, keep_default_na=False, sep=_sniff_delimiter(content),
                             engine="python", encoding="utf-8-sig", header=None)
            sheet = None
        else:
            raise SpecificationError(f"Unsupported file type: {filename} (use CSV or Excel).")
    except SpecificationError:
        raise
    except Exception as exc:  # parser errors -> one clear domain error
        raise SpecificationError(f"Could not read {filename}: {exc}") from exc
    if df.empty:
        raise SpecificationError("The file is empty.")
    # header read by hand: pandas would silently rename duplicate names (a, a.1)
    header = [str(c).strip() for c in df.iloc[0]]
    df = df.iloc[1:].reset_index(drop=True)
    df.columns = header
    if len(set(header)) != len(header):
        raise SpecificationError("Duplicate column names in the header row.")
    if df.empty:
        raise SpecificationError("The table has no data rows.")
    df = df.apply(lambda s: s.astype(object).map(lambda v: v.strip() if isinstance(v, str) else v))
    return RawTable(df, filename, sheet, hashlib.sha256(content).hexdigest(), len(content))


def _sniff_delimiter(content: bytes) -> str:
    """Delimiter among , ; tab | (audit D7: free sniffing mis-split single-column files)."""
    sample = content[:64_000].decode("utf-8-sig", errors="replace")
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def _parse_number(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def infer_types(raw: RawTable, missing_codes=DEFAULT_MISSING_CODES,
                text_columns: tuple[str, ...] = ()) -> TypedTable:
    """Explicit typing; `text_columns` (design factors) are never converted to numbers."""
    codes = tuple(missing_codes)
    out = {}
    counts, invalid, numeric = {}, [], []
    for col in raw.text.columns:
        s = raw.text[col]
        is_missing = s.isin(codes)
        counts[col] = int(is_missing.sum())
        s = s.where(~is_missing, None)
        if col in text_columns:
            out[col] = s
            continue
        parsed = _parse_number(s)
        # "inf", "-Infinity" etc. parse as numbers but are not observations (audit D6)
        bad = s.notna() & (parsed.isna() | ~np.isfinite(parsed.astype(float)))
        n_ok = int((s.notna() & ~bad).sum())
        if n_ok and not bad.any():
            out[col] = parsed.astype(float)
            numeric.append(col)
        else:
            out[col] = s
            # mostly numeric column with a few unparseable entries -> invalid observations
            if n_ok and bad.sum() <= 0.5 * s.notna().sum():
                for idx in s.index[bad]:
                    invalid.append({"row": int(idx) + 2, "column": col, "value": s[idx]})
    data = pd.DataFrame(out, index=raw.text.index)
    inv = pd.DataFrame(invalid, columns=["row", "column", "value"])
    return TypedTable(data, codes, counts, inv, tuple(numeric))


def numeric_with_invalid_as_missing(typed: TypedTable, columns: list[str]) -> pd.DataFrame:
    """Explicit user-requested transform: unparseable entries in `columns` -> missing.

    Returns a NEW DataFrame; callers must record the step in the transform log.
    """
    df = typed.data.copy()
    for c in columns:
        v = _parse_number(df[c]).astype(float)
        df[c] = v.where(np.isfinite(v))
    return df


def is_finite_number(x) -> bool:
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False
