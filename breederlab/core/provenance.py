"""Provenance: everything needed to reproduce a result."""

from __future__ import annotations

import hashlib
import platform
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import scipy

from breederlab import __version__


def dataframe_hash(df: pd.DataFrame) -> str:
    """SHA-256 of a DataFrame's content (values, column names and order).

    Row order matters: the hash identifies the exact table that was analysed.
    """
    h = hashlib.sha256()
    h.update("|".join(map(str, df.columns)).encode())
    h.update(pd.util.hash_pandas_object(df, index=False).values.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class Provenance:
    data_sha256: str
    spec: dict
    engine_version: str = __version__
    numpy_version: str = np.__version__
    scipy_version: str = scipy.__version__
    pandas_version: str = pd.__version__
    python_version: str = platform.python_version()
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
