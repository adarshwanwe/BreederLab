"""Everything a report needs, collected in one object."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from breederlab.core.results import DesignResult


@dataclass
class ReportContext:
    project: str
    design: str  # key in services.analysis.DESIGNS
    result: DesignResult
    data: pd.DataFrame  # dataset actually analysed
    source: dict = field(default_factory=dict)  # filename, sheet, file_sha256, rows, columns
    transform_log: list[dict] = field(default_factory=list)
    validation_flags: list = field(default_factory=list)
    is_example: bool = False
    author: str = ""
    extras: dict = field(default_factory=dict)  # genetic parameters, correlations, path, multivariate
