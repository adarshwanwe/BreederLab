"""Structured warnings attached to every result.

Severity levels
---------------
INFO      Noteworthy but does not affect validity (e.g. rows dropped for a
          missing trait value, reported so nothing happens silently).
WARNING   A result was produced but its interpretation is limited
          (e.g. error df < 10, negative variance component estimate).
BLOCKING  A specific quantity must not be used (e.g. design not connected).
          The engine raises instead of returning when the *whole* analysis is
          invalid; BLOCKING flags mark invalid *parts* of a result.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    BLOCKING = "blocking"


@dataclass(frozen=True)
class Flag:
    code: str
    severity: Severity
    message: str
    trait: str | None = None

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        where = f"[{self.trait}] " if self.trait else ""
        return f"{self.severity.value.upper()} {self.code}: {where}{self.message}"


# Thresholds used across designs (documented in docs/statistical_methods.md)
LOW_ERROR_DF = 10
