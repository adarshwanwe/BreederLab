"""Audit log of explicit, user-requested data changes.

The analysis dataset is always derived from the untouched upload by
replaying these steps. Each step records what was done, to which columns,
how many cells or rows were affected, and why.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass(frozen=True)
class TransformStep:
    action: str
    detail: str
    n_affected: int
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))


@dataclass
class TransformLog:
    steps: list[TransformStep] = field(default_factory=list)

    def add(self, action: str, detail: str, n_affected: int) -> None:
        self.steps.append(TransformStep(action, detail, n_affected))

    def as_records(self) -> list[dict]:
        return [s.__dict__.copy() for s in self.steps]
