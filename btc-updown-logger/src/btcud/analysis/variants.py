"""Variant log, chronological day split and the one-shot holdout lock.

Every variant evaluated on search data is appended to results/variants.jsonl so that the
multiple-testing correction can see the true number of trials, including the failures.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

HOLDOUT_FRACTION = 0.2
MIN_DAYS_FOR_SPLIT = 5


def variant_id(family: str, params: Any) -> str:
    body = asdict(params) if is_dataclass(params) and not isinstance(params, type) else dict(params)
    blob = json.dumps({"family": family, **body}, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def split_days(days: list[str]) -> tuple[list[str], list[str]]:
    """Chronological split: search days first, last ceil(20%) of days held out (at least one).

    The split is recomputed from the days present, so as data accrues the holdout always lies
    after every search day. Raises when there are too few days for a meaningful holdout.
    """
    days = sorted(days)
    if len(days) < MIN_DAYS_FOR_SPLIT:
        raise ValueError(
            f"only {len(days)} day(s) of data; need {MIN_DAYS_FOR_SPLIT} for a day-level holdout "
            "(use --dev for exploratory runs on the first hours of data)"
        )
    n_hold = max(1, math.ceil(len(days) * HOLDOUT_FRACTION))
    return days[:-n_hold], days[-n_hold:]


class VariantLog:
    def __init__(self, results_dir: Path, dev: bool = False) -> None:
        self.path = results_dir / ("variants_dev.jsonl" if dev else "variants.jsonl")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.dev = dev

    def record(
        self, family: str, params: Any, metrics: dict[str, Any], span: dict[str, Any]
    ) -> str:
        vid = variant_id(family, params)
        row = {
            "ts": time.time(),
            "id": vid,
            "family": family,
            "params": asdict(params)
            if is_dataclass(params) and not isinstance(params, type)
            else params,
            "span": span,
            "metrics": metrics,
        }
        with self.path.open("a") as fh:
            fh.write(json.dumps(row, default=float) + "\n")
        return vid

    def rows(self, family: str | None = None) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out = [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]
        return [r for r in out if family is None or r["family"] == family]

    def latest_by_id(self, family: str) -> dict[str, dict[str, Any]]:
        """Most recent evaluation of each unique variant (re-runs do not add trials)."""
        return {r["id"]: r for r in self.rows(family)}

    def n_trials(self, family: str) -> int:
        return len(self.latest_by_id(family))


class HoldoutLock:
    """The holdout may be evaluated once. The lock file records what was run on it."""

    def __init__(self, results_dir: Path) -> None:
        self.path = results_dir / "holdout.lock.json"

    @property
    def used(self) -> bool:
        return self.path.exists()

    def acquire(self, finalists: list[str], days: list[str]) -> None:
        if self.used:
            raise RuntimeError(
                f"holdout already evaluated ({self.path}); it can only be touched once. "
                "Deleting the lock voids the holdout as an out-of-sample test."
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"ts": time.time(), "finalists": finalists, "days": days}))
