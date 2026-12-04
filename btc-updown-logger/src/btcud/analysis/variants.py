"""Variant log, chronological day split and the one-shot holdout lock.

Every variant evaluated on search data is appended to results/variants.jsonl so that the
multiple-testing correction can see the true number of trials, including the failures.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Protocol

HOLDOUT_FRACTION = 0.2
MIN_DAYS_FOR_SPLIT = 5
# Window-level split (default). Clean windows are complete, resolved and not degraded.
# The holdout is the last 20% of them in time; search windows must end at least PURGE_SECONDS
# before the first holdout window starts, so nothing straddles the cut and quote-level
# autocorrelation cannot leak across it.
PURGE_SECONDS = 3600
# Minimum clean windows (5m and 15m together) before a holdout may be run. This is a floor for
# the test to be worth running, not a claim of statistical power.
MIN_CLEAN_WINDOWS = 400
MIN_HOLDOUT_WINDOWS = 60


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


class _Window(Protocol):
    start: int
    end: int
    degraded: bool
    winner: str | None


class InsufficientDataError(ValueError):
    """Raised when there are too few clean windows to define a holdout."""


@dataclass(frozen=True)
class WindowSplit[W: _Window]:
    search: list[W]
    holdout: list[W]
    cut_start: int  # first holdout window starts at or after this unix second
    search_end_limit: int  # search windows end at or before this unix second
    n_clean: int


def clean_windows[W: _Window](windows: Sequence[W]) -> list[W]:
    """Complete, resolved, non-degraded windows in time order."""
    return sorted(
        (w for w in windows if not w.degraded and w.winner), key=lambda w: (w.start, w.end)
    )


def readiness[W: _Window](windows: Sequence[W]) -> dict[str, Any]:
    """Can the window-level holdout run yet, and if not, roughly how long until it can?"""
    clean = clean_windows(windows)
    n = len(clean)
    n_hold = math.ceil(n * HOLDOUT_FRACTION) if n else 0
    span_h = (clean[-1].end - clean[0].start) / 3600 if n > 1 else 0.0
    # Clean windows accrue at this rate per wall-clock hour (sleep gaps lower it).
    rate = n / span_h if span_h > 0 else 0.0
    missing = max(0, MIN_CLEAN_WINDOWS - n)
    return {
        "n_clean": n,
        "needed": MIN_CLEAN_WINDOWS,
        "n_holdout_now": n_hold,
        "min_holdout": MIN_HOLDOUT_WINDOWS,
        "ready": n >= MIN_CLEAN_WINDOWS and n_hold >= MIN_HOLDOUT_WINDOWS,
        "est_hours_to_ready": round(missing / rate, 1) if missing and rate else 0.0,
    }


def split_windows[W: _Window](windows: Sequence[W]) -> WindowSplit[W]:
    """Chronological window-level split: last 20% of clean windows are the locked holdout.

    Search windows are those ending at least PURGE_SECONDS before the first holdout window
    starts; windows inside the purge gap belong to neither set. Recomputed from the data present,
    so the holdout always lies after every search window. Raises InsufficientDataError below the floor.
    """
    info = readiness(windows)
    if not info["ready"]:
        raise InsufficientDataError(
            f"{info['n_clean']} clean windows, need {info['needed']} (and >= {info['min_holdout']} "
            f"in the holdout) before the holdout can run; about {info['est_hours_to_ready']} more "
            "hours at the current clean-window rate. Use --dev for exploratory runs."
        )
    clean = clean_windows(windows)
    n_hold = math.ceil(len(clean) * HOLDOUT_FRACTION)
    cut_start = clean[len(clean) - n_hold].start
    limit = cut_start - PURGE_SECONDS
    return WindowSplit(
        search=[w for w in clean if w.end <= limit],
        holdout=[w for w in clean if w.start >= cut_start],
        cut_start=cut_start,
        search_end_limit=limit,
        n_clean=len(clean),
    )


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

    def acquire(self, finalists: list[str], scope: dict[str, Any]) -> None:
        if self.used:
            raise RuntimeError(
                f"holdout already evaluated ({self.path}); it can only be touched once. "
                "Deleting the lock voids the holdout as an out-of-sample test."
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps({"ts": time.time(), "finalists": finalists, **scope}, default=float)
        )
