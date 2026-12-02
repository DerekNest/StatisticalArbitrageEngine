"""Health log: reconnects, errors, gaps, clock offsets, plus live per-source counters."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from btcud.storage import JsonlStore


@dataclass
class SourceStats:
    count: int = 0
    last_rx_ns: int = 0
    first_rx_ns: int = 0
    reconnects: int = 0
    gaps: int = 0
    longest_gap_s: float = 0.0
    in_gap: bool = False
    kinds: dict[str, int] = field(default_factory=dict)


class Health:
    """Tracks every source's liveness and writes notable events to the `health` stream."""

    def __init__(self, store: JsonlStore, gap_seconds: float) -> None:
        self.store = store
        self.gap_ns = int(gap_seconds * 1e9)
        self.sources: dict[str, SourceStats] = {}
        self.clock: dict[str, Any] = {}

    def event(self, kind: str, **fields: Any) -> None:
        now = time.time_ns()
        self.store.write_obj("health", now, {"rx": now, "ev": kind, **fields})

    def _stats(self, source: str) -> SourceStats:
        stats = self.sources.get(source)
        if stats is None:
            stats = self.sources[source] = SourceStats()
        return stats

    def touch(self, source: str, rx_ns: int, kind: str = "msg") -> None:
        """Record a message from `source`; closes an open gap and logs its length if over limit."""
        stats = self._stats(source)
        if stats.last_rx_ns and rx_ns - stats.last_rx_ns > self.gap_ns:
            seconds = (rx_ns - stats.last_rx_ns) / 1e9
            stats.gaps += 1
            stats.longest_gap_s = max(stats.longest_gap_s, seconds)
            self.event(
                "gap",
                source=source,
                seconds=round(seconds, 3),
                start_ns=stats.last_rx_ns,
                end_ns=rx_ns,
            )
        stats.in_gap = False
        if not stats.first_rx_ns:
            stats.first_rx_ns = rx_ns
        stats.last_rx_ns = rx_ns
        stats.count += 1
        stats.kinds[kind] = stats.kinds.get(kind, 0) + 1

    def note_reconnect(self, source: str) -> None:
        self._stats(source).reconnects += 1

    def check_open_gaps(self) -> None:
        """Flag sources that are silent right now (the closing `gap` record comes on resume)."""
        now = time.time_ns()
        for name, stats in self.sources.items():
            if stats.last_rx_ns and not stats.in_gap and now - stats.last_rx_ns > self.gap_ns:
                stats.in_gap = True
                self.event("silent", source=name, since_ns=stats.last_rx_ns)
