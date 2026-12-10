"""Clock-domain check: Polymarket server timestamps vs local receive times vs Coinbase.

Question: is the "stale ask" the signal strategy buys stale in real (server) time, or only in our
feed? Every recorded event has `rx` (local clock, ns) and, for live websocket events, `ets` (the
sender's own timestamp). With the NTP offset (true minus local) both feeds can be put on one clock:
  feed delay = (rx + offset) - ets.
The order of events by `ets` is the real order; our `rx` order differs by the feed delays.

Cost: one pass over the raw pm and px files, O(N) lines, but only lines whose receive time falls in
a target interval are JSON-parsed (the rx is read from the line prefix), so time is dominated by
decompression; memory is O(events inside intervals).
"""

from __future__ import annotations

import bisect
import gzip
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from btcud.pmevents import asset_key, flatten
from btcud.storage import stream_files

NS = 1_000_000_000
F64 = NDArray[np.float64]


@dataclass
class Target:
    slug: str
    t_ns: int  # local rx-clock time of the signal
    up_favored: bool
    up_suffix: str
    down_suffix: str


@dataclass
class Extract:
    """Per target: PM events of both tokens and Coinbase quotes around the signal."""

    pm: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    cb: dict[int, list[dict[str, Any]]] = field(default_factory=dict)


def rx_of_line(line: str) -> int | None:
    """rx from the line prefix `{"rx":<19 digits>,` without parsing the JSON; None if absent."""
    if not line.startswith('{"rx":'):
        return None
    end = line.find(",", 6)
    try:
        return int(line[6:end])
    except ValueError:
        return None


class IntervalIndex:
    """Sorted, possibly overlapping intervals: which targets does a time fall in?"""

    def __init__(self, intervals: list[tuple[int, int]]) -> None:
        order = sorted(range(len(intervals)), key=lambda i: intervals[i][0])
        self.order = order
        self.lo = [intervals[i][0] for i in order]
        self.hi = [intervals[i][1] for i in order]
        self.max_width = max((b - a for a, b in intervals), default=0)

    def hits(self, t: int) -> list[int]:
        j = bisect.bisect_right(self.lo, t)
        out = []
        i = j - 1
        while i >= 0 and self.lo[i] >= t - self.max_width:
            if self.hi[i] >= t:
                out.append(self.order[i])
            i -= 1
        return out


def _lines(path: Path) -> Iterator[str]:
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        yield from fh


def extract(root: Path, targets: list[Target], pre_s: float = 3.0, post_s: float = 30.0) -> Extract:
    intervals = [(t.t_ns - int(pre_s * NS), t.t_ns + int(post_s * NS)) for t in targets]
    index = IntervalIndex(intervals)
    lo, hi = min(a for a, _ in intervals), max(b for _, b in intervals)
    out = Extract()
    suffix_to: dict[str, list[tuple[int, bool]]] = {}
    for i, t in enumerate(targets):
        suffix_to.setdefault(t.up_suffix, []).append((i, True))
        suffix_to.setdefault(t.down_suffix, []).append((i, False))
    for path in stream_files(root, "pm"):
        for line in _lines(path):
            rx = rx_of_line(line)
            if rx is None or rx < lo or rx > hi:
                continue
            hit = index.hits(rx)
            if not hit:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            for ev in flatten(rec):
                for i, is_up in suffix_to.get(asset_key(ev["asset"]), ()):
                    if i in hit:
                        ev2 = dict(ev)
                        ev2["is_up"] = is_up
                        out.pm.setdefault(i, []).append(ev2)
    for path in stream_files(root, "px"):
        for line in _lines(path):
            rx = rx_of_line(line)
            if rx is None or rx < lo or rx > hi or '"x":"cb"' not in line:
                continue
            hit = index.hits(rx)
            if not hit:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("t") == "q" and rec.get("sym") == "BTC-USD":
                for i in hit:
                    out.cb.setdefault(i, []).append(rec)
    return out


def delay_stats(delays_ms: F64) -> dict[str, float]:
    d = delays_ms[np.isfinite(delays_ms)]
    if len(d) == 0:
        return {"n": 0}
    q = np.percentile(d, [5, 25, 50, 75, 95, 99])
    return {
        "n": float(len(d)),
        **{f"p{p}": float(v) for p, v in zip((5, 25, 50, 75, 95, 99), q, strict=True)},
    }


def server_series(events: list[dict[str, Any]], is_up: bool, ask: bool) -> tuple[F64, F64]:
    """(server time s, best price) of a token's best-bid/ask events, ordered by server time."""
    pts = [
        (e["ets"] / 1000.0, e["best_ask" if ask else "best_bid"])
        for e in events
        if e["t"] == "pc"
        and e["is_up"] == is_up
        and e.get("ets")
        and e.get("src") == "ws"
        and e.get("best_ask" if ask else "best_bid") is not None
    ]
    pts.sort(key=lambda p: p[0])
    if not pts:
        return np.array([]), np.array([])
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def value_at(times: F64, vals: F64, t: float) -> float:
    i = int(np.searchsorted(times, t, side="right")) - 1
    return float(vals[i]) if i >= 0 else float("nan")


@dataclass
class Lag:
    cb_delay_ms: float
    pm_delay_ms: float
    # mean favored-token mid change (cents) from server time e_cb - 1 s, by offset from e_cb
    path: dict[float, float]
    t_half_s: float  # server-time seconds after e_cb until the favored mid covers half its 5 s move


def analyse(
    ex: Extract, targets: list[Target], offset_ns: int, offs: tuple[float, ...]
) -> tuple[list[Lag], dict[str, Any]]:
    cb_d: list[float] = []
    pm_d: list[float] = []
    near_d: list[float] = []  # websocket events within [-1 s, +2 s] of a signal
    lags: list[Lag] = []
    for i, t in enumerate(targets):
        pm = ex.pm.get(i, [])
        cb = ex.cb.get(i, [])
        for e in pm:
            if e.get("ets") and e.get("src") == "ws":
                d = (e["rx"] + offset_ns) / 1e6 - e["ets"]
                pm_d.append(d)
                if -NS <= e["rx"] - t.t_ns <= 2 * NS:
                    near_d.append(d)
        # the quote that triggered the signal: last Coinbase quote received at or before the signal
        prior = [q for q in cb if q["rx"] <= t.t_ns and q.get("ets")]
        if not prior:
            continue
        q = max(prior, key=lambda r: r["rx"])
        e_cb = q["ets"] / 1e9
        cb_delay = (q["rx"] + offset_ns) / 1e6 - q["ets"] / 1e6
        cb_d.append(cb_delay)
        ta, aa = server_series(pm, t.up_favored, True)
        tb, bb = server_series(pm, t.up_favored, False)
        if len(ta) < 2 or len(tb) < 2:
            continue

        def mid(tt: float, ta: F64 = ta, aa: F64 = aa, tb: F64 = tb, bb: F64 = bb) -> float:
            return (value_at(ta, aa, tt) + value_at(tb, bb, tt)) / 2

        base = mid(e_cb - 1.0)
        path = {o: 100.0 * (mid(e_cb + o) - base) for o in offs}
        final = path.get(5.0, float("nan"))
        t_half = float("nan")
        if final > 1.0:
            for o in sorted(offs):
                if o >= -1.0 and path[o] >= final / 2:
                    t_half = o
                    break
        lags.append(
            Lag(cb_delay, float(np.nanmedian(pm_d[-20:])) if pm_d else float("nan"), path, t_half)
        )
    summary = {
        "pm_feed_delay_ms": delay_stats(np.array(pm_d)),
        "pm_feed_delay_near_signal_ms": delay_stats(np.array(near_d)),
        "cb_feed_delay_ms": delay_stats(np.array(cb_d)),
        "n_targets": len(targets),
        "n_with_cb_ets": len(cb_d),
        "n_lags": len(lags),
    }
    return lags, summary
