"""Turn the raw `pm` event stream into compact per-window arrays, cached on disk.

A 5-minute window carries ~600k order-book changes, so the raw stream is reduced once, in one
streaming pass, to what the analyses need per token:
  bbo:    change points of (best bid, best ask)
  levels: per (side, price) time series of the resting size (for queue position)
  trades: executed trades (time, price, size)
Time complexity O(E) in the number of events E; space O(changes kept) per open window.
"""

from __future__ import annotations

import pickle
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from btcud.markets import Market
from btcud.pmevents import asset_key, flatten
from btcud.storage import iter_lines, iter_stream, list_days, stream_files

I64 = NDArray[np.int64]
F64 = NDArray[np.float64]

BID, ASK = 0, 1
CLOSE_AFTER_NS = 60 * 1_000_000_000  # a window is complete this long after its end


def milli(price: float) -> int:
    """Price in thousandths: integer keys avoid float-equality bugs between 0.1 + 0.2 and 0.3."""
    return round(price * 1000)


@dataclass
class TokenData:
    bbo_rx: I64
    bbo_bid: F64
    bbo_ask: F64
    levels: dict[tuple[int, int], tuple[I64, F64]]
    trade_rx: I64
    trade_price: F64
    trade_size: F64


@dataclass
class WindowData:
    slug: str
    kind: str
    start: int
    end: int
    winner: str | None
    fee_schedule: dict[str, Any] | None
    tick_size: float | None
    up: TokenData
    down: TokenData
    first_rx: int
    last_rx: int
    degraded: bool
    n_events: int
    day: str = field(default="")


class _TokenAcc:
    def __init__(self) -> None:
        self.bbo_rx = array("q")
        self.bbo_bid = array("d")
        self.bbo_ask = array("d")
        self.levels: dict[tuple[int, int], tuple[array[int], array[float]]] = {}
        self.tr_rx = array("q")
        self.tr_price = array("d")
        self.tr_size = array("d")

    def set_bbo(self, rx: int, bid: float | None, ask: float | None) -> None:
        bid = float("nan") if bid is None else bid
        ask = float("nan") if ask is None else ask
        if self.bbo_rx and _same(self.bbo_bid[-1], bid) and _same(self.bbo_ask[-1], ask):
            return
        self.bbo_rx.append(rx)
        self.bbo_bid.append(bid)
        self.bbo_ask.append(ask)

    def set_level(self, rx: int, side: int, price: float, size: float) -> None:
        series = self.levels.setdefault((side, milli(price)), (array("q"), array("d")))
        series[0].append(rx)
        series[1].append(size)

    def build(self) -> TokenData:
        return TokenData(
            np.frombuffer(self.bbo_rx, dtype=np.int64).copy(),
            np.frombuffer(self.bbo_bid, dtype=np.float64).copy(),
            np.frombuffer(self.bbo_ask, dtype=np.float64).copy(),
            {
                k: (
                    np.frombuffer(a, dtype=np.int64).copy(),
                    np.frombuffer(b, dtype=np.float64).copy(),
                )
                for k, (a, b) in self.levels.items()
            },
            np.frombuffer(self.tr_rx, dtype=np.int64).copy(),
            np.frombuffer(self.tr_price, dtype=np.float64).copy(),
            np.frombuffer(self.tr_size, dtype=np.float64).copy(),
        )


def _same(a: float, b: float) -> bool:
    return (a != a and b != b) or a == b  # NaN-aware equality


class _WindowAcc:
    def __init__(self, market: Market) -> None:
        self.market = market
        self.up, self.down = _TokenAcc(), _TokenAcc()
        self.first_rx = 0
        self.last_rx = 0
        self.n = 0
        self.rest_rows = 0

    def feed(self, tok: _TokenAcc, ev: dict[str, Any]) -> None:
        rx = ev["rx"]
        self.first_rx = self.first_rx or rx
        self.last_rx = rx
        self.n += 1
        kind = ev["t"]
        if ev["src"] == "rest":
            self.rest_rows += 1
        if kind == "pc":
            side = BID if ev["side"] == "BUY" else ASK
            tok.set_level(rx, side, ev["price"], ev["size"])
            tok.set_bbo(rx, ev["best_bid"], ev["best_ask"])
        elif kind == "trade":
            tok.tr_rx.append(rx)
            tok.tr_price.append(ev["price"])
            tok.tr_size.append(ev["size"])
        elif kind == "book":
            listed: set[tuple[int, int]] = set()
            for side, rows in ((BID, ev["bids"]), (ASK, ev["asks"])):
                for price, size in rows:
                    tok.set_level(rx, side, price, size)
                    listed.add((side, milli(price)))
            if not ev.get("trunc"):
                # A full snapshot also tells us every unlisted level is empty.
                for key in tok.levels:
                    if key not in listed and tok.levels[key][1][-1] != 0.0:
                        tok.levels[key][0].append(rx)
                        tok.levels[key][1].append(0.0)
            bid = ev["bids"][0][0] if ev["bids"] else None
            ask = ev["asks"][0][0] if ev["asks"] else None
            tok.set_bbo(rx, bid, ask)


def load_market_meta(root: Path) -> tuple[dict[str, Market], dict[str, str]]:
    """All market records and their winners (slug -> 'up'|'down') from the meta stream."""
    markets: dict[str, Market] = {}
    winners: dict[str, str] = {}
    for rec in iter_stream(root, "meta"):
        if rec.get("type") == "market":
            fields = {k: v for k, v in rec.items() if k not in ("type", "rx")}
            markets[rec["slug"]] = Market(**fields)
        elif rec.get("type") == "resolution" and rec.get("winner"):
            winners[rec["slug"]] = rec["winner"]
    return markets, winners


def load_pm_gaps(root: Path) -> list[tuple[int, int]]:
    """Intervals (ns) in which the Polymarket websocket was silent for more than the gap limit.

    pm_rest is excluded on purpose: its own "gaps" are just idle time while the websocket is
    healthy. Windows that did use the REST fallback are flagged by their rest rows instead.
    """
    gaps = []
    for path in stream_files(root, "health"):
        for rec in iter_lines(path):
            if rec.get("ev") == "gap" and rec.get("source") == "pm_ws":
                gaps.append((rec["start_ns"], rec["end_ns"]))
    return gaps


def build_windows(root: Path, cache_dir: Path, days: list[str] | None = None) -> int:
    """Stream the pm files once and write one cache file per completed, resolved window.

    Returns the number of windows written. Existing cache files are kept.
    """
    markets, winners = load_market_meta(root)
    gaps = load_pm_gaps(root)
    cache_dir.mkdir(parents=True, exist_ok=True)
    by_suffix: dict[str, tuple[str, bool]] = {}  # asset suffix -> (slug, is_up)
    for slug, m in markets.items():
        by_suffix[asset_key(m.up_token)] = (slug, True)
        by_suffix[asset_key(m.down_token)] = (slug, False)

    open_windows: dict[str, _WindowAcc] = {}
    done = {p.stem for p in cache_dir.glob("*.pkl")}
    written = 0
    seen = 0

    def finish(slug: str) -> int:
        acc = open_windows.pop(slug)
        winner = winners.get(slug)
        m = acc.market
        if winner is None or acc.n == 0:
            return 0
        start_ns, end_ns = m.start * 10**9, m.end * 10**9
        degraded = acc.rest_rows > 0 or any(a < end_ns and b > start_ns for a, b in gaps)
        data = WindowData(
            slug,
            m.kind,
            m.start,
            m.end,
            winner,
            m.fee_schedule,
            m.tick_size,
            acc.up.build(),
            acc.down.build(),
            acc.first_rx,
            acc.last_rx,
            degraded,
            acc.n,
            day=_day_of(m.start),
        )
        with (cache_dir / f"{slug}.pkl").open("wb") as fh:
            pickle.dump(data, fh)
        done.add(slug)
        return 1

    for path in stream_files(root, "pm"):
        if days is not None and path.name.split(".")[0] not in days:
            continue
        for rec in iter_lines(path):
            for ev in flatten(rec):
                hit = by_suffix.get(asset_key(ev["asset"]))
                if hit is None:
                    continue
                slug, is_up = hit
                if slug in done:
                    continue
                acc = open_windows.get(slug)
                if acc is None:
                    acc = open_windows[slug] = _WindowAcc(markets[slug])
                acc.feed(acc.up if is_up else acc.down, ev)
            seen += 1
            if seen % 2000 == 0:
                # Close windows once the stream has moved well past their end.
                limit = rec["rx"] - CLOSE_AFTER_NS
                for slug in [s for s, a in open_windows.items() if limit > a.market.end * 10**9]:
                    written += finish(slug)
    for slug in list(open_windows):
        m = open_windows[slug].market
        if m.end * 10**9 + CLOSE_AFTER_NS < _latest_rx(root):
            written += finish(slug)
    return written


def _latest_rx(root: Path) -> int:
    files = stream_files(root, "pm")
    last = 0
    if files:
        for rec in iter_lines(files[-1]):
            last = rec.get("rx", last)
    return last


def _day_of(start: int) -> str:
    from btcud.storage import day_string

    return day_string(start // 86400)


def load_cached(
    cache_dir: Path, days: list[str] | None, kind: str | None = None
) -> list[WindowData]:
    """Cached windows whose start falls on one of `days` (UTC), oldest first."""
    out: list[WindowData] = []
    for path in cache_dir.glob("*.pkl"):
        with path.open("rb") as fh:
            w: WindowData = pickle.load(fh)
        if (days is None or w.day in days) and (kind is None or w.kind == kind):
            out.append(w)
    return sorted(out, key=lambda w: (w.start, w.kind))


def available_days(root: Path) -> list[str]:
    return list_days(root, "pm")
