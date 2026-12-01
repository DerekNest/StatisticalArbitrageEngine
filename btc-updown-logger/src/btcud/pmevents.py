"""Flatten stored Polymarket records into simple per-token events shared by verify and analysis.

`asset` is the full token id for book/trade/tick events but only its last 10 digits for compact pc
events; use `asset_key` to compare. Event dicts have: t ("book" | "pc" | "trade" | "tick"), rx
(local ns), asset, plus type fields:
  book:  bids/asks as lists of (price, size) sorted best first, trunc (levels kept or None)
  pc:    price, size (new total at the level), side ("BUY"=bid / "SELL"=ask), best_bid, best_ask
  trade: price, size, side (taker side as reported)
  tick:  tick (new minimum tick size)
All have ets (exchange ms timestamp, or None) and src ("ws" | "rest").
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

Event = dict[str, Any]


def _levels(raw: list[dict[str, str]], descending: bool) -> list[tuple[float, float]]:
    out = [(float(x["price"]), float(x["size"])) for x in raw]
    out.sort(reverse=descending)
    return out


def _ms(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def flatten(rec: dict[str, Any]) -> Iterator[Event]:
    """Yield events of one stored `pm` record (a websocket message, a list of books, or REST)."""
    rx = rec["rx"]
    src = rec.get("src", "ws")
    if "c" in rec:  # compact price_change written by the collector
        for suffix, side, price, size, best_bid, best_ask in rec["c"]:
            yield {
                "t": "pc",
                "rx": rx,
                "src": src,
                "ets": rec.get("ets"),
                "asset": suffix,
                "price": price,
                "size": size,
                "side": "BUY" if side == "B" else "SELL",
                "best_bid": best_bid,
                "best_ask": best_ask,
            }
        return
    msg = rec.get("m")
    if msg is None:
        return
    for item in msg if isinstance(msg, list) else [msg]:
        kind = item.get("event_type")
        if kind == "price_change" or "price_changes" in item:
            ets = _ms(item.get("timestamp"))
            for ch in item["price_changes"]:
                yield {
                    "t": "pc",
                    "rx": rx,
                    "src": src,
                    "ets": ets,
                    "asset": ch["asset_id"],
                    "price": float(ch["price"]),
                    "size": float(ch["size"]),
                    "side": ch["side"],
                    "best_bid": _opt(ch.get("best_bid")),
                    "best_ask": _opt(ch.get("best_ask")),
                }
        elif kind == "last_trade_price":
            yield {
                "t": "trade",
                "rx": rx,
                "src": src,
                "ets": _ms(item.get("timestamp")),
                "asset": item["asset_id"],
                "price": float(item["price"]),
                "size": float(item["size"]),
                "side": item.get("side"),
            }
        elif kind == "tick_size_change":
            yield {
                "t": "tick",
                "rx": rx,
                "src": src,
                "ets": _ms(item.get("timestamp")),
                "asset": item["asset_id"],
                "tick": _opt(item.get("new_tick_size")),
            }
        elif "bids" in item and "asks" in item:
            yield {
                "t": "book",
                "rx": rx,
                "src": src,
                "ets": _ms(item.get("timestamp")),
                "asset": item.get("asset_id", rec.get("asset_id")),
                "bids": _levels(item["bids"], True),
                "asks": _levels(item["asks"], False),
                "trunc": item.get("trunc"),
            }


def _opt(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def asset_key(asset: str) -> str:
    """Token ids are matched by their last 10 digits (compact records only store the suffix)."""
    return asset[-10:]
