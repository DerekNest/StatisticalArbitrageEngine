"""Market discovery and resolution lookups against the public Gamma API (read-only)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

import aiohttp

from btcud.config import GAMMA_URL, KINDS


@dataclass(frozen=True)
class Market:
    slug: str
    kind: str
    start: int
    end: int
    up_token: str
    down_token: str
    condition_id: str
    fee_schedule: dict[str, Any] | None
    tick_size: float | None
    min_size: float | None
    neg_risk: bool | None
    accepting_orders: bool | None

    def record(self) -> dict[str, Any]:
        return {"type": "market", **asdict(self)}


@dataclass(frozen=True)
class Resolution:
    slug: str
    outcome_prices: list[str]
    closed: bool
    uma_status: str | None
    winner: str | None  # "up", "down", or None while unresolved

    def record(self) -> dict[str, Any]:
        return {"type": "resolution", **asdict(self)}


def slug_for(kind: str, start: int) -> str:
    return f"btc-updown-{kind}-{start}"


def window_start(kind: str, now_s: float) -> int:
    """Start (unix s) of the window containing `now_s`; starts are multiples of the window length."""
    step = KINDS[kind]
    return int(now_s) - int(now_s) % step


def _json_list(value: Any) -> list[Any]:
    """Gamma returns some list fields as JSON-encoded strings."""
    if isinstance(value, str):
        parsed = json.loads(value)
        return parsed if isinstance(parsed, list) else []
    return list(value) if value else []


def parse_market(kind: str, start: int, events: list[dict[str, Any]]) -> Market | None:
    """Build a Market from a Gamma /events?slug= response; None if the event does not exist."""
    if not events or not events[0].get("markets"):
        return None
    mkt = events[0]["markets"][0]
    tokens = _json_list(mkt.get("clobTokenIds"))
    outcomes = [str(o).lower() for o in _json_list(mkt.get("outcomes"))]
    if len(tokens) != 2:
        return None
    # Map by outcome label instead of trusting position, falling back to Up-first.
    up_idx = outcomes.index("up") if "up" in outcomes else 0
    return Market(
        slug=slug_for(kind, start),
        kind=kind,
        start=start,
        end=start + KINDS[kind],
        up_token=str(tokens[up_idx]),
        down_token=str(tokens[1 - up_idx]),
        condition_id=str(mkt.get("conditionId", "")),
        fee_schedule=mkt.get("feeSchedule"),
        tick_size=_opt_float(mkt.get("orderPriceMinTickSize")),
        min_size=_opt_float(mkt.get("orderMinSize")),
        neg_risk=mkt.get("negRisk"),
        accepting_orders=mkt.get("acceptingOrders"),
    )


def _opt_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_resolution(slug: str, events: list[dict[str, Any]]) -> Resolution | None:
    """Extract the outcome. `winner` is only set once prices are exactly 1/0 after closing."""
    if not events or not events[0].get("markets"):
        return None
    mkt = events[0]["markets"][0]
    prices = [str(p) for p in _json_list(mkt.get("outcomePrices"))]
    outcomes = [str(o).lower() for o in _json_list(mkt.get("outcomes"))]
    closed = bool(mkt.get("closed"))
    status = mkt.get("umaResolutionStatus")
    winner: str | None = None
    if closed and len(prices) == 2 and sorted(prices) == ["0", "1"]:
        up_idx = outcomes.index("up") if "up" in outcomes else 0
        winner = "up" if prices[up_idx] == "1" else "down"
    return Resolution(slug, prices, closed, status, winner)


async def fetch_events(session: aiohttp.ClientSession, slug: str) -> list[dict[str, Any]]:
    async with session.get(f"{GAMMA_URL}/events", params={"slug": slug}) as resp:
        resp.raise_for_status()
        data = await resp.json()
    return data if isinstance(data, list) else []


async def fetch_market(session: aiohttp.ClientSession, kind: str, start: int) -> Market | None:
    return parse_market(kind, start, await fetch_events(session, slug_for(kind, start)))


async def fetch_resolution(session: aiohttp.ClientSession, slug: str) -> Resolution | None:
    return parse_resolution(slug, await fetch_events(session, slug))
