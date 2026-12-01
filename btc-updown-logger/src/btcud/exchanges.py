"""Public BTC exchange feeds (no keys): Coinbase, Binance.US and OKX swap.

Records go to the `px` stream, one JSON object per line:
  quote: {"rx", "x", "t": "q", "sym", "bid", "bsz", "ask", "asz", "ets"}
  trade: {"rx", "x", "t": "tr", "sym", "p", "q", "sd", "id", "ets"}
`rx` is local receive time (ns), `ets` the exchange timestamp in unix ns (null when the feed has
none), and `sd` the TAKER side ("buy" lifted an ask). Sizes are in BTC.
"""

from __future__ import annotations

import asyncio
import calendar
import json
import time
from collections.abc import Awaitable, Callable
from typing import Any

import websockets
from sortedcontainers import SortedDict

from btcud.config import (
    BINANCE_SYMBOLS,
    BINANCE_WS_URL,
    COINBASE_PRODUCT,
    COINBASE_WS_URL,
    OKX_CONTRACT_BTC,
    OKX_INST,
    OKX_WS_URL,
    Config,
)
from btcud.health import Health
from btcud.storage import JsonlStore
from btcud.ws import run_forever

Record = dict[str, Any]


def iso_to_ns(stamp: str) -> int:
    """Parse '2026-11-30T23:25:13.120948Z' to unix ns using integer math (floats lose digits)."""
    date_part, _, frac = stamp.rstrip("Z").partition(".")
    seconds = calendar.timegm(time.strptime(date_part, "%Y-%m-%dT%H:%M:%S"))
    return seconds * 1_000_000_000 + int((frac + "000000000")[:9])


class CoinbaseBook:
    """Local L2 book rebuilt from the public `level2_batch` channel (50 ms batches).

    Updates are O(log n) per level change in a SortedDict; best bid/ask lookups are O(1).
    """

    def __init__(self) -> None:
        self.bids: SortedDict = SortedDict()
        self.asks: SortedDict = SortedDict()

    def snapshot(self, bids: list[list[str]], asks: list[list[str]]) -> None:
        self.bids = SortedDict({float(p): float(s) for p, s in bids})
        self.asks = SortedDict({float(p): float(s) for p, s in asks})

    def update(self, changes: list[list[str]]) -> None:
        for side, price, size in changes:
            book = self.bids if side == "buy" else self.asks
            px, sz = float(price), float(size)
            if sz == 0.0:
                book.pop(px, None)
            else:
                book[px] = sz

    def top(self) -> tuple[float, float, float, float] | None:
        if not self.bids or not self.asks:
            return None
        bid, bsz = self.bids.peekitem(-1)
        ask, asz = self.asks.peekitem(0)
        return bid, bsz, ask, asz


def coinbase_trade(msg: Record, rx: int) -> Record:
    return {
        "rx": rx,
        "x": "cb",
        "t": "tr",
        "sym": msg["product_id"],
        "p": float(msg["price"]),
        "q": float(msg["size"]),
        # Coinbase reports the MAKER side; the taker is the opposite side.
        "sd": "sell" if msg["side"] == "buy" else "buy",
        "id": msg["trade_id"],
        "ets": iso_to_ns(msg["time"]),
    }


def binance_records(msg: Record, rx: int) -> list[Record]:
    """Combined-stream envelope -> normalized records. bookTicker has no exchange timestamp."""
    data = msg.get("data", {})
    sym = str(data.get("s", ""))
    if "b" in data and "a" in data:
        return [
            {
                "rx": rx,
                "x": "bn",
                "t": "q",
                "sym": sym,
                "bid": float(data["b"]),
                "bsz": float(data["B"]),
                "ask": float(data["a"]),
                "asz": float(data["A"]),
                "ets": None,
            }
        ]
    if data.get("e") == "trade":
        return [
            {
                "rx": rx,
                "x": "bn",
                "t": "tr",
                "sym": sym,
                "p": float(data["p"]),
                "q": float(data["q"]),
                # m=True means the buyer was the maker, i.e. the taker sold.
                "sd": "sell" if data["m"] else "buy",
                "id": data["t"],
                "ets": int(data["T"]) * 1_000_000,
            }
        ]
    return []


def okx_records(msg: Record, rx: int) -> list[Record]:
    arg = msg.get("arg", {})
    channel = arg.get("channel")
    out: list[Record] = []
    for item in msg.get("data", []):
        if channel == "bbo-tbt" and item.get("bids") and item.get("asks"):
            bid, ask = item["bids"][0], item["asks"][0]
            out.append(
                {
                    "rx": rx,
                    "x": "okx",
                    "t": "q",
                    "sym": arg["instId"],
                    "bid": float(bid[0]),
                    "bsz": float(bid[1]) * OKX_CONTRACT_BTC,
                    "ask": float(ask[0]),
                    "asz": float(ask[1]) * OKX_CONTRACT_BTC,
                    "ets": int(item["ts"]) * 1_000_000,
                }
            )
        elif channel == "trades":
            out.append(
                {
                    "rx": rx,
                    "x": "okx",
                    "t": "tr",
                    "sym": arg["instId"],
                    "p": float(item["px"]),
                    "q": float(item["sz"]) * OKX_CONTRACT_BTC,
                    "sd": item["side"],
                    "id": item["tradeId"],
                    "ets": int(item["ts"]) * 1_000_000,
                }
            )
    return out


class ExchangeFeeds:
    def __init__(self, cfg: Config, store: JsonlStore, health: Health) -> None:
        self.cfg = cfg
        self.store = store
        self.health = health

    def _emit(self, source: str, rec: Record) -> None:
        rx = rec["rx"]
        self.store.write_obj("px", rx, rec)
        self.health.touch(source, rx, f"{rec['sym']}:{rec['t']}")

    async def _loop(
        self,
        source: str,
        url: str,
        subscribe: list[Record],
        handle: Callable[[str, int], None],
        text_ping: tuple[str, float] | None = None,
    ) -> None:
        """Generic connect-subscribe-read session with a stall watchdog."""
        async with websockets.connect(url, max_size=None, open_timeout=10) as ws:
            for sub in subscribe:
                await ws.send(json.dumps(sub))
            self.health.event("connected", source=source)

            async def pinger() -> None:
                assert text_ping is not None
                while True:
                    await asyncio.sleep(text_ping[1])
                    await ws.send(text_ping[0])

            async with asyncio.TaskGroup() as group:
                if text_ping:
                    group.create_task(pinger())
                group.create_task(self._reader(source, ws, handle))

    async def _reader(
        self, source: str, ws: websockets.ClientConnection, handle: Callable[[str, int], None]
    ) -> None:
        while True:
            try:
                raw = await asyncio.wait_for(ws.recv(), self.cfg.exchange_stall_seconds)
            except TimeoutError:
                self.health.event("stall", source=source, seconds=self.cfg.exchange_stall_seconds)
                return
            rx = time.time_ns()
            handle(raw if isinstance(raw, str) else raw.decode("utf-8", "replace"), rx)

    # --- per-venue sessions --------------------------------------------------------------------

    async def _coinbase(self) -> None:
        book = CoinbaseBook()
        last_top: tuple[float, float, float, float] | None = None

        def handle(raw: str, rx: int) -> None:
            nonlocal last_top
            msg = json.loads(raw)
            kind = msg.get("type")
            if kind in ("snapshot", "l2update"):
                ets: int | None = None
                if kind == "snapshot":
                    book.snapshot(msg["bids"], msg["asks"])
                else:
                    book.update(msg["changes"])
                    ets = iso_to_ns(msg["time"])
                top = book.top()
                # Emit only when the best bid/ask or their sizes changed.
                if top is not None and top != last_top:
                    last_top = top
                    self._emit(
                        "cb",
                        {
                            "rx": rx,
                            "x": "cb",
                            "t": "q",
                            "sym": COINBASE_PRODUCT,
                            "bid": top[0],
                            "bsz": top[1],
                            "ask": top[2],
                            "asz": top[3],
                            "ets": ets,
                        },
                    )
            elif kind == "match":
                self._emit("cb", coinbase_trade(msg, rx))
            elif kind == "error":
                self.health.event("error", source="cb", error=str(msg)[:300])

        sub = {
            "type": "subscribe",
            "product_ids": [COINBASE_PRODUCT],
            "channels": ["level2_batch", "matches"],
        }
        await self._loop("cb", COINBASE_WS_URL, [sub], handle)

    async def _binance(self) -> None:
        streams = "/".join(f"{s}@{k}" for s in BINANCE_SYMBOLS for k in ("bookTicker", "trade"))

        def handle(raw: str, rx: int) -> None:
            for rec in binance_records(json.loads(raw), rx):
                self._emit("bn", rec)

        await self._loop("bn", f"{BINANCE_WS_URL}?streams={streams}", [], handle)

    async def _okx(self) -> None:
        def handle(raw: str, rx: int) -> None:
            if raw == "pong":
                return
            msg = json.loads(raw)
            if msg.get("event") == "error":
                self.health.event("error", source="okx", error=str(msg)[:300])
            for rec in okx_records(msg, rx):
                self._emit("okx", rec)

        sub = {
            "op": "subscribe",
            "args": [
                {"channel": "bbo-tbt", "instId": OKX_INST},
                {"channel": "trades", "instId": OKX_INST},
            ],
        }
        await self._loop("okx", OKX_WS_URL, [sub], handle, text_ping=("ping", 20.0))

    def tasks(self) -> list[Callable[[], Awaitable[None]]]:
        out: list[Callable[[], Awaitable[None]]] = [
            lambda: run_forever("cb", self._coinbase, self.health)
        ]
        if self.cfg.enable_binance:
            out.append(lambda: run_forever("bn", self._binance, self.health))
        if self.cfg.enable_okx:
            out.append(lambda: run_forever("okx", self._okx, self.health))
        return out
