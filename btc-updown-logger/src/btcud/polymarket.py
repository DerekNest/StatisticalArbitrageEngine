"""Polymarket CLOB market websocket feed with a REST /book polling fallback (read-only).

Every message is stored verbatim next to the local receive time in ns, so analysis can replay
the exact event stream. Nothing here can place or cancel an order: only public market data
endpoints are touched and no credentials exist.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

import aiohttp
import websockets

from btcud.config import CLOB_URL, PM_WS_URL, Config
from btcud.health import Health
from btcud.storage import JsonlStore
from btcud.ws import run_forever

log = logging.getLogger(__name__)

SOURCE_WS = "pm_ws"
SOURCE_REST = "pm_rest"


def classify(raw: str) -> str:
    """Cheap substring classification for counters; avoids a full JSON parse on the hot path."""
    if "price_changes" in raw:
        return "price_change"
    if "last_trade_price" in raw:
        return "last_trade_price"
    if "tick_size_change" in raw:
        return "tick_size_change"
    if '"bids"' in raw:
        return "book"
    return "other"


ASSET_SUFFIX = 10  # token ids are 77 digits; the last 10 are unique within any realistic set


def compact_price_change(text: str, rx_ns: int) -> str | None:
    """Re-encode a price_change message compactly (the raw feed is ~50 GB/day, this is ~4x less).

    Each change becomes [asset_suffix, side B/S, price, new_size_at_level, best_bid, best_ask].
    The 77-digit asset id, the market id and the per-entry content hash are what bloat the raw
    message; the suffix maps back to a token through the `meta` market records.
    """
    try:
        msg = json.loads(text)
        rows = [
            [
                str(ch["asset_id"])[-ASSET_SUFFIX:],
                "B" if ch["side"] == "BUY" else "S",
                float(ch["price"]),
                float(ch["size"]),
                _opt_num(ch.get("best_bid")),
                _opt_num(ch.get("best_ask")),
            ]
            for ch in msg["price_changes"]
        ]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None
    ets = msg.get("timestamp")
    body = json.dumps({"c": rows, "ets": int(ets) if ets else None}, separators=(",", ":"))
    return f'{{"rx":{rx_ns},"src":"ws",{body[1:]}'


def _opt_num(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


FULL_BOOK_EVERY_S = 30.0
SLIM_LEVELS = 5


def slim_book(book: dict[str, Any], levels: int) -> dict[str, Any]:
    """Keep only the `levels` best prices per side; the full ladder is ~30 KB per snapshot.

    Bids are sorted high to low and asks low to high, so index 0 is always the touch.
    """
    out = dict(book)
    out.pop("hash", None)
    out["bids"] = sorted(book.get("bids", []), key=lambda x: -float(x["price"]))[:levels]
    out["asks"] = sorted(book.get("asks", []), key=lambda x: float(x["price"]))[:levels]
    out["trunc"] = levels
    return out


def envelope(rx_ns: int, src: str, raw: str) -> str:
    """Wrap a raw payload in a JSON line without re-serializing it (verbatim, lossless)."""
    if raw[:1] in ("{", "["):
        return f'{{"rx":{rx_ns},"src":"{src}","m":{raw}}}'
    # Plain-text control replies would corrupt the JSONL if embedded unquoted.
    return f'{{"rx":{rx_ns},"src":"{src}","txt":{json.dumps(raw)}}}'


class PolymarketFeed:
    def __init__(
        self,
        cfg: Config,
        store: JsonlStore,
        health: Health,
        http: aiohttp.ClientSession,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.health = health
        self.http = http
        self.tokens: set[str] = set()
        self._ws: websockets.ClientConnection | None = None
        self._last_ws_rx = 0.0  # monotonic seconds of the last websocket message
        # Per-token monotonic time of the last full book written; the book events that follow each
        # trade are stored truncated to the touch, and price_change events keep the rest in sync.
        self._last_full_book: dict[str, float] = {}
        self._ws_up_since = 0.0

    # --- subscription management -------------------------------------------------------------

    def add_tokens(self, tokens: list[str]) -> None:
        new = [t for t in tokens if t not in self.tokens]
        self.tokens.update(new)
        if new and self._ws is not None:
            asyncio.get_running_loop().create_task(
                self._send({"assets_ids": new, "operation": "subscribe"})
            )

    def remove_tokens(self, tokens: list[str]) -> None:
        gone = [t for t in tokens if t in self.tokens]
        self.tokens.difference_update(gone)
        if gone and self._ws is not None:
            asyncio.get_running_loop().create_task(
                self._send({"assets_ids": gone, "operation": "unsubscribe"})
            )

    async def _send(self, payload: dict[str, object]) -> None:
        ws = self._ws
        if ws is None:
            return
        try:
            await ws.send(json.dumps(payload))
        except Exception as exc:
            self.health.event("error", source=SOURCE_WS, error=f"send failed: {exc!r}"[:200])

    # --- websocket session -------------------------------------------------------------------

    async def _session(self) -> None:
        async with websockets.connect(
            PM_WS_URL, max_size=None, ping_interval=None, open_timeout=10
        ) as ws:
            self._ws = ws
            self._ws_up_since = time.monotonic()
            try:
                await ws.send(json.dumps({"assets_ids": sorted(self.tokens), "type": "market"}))
                self.health.event("connected", source=SOURCE_WS, tokens=len(self.tokens))
                async with asyncio.TaskGroup() as group:
                    group.create_task(self._ping(ws))
                    group.create_task(self._read(ws))
            finally:
                self._ws = None

    async def _ping(self, ws: websockets.ClientConnection) -> None:
        # The market channel expects an application-level text PING roughly every 10 seconds.
        while True:
            await asyncio.sleep(8)
            await ws.send("PING")

    async def _read(self, ws: websockets.ClientConnection) -> None:
        while True:
            try:
                raw = await asyncio.wait_for(ws.recv(), self.cfg.pm_stall_seconds)
            except TimeoutError:
                self.health.event("stall", source=SOURCE_WS, seconds=self.cfg.pm_stall_seconds)
                return
            rx = time.time_ns()
            self._last_ws_rx = time.monotonic()
            text = raw if isinstance(raw, str) else raw.decode("utf-8", "replace")
            if text == "PONG":
                continue
            kind = classify(text)
            line: str | None = None
            if kind == "price_change":
                line = compact_price_change(text, rx)
            elif kind == "book" and text[:1] == "{":
                text = self._maybe_slim(text)
            self.store.write("pm", rx, line or envelope(rx, "ws", text))
            self.health.touch(SOURCE_WS, rx, kind)

    def _maybe_slim(self, text: str) -> str:
        """Full snapshot on first sight and every 30 s per token, truncated ones in between."""
        try:
            book = json.loads(text)
        except json.JSONDecodeError:
            return text
        token = str(book.get("asset_id", ""))
        now = time.monotonic()
        if now - self._last_full_book.get(token, -1e9) >= FULL_BOOK_EVERY_S:
            self._last_full_book[token] = now
            book.pop("hash", None)
            return json.dumps(book, separators=(",", ":"))
        return json.dumps(slim_book(book, SLIM_LEVELS), separators=(",", ":"))

    async def run_ws(self) -> None:
        await run_forever(SOURCE_WS, self._session, self.health)

    # --- REST fallback -----------------------------------------------------------------------

    async def _poll_token(self, token: str) -> None:
        rx0 = time.time_ns()
        try:
            async with self.http.get(f"{CLOB_URL}/book", params={"token_id": token}) as resp:
                text = await resp.text()
                status = resp.status
        except (aiohttp.ClientError, TimeoutError) as exc:
            self.health.event("error", source=SOURCE_REST, error=repr(exc)[:200])
            return
        rx = time.time_ns()
        if status != 200 or text[:1] != "{":
            self.health.event("error", source=SOURCE_REST, error=f"http {status}: {text[:120]}")
            return
        try:
            body = json.dumps(slim_book(json.loads(text), 10), separators=(",", ":"))
        except json.JSONDecodeError:
            return
        line = f'{{"rx":{rx},"rx0":{rx0},"src":"rest","asset_id":"{token}","m":{body}}}'
        self.store.write("pm", rx, line)
        self.health.touch(SOURCE_REST, rx, "book")

    async def run_rest_fallback(self) -> None:
        """Poll /book at 1 Hz per token, but only while the websocket is silent or down."""
        while True:
            started = time.monotonic()
            ws_silent = (
                self._ws is None
                or time.monotonic() - self._last_ws_rx > self.cfg.rest_fallback_after
            )
            if ws_silent and self.tokens:
                await asyncio.gather(*(self._poll_token(t) for t in sorted(self.tokens)))
            await asyncio.sleep(
                max(0.0, self.cfg.rest_poll_interval - (time.monotonic() - started))
            )
