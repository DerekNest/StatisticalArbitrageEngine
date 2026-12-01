"""Keeps the Polymarket subscription on the right windows and attaches resolutions."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Coroutine
from typing import Any

import aiohttp

from btcud.config import KINDS, Config
from btcud.health import Health
from btcud.markets import Market, fetch_market, fetch_resolution, window_start
from btcud.polymarket import PolymarketFeed
from btcud.storage import JsonlStore, iter_stream

log = logging.getLogger(__name__)


class WindowScheduler:
    def __init__(
        self,
        cfg: Config,
        store: JsonlStore,
        health: Health,
        feed: PolymarketFeed,
        http: aiohttp.ClientSession,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.health = health
        self.feed = feed
        self.http = http
        self.active: dict[str, Market] = {}
        self._loading: set[str] = set()
        self._retry_at: dict[str, float] = {}
        self._resolving: set[str] = set()
        self.resolved: set[str] = set()
        self._background: set[asyncio.Task[None]] = set()

    def _spawn(self, coro: Coroutine[Any, Any, None]) -> None:
        # The loop only keeps weak references to tasks, so hold them until they finish.
        task = asyncio.get_running_loop().create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    def _wanted(self, now: float) -> list[tuple[str, int]]:
        out: list[tuple[str, int]] = []
        for kind, step in KINDS.items():
            cur = window_start(kind, now)
            out.extend((kind, cur + i * step) for i in range(self.cfg.lookahead + 1))
        return out

    async def _load(self, kind: str, start: int) -> None:
        slug = f"btc-updown-{kind}-{start}"
        try:
            market = await fetch_market(self.http, kind, start)
            if market is None:
                self._retry_at[slug] = time.time() + 3
                return
            rx = time.time_ns()
            self.store.write_obj("meta", rx, {"rx": rx, **market.record()})
            self.active[slug] = market
            self.feed.add_tokens([market.up_token, market.down_token])
            self.health.event("market_added", slug=slug)
        except (aiohttp.ClientError, TimeoutError) as exc:
            self._retry_at[slug] = time.time() + 3
            self.health.event("error", source="gamma", error=repr(exc)[:200])
        finally:
            self._loading.discard(slug)

    async def _resolve(self, market: Market) -> None:
        """Poll Gamma until the outcome is final; it can take several minutes after the end."""
        try:
            await asyncio.sleep(max(0.0, market.end + 5 - time.time()))
            deadline = time.time() + 2 * 3600
            while time.time() < deadline:
                try:
                    res = await fetch_resolution(self.http, market.slug)
                except (aiohttp.ClientError, TimeoutError) as exc:
                    self.health.event("error", source="gamma", error=repr(exc)[:200])
                    res = None
                if res is not None and res.winner is not None:
                    rx = time.time_ns()
                    self.store.write_obj("meta", rx, {"rx": rx, **res.record()})
                    self.resolved.add(market.slug)
                    return
                await asyncio.sleep(10 if time.time() - market.end < 600 else 60)
            rx = time.time_ns()
            self.store.write_obj(
                "meta", rx, {"rx": rx, "type": "resolution_timeout", "slug": market.slug}
            )
        finally:
            self._resolving.discard(market.slug)

    def recover_unresolved(self) -> int:
        """After a restart, resume resolution polling for markets that ended without an outcome."""
        markets: dict[str, Market] = {}
        resolved: set[str] = set()
        for rec in iter_stream(self.cfg.data_dir, "meta"):
            if rec.get("type") == "market":
                fields = {k: v for k, v in rec.items() if k not in ("type", "rx")}
                markets[rec["slug"]] = Market(**fields)
            elif rec.get("type") == "resolution" and rec.get("winner"):
                resolved.add(rec["slug"])
        self.resolved |= resolved
        count = 0
        horizon = time.time() - 2 * 3600
        for slug, market in markets.items():
            if slug not in resolved and market.end > horizon and slug not in self._resolving:
                self._resolving.add(slug)
                self._spawn(self._resolve(market))
                count += 1
        return count

    async def run(self) -> None:
        while True:
            now = time.time()
            for kind, start in self._wanted(now):
                slug = f"btc-updown-{kind}-{start}"
                if slug in self.active or slug in self._loading:
                    continue
                if self._retry_at.get(slug, 0.0) > now:
                    continue
                self._loading.add(slug)
                self._spawn(self._load(kind, start))
            # Drop windows once they have been over for `linger_seconds`, then chase the outcome.
            for slug, market in list(self.active.items()):
                if now > market.end + self.cfg.linger_seconds:
                    del self.active[slug]
                    self.feed.remove_tokens([market.up_token, market.down_token])
                    if slug not in self._resolving and slug not in self.resolved:
                        self._resolving.add(slug)
                        self._spawn(self._resolve(market))
            await asyncio.sleep(1.0)
