"""Collector entry point: wires feeds, scheduler, health, clock checks and status snapshots."""

from __future__ import annotations

import asyncio
import fcntl
import json
import logging
import os
import signal
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import IO

import aiohttp

from btcud.clock import measure_clock
from btcud.config import GAP_SECONDS, NTP_SERVERS, Config
from btcud.exchanges import ExchangeFeeds
from btcud.health import Health
from btcud.polymarket import PolymarketFeed
from btcud.scheduler import WindowScheduler
from btcud.storage import JsonlStore, day_index

log = logging.getLogger(__name__)


def acquire_lock(data_dir: Path) -> IO[str]:
    """Single-instance guard: an exclusive flock on data/collector.pid, held for the process life."""
    data_dir.mkdir(parents=True, exist_ok=True)
    handle = (data_dir / "collector.pid").open("a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise SystemExit(
            "another collector is already running (data/collector.pid is locked)"
        ) from exc
    handle.seek(0)
    handle.truncate()
    handle.write(str(os.getpid()))
    handle.flush()
    return handle


class Collector:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.store = JsonlStore(cfg.data_dir)
        self.health = Health(self.store, GAP_SECONDS)
        self.started_ns = time.time_ns()

    async def _supervise(self, name: str, factory: Callable[[], Awaitable[None]]) -> None:
        """Restart a background task if it dies from an unexpected exception."""
        while True:
            try:
                await factory()
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.health.event("task_crash", task=name, error=repr(exc)[:300])
                log.exception("task %s crashed", name)
                await asyncio.sleep(2.0)

    async def _clock_loop(self) -> None:
        """Measure the NTP offset at start and then once a day; each result is logged."""
        loop = asyncio.get_running_loop()
        while True:
            result = await loop.run_in_executor(None, measure_clock, NTP_SERVERS)
            self.health.clock = result
            self.health.event("clock", **result)
            await asyncio.sleep(86_400)

    async def _housekeeping(self) -> None:
        """Flush buffers every second, flag silent sources, rotate/compress finished days."""
        loop = asyncio.get_running_loop()
        last_maintenance = 0.0
        while True:
            self.store.flush()
            self.health.check_open_gaps()
            if time.monotonic() - last_maintenance > 600:
                last_maintenance = time.monotonic()
                today = day_index(time.time_ns())
                self.store.close_stale(today)
                await loop.run_in_executor(None, self.store.compress_finished_days, today)
            await asyncio.sleep(1.0)

    def _write_status(self, scheduler: WindowScheduler, feed: PolymarketFeed) -> None:
        now = time.time_ns()
        sources = {
            name: {
                "count": s.count,
                "age_s": round((now - s.last_rx_ns) / 1e9, 2) if s.last_rx_ns else None,
                "reconnects": s.reconnects,
                "gaps": s.gaps,
                "longest_gap_s": round(s.longest_gap_s, 2),
                "kinds": s.kinds,
            }
            for name, s in self.health.sources.items()
        }
        snap = {
            "pid": os.getpid(),
            "started_ns": self.started_ns,
            "updated_ns": now,
            "sources": sources,
            "clock": self.health.clock,
            "subscribed_tokens": len(feed.tokens),
            "active_markets": sorted(scheduler.active),
            "resolved_this_run": len(scheduler.resolved),
            "lines_written": dict(self.store.lines_written),
        }
        tmp = self.cfg.data_dir / "status.json.tmp"
        tmp.write_text(json.dumps(snap))
        tmp.replace(self.cfg.data_dir / "status.json")

    async def _status_loop(self, scheduler: WindowScheduler, feed: PolymarketFeed) -> None:
        while True:
            self._write_status(scheduler, feed)
            await asyncio.sleep(5.0)

    async def run(self) -> None:
        timeout = aiohttp.ClientTimeout(total=15)
        async with aiohttp.ClientSession(timeout=timeout) as http:
            feed = PolymarketFeed(self.cfg, self.store, self.health, http)
            scheduler = WindowScheduler(self.cfg, self.store, self.health, feed, http)
            exchanges = ExchangeFeeds(self.cfg, self.store, self.health)
            self.health.event("start", pid=os.getpid(), lookahead=self.cfg.lookahead)
            recovered = scheduler.recover_unresolved()
            if recovered:
                self.health.event("recovered_unresolved", count=recovered)

            factories: list[tuple[str, Callable[[], Awaitable[None]]]] = [
                ("pm_ws", feed.run_ws),
                ("pm_rest", feed.run_rest_fallback),
                ("scheduler", scheduler.run),
                ("clock", self._clock_loop),
                ("housekeeping", self._housekeeping),
                ("status", lambda: self._status_loop(scheduler, feed)),
                *((f"exchange{i}", make) for i, make in enumerate(exchanges.tasks())),
            ]
            tasks = [asyncio.create_task(self._supervise(n, f)) for n, f in factories]
            stop = asyncio.Event()
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.add_signal_handler(sig, stop.set)
            await stop.wait()
            self.health.event("stop", pid=os.getpid())
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        self.store.flush()
        self.store.close()


def run_collector(cfg: Config) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    lock = acquire_lock(cfg.data_dir)
    try:
        asyncio.run(Collector(cfg).run())
    finally:
        lock.close()
