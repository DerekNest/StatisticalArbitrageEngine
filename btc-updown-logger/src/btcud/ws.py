"""Shared reconnect loop for websocket sessions."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable

from btcud.health import Health


async def run_forever(
    name: str, session: Callable[[], Awaitable[None]], health: Health, max_backoff: float = 30.0
) -> None:
    """Run `session` until cancelled, reconnecting with exponential backoff.

    The backoff resets once a session stayed up for a minute, so a flapping endpoint is slowed
    down while a healthy one that drops once reconnects after one second.
    """
    backoff = 1.0
    first = True
    while True:
        started = time.monotonic()
        if not first:
            health.note_reconnect(name)
        first = False
        try:
            health.event("connecting", source=name)
            await session()
            health.event("closed", source=name)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            health.event("error", source=name, error=repr(exc)[:300])
        backoff = 1.0 if time.monotonic() - started > 60 else min(backoff * 2, max_backoff)
        await asyncio.sleep(backoff)
