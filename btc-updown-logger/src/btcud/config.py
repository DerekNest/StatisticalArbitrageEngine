"""Static endpoints and runtime configuration. No credentials are used anywhere."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Window length in seconds for each market kind; slug start timestamps are multiples of it.
KINDS: dict[str, int] = {"5m": 300, "15m": 900}

GAMMA_URL = "https://gamma-api.polymarket.com"
CLOB_URL = "https://clob.polymarket.com"
PM_WS_URL = "wss://ws-subscriptions-clob.polymarket.com/ws/market"

COINBASE_WS_URL = "wss://ws-feed.exchange.coinbase.com"
COINBASE_PRODUCT = "BTC-USD"
# binance.com answers HTTP 451 from US IPs, so the .us host is the default. Override with env.
BINANCE_WS_URL = os.environ.get("BTCUD_BINANCE_WS", "wss://stream.binance.us:9443/stream")
BINANCE_SYMBOLS = ("btcusdt", "btcusd")
OKX_WS_URL = "wss://ws.okx.com/ws/v5/public"
OKX_INST = "BTC-USDT-SWAP"
# One BTC-USDT-SWAP contract is 0.01 BTC, trade sizes arrive in contracts.
OKX_CONTRACT_BTC = 0.01

NTP_SERVERS = ("time.apple.com", "time.cloudflare.com", "pool.ntp.org")

# A source with no message for longer than this is logged as a gap.
GAP_SECONDS = 5.0


@dataclass(frozen=True)
class Config:
    data_dir: Path
    # Windows ahead of the current one to subscribe to, per kind (1 = current plus next).
    lookahead: int = 1
    # Seconds after a window ends before its tokens are unsubscribed.
    linger_seconds: float = 30.0
    # Websocket silence (seconds) before a connection is declared stalled and recycled.
    pm_stall_seconds: float = 15.0
    exchange_stall_seconds: float = 20.0
    # REST /book polling starts when the Polymarket socket has been silent this long.
    rest_fallback_after: float = 8.0
    rest_poll_interval: float = 1.0
    enable_okx: bool = True
    enable_binance: bool = True


def default_data_dir() -> Path:
    """Data lives beside the code in <repo>/data unless BTCUD_DATA overrides it."""
    env = os.environ.get("BTCUD_DATA")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "data"
