"""Data access for the carry study: Yahoo daily bars, Alpaca hourly spot crypto, cached as parquet.

Credentials come only from the environment (ALPACA_API_KEY, ALPACA_API_SECRET) and are sent only to
data.alpaca.markets. Yahoo needs a User-Agent header from the cloud or it answers 429.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
import requests

CACHE = Path(__file__).resolve().parent / "cache"
YAHOO_UA = {"User-Agent": "Mozilla/5.0"}
ALPACA_BARS = "https://data.alpaca.markets/v1beta3/crypto/us/bars"


def fetch_yahoo(symbol: str, start: str = "2008-01-01") -> pd.DataFrame:
    """Daily OHLCV plus adjclose (dividend/split adjusted) indexed by the bar timestamp."""
    p1 = int(pd.Timestamp(start, tz="UTC").timestamp())
    p2 = int(time.time()) + 86400
    for attempt in range(6):
        resp = requests.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
            params={"period1": p1, "period2": p2, "interval": "1d", "events": "div,split"},
            headers=YAHOO_UA,
            timeout=30,
        )
        if resp.status_code == 200:
            break
        time.sleep(2**attempt)
    else:
        raise RuntimeError(f"Yahoo fetch failed for {symbol}: {resp.status_code}")
    res = resp.json()["chart"]["result"][0]
    frame = pd.DataFrame(res["indicators"]["quote"][0], index=pd.to_datetime(res["timestamp"], unit="s"))
    if "adjclose" in res["indicators"]:
        frame["adjclose"] = res["indicators"]["adjclose"][0]["adjclose"]
    return frame[~frame.index.duplicated(keep="last")].dropna(subset=["close"])


def fetch_alpaca_hourly(symbol: str, start: str = "2021-01-01") -> pd.DataFrame:
    """Hourly spot bars (UTC, bar-open timestamps). `symbol` like 'BTC/USD'."""
    headers = {
        "APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"],
        "APCA-API-SECRET-KEY": os.environ["ALPACA_API_SECRET"],
    }
    rows: list[dict] = []
    token: str | None = None
    while True:
        params = {"symbols": symbol, "timeframe": "1Hour", "start": f"{start}T00:00:00Z", "limit": 10000}
        if token:
            params["page_token"] = token
        payload = requests.get(ALPACA_BARS, params=params, headers=headers, timeout=60).json()
        rows += payload["bars"].get(symbol, [])
        token = payload.get("next_page_token")
        if not token:
            break
    frame = pd.DataFrame(rows)
    frame["t"] = pd.to_datetime(frame["t"]).dt.tz_localize(None)
    return frame.set_index("t")[["o", "h", "l", "c", "v"]]


def cached(name: str, builder, refresh: bool = False) -> pd.DataFrame:
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{name}.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    frame = builder()
    frame.to_parquet(path)
    return frame


def yahoo_cached(symbol: str, refresh: bool = False) -> pd.DataFrame:
    return cached("y_" + symbol.replace("^", "").replace("=", "_"), lambda: fetch_yahoo(symbol), refresh)


def alpaca_cached(symbol: str, refresh: bool = False) -> pd.DataFrame:
    return cached("a_" + symbol.replace("/", ""), lambda: fetch_alpaca_hourly(symbol), refresh)


def tbill_daily_rate(refresh: bool = False) -> pd.Series:
    """Annualised 13-week bill yield (decimal) per calendar date, forward-filled (^IRX is quoted in percent)."""
    irx = yahoo_cached("^IRX", refresh)["close"] / 100.0
    irx.index = irx.index.normalize()
    return irx[~irx.index.duplicated(keep="last")]
