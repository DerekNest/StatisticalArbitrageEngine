"""Perpetual-futures funding and price data: Deribit (2018+) and Hyperliquid (2023+), public endpoints, cached as parquet.

Deribit's perpetuals are coin-margined and Deribit does not serve US persons; Hyperliquid is a decentralised venue with
the same restriction in its terms. The study measures whether the premium exists; whether derek can legally and
practically capture it from where he lives is a separate question stated in RESULTS.md.
"""
from __future__ import annotations

import time

import pandas as pd
import requests

from market_data import CACHE, cached

DERIBIT = "https://www.deribit.com/api/v2/public"
HL = "https://api.hyperliquid.xyz/info"
HOUR_MS = 3_600_000


def _get(url: str, params: dict) -> dict:
    for attempt in range(6):
        try:
            resp = requests.get(url, params=params, timeout=60)
            if resp.status_code == 200 and "error" not in resp.json():
                return resp.json()["result"]
        except requests.RequestException:
            pass
        time.sleep(2**attempt)
    raise RuntimeError(f"Deribit request failed: {params}")


def fetch_deribit_funding(coin: str, start: str = "2018-08-01") -> pd.DataFrame:
    """Hourly rows: index_price and interest_1h (rate paid by longs to shorts for that hour). 720 rows per call."""
    t = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    end = int(time.time() * 1000)
    rows: list[dict] = []
    while t < end:
        chunk = _get(f"{DERIBIT}/get_funding_rate_history",
                     {"instrument_name": f"{coin}-PERPETUAL", "start_timestamp": t, "end_timestamp": t + 30 * 86_400_000})
        rows += chunk
        t += 30 * 86_400_000
        time.sleep(0.05)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["t"] = pd.to_datetime(frame["timestamp"], unit="ms")
    return frame.drop_duplicates("t").set_index("t")[["index_price", "interest_1h", "interest_8h"]].sort_index()


def fetch_deribit_perp_hourly(coin: str, start: str = "2018-08-01") -> pd.DataFrame:
    """Hourly OHLC of the perpetual itself (TradingView chart endpoint, up to 5000 candles per call)."""
    t = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    end = int(time.time() * 1000)
    parts = []
    while t < end:
        res = _get(f"{DERIBIT}/get_tradingview_chart_data",
                   {"instrument_name": f"{coin}-PERPETUAL", "resolution": "60", "start_timestamp": t,
                    "end_timestamp": min(t + 4000 * HOUR_MS, end)})
        if res.get("ticks"):
            parts.append(pd.DataFrame({"t": pd.to_datetime(res["ticks"], unit="ms"), "perp": res["close"]}))
        t += 4000 * HOUR_MS
        time.sleep(0.05)
    return pd.concat(parts).drop_duplicates("t").set_index("t").sort_index()


def fetch_hl_funding(coin: str, start: str = "2023-05-01") -> pd.DataFrame:
    t = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    end = int(time.time() * 1000)
    rows: list[dict] = []
    while t < end:
        chunk = requests.post(HL, json={"type": "fundingHistory", "coin": coin, "startTime": t}, timeout=60).json()
        if not chunk:
            break
        rows += chunk
        t = chunk[-1]["time"] + 1
        time.sleep(0.1)
    frame = pd.DataFrame(rows)
    frame["t"] = pd.to_datetime(frame["time"], unit="ms").dt.floor("h")
    frame["rate_1h"] = frame["fundingRate"].astype(float)
    return frame.drop_duplicates("t").set_index("t")[["rate_1h"]].sort_index()


def fetch_hl_candles(coin: str, start: str = "2023-05-01") -> pd.DataFrame:
    t = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    end = int(time.time() * 1000)
    parts = []
    while t < end:
        res = requests.post(HL, json={"type": "candleSnapshot", "req": {"coin": coin, "interval": "1h", "startTime": t,
                                                                        "endTime": min(t + 4000 * HOUR_MS, end)}}, timeout=60).json()
        if res:
            parts.append(pd.DataFrame({"t": pd.to_datetime([c["t"] for c in res], unit="ms"), "perp": [float(c["c"]) for c in res]}))
        t += 4000 * HOUR_MS
        time.sleep(0.1)
    return pd.concat(parts).drop_duplicates("t").set_index("t").sort_index()


def deribit_cached(coin: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return (cached(f"d_{coin}_funding", lambda: fetch_deribit_funding(coin)),
            cached(f"d_{coin}_perp", lambda: fetch_deribit_perp_hourly(coin)))


def hl_cached(coin: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return (cached(f"h_{coin}_funding", lambda: fetch_hl_funding(coin)),
            cached(f"h_{coin}_candles", lambda: fetch_hl_candles(coin)))


__all__ = ["CACHE", "deribit_cached", "hl_cached"]
