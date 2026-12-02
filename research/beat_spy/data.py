"""Daily data for the SPY-plus-crypto-sleeve study (Yahoo chart API, cached to parquet).

SPY uses the split/dividend adjusted close (total return). Crypto closes are Yahoo's UTC-midnight
close, sampled on NYSE trading dates so weekend moves land in Monday's bar, the same convention
as research/harness.py. ^IRX (13-week bill yield, percent) is the cash rate.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

CACHE = Path(__file__).resolve().parent / "cache"
UA = {"User-Agent": "Mozilla/5.0"}


def _fetch(symbol: str, start: str = "2003-01-01") -> pd.DataFrame:
    p1 = int(pd.Timestamp(start, tz="UTC").timestamp())
    p2 = int(time.time()) + 86400
    q = urllib.parse.urlencode({"period1": p1, "period2": p2, "interval": "1d", "events": "div,split"})
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol)}?{q}"
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                res = json.load(r)["chart"]["result"][0]
            break
        except Exception:  # noqa: BLE001 - retry any transient proxy / rate-limit failure
            time.sleep(2 ** attempt)
    else:
        raise RuntimeError(f"could not fetch {symbol}")
    idx = pd.to_datetime(res["timestamp"], unit="s").normalize()
    q0 = res["indicators"]["quote"][0]
    df = pd.DataFrame({"close": q0["close"]}, index=idx)
    if "adjclose" in res["indicators"]:
        df["adj"] = res["indicators"]["adjclose"][0]["adjclose"]
    df = df[~df.index.duplicated(keep="last")]
    return df.dropna(subset=["close"])


def load(refresh: bool = False) -> pd.DataFrame:
    """Columns: SPY (total-return index level), BTC, ETH (closes), rf (daily T-bill return)."""
    CACHE.mkdir(exist_ok=True)
    f = CACHE / "daily.parquet"
    if f.exists() and not refresh:
        return pd.read_parquet(f)
    spy = _fetch("SPY")["adj"].rename("SPY")
    btc = _fetch("BTC-USD")["close"].rename("BTC")
    eth = _fetch("ETH-USD")["close"].rename("ETH")
    irx = _fetch("^IRX")["close"].rename("irx")
    nyse = spy.index
    df = pd.concat([spy, btc.reindex(nyse), eth.reindex(nyse), irx.reindex(nyse).ffill()], axis=1)
    df["rf"] = df["irx"] / 100.0 / 252.0
    df = df.drop(columns="irx")
    df.to_parquet(f)
    return df
