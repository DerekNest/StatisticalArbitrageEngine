"""Fetch survivorship-free daily bars from Alpaca for every S&P 500 member since mid-2015.

Each ticker is queried with asof = its last membership date, so Alpaca resolves the
entity that held that symbol then (handles later renames and symbol reuse).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

DATA = Path(__file__).resolve().parents[1] / "data"
URL = "https://data.alpaca.markets/v2/stocks/bars"
HDR = {
    "APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"],
    "APCA-API-SECRET-KEY": os.environ["ALPACA_API_SECRET"],
}
START = "2015-12-01"
ETFS = [
    "SPY",
    "QQQ",
    "IWM",
    "DIA",
    "MDY",
    "XLK",
    "XLF",
    "XLE",
    "XLV",
    "XLI",
    "XLP",
    "XLY",
    "XLU",
    "XLB",
    "XLRE",
    "XLC",
    "KRE",
    "KBE",
    "SMH",
    "XBI",
    "IBB",
    "IYR",
    "ITB",
    "XHB",
    "XOP",
    "OIH",
    "XME",
    "XRT",
    "KIE",
    "IGV",
    "VNQ",
    "XTN",
    "IYT",
    "XAR",
    "ITA",
    "VOX",
    "IHI",
    "XPH",
    "PBJ",
    "SOXX",
    "GDX",
    "TAN",
    "JETS",
    "BIL",
    "SHY",
]


def get(symbols: list[str], asof: str | None) -> list[dict]:
    rows: list[dict] = []
    token = None
    while True:
        p = {
            "symbols": ",".join(symbols),
            "timeframe": "1Day",
            "start": START,
            "adjustment": "all",
            "feed": "sip",
            "limit": 10000,
        }
        if asof:
            p["asof"] = asof
        if token:
            p["page_token"] = token
        for attempt in range(6):
            r = requests.get(URL, headers=HDR, params=p, timeout=60)
            if r.status_code == 429:
                time.sleep(2**attempt)
                continue
            r.raise_for_status()
            break
        js = r.json()
        for sym, bars in (js.get("bars") or {}).items():
            for b in bars:
                rows.append({"sym": sym, **b})
        token = js.get("next_page_token")
        if not token:
            return rows


def main() -> None:
    hist = pd.read_csv(DATA / "sp500_hist.csv", parse_dates=["date"])
    hist = hist[hist.date >= "2015-06-01"]
    last: dict[str, pd.Timestamp] = {}
    for d, tks in zip(hist.date, hist.tickers):
        for t in tks.split(","):
            last[t] = d
    latest = hist.date.max()
    groups: dict[str | None, list[str]] = {}
    for t, d in last.items():
        key = None if d == latest else d.strftime("%Y-%m-%d")
        groups.setdefault(key, []).append(t)
    groups.setdefault(None, []).extend(ETFS)
    rows: list[dict] = []
    for asof, syms in groups.items():
        for i in range(0, len(syms), 50):
            rows += get(syms[i : i + 50], asof)
        print(asof, len(syms), len(rows), file=sys.stderr)
    df = pd.DataFrame(rows)
    df["t"] = pd.to_datetime(df["t"]).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    df.to_parquet(DATA / "alpaca_daily.parquet")
    missing = sorted(set(last) | set(ETFS) - set(df.sym))
    print("symbols", df.sym.nunique(), "missing", len(missing), missing, file=sys.stderr)


if __name__ == "__main__":
    main()
