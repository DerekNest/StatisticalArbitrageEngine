"""5-min bars 09:30-09:45 ET for every gap-fade event (thr 1.5 superset) plus SPY, search period only."""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

DATA = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data")
HDR = {
    "APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"],
    "APCA-API-SECRET-KEY": os.environ["ALPACA_API_SECRET"],
}
ev = pd.read_parquet(f"{DATA}/gap_events.parquet")
ev.columns = ["t", "sym", "flag"]
by_day = ev.groupby("t").sym.apply(list)


def one(item):
    d, syms = item
    syms = sorted(set(syms) | {"SPY"})
    s = pd.Timestamp(d).tz_localize("America/New_York") + pd.Timedelta(hours=9, minutes=30)
    e = s + pd.Timedelta(minutes=15)
    out, tok = [], None
    while True:
        prm = {
            "symbols": ",".join(syms),
            "timeframe": "5Min",
            "start": s.isoformat(),
            "end": e.isoformat(),
            "adjustment": "all",
            "feed": "sip",
            "limit": 10000,
            "asof": pd.Timestamp(d).strftime("%Y-%m-%d"),
        }
        if tok:
            prm["page_token"] = tok
        for a in range(6):
            r = requests.get(
                "https://data.alpaca.markets/v2/stocks/bars", headers=HDR, params=prm, timeout=60
            )
            if r.status_code == 429:
                time.sleep(2**a)
                continue
            r.raise_for_status()
            break
        js = r.json()
        for sym, bars in (js.get("bars") or {}).items():
            for b in bars:
                out.append({"day": d, "sym": sym, **b})
        tok = js.get("next_page_token")
        if not tok:
            return out


rows = []
with ThreadPoolExecutor(6) as ex:
    for i, res in enumerate(ex.map(one, by_day.items())):
        rows += res
        if i % 200 == 0:
            print(i, len(rows), file=sys.stderr, flush=True)
pd.DataFrame(rows).to_parquet(f"{DATA}/gap_5m.parquet")
print("done", len(rows), file=sys.stderr)
