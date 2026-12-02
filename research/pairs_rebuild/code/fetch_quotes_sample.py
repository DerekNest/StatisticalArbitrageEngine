"""Measured NBBO half-spreads for a random sample of gap events: at 09:36 ET and 15:59 ET."""

import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

DATA = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data")
HDR = {
    "APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"],
    "APCA-API-SECRET-KEY": os.environ["ALPACA_API_SECRET"],
}
ev = pd.read_parquet(f"{DATA}/gap_events.parquet")
ev.columns = ["t", "sym", "flag"]
smp = ev.sample(400, random_state=7)


def hs(sym, d, hh, mm):
    s = pd.Timestamp(d).tz_localize("America/New_York") + pd.Timedelta(hours=hh, minutes=mm)
    prm = {
        "start": s.isoformat(),
        "end": (s + pd.Timedelta(seconds=20)).isoformat(),
        "limit": 1000,
        "feed": "sip",
        "asof": pd.Timestamp(d).strftime("%Y-%m-%d"),
    }
    for a in range(6):
        r = requests.get(
            f"https://data.alpaca.markets/v2/stocks/{sym}/quotes", headers=HDR, params=prm, timeout=60
        )
        if r.status_code == 429:
            time.sleep(2**a)
            continue
        if r.status_code != 200:
            return np.nan
        break
    q = r.json().get("quotes") or []
    v = [
        (x["ap"] - x["bp"]) / ((x["ap"] + x["bp"]) / 2) / 2 * 1e4
        for x in q
        if x["ap"] > 0 and x["bp"] > 0 and x["ap"] >= x["bp"]
    ]
    return float(np.median(v)) if v else np.nan


def one(row):
    return {
        "t": row.t,
        "sym": row.sym,
        "hs_0936": hs(row.sym, row.t, 9, 36),
        "hs_1559": hs(row.sym, row.t, 15, 59),
    }


with ThreadPoolExecutor(6) as ex:
    out = list(ex.map(one, smp.itertuples()))
df = pd.DataFrame(out)
df.to_parquet(f"{DATA}/quote_sample.parquet")
print(df[["hs_0936", "hs_1559"]].describe().round(2))
