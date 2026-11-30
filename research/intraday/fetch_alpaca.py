"""Fetch 5-minute SIP bars from Alpaca (regular session only) and save per symbol.
Usage: python3 fetch_alpaca.py START END TAG   e.g. 2016-01-01 2024-01-01 search
Keys come from ALPACA_API_KEY / ALPACA_API_SECRET env vars only."""
import os, sys, json, time, urllib.request, urllib.parse
import pandas as pd

SYMBOLS = ["SPY", "QQQ", "IWM", "DIA", "TLT", "GLD", "XLF", "XLE", "XLK", "XLU", "EEM", "HYG"]
H = {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_API_SECRET"]}

def get(sym, start, end):
    rows, tok = [], None
    while True:
        q = {"timeframe": "5Min", "start": start, "end": end, "limit": 10000, "feed": "sip", "adjustment": "all"}
        if tok: q["page_token"] = tok
        u = f"https://data.alpaca.markets/v2/stocks/{sym}/bars?" + urllib.parse.urlencode(q)
        for attempt in range(5):
            try:
                js = json.load(urllib.request.urlopen(urllib.request.Request(u, headers=H), timeout=60)); break
            except Exception as e:
                time.sleep(2 ** attempt)
        else:
            raise RuntimeError(f"failed {sym}")
        rows += js.get("bars") or []
        tok = js.get("next_page_token")
        time.sleep(0.35)
        if not tok: break
    df = pd.DataFrame(rows)
    df["t"] = pd.to_datetime(df["t"]).dt.tz_convert("America/New_York")
    df = df.set_index("t").rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume", "vw": "vwap", "n": "trades"})
    tm = df.index.time
    df = df[(tm >= pd.Timestamp("09:30").time()) & (tm < pd.Timestamp("16:00").time())]
    return df

if __name__ == "__main__":
    start, end, tag = sys.argv[1], sys.argv[2], sys.argv[3]
    for s in SYMBOLS:
        df = get(s, start, end)
        df.to_parquet(f"data/{tag}_{s}.parquet")
        print(s, len(df), df.index.min(), df.index.max(), flush=True)
