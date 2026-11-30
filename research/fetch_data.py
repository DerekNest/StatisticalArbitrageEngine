"""Download daily OHLCV for the research universe.

SEARCH data stops at 2023-12-31. The holdout (2024-01-01 onward) is
downloaded ONLY by holdout.py at the very end, so nothing in the search
phase can see it.
"""
import sys
import pandas as pd
import yfinance as yf
sys.path.insert(0, ".")
from universe import ALL, INDICES

def fetch(tickers, start, end):
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, group_by="column", threads=True)
    return {f: raw[f] for f in ["Open", "High", "Low", "Close", "Volume"]}

if __name__ == "__main__":
    end = sys.argv[1] if len(sys.argv) > 1 else "2024-01-01"
    tag = sys.argv[2] if len(sys.argv) > 2 else "search"
    d = fetch(ALL + INDICES, "2003-01-01", end)
    for f, df in d.items():
        df.to_parquet(f"data/{tag}_{f.lower()}.parquet")
    c = d["Close"]
    print(c.shape, c.index.min(), c.index.max())
    print("missing entirely:", [t for t in c.columns if c[t].notna().sum() == 0])
