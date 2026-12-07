"""Forward scorecard: paper-account equity vs SPY buy-and-hold since a fixed start close.

Read-only: uses the paper account's daily portfolio history and Alpaca daily SPY bars. Keys come from
ALPACA_API_KEY / ALPACA_API_SECRET. This is the only fresh (never-searched) evidence on whether the book
beats the S&P, so the start date is fixed and must not be moved after seeing results.

Usage: python3 research/paper/live_scorecard.py [--start 2026-12-01]
Time O(n) in the number of days since the start; space O(n).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import urllib.parse
import urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo

TRADE_API = "https://paper-api.alpaca.markets"
DATA_API = "https://data.alpaca.markets"
TD = 252
NY = ZoneInfo("America/New_York")


def _get(url: str) -> dict:
    assert url.startswith((TRADE_API, DATA_API)), "Alpaca endpoints only"
    h = {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_API_SECRET"]}
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=30) as r:
        return json.load(r)


def equity_by_trading_date(timestamps: list[int], equity: list[float | None]) -> dict[str, float]:
    """Map Alpaca daily portfolio-history points to the New York session date they close.

    Alpaca stamps each daily point at 20:00 New York time (01:00 UTC the next day), so a UTC date label is one
    calendar day late: the point stamped 2026-12-02T01:00Z is the 2026-12-01 close. Keying by the UTC date
    shifted the account a day against the SPY bars and used the previous close as the baseline. Converting to
    New York time recovers the session date. Zero or missing equity (no session) is dropped.
    """
    return {
        datetime.fromtimestamp(t, NY).date().isoformat(): float(v) for t, v in zip(timestamps, equity) if v
    }


def compare(equity: dict[str, float], spy: dict[str, float], start: str) -> dict[str, float]:
    """Return since the `start` close for the account and SPY, on the dates both series share.

    Both inputs map ISO date -> level. Raises ValueError if `start` is missing from either series.
    """
    dates = sorted(d for d in equity if d in spy and d >= start)
    if not dates or dates[0] != start:
        raise ValueError(f"start close {start} missing from account or SPY series")
    e = [equity[d] for d in dates]
    s = [spy[d] for d in dates]
    n = len(dates) - 1
    acct = e[-1] / e[0] - 1
    bench = s[-1] / s[0] - 1
    out = {"days": float(n), "account": acct, "spy": bench, "excess": acct - bench}
    if n >= 2:
        d_e = [e[i + 1] / e[i] - 1 for i in range(n)]
        d_s = [s[i + 1] / s[i] - 1 for i in range(n)]
        diff = [a - b for a, b in zip(d_e, d_s)]
        m = sum(diff) / n
        sd = math.sqrt(sum((x - m) ** 2 for x in diff) / (n - 1))
        out["tracking_error_ann"] = sd * math.sqrt(TD)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-12-01", help="baseline close date (YYYY-MM-DD)")
    a = ap.parse_args()
    h = _get(f"{TRADE_API}/v2/account/portfolio/history?period=1M&timeframe=1D")
    equity = equity_by_trading_date(h["timestamp"], h["equity"])
    # The history only holds completed sessions, while the SPY bars include today's in-progress bar. Add the
    # live account equity under today's New York date so both series end on the same day.
    today = datetime.now(NY).date().isoformat()
    equity[today] = float(_get(f"{TRADE_API}/v2/account")["equity"])
    q = urllib.parse.urlencode({"symbols": "SPY", "timeframe": "1Day", "start": a.start, "adjustment": "all", "feed": "sip",
                                "limit": 10000})
    bars = _get(f"{DATA_API}/v2/stocks/bars?{q}")["bars"]["SPY"]
    spy = {b["t"][:10]: b["c"] for b in bars}
    res = compare(equity, spy, a.start)
    print(json.dumps({"start": a.start, "end": max(d for d in equity if d in spy), **res}, indent=1))


if __name__ == "__main__":
    main()
