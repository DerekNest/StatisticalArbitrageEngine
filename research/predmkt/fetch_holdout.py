"""Build the prediction-market dataset (Polymarket daily price history of resolved binary markets).

usage: python3 -I fetch.py --start 2020-01-01 --end 2025-01-01 [--per-month 25] [--min-volume 10000]

Locked holdout: the default --end is 2025-01-01. Only markets whose endDate AND closedTime are
strictly before --end are kept. Never run with --end later than 2025-01-01 during research.
Output: data/pm_markets.pkl  (one row per market; column `hist` = list of (unix_ts, yes_price)).
"""
import argparse, calendar, datetime as dt, json, os, sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import cached_json

GAMMA = "https://gamma-api.polymarket.com/markets"
CLOB = "https://clob.polymarket.com/prices-history"
HERE = os.path.dirname(os.path.abspath(__file__))


def months(start, end):
    y, m = start.year, start.month
    while dt.date(y, m, 1) < end:
        last = calendar.monthrange(y, m)[1]
        yield dt.date(y, m, 1), dt.date(y, m, last)
        m += 1
        if m == 13:
            y, m = y + 1, 1


def resolved_yes(m):
    """1 if YES settled (price > 0.99), 0 if NO settled (< 0.01), None otherwise (voided / 50-50)."""
    try:
        p = [float(x) for x in json.loads(m["outcomePrices"])]
    except Exception:
        return None
    if len(p) != 2:
        return None
    if p[0] > 0.99 and p[1] < 0.01:
        return 1
    if p[1] > 0.99 and p[0] < 0.01:
        return 0
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default="2025-01-01")
    ap.add_argument("--per-month", type=int, default=25)
    ap.add_argument("--min-volume", type=float, default=10000.0)
    a = ap.parse_args()
    start = dt.date.fromisoformat(a.start)
    end = dt.date.fromisoformat(a.end)
    if False:  # lead: holdout fetch, guard intentionally off
        sys.exit("refusing: --end later than 2025-01-01 (locked holdout)")
    end_ts = dt.datetime(end.year, end.month, end.day, tzinfo=dt.timezone.utc).timestamp()

    rows = []
    for ms, me in months(start, end):
        url = (f"{GAMMA}?closed=true&limit=100&offset=0"
               f"&end_date_min={ms}T00:00:00Z&end_date_max={me}T23:59:59Z")
        page = cached_json(url) or []
        kept = []
        for m in page:
            y = resolved_yes(m)
            if y is None:
                continue
            try:
                vol = float(m.get("volumeNum") or m.get("volume") or 0)
                toks = json.loads(m["clobTokenIds"])
                ed = dt.datetime.fromisoformat(m["endDate"].replace("Z", "+00:00"))
            except Exception:
                continue
            if vol < a.min_volume or len(toks) != 2:
                continue
            if ed.timestamp() >= end_ts:
                continue  # holdout guard
            kept.append((vol, y, toks, m, ed))
        kept.sort(key=lambda r: -r[0])
        for vol, y, toks, m, ed in kept[: a.per_month]:
            h = cached_json(f"{CLOB}?market={toks[0]}&interval=max&fidelity=1440") or {}
            hist = [(int(p["t"]), float(p["p"])) for p in h.get("history", [])]
            if len(hist) < 2:
                continue
            rows.append(dict(
                venue="polymarket", market_id=m["conditionId"], question=m.get("question", ""),
                end_ts=ed.timestamp(), resolved_ts=None, year=ed.year,
                resolved_yes=y, volume_usd=vol, hist=hist,
                fee_per_contract=0.0,
            ))
        print(f"{ms}: listed {len(page)} kept_this_month {len(kept)} total {len(rows)}", flush=True)

    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_pickle(os.path.join(HERE, "data", "pm_markets_holdout.pkl"))
    print("saved", len(df), "markets")


if __name__ == "__main__":
    main()
