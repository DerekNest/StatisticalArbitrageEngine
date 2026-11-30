"""Prediction-market test harness. Frozen interface for the lead's holdout run:

    evaluate(markets_df, rule_params) -> dict
    walk_forward(markets_df, family, grid, test_years) -> dict
    calibration(markets_df, entry_days, years) -> DataFrame

markets_df: one row per resolved binary market with columns
    venue, market_id, question, end_ts (unix, seconds), year, resolved_yes (0/1),
    volume_usd, fee_per_contract (0 for Polymarket), hist (list of (unix_ts, yes_price)).
Prices are the daily series from the venue. Entry at time T = end_ts - entry_days*86400 uses only
bars that were COMPLETE before T (bar ts <= T - 1 day), so there is no look-ahead.

rule_params keys (all optional unless noted):
  family   (required): "longshot" | "favorite" | "late_move"
  entry_days (default 7): enter this many days before the scheduled end
  lo, hi   price band for the entry YES price, [lo, hi)  (longshot/favorite)
  side     "yes" | "no" | "fav" | "dog"  (which contract to buy; "fav" = the one priced >0.5)
  lookback (days) and move (abs YES-price move, 0-1) for late_move: fade a move of >= `move`
           over `lookback` days by buying the opposite side of the move
  cost     round-trip spread charge per contract in dollars (default 0.02; entry-only crossing is 0.01)
  min_volume  skip markets below this USD volume (default 10000)
PnL per contract bought at price q: (1 if the side wins else 0) - q - cost - fee.
ROI = pnl / q.  Returns metrics; no parameter is fitted inside evaluate().
"""
import math
import numpy as np
import pandas as pd

DAY = 86400


def _price_at(hist, t):
    """Last bar with bar_ts <= t - DAY (bar must be complete at t). None if stale (>10 days)."""
    best = None
    for ts, p in hist:
        if ts <= t - DAY:
            best = (ts, p)
        else:
            break
    if best is None or t - best[0] > 10 * DAY:
        return None
    return best[1]


def _trades(markets_df, rp):
    family = rp["family"]
    N = rp.get("entry_days", 7)
    min_vol = rp.get("min_volume", 10000.0)
    cost = rp.get("cost", 0.02)
    out = []
    for r in markets_df.itertuples(index=False):
        if r.volume_usd < min_vol:
            continue
        t = r.end_ts - N * DAY
        p = _price_at(r.hist, t)
        if p is None or not (0.0 < p < 1.0):
            continue
        if family in ("longshot", "favorite"):
            if not (rp["lo"] <= p < rp["hi"]):
                continue
            side = rp["side"]
            if family == "longshot":
                side = side if side in ("yes", "no") else "no"
            else:
                side = "yes" if p > 0.5 else "no"
                if rp.get("side") == "dog":
                    side = "no" if p > 0.5 else "yes"
                elif rp.get("side") in ("yes", "no"):
                    side = rp["side"]
        elif family == "late_move":
            p0 = _price_at(r.hist, t - rp["lookback"] * DAY)
            if p0 is None:
                continue
            mv = p - p0
            if abs(mv) < rp["move"]:
                continue
            side = "no" if mv > 0 else "yes"  # fade the move
        else:
            raise ValueError(family)
        q = p if side == "yes" else 1 - p
        win = r.resolved_yes if side == "yes" else 1 - r.resolved_yes
        fee = r.fee_per_contract if r.fee_per_contract else 0.0
        if r.venue == "kalshi":
            fee = _kalshi_fee(q)
        pnl = win - q - cost - fee
        out.append(dict(venue=r.venue, market_id=r.market_id, year=r.year, end_ts=r.end_ts,
                        side=side, q=q, win=int(win), pnl=pnl, roi=pnl / q, volume=r.volume_usd))
    return pd.DataFrame(out, columns=["venue", "market_id", "year", "end_ts", "side", "q", "win",
                                      "pnl", "roi", "volume"])


def _kalshi_fee(q):
    """Kalshi taker fee ceil(0.07*C*P*(1-P)) dollars for C contracts, evaluated per contract at C=100
    (rounding to the cent over 100 contracts)."""
    c = 100
    total = math.ceil(0.07 * c * q * (1 - q) * 100) / 100.0
    return total / c


def evaluate(markets_df, rule_params):
    tr = _trades(markets_df, rule_params)
    n = len(tr)
    if n == 0:
        return dict(n=0, roi_per_trade=float("nan"), pnl_per_contract=float("nan"))
    se = tr["roi"].std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
    by_year = tr.groupby("year").agg(n=("roi", "size"), roi=("roi", "mean"),
                                     pnl=("pnl", "mean"), win=("win", "mean")).round(4)
    res = dict(
        n=n, roi_per_trade=float(tr["roi"].mean()), roi_se=float(se),
        pnl_per_contract=float(tr["pnl"].mean()), win_rate=float(tr["win"].mean()),
        mean_price=float(tr["q"].mean()),
        by_year={int(k): dict(n=int(v.n), roi=float(v.roi), pnl=float(v.pnl), win=float(v.win))
                 for k, v in by_year.iterrows()},
        capital_per_year_usd=float(tr["q"].sum() / max(1, tr["year"].nunique())),
    )
    res["_trades"] = tr
    return res


def walk_forward(markets_df, family, grid, test_years, min_train_n=100):
    """For each test year Y: pick the grid point with best mean ROI on markets resolved in years < Y
    (requires >= min_train_n trades), then report its results on year Y only."""
    out = {}
    for Y in test_years:
        train = markets_df[markets_df.year < Y]
        best, best_score = None, -np.inf
        for g in grid:
            rp = dict(family=family, **g)
            m = evaluate(train, rp)
            if m["n"] >= min_train_n and m["roi_per_trade"] > best_score:
                best, best_score = g, m["roi_per_trade"]
        if best is None:
            out[Y] = dict(chosen=None, note="no grid point with enough training trades")
            continue
        test = markets_df[markets_df.year == Y]
        m = evaluate(test, dict(family=family, **best))
        tr = m.pop("_trades", None)
        m.update(chosen=best, train_roi=best_score)
        out[Y] = m
    return out


def calibration(markets_df, entry_days=1, years=None):
    """Price bucket vs realised frequency of YES resolving, at entry_days before end."""
    rows = []
    edges = [0, .05, .10, .15, .20, .30, .40, .50, .60, .70, .80, .85, .90, .95, 1.0001]
    df = markets_df if years is None else markets_df[markets_df.year.isin(years)]
    for r in df.itertuples(index=False):
        p = _price_at(r.hist, r.end_ts - entry_days * DAY)
        if p is None:
            continue
        rows.append((p, r.resolved_yes))
    d = pd.DataFrame(rows, columns=["p", "y"])
    d["bin"] = pd.cut(d.p, edges, right=False)
    g = d.groupby("bin", observed=True).agg(n=("y", "size"), implied=("p", "mean"),
                                           realised=("y", "mean"))
    g["se"] = np.sqrt(g.realised * (1 - g.realised) / g.n)
    g["edge_vs_price"] = g.realised - g.implied
    return g.round(4)
