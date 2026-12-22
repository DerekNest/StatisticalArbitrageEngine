"""F4 earnings-announcement premium: hold S&P 500 stocks around their PREDICTED report date.

The predicted date is last year's 8-K Item 2.02 session + 364 calendar days, so the schedule uses only
filings that were public a year earlier.
Complexity: O(E * w) to build windows for E events, O(D * N) for the daily book.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from rv2_common import (
    HOLDOUT_START,
    ROOT,
    book_stats,
    holdout_allowed,
    log_trial,
    sleeve_stats,
    tbill_daily,
    yahoo,
)

PANEL = "/mnt/project-files/fresh-edges/round2/shared/data/daily.parquet"
EVENTS = "/mnt/project-files/fresh-edges/round2/pead/data/events_raw.parquet"
MEMBERS = "/mnt/project-files/fresh-edges/round2/shared/data/sp500_ticker_start_end.csv"
COST, BORROW, LEVER_SPREAD = 0.0005, 0.005, 0.01
WINDOWS = {"E1": (-5, 1), "E2": (-10, 1), "E3": (-2, 2)}


def event_sessions(ev: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Session whose close first reflects each 8-K: same day if accepted before 16:00 ET, else the next."""
    # the submissions API stamps are true UTC: the after-close peak moves from 21h in winter to 20h in summer
    acc = pd.to_datetime(ev["accept"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    day = acc.dt.normalize()
    after = acc.dt.hour >= 16
    pos = days.searchsorted(day.values)  # first session on or after the calendar day
    on_session = (pos < len(days)) & (days[np.minimum(pos, len(days) - 1)] == day.values)
    pos = np.where(on_session & after.to_numpy(), pos + 1, pos)
    out = ev[["sym"]].copy()
    out["d0"] = days[np.minimum(pos, len(days) - 1)]
    return out[pos < len(days)]


def main() -> None:
    panel = pd.read_parquet(PANEL, columns=["sym", "t", "close"])
    panel["t"] = pd.to_datetime(panel["t"])
    if not holdout_allowed():
        panel = panel[panel["t"] < HOLDOUT_START]
    px = panel.pivot(index="t", columns="sym", values="close").sort_index()
    days = px.index
    ret = px.pct_change()
    mem = pd.read_csv(MEMBERS, parse_dates=["start_date", "end_date"])
    member = pd.DataFrame(False, index=days, columns=px.columns)
    for _, m in mem.iterrows():
        if m.ticker in member.columns:
            end = m.end_date if pd.notna(m.end_date) else days[-1] + pd.Timedelta(days=1)
            member.loc[(days > m.start_date) & (days < end), m.ticker] = True
    is_member = member.to_numpy()
    ev = pd.read_parquet(EVENTS)
    ev = ev[ev.sym.isin(px.columns)]
    s = event_sessions(ev, days)
    # predicted session: last year's event session + 364 calendar days, snapped forward to a trading day
    pred_cal = s["d0"] + pd.Timedelta(days=364)
    ppos = days.searchsorted(pred_cal.values)
    s = s.assign(ppos=ppos)[ppos < len(days)]
    spy = yahoo("SPY")["adjclose"].pct_change().reindex(days).fillna(0.0)
    cash = tbill_daily().reindex(days).ffill().fillna(0.0)
    start = pd.Timestamp("2016-10-03")
    tag = "holdout" if holdout_allowed() else "dev"
    results = {}
    for tid, (lo, hi) in WINDOWS.items():
        # held on day k means the return of day k counts: entry at close of P+lo-1, exit at close of P+hi
        hold = np.zeros(px.shape, dtype=bool)
        col = {c: i for i, c in enumerate(px.columns)}
        for sym, p in zip(s.sym, s.ppos, strict=True):
            a, b = max(p + lo, 0), min(p + hi, len(days) - 1)
            if a > 0 and is_member[a - 1, col[sym]]:  # must be in the index at the entry close, P+lo-1
                hold[a : b + 1, col[sym]] = True
        held = pd.DataFrame(hold, index=days, columns=px.columns)
        held &= ret.notna()
        n = held.sum(axis=1)
        w = held.div(n.replace(0, np.nan), axis=0).fillna(0.0)
        basket = (w * ret.fillna(0.0)).sum(axis=1)
        turn = w.diff().abs().sum(axis=1).fillna(0.0)
        sleeve = (
            0.5 * (basket - cash)
            - 0.5 * (spy - cash)
            - 0.5 * (LEVER_SPREAD + BORROW) / 252
            - 0.5 * COST * turn
        ).where(n > 0, 0.0)
        sleeve = sleeve[sleeve.index >= start]
        book = spy.loc[sleeve.index] + sleeve
        bs = book_stats(book, spy.loc[sleeve.index], cash.loc[sleeve.index], n_family=3)
        ss = sleeve_stats(sleeve, (spy - cash).loc[sleeve.index])
        gross = (0.5 * (basket - spy)).loc[sleeve.index]
        ss.update(
            {
                "gross_sharpe": float(gross.mean() / gross.std() * np.sqrt(252)),
                "gross_ann": float(gross.mean() * 252),
                "avg_names": float(n.loc[sleeve.index].mean()),
                "turnover_per_year": float(turn.loc[sleeve.index].sum() / (len(sleeve) / 252)),
                "basket_minus_spy_bp_per_day": float((basket - spy).loc[sleeve.index][n > 0].mean() * 1e4),
            }
        )
        results[tid] = {"book": bs, "sleeve": ss}
        log_trial(
            {
                "family": "F4",
                "trial": tid,
                "book": bs,
                "sleeve": {k: v for k, v in ss.items() if k != "by_year"},
            }
        )
        print(
            tid,
            json.dumps(
                {
                    "book": round(bs["sharpe"], 3),
                    "spy": round(bs["spy_sharpe"], 3),
                    "alpha_t": round(bs["alpha_t"], 2),
                    "sleeve_sh": round(ss["sharpe"], 3),
                    "gross_sh": round(ss["gross_sharpe"], 3),
                    "gross_ann": round(ss["gross_ann"], 4),
                    "names": round(ss["avg_names"], 1),
                    "turn": round(ss["turnover_per_year"], 1),
                    "bp_day": round(ss["basket_minus_spy_bp_per_day"], 2),
                    "yrs": ss["years_pos"],
                    "finalist": bs["finalist"],
                }
            ),
        )
    (ROOT / f"results_f4_{tag}.json").write_text(json.dumps(results, indent=1, default=float))
    print("events", len(s), "symbols", s.sym.nunique())


if __name__ == "__main__" and "--holdout" not in sys.argv:
    main()
