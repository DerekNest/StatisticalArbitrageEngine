"""events: scheduled FOMC announcement effects on SPY, 5-minute SIP bars.

Two hypotheses, one file, each run as its own evaluate call:

1. drift (Lucca & Moench 2015, pre-FOMC drift). Economic reason: investors hold risk into scheduled
   announcements and demand a premium for doing so, so equities earn a positive drift in the hours before
   the statement. The original effect is measured from 14:00 the day before to 14:00 on the statement day,
   i.e. it spans the overnight gap. The harness forces flat at every close and cannot hold overnight, so
   only the intraday parts are testable: (a) dayb = 14:00 to the close on the day BEFORE the statement, and
   (b) fomc_am = 09:35 to 14:00 on the statement day. The overnight leg is lost, so this is a partial test.

2. react (post-announcement momentum or reversal). Economic reason: the 14:00 statement and the 14:30 press
   conference reveal information, and the first half-hour reaction either keeps going as the market digests
   guidance (mom) or overshoots and reverts (rev). Signal = log return from the 14:00 price (close of bar 53)
   to the close of bar `end`; position is taken at that close and held to 15:55.

Calendar: FOMC scheduled statement dates (second day of each meeting). Source: Federal Reserve FOMC calendar,
https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm . UNVERIFIED: written from memory because
www.federalreserve.gov was not reachable from the session (DNS/allowlist). Unscheduled actions (e.g. 2020-03-03,
2020-03-15) and the cancelled scheduled March 2020 meeting are excluded. These are scheduled dates, so using
them is not look-ahead.

All signals are causal: bar indices and the pre-announcement price are fixed in the session before any
later bar is used. Positions are set only on FOMC statement days (and the day before for dayb).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from iharness import IData, evaluate, load

FOMC_DATES = [
    # 2016
    "2016-01-27", "2016-03-16", "2016-04-27", "2016-06-15", "2016-07-27", "2016-09-21", "2016-11-02", "2016-12-14",
    # 2017
    "2017-02-01", "2017-03-15", "2017-05-03", "2017-06-14", "2017-07-26", "2017-09-20", "2017-11-01", "2017-12-13",
    # 2018
    "2018-01-31", "2018-03-21", "2018-05-02", "2018-06-13", "2018-08-01", "2018-09-26", "2018-11-08", "2018-12-19",
    # 2019
    "2019-01-30", "2019-03-20", "2019-05-01", "2019-06-19", "2019-07-31", "2019-09-18", "2019-10-30", "2019-12-11",
    # 2020 (March 2020 excluded: unscheduled cuts and cancelled meeting)
    "2020-01-29", "2020-04-29", "2020-06-10", "2020-07-29", "2020-09-16", "2020-11-05", "2020-12-16",
    # 2021
    "2021-01-27", "2021-03-17", "2021-04-28", "2021-06-16", "2021-07-28", "2021-09-22", "2021-11-03", "2021-12-15",
    # 2022
    "2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15", "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14",
    # 2023
    "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14", "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
]
TRADE = "SPY"
BAR_PRE = 53     # bar 53 = 13:55-14:00; its close is the 14:00 price, the last one before the statement
BAR_LAST = 76    # bar 77 = 15:55 is forced flat by the harness, so positions stop at bar 76


def _events(D: IData):
    """Return (statement sessions, sessions before them) present in D, as pd.Timestamps."""
    sess = pd.DatetimeIndex(sorted(D.date.unique()))
    stmt, prev = [], []
    for s in FOMC_DATES:
        d = pd.Timestamp(s)
        if d in sess:
            stmt.append(d)
            i = sess.get_loc(d)
            if i > 0:
                prev.append(sess[i - 1])
    return stmt, prev


def _bars(D: IData, d):
    """Global bar positions of session d and their bar_of_day values, in time order."""
    ix = np.flatnonzero((D.date == d).values)
    return ix, D.bar_of_day.values[ix]


def _frame(D: IData, p: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({TRADE: p}, index=D.close.index)


def drift(D: IData, leg="both", dirn=1):
    """Pre-FOMC drift, intraday legs only. dayb: 14:00 to close the day before the statement.
    fomc_am: 09:35 to 14:00 on the statement day. Both legs use dirn (+1 long, -1 short)."""
    p = np.zeros(len(D.close.index))
    stmt, prev = _events(D)
    if leg in ("fomc_am", "both"):
        for d in stmt:
            ix, b = _bars(D, d)
            p[ix[b < BAR_PRE]] = dirn           # bars 0..52 earn close0 -> close53 (09:35 -> 14:00)
    if leg in ("dayb", "both"):
        for d in prev:
            ix, b = _bars(D, d)
            p[ix[(b >= BAR_PRE) & (b <= BAR_LAST)]] = dirn   # earns 14:00 -> 15:55 close
    return _frame(D, p)


def react(D: IData, mode="mom", end=59, thr_bps=0.0):
    """Post-statement reaction. ref = 14:00 price (close of bar 53); signal at close of bar `end`
    (59 = 14:30, 65 = 14:45). mom follows the sign of the move, rev fades it. Hold to 15:55 close."""
    p = np.zeros(len(D.close.index))
    cl = D.close[TRADE].values
    stmt, _ = _events(D)
    for d in stmt:
        ix, b = _bars(D, d)
        pre = np.flatnonzero(b == BAR_PRE)
        e = np.flatnonzero(b == end)
        if len(pre) == 0 or len(e) == 0:
            continue
        r = np.log(cl[ix[e[0]]] / cl[ix[pre[0]]])
        if abs(r) <= thr_bps / 1e4:
            continue
        s = np.sign(r) if mode == "mom" else -np.sign(r)
        p[ix[(b >= end) & (b <= BAR_LAST)]] = s
    return _frame(D, p)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "drift"
    if which == "drift":
        grid = [dict(leg=l, dirn=s) for l in ["dayb", "fomc_am", "both"] for s in [1, -1]]
        evaluate(drift, grid, name="drift_fomc", agent="events",
                 hypothesis="Pre-FOMC drift (Lucca-Moench) survives as intraday legs: 14:00->close the day before and "
                            "open->14:00 on the statement day, long SPY.")
    elif which == "react":
        grid = [dict(mode=m, end=e, thr_bps=t) for m in ["mom", "rev"] for e in [59, 65] for t in [0.0, 10.0]]
        evaluate(react, grid, name="react_fomc", agent="events",
                 hypothesis="The 14:00-14:30 move after the FOMC statement and press conference either continues (mom) "
                            "or reverts (rev) until the close.")
    elif which == "rev":
        grid = [dict(mode="rev", end=e, thr_bps=t) for e in [56, 57, 58, 59, 60, 61, 62, 63] for t in [0.0]]
        evaluate(react, grid, name="rev_fomc_nb", agent="events",
                 hypothesis="Reversal only: the 14:00 to ~14:30 post-statement move overshoots and fades by the close "
                            "(neighbourhood of end bar 59 = 14:30).")
    else:
        raise SystemExit("usage: python3 -m strat_events [drift|react]")
