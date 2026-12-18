"""F1 Treasury auction cycle: short duration before coupon auctions, long after (Lou, Yan & Zhang 2013).

Positions for day d are fixed at the close of d-1 from the published auction calendar, so nothing here uses
information that was not public in advance. Complexity: O(A * w + D) for A auctions, window w, D days.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from rv2_common import ROOT, book_stats, cut, log_trial, sleeve_stats, tbill_daily, yahoo

DURATION = {2: 1.9, 3: 2.8, 5: 4.6, 7: 6.3, 10: 8.5, 20: 14.0, 30: 19.0}
COST_PER_SIDE = 0.0002
BORROW = 0.005
LEVER_SPREAD = 0.01


def load_auctions() -> pd.DataFrame:
    """Parse the compact calendar: yymmdd + 2-digit original term + reopening flag."""
    toks = (ROOT / "data" / "auctions_compact.txt").read_text().split()
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["20" + t[:6] for t in toks]),
            "term": [int(t[6:8]) for t in toks],
            "reopen": [t[8] == "Y" for t in toks],
        }
    )
    return df


def window_signal(
    days: pd.DatetimeIndex, dates: pd.Series, pre: range, post: range, weights: pd.Series | None = None
) -> pd.Series:
    """+w on post-window days, -w on pre-window days, summed over auctions. Offsets are in trading days."""
    sig = np.zeros(len(days))
    pos = days.searchsorted(dates.values)
    w = np.ones(len(dates)) if weights is None else weights.to_numpy(float)
    for p, wi, d in zip(pos, w, dates.values, strict=True):
        if p >= len(days) or days[p] != d:
            continue  # auction on a non-trading day for this ETF calendar (never happens in practice)
        for k in pre:
            if 0 <= p + k < len(days):
                sig[p + k] -= wi
        for k in post:
            if 0 <= p + k < len(days):
                sig[p + k] += wi
    return pd.Series(sig, index=days)


def sleeve_returns(pos: pd.Series, etf_ret: pd.Series, cash: pd.Series) -> pd.Series:
    """Excess return of holding `pos` x ETF against T-bills, net of trading, borrow and leverage costs."""
    pos = pos.reindex(etf_ret.index).fillna(0.0)
    turn = pos.diff().abs().fillna(pos.abs())
    gross = pos * (etf_ret - cash)
    carry = np.where(pos < 0, -BORROW / 252 * pos.abs(), -LEVER_SPREAD / 252 * pos.clip(lower=0))
    return (gross - COST_PER_SIDE * turn + carry).rename("sleeve")


def main() -> None:
    auc = load_auctions()
    ief, tlt, spy = (yahoo(s)["adjclose"].pct_change() for s in ("IEF", "TLT", "SPY"))
    cash = tbill_daily()
    start = pd.Timestamp("2004-01-01")
    days = ief.index[ief.index >= pd.Timestamp("2003-01-01")]  # already holdout-cut by yahoo()

    a10 = auc[auc.term == 10].date
    a30 = auc[auc.term == 30].date
    std_pre, std_post = range(-5, 0), range(1, 6)
    specs: dict[str, tuple[pd.Series, pd.Series]] = {
        "T1": (window_signal(days, a10, std_pre, std_post).clip(-1, 1), ief),
        "T2": (window_signal(days, a10, range(-2, 1), range(1, 4)).clip(-1, 1), ief),
        "T3": (window_signal(days, a30, std_pre, std_post).clip(-1, 1), tlt),
    }
    w = auc.term.map(DURATION)
    raw4 = window_signal(days, auc.date, std_pre, std_post, w)
    scale = raw4.abs().rolling(252, min_periods=60).max().shift(1)
    specs["T4"] = ((raw4 / scale).clip(-1, 1).fillna(0.0), ief)

    results = {}
    for tid, (pos, etf) in specs.items():
        r = etf.reindex(days).fillna(0.0)
        c = cash.reindex(days).ffill().fillna(0.0)
        s = sleeve_returns(pos, r, c)
        s = cut(s[s.index >= start])
        sp = spy.reindex(s.index).fillna(0.0)
        book = sp + s
        bs = book_stats(book, sp, c.reindex(s.index), n_family=4)
        ss = sleeve_stats(s, sp - c.reindex(s.index))
        ss["frac_days_active"] = float((pos.reindex(s.index) != 0).mean())
        gross = pos.reindex(s.index) * (r.reindex(s.index) - c.reindex(s.index))
        ss["gross_sharpe"] = float(gross.mean() / gross.std() * np.sqrt(252))
        pre_mask, post_mask = pos.reindex(s.index) < 0, pos.reindex(s.index) > 0
        exr = (r - c).reindex(s.index)
        ss["mean_bp_pre_days"] = float(exr[pre_mask].mean() * 1e4)
        ss["mean_bp_post_days"] = float(exr[post_mask].mean() * 1e4)
        ss["mean_bp_other_days"] = float(exr[~pre_mask & ~post_mask].mean() * 1e4)
        results[tid] = {"book": bs, "sleeve": ss}
        log_trial(
            {
                "family": "F1",
                "trial": tid,
                "book": bs,
                "sleeve": {k: v for k, v in ss.items() if k != "by_year"},
            }
        )
        print(
            tid,
            json.dumps(
                {
                    "book_sharpe": round(bs["sharpe"], 3),
                    "spy": round(bs["spy_sharpe"], 3),
                    "alpha_t": round(bs["alpha_t"], 2),
                    "sleeve_sh": round(ss["sharpe"], 3),
                    "gross_sh": round(ss["gross_sharpe"], 3),
                    "pre_bp": round(ss["mean_bp_pre_days"], 2),
                    "post_bp": round(ss["mean_bp_post_days"], 2),
                    "other_bp": round(ss["mean_bp_other_days"], 2),
                    "yrs": ss["years_pos"],
                    "finalist": bs["finalist"],
                }
            ),
        )
    tag = "holdout" if "--holdout" in sys.argv else "dev"
    (ROOT / f"results_f1_{tag}.json").write_text(json.dumps(results, indent=1, default=float))


if __name__ == "__main__":
    main()
