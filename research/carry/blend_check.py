"""Descriptive check (not a trial): does a fixed 80/20 SPY + decay-harvest blend change risk-adjusted results?

The weight is stated here before running, not searched. Uses the three core leveraged pairs at borrow 3%.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from levetf_pair import HEADLINE_BORROW, PAIR_SETS, SPLITS, load_returns, simulate  # noqa: E402
from market_data import yahoo_cached  # noqa: E402
from stats_util import max_drawdown  # noqa: E402

TD = 252


def stats(r: pd.Series, rf: pd.Series) -> dict:
    ex = r - rf
    yrs = len(r) / TD
    return {"cagr": float((1 + r).prod() ** (1 / yrs) - 1), "sharpe": float(ex.mean() / ex.std() * math.sqrt(TD)),
            "maxdd": max_drawdown(r)}


if __name__ == "__main__":
    spy_px = yahoo_cached("SPY")["adjclose"]
    spy_px.index = spy_px.index.normalize()
    spy = spy_px[~spy_px.index.duplicated()].pct_change().dropna()
    sims = {}
    for name, tk in PAIR_SETS["core"].items():
        rets, rf = load_returns(tk)
        sims[name] = simulate(rets, rf, HEADLINE_BORROW)
    idx = sims["SPXL_SPXS"].index
    for s in sims.values():
        idx = idx.intersection(s.index)
    idx = idx.intersection(spy.index)
    decay = sum(s.loc[idx, "ret"] for s in sims.values()) / len(sims)
    rfs = sims["SPXL_SPXS"].loc[idx, "rf"]
    for label, key in (("dev", "dev"), ("holdout", "holdout")):
        a, b = SPLITS[key]
        sl = idx[(idx >= a) & (idx <= b)]
        book = {"SPY": spy.loc[sl], "decay_only": decay.loc[sl], "80SPY_20decay": 0.8 * spy.loc[sl] + 0.2 * decay.loc[sl],
                "60SPY_40decay": 0.6 * spy.loc[sl] + 0.4 * decay.loc[sl]}
        corr = float(spy.loc[sl].corr(decay.loc[sl]))
        print(f"-- {label} {sl[0].date()}..{sl[-1].date()}  corr(SPY, decay)={corr:.2f}")
        for k, v in book.items():
            s = stats(v, rfs.loc[sl])
            print(f"   {k:14s} CAGR {s['cagr']:+.3f}  Sharpe {s['sharpe']:.2f}  maxDD {s['maxdd']:.2f}")
