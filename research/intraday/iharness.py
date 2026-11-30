"""Intraday research harness (5-minute SIP bars from Alpaca, regular session).

SEARCH data = 2016-01-04 .. 2023-12-29. Holdout (2024+) is NOT on disk.

Strategy contract:
    def my_strategy(D: IData, **params) -> pd.DataFrame
returns target positions (index = bar timestamps D.close.index, columns = symbols),
decided at the CLOSE of each bar using data up to and including that bar.
Position at bar i is held from close[i] to close[i+1]. The harness forces every
position flat at the last bar of each session (no overnight risk) and caps gross at 4x
(intraday buying power). Costs: per-side slippage+spread on |change in position|.
Walk-forward: test years 2018..2023; for each, the param set with best Sharpe on all prior
data (from 2016) is chosen. Every grid point is a trial logged to ../ledger.jsonl (family 'intraday_*').
"""
from __future__ import annotations
import json, math, os, sys, time
from dataclasses import dataclass
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from harness import metrics, yearly, deflated_sharpe, load as load_daily  # noqa: E402

LEDGER = ROOT.parent / "ledger.jsonl"
SYMBOLS = ["SPY", "QQQ", "IWM", "DIA", "TLT", "GLD", "XLF", "XLE", "XLK", "XLU", "EEM", "HYG"]
TEST_YEARS = list(range(2018, 2024))
MAX_GROSS = 4.0
COST_BPS = {s: (1.0 if s in ("SPY", "QQQ", "IWM", "DIA") else 2.0) for s in SYMBOLS}


@dataclass
class IData:
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    vwap: pd.DataFrame
    date: pd.Series        # session date of each bar (index = bars)
    bar_of_day: pd.Series  # 0 = 09:30 bar ... 77 = 15:55 bar
    last_bar: pd.Series    # True on each session's final bar

    def truncate(self, end) -> "IData":
        f = lambda x: x.loc[:end]
        return IData(*(f(getattr(self, k)) for k in
                       ["open", "high", "low", "close", "volume", "vwap", "date", "bar_of_day", "last_bar"]))


_C = {}


def load(tag: str = "search") -> IData:
    if tag in _C:
        return _C[tag]
    fr = {s: pd.read_parquet(ROOT / "data" / f"{tag}_{s}.parquet") for s in SYMBOLS
          if (ROOT / "data" / f"{tag}_{s}.parquet").exists()}
    idx = sorted(set().union(*[f.index for f in fr.values()]))
    idx = pd.DatetimeIndex(idx)
    if tag == "search":
        assert idx.max() < pd.Timestamp("2024-01-01", tz="America/New_York")
    date = pd.Series(idx.tz_localize(None).normalize(), index=idx)
    def panel(col):
        p = pd.DataFrame({s: f[col] for s, f in fr.items()}).reindex(idx)
        return p.groupby(date.values).ffill()   # fill gaps within a session only
    c = panel("close")
    vol = pd.DataFrame({s: f["volume"] for s, f in fr.items()}).reindex(idx).fillna(0)
    bod = pd.Series(((idx.hour * 60 + idx.minute) - 570) // 5, index=idx)
    last = date.ne(date.shift(-1))
    D = IData(panel("open"), panel("high"), panel("low"), c, vol, panel("vwap"), date, bod, last)
    _C[tag] = D
    return D


def backtest_daily(D: IData, pos: pd.DataFrame) -> pd.Series:
    """Net daily returns (index = session date)."""
    pos = pos.reindex(index=D.close.index, columns=D.close.columns).fillna(0.0)
    pos = pos.where(~D.last_bar, 0.0, axis=0) if False else pos.mul((~D.last_bar).astype(float), axis=0)
    gross = pos.abs().sum(axis=1)
    pos = pos.mul((MAX_GROSS / gross).clip(upper=1.0).fillna(1.0), axis=0)
    r = (D.close.shift(-1) / D.close - 1).fillna(0.0)
    # never earn the overnight move: return from last bar to next day's first bar is excluded
    r = r.mul((~D.last_bar).astype(float), axis=0)
    pnl = (pos * r).sum(axis=1)
    cost_vec = pd.Series({s: COST_BPS[s] / 1e4 for s in pos.columns})
    prev = pos.shift(1).fillna(0.0).mul((~D.last_bar.shift(1, fill_value=True)).astype(float), axis=0)
    cost = ((pos - prev).abs() * cost_vec).sum(axis=1)
    net = pnl - cost
    daily = (1 + net).groupby(D.date.values).prod() - 1
    daily.index = pd.DatetimeIndex(daily.index)
    return daily


def check_lookahead(fn, D: IData, params: dict) -> None:
    full = fn(D, **params).reindex(columns=D.close.columns).fillna(0.0)
    for cut in ["2017-06-15 13:00", "2020-03-16 11:00", "2022-09-30 15:00"]:
        cut = pd.Timestamp(cut, tz="America/New_York")
        part = fn(D.truncate(cut), **params).reindex(columns=D.close.columns).fillna(0.0)
        common = part.index[part.index <= cut]
        diff = (full.loc[common] - part.loc[common]).abs().max().max()
        if diff > 1e-8:
            b = (full.loc[common] - part.loc[common]).abs().max(axis=1)
            raise AssertionError(f"LOOK-AHEAD before {cut}: max diff {diff:.3g}, first bad bar {b[b > 1e-8].index[0]}")


def evaluate(fn, grid, *, name, agent, hypothesis, note=""):
    D = load()
    dd = load_daily()
    t0 = time.time()
    check_lookahead(fn, D, grid[0])
    R = pd.DataFrame({i: backtest_daily(D, fn(D, **p)) for i, p in enumerate(grid)}).fillna(0.0)
    rf = dd.rf.reindex(R.index).fillna(0.0)
    parts, chosen = [], {}
    for y in TEST_YEARS:
        tr = R.loc[: f"{y - 1}-12-31"].sub(rf.loc[: f"{y - 1}-12-31"], axis=0)
        best = int((tr.mean() / tr.std().replace(0, np.nan)).fillna(-9).idxmax())
        chosen[y] = best
        parts.append(R.loc[f"{y}-01-01": f"{y}-12-31", best])
    oos = pd.concat(parts)
    # strategy is flat overnight, so idle cash would earn rf: add it so Sharpe uses excess correctly
    oos_tot = oos + rf.reindex(oos.index).fillna(0.0)
    m = metrics(oos_tot, dd)
    grid_sh = [metrics(R[c].loc["2018":] + rf.loc["2018":], dd)["sharpe"] for c in R.columns]
    res = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "agent": agent, "family": "intraday_" + agent,
           "name": name, "hypothesis": hypothesis, "note": note, "mode": "intraday5m",
           "n_trials": len(grid), "oos": {k: round(v, 4) for k, v in m.items()},
           "oos_yearly": yearly(oos_tot), "folds_positive": int(sum(v > 0 for v in yearly(oos_tot).values())),
           "chosen_params": {y: grid[i] for y, i in chosen.items()},
           "grid_sharpes_2010_2023": [round(s, 3) for s in grid_sh], "secs": round(time.time() - t0, 1)}
    with open(LEDGER, "a") as f:
        f.write(json.dumps(res, default=str) + "\n")
    os.makedirs(ROOT / "oos", exist_ok=True)
    oos_tot.to_frame("r").to_parquet(ROOT / "oos" / f"{agent}__{name}.parquet")
    print(json.dumps({k: res[k] for k in ["name", "n_trials", "oos", "oos_yearly", "folds_positive"]}, indent=1))
    return res
