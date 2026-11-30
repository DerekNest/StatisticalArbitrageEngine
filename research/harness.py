"""Shared research harness. EVERY strategy test must go through `evaluate`.

Rules enforced here:
  * Only SEARCH data (< 2024-01-01) is loaded. The holdout is not on disk.
  * Strategies are checked for look-ahead by truncation (weights at date t
    must not change when data after t is removed).
  * Costs: slippage per side, short borrow fee, cash at T-bill rate,
    margin borrowing at T-bill + 1%.
  * Walk-forward: for each test year 2010..2023 the parameter set with the
    best Sharpe on ALL PRIOR data (from 2006) is chosen, then applied to the
    test year. Only those stitched test-year returns are reported as OOS.
  * Every grid point counts as a trial and is appended to ledger.jsonl.

Strategy contract
-----------------
    def my_strategy(data: Data, **params) -> pd.DataFrame
returns target weights (index = trading dates, columns = tickers) decided
using information available at the CLOSE of each date (or, for mode
"oc", at the OPEN of the next day — see below). Weight 1.0 = 100% of equity
long. Negative = short. Sum of |w| is gross leverage (capped at MAX_GROSS).

Holding modes (`mode` argument of evaluate):
  "cc": weights at close t are held from close t to close t+1 (default).
  "co": weights at close t held overnight, close t -> open t+1, then flat.
  "oc": weights indexed at date t are held open t+1 -> close t+1 (intraday).
        They may use data up to close t only (NOT the t+1 open). For signals
        that need the t+1 open (gap strategies), use mode "oc_gap": weights
        indexed t+1 may use open[t+1] but nothing later on day t+1.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from universe import ETFS, STOCKS, VOL_ETP, COUNTRY, COMMOD
CRYPTO = ["BTC", "ETH", "LTC", "XRP", "BCH", "ADA", "DOGE", "XLM", "LINK", "BNB"]

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
LEDGER = ROOT / "ledger.jsonl"
HOLDOUT_START = pd.Timestamp("2024-01-01")
WF_START = pd.Timestamp("2006-01-01")   # first date counted in training stats
TEST_YEARS = list(range(2010, 2024))
MAX_GROSS = 3.0
TRADING_DAYS = 252


def slippage_bps(t: str) -> float:
    if t in CRYPTO:
        return 10.0  # spread + fees on a retail crypto venue (Alpaca charges ~15-25 bps taker)
    if t in VOL_ETP:
        return 10.0
    if t in COUNTRY or t in COMMOD:
        return 4.0
    if t in ETFS:
        return 2.0
    return 5.0  # single stocks


def borrow_rate(t: str) -> float:
    if t in CRYPTO:
        return 0.10
    if t in VOL_ETP:
        return 0.05
    return 0.005 if t in ETFS else 0.01


@dataclass
class Data:
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    vix: pd.Series
    vix3m: pd.Series
    rf: pd.Series        # daily risk-free return (from ^IRX)

    @property
    def tickers(self):
        return list(self.close.columns)

    def truncate(self, end) -> "Data":
        f = lambda x: x.loc[:end]
        return Data(*(f(getattr(self, k)) for k in
                      ["open", "high", "low", "close", "volume", "vix", "vix3m", "rf"]))


_CACHE: Data | None = None


def load(tag: str = "search") -> Data:
    global _CACHE
    if tag == "search" and _CACHE is not None:
        return _CACHE
    fr = {f: pd.read_parquet(DATA / f"{tag}_{f}.parquet") for f in
          ["open", "high", "low", "close", "volume"]}
    idx = fr["close"].index
    if tag == "search":
        assert idx.max() < HOLDOUT_START, "holdout leaked into search data"
    tradable = [t for t in ETFS + STOCKS if t in fr["close"].columns
                and fr["close"][t].notna().sum() > 0]
    irx = fr["close"]["^IRX"].ffill() / 100.0
    rf = (irx / TRADING_DAYS).reindex(idx).fillna(0.0)
    d = Data(*(fr[f][tradable] for f in ["open", "high", "low", "close", "volume"]),
             vix=fr["close"]["^VIX"], vix3m=fr["close"]["^VIX3M"], rf=rf)
    if tag == "search":
        _CACHE = d
    return d


def load_crypto(tag: str = "search") -> Data:
    """ETF/stock data plus crypto (Yahoo daily, sampled on NYSE trading dates).
    Crypto holdout (2024+) is untouched: only crypto_search_* exists during the search."""
    base = load(tag)
    fr = {f: pd.read_parquet(DATA / f"crypto_{tag}_{f}.parquet").reindex(base.close.index)
          for f in ["open", "high", "low", "close", "volume"]}
    if tag == "search":
        assert fr["close"].index.max() < HOLDOUT_START
    j = lambda a, f: pd.concat([getattr(base, a), fr[f]], axis=1)
    return Data(j("open", "open"), j("high", "high"), j("low", "low"), j("close", "close"),
                j("volume", "volume"), base.vix, base.vix3m, base.rf)


# ---------------------------------------------------------------- backtest
def _period_returns(d: Data, mode: str) -> pd.DataFrame:
    c, o = d.close, d.open
    if mode == "cc":
        return c.shift(-1) / c - 1           # indexed at decision date t
    if mode == "co":
        return o.shift(-1) / c - 1
    if mode == "oc":
        return (c / o - 1).shift(-1)
    if mode == "oc_gap":
        return c / o - 1                     # weights indexed at t+1 itself
    raise ValueError(mode)


def backtest(d: Data, w: pd.DataFrame, mode: str = "cc") -> pd.Series:
    """Net daily returns, indexed by the date the return is realised."""
    w = w.reindex(index=d.close.index, columns=d.close.columns).fillna(0.0)
    gross = w.abs().sum(axis=1)
    scale = (MAX_GROSS / gross).clip(upper=1.0).fillna(1.0)
    w = w.mul(scale, axis=0)
    r = _period_returns(d, mode)
    tradable = r.notna() & d.close.notna()
    w = w.where(tradable, 0.0)
    pnl = (w * r.fillna(0.0)).sum(axis=1)
    slip = pd.Series({t: slippage_bps(t) / 1e4 for t in w.columns})
    if mode == "cc":
        turnover = w.diff().abs().fillna(w.abs())
    else:  # opened and closed every period
        turnover = 2 * w.abs()
    cost = (turnover * slip).sum(axis=1)
    borrow = pd.Series({t: borrow_rate(t) / TRADING_DAYS for t in w.columns})
    short_cost = (w.clip(upper=0).abs() * borrow).sum(axis=1)
    long_exp = w.clip(lower=0).sum(axis=1)
    cash = 1.0 - long_exp
    rf = d.rf.reindex(w.index).fillna(0.0)
    if mode in ("oc", "oc_gap"):
        cash_ret = rf  # intraday positions: cash earns rf overnight, no margin charged
    else:
        cash_ret = np.where(cash >= 0, cash * rf, cash * (rf + 0.01 / TRADING_DAYS))
    net = pnl - cost - short_cost + cash_ret
    if mode == "oc_gap":
        out = pd.Series(net, index=w.index)
    else:
        out = pd.Series(net, index=w.index).shift(1)   # realised next day
    return out.dropna()


# ---------------------------------------------------------------- metrics
def metrics(r: pd.Series, d: Data | None = None) -> dict:
    r = r.dropna()
    if len(r) < 20 or r.std() == 0:
        return {"sharpe": 0.0, "cagr": 0.0, "vol": 0.0, "maxdd": 0.0, "n": len(r)}
    rf = d.rf.reindex(r.index).fillna(0) if d is not None else 0.0
    ex = r - rf
    eq = (1 + r).cumprod()
    yrs = len(r) / TRADING_DAYS
    out = {
        "sharpe": float(ex.mean() / ex.std() * math.sqrt(TRADING_DAYS)),
        "cagr": float(eq.iloc[-1] ** (1 / yrs) - 1),
        "vol": float(r.std() * math.sqrt(TRADING_DAYS)),
        "maxdd": float((eq / eq.cummax() - 1).min()),
        "skew": float(stats.skew(ex)),
        "kurt": float(stats.kurtosis(ex, fisher=False)),
        "n": len(r),
    }
    if d is not None and "SPY" in d.close:
        spy = d.close["SPY"].pct_change().reindex(r.index).fillna(0)
        out["corr_spy"] = float(np.corrcoef(r, spy)[0, 1])
        beta = np.cov(r, spy)[0, 1] / spy.var()
        out["beta_spy"] = float(beta)
        out["alpha_ann"] = float((r - rf - beta * (spy - rf)).mean() * TRADING_DAYS)
    return out


def yearly(r: pd.Series) -> dict:
    return {int(y): round(float((1 + g).prod() - 1), 4) for y, g in r.groupby(r.index.year)}


# ---------------------------------------------------------------- look-ahead
def check_lookahead(fn, d: Data, params: dict, mode: str) -> None:
    full = fn(d, **params).reindex(columns=d.close.columns).fillna(0.0)
    cuts = [pd.Timestamp("2012-06-29"), pd.Timestamp("2016-03-31"), pd.Timestamp("2021-09-30")]
    for cut in cuts:
        part = fn(d.truncate(cut), **params).reindex(columns=d.close.columns).fillna(0.0)
        # for oc_gap the last row may use that day's open, which truncation keeps — fine.
        common = part.index[part.index <= cut]
        common = common[common >= WF_START]
        a, b = full.loc[common], part.loc[common]
        diff = (a - b).abs().max().max()
        if diff > 1e-8:
            bad = (a - b).abs().max(axis=1)
            raise AssertionError(
                f"LOOK-AHEAD: weights before {cut.date()} change when later data is removed "
                f"(max diff {diff:.3g}, first bad date {bad[bad > 1e-8].index[0].date()})")


# ---------------------------------------------------------------- walk-forward
def evaluate(fn, grid: list[dict], *, name: str, family: str, agent: str,
             hypothesis: str, mode: str = "cc", note: str = "", crypto: bool = False) -> dict:
    """Walk-forward evaluate a strategy over a parameter grid. Logs to ledger.
    crypto=True adds the crypto columns (load_crypto)."""
    d = load_crypto() if crypto else load()
    t0 = time.time()
    check_lookahead(fn, d, grid[0], mode)
    rets = {}
    for i, p in enumerate(grid):
        w = fn(d, **p)
        rets[i] = backtest(d, w, mode).loc[WF_START:]
    R = pd.DataFrame(rets).fillna(0.0)
    oos_parts, chosen = [], {}
    for y in TEST_YEARS:
        train = R.loc[: f"{y - 1}-12-31"]
        ex = train.sub(d.rf.reindex(train.index).fillna(0), axis=0)
        sh = ex.mean() / ex.std().replace(0, np.nan)
        best = int(sh.fillna(-9).idxmax())
        chosen[y] = best
        oos_parts.append(R.loc[f"{y}-01-01": f"{y}-12-31", best])
    oos = pd.concat(oos_parts)
    m = metrics(oos, d)
    # full-period per-param sharpes (for multiple-testing variance; NOT selection)
    allsh = [metrics(R[c].loc["2010":], d)["sharpe"] for c in R.columns]
    res = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "agent": agent, "family": family,
        "name": name, "hypothesis": hypothesis, "note": note, "mode": mode,
        "n_trials": len(grid), "oos": {k: round(v, 4) for k, v in m.items()},
        "oos_yearly": yearly(oos),
        "folds_positive": int(sum(v > 0 for v in yearly(oos).values())),
        "chosen_params": {y: grid[i] for y, i in chosen.items()},
        "grid_sharpes_2010_2023": [round(s, 3) for s in allsh],
        "secs": round(time.time() - t0, 1),
    }
    with open(LEDGER, "a") as f:
        f.write(json.dumps(res, default=str) + "\n")
    # save OOS return series for later portfolio / DSR work
    os.makedirs(ROOT / "oos", exist_ok=True)
    oos.to_frame("r").to_parquet(ROOT / "oos" / f"{agent}__{name}.parquet")
    print(json.dumps({k: res[k] for k in
                      ["name", "n_trials", "oos", "oos_yearly", "folds_positive"]}, indent=1))
    return res


# ---------------------------------------------------------------- helpers
def vol_target(w: pd.DataFrame, d: Data, target: float = 0.10, lookback: int = 63,
               mode: str = "cc", max_lev: float = MAX_GROSS) -> pd.DataFrame:
    """Scale weights so trailing realised strategy vol ~= target. Causal."""
    raw = backtest(d, w, mode)  # realised at t+1 for decision t
    # vol known at close t uses returns realised up to t
    vol = raw.rolling(lookback, min_periods=20).std() * math.sqrt(TRADING_DAYS)
    lev = (target / vol).clip(upper=max_lev).reindex(w.index).ffill().fillna(0.0)
    return w.mul(lev, axis=0)


def deflated_sharpe(sr_ann: float, n_obs: int, n_trials: int, sr_var_ann: float,
                    skew: float = 0.0, kurt: float = 3.0) -> float:
    """Bailey & Lopez de Prado deflated Sharpe ratio (probability SR>0 after
    correcting for the best of n_trials). Inputs annualised; converted to daily."""
    g = 0.5772156649
    sr = sr_ann / math.sqrt(TRADING_DAYS)
    var = sr_var_ann / TRADING_DAYS
    n = max(n_trials, 2)
    sr0 = math.sqrt(var) * ((1 - g) * stats.norm.ppf(1 - 1 / n) + g * stats.norm.ppf(1 - 1 / (n * math.e)))
    den = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr * sr, 1e-12))
    return float(stats.norm.cdf((sr - sr0) * math.sqrt(n_obs - 1) / den))
