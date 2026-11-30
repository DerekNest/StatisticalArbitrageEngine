"""etf_mr: short-horizon mean reversion on ETFs (not cointegration pairs).

Three candidate families, each a separate evaluate call:
  A. sector_reversal  - cross-sectional k-day reversal among sector ETFs, dollar neutral.
  B. rsi2_dip         - Connors-style RSI(2) dip buying, long only, trend filter close > SMA200.
  C. ibs_reversal     - internal bar strength (close-low)/(high-low) dip buying on index ETFs,
                        long only, trend filter close > SMA200.

All signals use only data up to and including the close of date t (weights indexed at t).
Run: python3 -m strategies.etf_mr   (only runs what is listed under __main__)
"""
import sys; sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from harness import evaluate, load
from universe import SECTOR_ETFS

INDEX_ETFS = ["SPY", "QQQ", "IWM", "DIA"]
UNIVERSES = {
    "spy": ["SPY"],
    "index3": ["SPY", "QQQ", "IWM"],
    "index4": ["SPY", "QQQ", "IWM", "DIA"],
    # broad + sector ETFs: same mechanism, more independent bets (diversification)
    "wide": ["SPY", "QQQ", "IWM", "DIA", "MDY", "EFA", "EEM", "VGK", "EWJ"] + SECTOR_ETFS,
}


def _blank(d):
    return pd.DataFrame(0.0, index=d.close.index, columns=d.close.columns)


# ---------------------------------------------------------------- A. cross-sectional reversal
def sector_reversal(d, lookback=5, hold=1, **p):
    """Long recent losers / short recent winners among sector ETFs.
    w_i = -(r_i - mean_r) / sum_j |r_j - mean_r|  -> dollar neutral, gross = 1.
    hold > 1 averages the last `hold` days of target weights (lower turnover)."""
    c = d.close[SECTOR_ETFS]
    r = c / c.shift(lookback) - 1
    z = r.sub(r.mean(axis=1), axis=0)
    den = z.abs().sum(axis=1).replace(0, np.nan)
    w = -z.div(den, axis=0)
    if hold > 1:
        w = w.rolling(hold, min_periods=1).mean()
    return _blank(d).assign(**{t: w[t] for t in SECTOR_ETFS}).fillna(0.0)


# ---------------------------------------------------------------- stateful long-only helper
def _stateful_long(entry: pd.DataFrame, exit_: pd.DataFrame) -> pd.DataFrame:
    """entry/exit are boolean frames (date x ticker). Enter when entry is True and flat;
    exit when exit_ is True. Position decided at close t, held t -> t+1."""
    E, X = entry.values, exit_.values
    pos = np.zeros_like(E, dtype=float)
    state = np.zeros(E.shape[1])
    for i in range(E.shape[0]):
        state = np.where(state == 0, E[i].astype(float), np.where(X[i], 0.0, 1.0))
        pos[i] = state
    return pd.DataFrame(pos, index=entry.index, columns=entry.columns)


def _weights_from_positions(d, pos: pd.DataFrame, universe: list) -> pd.DataFrame:
    w = _blank(d)
    pos = pos[universe].fillna(0.0)
    w[universe] = pos.div(len(universe))   # equal weight, unused capital is cash
    return w


# ---------------------------------------------------------------- B. RSI(2) dip buying
def rsi2_dip(d, rsi_entry=10, rsi_exit=65, universe="spy", **p):
    tick = UNIVERSES[universe]
    c = d.close[tick]
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=0.5, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
    rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    rsi = rsi.fillna(100.0)
    sma200 = c.rolling(200, min_periods=200).mean()
    trend = c > sma200
    entry = trend & (rsi < rsi_entry)
    exit_ = (rsi > rsi_exit) | ~trend.fillna(False)
    pos = _stateful_long(entry.fillna(False), exit_.fillna(True))
    return _weights_from_positions(d, pos, tick)


# ---------------------------------------------------------------- C. IBS dip buying
def ibs_reversal(d, ibs_entry=0.2, ibs_exit=0.8, universe="index3", **p):
    tick = UNIVERSES[universe]
    c, h, l = d.close[tick], d.high[tick], d.low[tick]
    rng = (h - l).replace(0, np.nan)
    ibs = ((c - l) / rng).fillna(0.5)
    sma200 = c.rolling(200, min_periods=200).mean()
    trend = c > sma200
    entry = trend & (ibs < ibs_entry)
    exit_ = (ibs > ibs_exit) | ~trend.fillna(False)
    pos = _stateful_long(entry.fillna(False), exit_.fillna(True))
    return _weights_from_positions(d, pos, tick)


def ibs_reversal_vt(d, ibs_entry=0.2, ibs_exit=0.8, universe="wide", target=0.10, **p):
    """ibs_reversal scaled to a fixed trailing-vol target (causal, max gross 3x via harness)."""
    from harness import vol_target
    w = ibs_reversal(d, ibs_entry=ibs_entry, ibs_exit=ibs_exit, universe=universe)
    return vol_target(w, d, target=target, lookback=63, mode="cc")


if __name__ == "__main__":
    pass  # evaluate calls are added one at a time below
