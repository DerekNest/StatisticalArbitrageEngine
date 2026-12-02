"""Frozen BTC/ETH trend sleeve on an SPY core: weights, a small net-of-cost backtest, metrics.

Rule (frozen before this study, research/holdout_crypto.py): BTC and ETH each get CAP/2 of equity when
the NYSE-date close is above its 21-sample simple moving average, otherwise cash. Signal refreshed every
5th NYSE date, counted from the first row of the index. Weights decided at close t earn the return
close t -> close t+1.

Time O(n) in the number of dates (rolling means and one pass of cumulative products); space O(n).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

TD = 252
SMA_N = 21
REBAL = 5
COINS = ("BTC", "ETH")


@dataclass(frozen=True)
class Costs:
    spy_bps: float = 2.0          # per side, harness default for large ETFs
    crypto_bps: float = 10.0      # per side, harness default for retail crypto
    margin_spread: float = 0.01   # extra annual rate on borrowed cash over T-bill (harness: +1%)


def trend_signal(px: pd.DataFrame, sma_n: int = SMA_N, rebal: int = REBAL, phase: int = 0) -> pd.DataFrame:
    """1.0 where close > SMA, refreshed every `rebal` rows starting at row `phase`; held in between."""
    sma = px.rolling(sma_n, min_periods=sma_n).mean()
    raw = (px > sma).fillna(False).astype(float)
    # sample on the refresh rows only, then forward-fill: weights at t use data up to and including t
    pos = np.arange(len(raw))
    keep = (pos - phase) % rebal == 0
    out = raw.where(pd.Series(keep, index=raw.index), axis=0).ffill().fillna(0.0)
    return out


def weights(df: pd.DataFrame, core: float, cap: float, phase: int = 0, lag: int = 0) -> pd.DataFrame:
    """Target weights. `lag` delays the sleeve signal by that many rows (execution-lag stress test)."""
    w = pd.DataFrame(0.0, index=df.index, columns=["SPY", *COINS])
    w["SPY"] = core
    sig = trend_signal(df[list(COINS)], phase=phase)
    if lag:
        sig = sig.shift(lag).fillna(0.0)
    for c in COINS:
        w[c] = sig[c] * cap / len(COINS)
    return w


def backtest(df: pd.DataFrame, w: pd.DataFrame, costs: Costs = Costs(), crypto_scale: float = 1.0) -> pd.Series:
    """Net daily returns indexed by the date they are realised.

    `crypto_scale` multiplies the crypto asset returns (used for decay stress tests only).
    """
    px = df[["SPY", *COINS]]
    r = px.shift(-1) / px - 1.0
    r[list(COINS)] = r[list(COINS)] * crypto_scale
    ok = r.notna()
    w = w.where(ok, 0.0)
    pnl = (w * r.fillna(0.0)).sum(axis=1)
    bps = pd.Series({"SPY": costs.spy_bps, "BTC": costs.crypto_bps, "ETH": costs.crypto_bps}) / 1e4
    turnover = w.diff().abs().fillna(w.abs())
    cost = (turnover * bps).sum(axis=1)
    cash = 1.0 - w.sum(axis=1)
    rf = df["rf"]
    cash_ret = np.where(cash >= 0, cash * rf, cash * (rf + costs.margin_spread / TD))
    net = pnl - cost + cash_ret
    return pd.Series(net, index=w.index).shift(1).dropna()


def metrics(r: pd.Series, rf: pd.Series, spy: pd.Series | None = None) -> dict[str, float]:
    r = r.dropna()
    ex = r - rf.reindex(r.index).fillna(0.0)
    eq = (1 + r).cumprod()
    yrs = len(r) / TD
    out = {
        "cagr": float(eq.iloc[-1] ** (1 / yrs) - 1),
        "vol": float(r.std() * math.sqrt(TD)),
        "sharpe": float(ex.mean() / ex.std() * math.sqrt(TD)),
        "maxdd": float((eq / eq.cummax() - 1).min()),
    }
    out["calmar"] = out["cagr"] / abs(out["maxdd"]) if out["maxdd"] else float("nan")
    if spy is not None:
        s = spy.reindex(r.index).fillna(0.0)
        beta = float(np.cov(r, s)[0, 1] / s.var())
        out["beta"] = beta
        out["corr_spy"] = float(np.corrcoef(r, s)[0, 1])
        out["alpha_ann"] = float((r - rf.reindex(r.index).fillna(0) - beta * (s - rf.reindex(r.index).fillna(0))).mean() * TD)
    return out
