"""Multi-asset time-series momentum (trend) on ETFs. Family: trend.

Hypothesis: investors underreact to news and herd, so an asset's own past
return sign predicts its next-month return across asset classes (Moskowitz,
Ooi & Pedersen 2012). Implemented as a monthly-rebalanced sign of the trailing
N-day return per ETF, sized equal-weight or inverse-vol, long/short or long-only.
Only ETFs are traded (no single stocks, no VIX ETPs).
"""
import sys; sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from harness import evaluate, load, vol_target, TRADING_DAYS
from universe import ETFS, VOL_ETP, SECTOR_ETFS, BROAD, COUNTRY, BONDS, COMMOD, REIT

REBAL = 21       # trading days between signal refreshes (monthly)
VOL_LB = 63      # trailing vol window for inverse-vol sizing


def _universe(d):
    return [t for t in ETFS if t not in VOL_ETP and t in d.close.columns]


CLASS = {**{t: "equity" for t in SECTOR_ETFS + BROAD + COUNTRY},
         **{t: "bond" for t in BONDS}, **{t: "commod" for t in COMMOD},
         **{t: "reit" for t in REIT}}


def trend(d, lookback=252, weighting="ew", short=True, balance="asset", signal="mom", vt=0.0, **_):
    tick = _universe(d)
    c = d.close[tick]
    ret = c.pct_change()
    # signal uses only data up to and including close t
    if signal == "sma":
        # Faber-style trend filter: in if close is above its N-day average (long-only)
        sma = c.rolling(lookback, min_periods=lookback).mean()
        sig = (c > sma).astype(float).where(sma.notna(), 0.0)
    elif signal == "ens":
        # multi-horizon ensemble: average sign of 63/126/252-day returns, in [-1, 1].
        # Averages out the lookback choice that made single-horizon results swing.
        sigs = []
        for n in (63, 126, 252):
            m = c / c.shift(n) - 1
            sigs.append(np.sign(m).where(m.notna(), 0.0))
        sig = sum(sigs) / 3.0
        if not short:
            sig = sig.clip(lower=0.0)
    else:
        mom = c / c.shift(lookback) - 1
        sig = np.sign(mom).where(mom.notna(), 0.0)
        if not short:
            sig = sig.clip(lower=0.0)
    if weighting == "ivol":
        vol = ret.rolling(VOL_LB, min_periods=20).std() * np.sqrt(TRADING_DAYS)
        size = (1.0 / vol).where(vol > 0)
    else:
        size = pd.DataFrame(1.0, index=c.index, columns=tick).where(c.notna())
    size = size.fillna(0.0)
    raw = sig * size
    # normalise so gross exposure is 1 across the active names
    active = (sig != 0) & (size > 0)
    denom = (size * active).sum(axis=1).replace(0, np.nan)
    if balance == "class":
        # equal risk budget per asset class: each class gets 1/ncls of gross,
        # split within the class by its own (inverse-vol) sizes
        cls = pd.Series({t: CLASS[t] for t in tick})
        ncls = cls.nunique()
        cw = (size * c.notna()).T.groupby(cls).transform("sum").T.replace(0, np.nan)
        w = (sig * size).div(cw, axis=0).fillna(0.0) / ncls
    else:
        w = raw.div(denom, axis=0).fillna(0.0)
    # monthly refresh: take the decision every REBAL rows, hold in between (causal)
    w = w.iloc[::REBAL].reindex(c.index).ffill().fillna(0.0)
    w = w.iloc[lookback if signal != "ens" else 252:]  # wait for the longest lookback
    out = pd.DataFrame(0.0, index=d.close.index, columns=d.close.columns)
    out.loc[w.index, tick] = w.values
    if vt:
        out = vol_target(out, d, target=vt, lookback=63, mode="cc")
    return out


if __name__ == "__main__":
    d = load()
    grid = [{"signal": "ens", "weighting": "ivol", "balance": bal, "short": sh, "vt": v}
            for bal in ("asset", "class") for sh in (True, False) for v in (0.0, 0.10, 0.15)]
    evaluate(trend, grid, name="tsmom_ens_voltarget", family="trend", agent="trend",
             hypothesis="Averaging the sign of 3/6/12-month ETF returns (multi-horizon "
                        "time-series momentum) removes the lookback-choice noise seen in "
                        "single-horizon tests; a portfolio vol target then sets risk level "
                        "without changing the signal. Monthly rebalance, cc holding.",
             mode="cc")
