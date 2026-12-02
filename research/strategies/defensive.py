"""Defensive family (agent="defensive").

Candidates:
  rp        : inverse-vol risk parity over SPY/TLT/GLD/DBC, monthly rebalance,
              levered to a 10% vol target (vol_target, causal).
  lowvol    : equal-weight the k lowest-trailing-vol sector ETFs, monthly rebalance,
              10% vol target.
  credit    : daily binary rotation. Risk-on SPY when HYG/IEF ratio is above its
              own lookback-ago level (credit spreads tightening), else IEF.
              12% vol target.
  tsmom     : time-series momentum across defensive assets (SPY, EFA, TLT, IEF,
              GLD, DBC). Hold inverse-vol weights only in assets with positive
              trailing return; monthly rebalance; 10% vol target.

Causality: every weight at date t uses closes up to and including t (or t-1 for
monthly rebalances, which are triggered on the first trading day of each month).
"""
import sys; sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from harness import evaluate, vol_target
from universe import SECTOR_ETFS

RP_ASSETS = ["SPY", "TLT", "GLD", "DBC"]
TSM_ASSETS = ["SPY", "EFA", "TLT", "IEF", "GLD", "DBC"]


def _monthly(d, sig: pd.DataFrame) -> pd.DataFrame:
    """Hold weights set from data through t-1, refreshed on the first trading day
    of each month (trigger depends only on dates t and t-1)."""
    idx = d.close.index
    per = pd.Series(idx.to_period("M"), index=idx)
    new_month = (per != per.shift(1)).to_numpy()
    out = sig.shift(1).copy()
    out.loc[~new_month] = np.nan
    return out.ffill().fillna(0.0).reindex(index=idx, columns=d.close.columns).fillna(0.0)


def risk_parity(d, lookback: int = 126, target: float = 0.10, **_):
    r = d.close[RP_ASSETS].pct_change()
    vol = r.rolling(lookback, min_periods=lookback).std()
    inv = 1.0 / vol.replace(0, np.nan)
    sig = inv.div(inv.sum(axis=1), axis=0).fillna(0.0)
    w = _monthly(d, sig)
    return vol_target(w, d, target=target, lookback=63, mode="cc")


def lowvol_sectors(d, lookback: int = 126, k: int = 3, target: float = 0.10, **_):
    r = d.close[SECTOR_ETFS].pct_change()
    vol = r.rolling(lookback, min_periods=lookback).std()
    rank = vol.rank(axis=1, method="first")
    sel = (rank <= k).astype(float) / k
    sig = sel.reindex(columns=d.close.columns).fillna(0.0)
    w = _monthly(d, sig)
    return vol_target(w, d, target=target, lookback=63, mode="cc")


def lowvol_ls(d, lookback: int = 126, k: int = 3, target: float = 0.10, **_):
    """Betting-against-vol: long the k lowest-vol sectors, short the k highest-vol
    sectors, equal weight per leg (dollar neutral before vol targeting)."""
    r = d.close[SECTOR_ETFS].pct_change()
    vol = r.rolling(lookback, min_periods=lookback).std()
    rank = vol.rank(axis=1, method="first")
    n = vol.notna().sum(axis=1)
    longs = (rank <= k).astype(float) / k
    shorts = rank.gt(n - k, axis=0).astype(float) / k
    sig = (longs - shorts).reindex(columns=d.close.columns).fillna(0.0)
    w = _monthly(d, sig)
    return vol_target(w, d, target=target, lookback=63, mode="cc")


def credit_rotation(d, lookback: int = 126, target: float = 0.12, **_):
    ratio = d.close["HYG"] / d.close["IEF"]
    mom = ratio / ratio.shift(lookback) - 1
    on = (mom > 0).astype(float).fillna(0.0)
    w = pd.DataFrame(0.0, index=d.close.index, columns=d.close.columns)
    w["SPY"] = on
    w["IEF"] = 1.0 - on
    w.loc[mom.isna(), :] = 0.0
    return vol_target(w, d, target=target, lookback=63, mode="cc")


def tsmom_defensive(d, lookback: int = 252, target: float = 0.10, **_):
    px = d.close[TSM_ASSETS]
    past = px / px.shift(lookback) - 1
    on = (past > 0).astype(float)
    vol = px.pct_change().rolling(63, min_periods=20).std()
    inv = (on / vol.replace(0, np.nan)).fillna(0.0)
    tot = inv.sum(axis=1).replace(0, np.nan)
    sig = inv.div(tot, axis=0).fillna(0.0)
    w = _monthly(d, sig)
    return vol_target(w, d, target=target, lookback=63, mode="cc")


CANDIDATES = {
    "lowvol_ls": dict(fn=lowvol_ls, name="defensive_lowvol_ls_sectors",
                      grid=[{"lookback": lb, "k": k} for lb in (126, 252) for k in (2, 3)],
                      hyp="Betting against volatility: long low-vol sectors and short high-vol sectors "
                          "removes market beta while keeping the low-vol anomaly (leverage-constrained "
                          "investors overpay for high-beta/high-vol exposure)."),
    "rp": dict(fn=risk_parity, name="defensive_risk_parity", grid=[{"lookback": lb} for lb in (63, 126, 252)],
               hyp="Inverse-vol risk parity across SPY/TLT/GLD/DBC earns a diversified risk premium "
                   "with low equity beta; levering to a vol target keeps the return in range."),
    "lowvol": dict(fn=lowvol_sectors, name="defensive_lowvol_sectors",
                   grid=[{"lookback": lb, "k": k} for lb in (126, 252) for k in (2, 3, 4)],
                   hyp="Low-volatility sectors earn a higher risk-adjusted return than high-vol sectors "
                       "because of leverage constraints and lottery preference (low-vol anomaly)."),
    "credit": dict(fn=credit_rotation, name="defensive_credit_rotation",
                   grid=[{"lookback": lb} for lb in (63, 126, 252)],
                   hyp="Relative momentum of HYG vs IEF reflects credit-spread tightening, which leads "
                       "equity risk appetite; rotating to equity when credit improves avoids drawdowns."),
    "tsmom": dict(fn=tsmom_defensive, name="defensive_tsmom",
                  grid=[{"lookback": lb} for lb in (126, 252, 63)],
                  hyp="Time-series momentum in cross-asset defensives (Moskowitz-Ooi-Pedersen) gives "
                      "a crisis-hedging premium via gold/bonds and cash-like exits from falling assets."),
}


if __name__ == "__main__":
    key = sys.argv[1]
    c = CANDIDATES[key]
    evaluate(c["fn"], c["grid"], name=c["name"], family="defensive", agent="defensive",
             hypothesis=c["hyp"], mode="cc")
