"""xsmom: cross-sectional and dual momentum rotation over ETFs, monthly rebalance.

Hypothesis: investors under-react to slow-moving information about relative
asset performance and herd into recent winners (Jegadeesh & Titman 1993;
Moskowitz & Grinblatt 1999 for industries; Asness/Moskowitz/Pedersen 2013 for
country and asset-class momentum). Skipping the most recent month avoids the
short-term reversal effect. Absolute momentum (asset's own trailing return > 0)
adds a crash filter: a slot whose asset is falling goes to a bond or cash.

Signal at the close of month-end t: mom = close[t-21] / close[t-L] - 1 with
L = 126 (6m) or 252 (12m). Top-k by mom, equal weight 1/k each. Weights are
set only on the last trading day of each month and held (cc mode) until the
next month-end, so turnover is about 12 rebalances per year.
"""
import sys; sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from harness import evaluate, load
from universe import SECTOR_ETFS, COUNTRY, BROAD, BONDS, COMMOD, REIT

SKIP = 21  # trading days skipped (last month)
GLOBAL = ["SPY", "QQQ", "IWM", "EFA", "EEM", "EWJ", "VGK",
          "TLT", "IEF", "LQD", "HYG", "TIP", "EMB",
          "GLD", "DBC", "VNQ"]


def _month_end_mask(idx: pd.DatetimeIndex) -> pd.Series:
    s = pd.Series(idx, index=idx)
    last = s.groupby(idx.to_period("M")).transform("last")
    return pd.Series(idx == last.values, index=idx)


def _momentum(c: pd.DataFrame, lb: int) -> pd.DataFrame:
    # return from t-lb to t-SKIP; uses only prices up to close t
    return c.shift(SKIP) / c.shift(lb) - 1


def _rotation(d, universe, lb, k, absolute=False, fallback=None):
    cols = d.close.columns
    c = d.close[[t for t in universe if t in cols]]
    mom = _momentum(c, lb)
    rank = mom.rank(axis=1, ascending=False, method="first")
    sel = (rank <= k) & mom.notna()
    if absolute:
        sel &= mom > 0
    w = pd.DataFrame(0.0, index=d.close.index, columns=cols)
    w[c.columns] = sel.astype(float) / k
    if fallback is not None:
        # unused slots (absolute filter or too few assets) go to the fallback
        w[fallback] = 1.0 - w[c.columns].sum(axis=1)
    m = _month_end_mask(d.close.index)
    w = w.where(m, np.nan).ffill().fillna(0.0)
    return w


def sector_rotation(d, lb=252, k=3, **p):
    return _rotation(d, SECTOR_ETFS, lb, k)


def country_rotation(d, lb=252, k=3, **p):
    return _rotation(d, COUNTRY, lb, k)


def dual_momentum(d, lb=252, k=1, fb="cash", **p):
    fallback = None if fb == "cash" else fb
    return _rotation(d, GLOBAL, lb, k, absolute=True, fallback=fallback)


def sector_dual(d, lb=252, k=3, fb="cash", **p):
    fallback = None if fb == "cash" else fb
    return _rotation(d, SECTOR_ETFS, lb, k, absolute=True, fallback=fallback)


if __name__ == "__main__":
    evaluate(sector_rotation,
             [{"lb": lb, "k": k} for lb in (126, 252) for k in (2, 3)],
             name="xsmom_sector_top", family="xsmom", agent="xsmom",
             hypothesis="Sector ETFs with the strongest 6-12m (skip 1m) return keep "
                        "outperforming next month (industry momentum, MG 1999).")
    evaluate(country_rotation,
             [{"lb": lb, "k": k} for lb in (126, 252) for k in (2, 4)],
             name="xsmom_country_top", family="xsmom", agent="xsmom",
             hypothesis="Country ETFs with the strongest 6-12m return keep outperforming "
                        "(country momentum, Asness-Moskowitz-Pedersen 2013).")
    evaluate(dual_momentum,
             [{"lb": 252, "k": k, "fb": fb} for k in (1, 2, 3) for fb in ("cash", "AGG")]
             + [{"lb": 126, "k": k, "fb": "AGG"} for k in (1, 2)],
             name="xsmom_dual_global", family="xsmom", agent="xsmom",
             hypothesis="Dual momentum (Antonacci): hold the top relative asset only if its "
                        "own 12m return is positive, else bonds/cash. Crash filter on a "
                        "global asset set.")
