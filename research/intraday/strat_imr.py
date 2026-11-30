"""imr: intraday mean reversion / liquidity provision on index ETFs (5-minute SIP bars).

Experiment 1 (vwap_fade): fade deviations of price from its cumulative session VWAP.
Economic reason: a one-sided stream of market orders pushes price away from the
volume-weighted average that liquidity providers have been transacting at; they are paid
to absorb that flow and the displacement dissipates, so price drifts back toward VWAP.
The deviation is measured in units of the volatility a diffusion would produce over the
elapsed session time (sigma_5m * sqrt(bars elapsed)), so the threshold is comparable across
the day and across volatility regimes. A time stop limits exposure when the displacement is
information rather than flow.

All signals are causal: session cumsums (groupby(date).cumsum) and trailing rolling stats
only use bars up to and including the decision bar.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from iharness import IData, evaluate, load

TRADE = ["SPY", "QQQ", "IWM", "DIA"]   # index ETFs only; HYG and the rest are not traded
ENTRY_FIRST = 6     # bar 6 = 10:00 ET: no entries in the first 30 minutes
ENTRY_LAST = 71     # bar 71 = 15:25 ET: no new entries in the last 30 minutes
EXIT_BAR = 75       # bar 75 = 15:45 ET: hard exit before the close
VOL_WIN = 390       # ~5 sessions of 5-minute returns for trailing volatility
VOL_MINP = 78       # at least one session before trusting the estimate


def _features(D: IData) -> dict:
    c = D.close[TRADE]
    h = D.high[TRADE]
    lo = D.low[TRADE]
    v = D.volume[TRADE]
    date = D.date.values
    tp = (h + lo + c) / 3.0
    cum_v = v.groupby(date).cumsum()
    cum_pv = (tp * v).groupby(date).cumsum()
    cvwap = (cum_pv / cum_v.where(cum_v > 0)).fillna(c)      # cumulative session VWAP
    dev = np.log(c / cvwap)                                   # log displacement from VWAP
    r1 = np.log(c).groupby(date).diff().fillna(0.0)           # within-session 5m log returns
    sig = r1.rolling(VOL_WIN, min_periods=VOL_MINP).std()     # trailing per-bar volatility
    elapsed = np.sqrt(D.bar_of_day.values + 1.0)              # diffusion scale over session time
    scale = sig.mul(elapsed, axis=0)
    z = dev.div(scale)                                        # deviation in vol-scaled units
    # regime: trailing vol relative to its trailing ~1-month median (1.0 = typical recent vol)
    med = sig.rolling(VOL_WIN * 20, min_periods=VOL_WIN).median()
    sig_rel = sig / med
    return {"dev": dev, "z": z, "sig_rel": sig_rel}


def _positions(z, dev, sig_rel, bod, date, thr, H, M, gate, vol_lo):
    """Stateful per-symbol position: +1 long, -1 short, 0 flat. Decided at each bar's close.
    New entries only when trailing vol relative to its recent median is <= gate (NaN blocks entry)."""
    n = len(z)
    out = np.zeros(n)
    zz = z.tolist()
    dv = dev.tolist()
    sr = sig_rel.tolist()
    b = bod.tolist()
    newday = np.r_[True, date[1:] != date[:-1]].tolist()
    cur, held, ent = 0, 0, 0
    for i in range(n):
        if newday[i]:
            cur, held, ent = 0, 0, 0
        bi = b[i]
        if cur != 0:
            held += 1
            if (held >= H or bi >= EXIT_BAR
                    or (cur > 0 and dv[i] >= 0.0) or (cur < 0 and dv[i] <= 0.0)):
                cur = 0
        if (cur == 0 and ENTRY_FIRST <= bi <= ENTRY_LAST and ent < M
                and (gate == np.inf or sr[i] <= gate)
                and (vol_lo == -np.inf or sr[i] >= vol_lo)):
            zi = zz[i]
            if zi <= -thr:
                cur, held, ent = 1, 0, ent + 1
            elif zi >= thr:
                cur, held, ent = -1, 0, ent + 1
        out[i] = cur
    return out


def imr_vwap_fade(D: IData, *, thr: float = 2.0, H: int = 12, M: int = 2, gate: float = np.inf,
                  vol_lo: float = -np.inf) -> pd.DataFrame:
    """thr: entry |z| in vol-scaled units; H: time stop in 5m bars; M: max entries per symbol per day;
    gate: max trailing-vol / trailing-median-vol ratio allowed for new entries (inf = no gate);
    vol_lo: min such ratio allowed for new entries (-inf = no floor)."""
    f = _features(D)
    out = pd.DataFrame(0.0, index=D.close.index, columns=TRADE)
    bod = D.bar_of_day.values
    date = D.date.values
    for s in TRADE:
        out[s] = _positions(f["z"][s].values, f["dev"][s].values, f["sig_rel"][s].values,
                            bod, date, thr, H, M, gate, vol_lo)
    return out


def entries_per_day(D: IData, fn, **p) -> pd.Series:
    """Count of new entries per session across traded symbols (signal only, no P&L)."""
    pos = fn(D, **p)
    started = (pos != 0) & (pos.shift(1, fill_value=0.0) == 0)
    return started.sum(axis=1).groupby(D.date.values).sum()


GRID_VWAP = [dict(thr=t, H=h, M=2) for t in [1.5, 2.0, 2.5, 3.0] for h in [6, 12]]
GRID_GATE = [dict(thr=t, H=12, M=2, gate=g) for g in [np.inf, 1.0] for t in [1.5, 2.0, 2.5, 3.0]]
GRID_HIVOL = [dict(thr=t, H=12, M=2, vol_lo=v) for v in [1.0, 1.2] for t in [1.5, 2.0, 2.5, 3.0]]
GRID_HIVOL_NB = [dict(thr=t, H=h, M=2, vol_lo=v) for v in [1.0, 1.2] for t in [1.5, 2.0] for h in [6, 24]]

HYP_VWAP = ("Price displaced from cumulative session VWAP by a large vol-scaled deviation reverts toward VWAP "
            "as the flow-driven displacement is absorbed by liquidity providers; a time stop caps losses when the move "
            "is information. Entries 10:00-15:25, flat by 15:45, max 2 entries per symbol per day.")
HYP_HIVOL = ("Session-VWAP fade works only in stressed regimes: when trailing vol is at or above its recent median, "
            "liquidity-demand shocks are large, providers are paid to absorb them, and the overshoot reverts; in calm "
            "regimes displacements are small and mostly noise, so entries are blocked there. Floor on vol ratio 1.0 or 1.2.")
HYP_GATE = ("Session-VWAP fade works only in calm regimes: when trailing vol is at or below its recent median, "
            "displacements are mostly transient order-flow pressure that liquidity providers absorb; in high-vol regimes "
            "displacements are more often information and keep trending, so entries are blocked there.")


if __name__ == "__main__":
    exp = sys.argv[1] if len(sys.argv) > 1 else "vwap"
    if exp == "vwap":
        evaluate(imr_vwap_fade, GRID_VWAP, name="vwap_fade_time_stop", agent="imr", hypothesis=HYP_VWAP)
    elif exp == "gate":
        evaluate(imr_vwap_fade, GRID_GATE, name="vwap_fade_calm_gate", agent="imr", hypothesis=HYP_GATE)
    elif exp == "hivol":
        evaluate(imr_vwap_fade, GRID_HIVOL, name="vwap_fade_stress_floor", agent="imr", hypothesis=HYP_HIVOL)
    elif exp == "hivol_nb":
        evaluate(imr_vwap_fade, GRID_HIVOL_NB, name="vwap_fade_stress_floor_nb", agent="imr", hypothesis=HYP_HIVOL)
    else:
        raise SystemExit(f"unknown experiment {exp}")
