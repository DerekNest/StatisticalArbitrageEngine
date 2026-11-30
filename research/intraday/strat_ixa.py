"""ixa: intraday relative value and cross-asset lead-lag (dollar-neutral, flat at close).

Experiments (run one at a time so each costs its evaluate calls deliberately):
    python3 -m strat_ixa pairs     SPY vs QQQ / IWM beta-hedged spread reversion
    python3 -m strat_ixa sectors   SPY vs XLF/XLE/XLK/XLU residual reversion, one book
    python3 -m strat_ixa leadlag   QQQ or TLT 15-min move vs SPY (run once only)

All signals use data up to and including the bar's close. Session-level quantities are
taken from the session's first bar (already in the past for every later bar), never from
the day's full range or mean.
"""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
from iharness import load, evaluate

BETA_DAYS = 60          # causal beta window, in sessions
BARS_PER_DAY = 78
BETA_CLIP = (0.2, 3.0)


def _session_causal(D, s: pd.Series) -> pd.Series:
    """Map a per-bar series to the value at the last bar of the previous session."""
    ends = pd.Series(s[D.last_bar.values].values, index=D.date[D.last_bar.values].values)
    days = pd.DatetimeIndex(pd.unique(D.date.values))
    # value at the last completed session's close, known before this session opens
    daily = ends.reindex(days).ffill().shift(1)
    return pd.Series(D.date.map(daily).values, index=D.close.index)


def _causal_beta(D, y: str, x: str) -> pd.Series:
    """Daily hedge ratio of log(y) on log(x) from the prior BETA_DAYS sessions only."""
    lp_y, lp_x = np.log(D.close[y]), np.log(D.close[x])
    ry = lp_y - lp_y.groupby(D.date.values).shift(1)   # within-session 5-min log returns
    rx = lp_x - lp_x.groupby(D.date.values).shift(1)
    W = BETA_DAYS * BARS_PER_DAY
    mp = W // 2
    beta = ry.rolling(W, min_periods=mp).cov(rx) / rx.rolling(W, min_periods=mp).var()
    beta = _session_causal(D, beta).clip(*BETA_CLIP)
    return beta.ffill().fillna(1.0)


def _pair_state(D, y: str, x: str, W: int, entry: float, exit_k: float) -> tuple[pd.Series, pd.Series]:
    """Return (pos, hedge) per bar for a long-x / short-y spread state machine.

    spread s = log y - b * log x, b causal daily beta. Intraday deviation c = s - s(first bar of
    session). z = (c - rolling mean of c over W bars) / rolling std, trading only once a full
    W-bar window lies inside the session. pos = +1 means long x / short y.
    """
    b = _causal_beta(D, y, x)
    s = np.log(D.close[y]) - b * np.log(D.close[x])
    first = s.groupby(D.date.values).transform("first")
    c = s - first
    m = c.rolling(W, min_periods=W).mean()
    sd = c.rolling(W, min_periods=W).std()
    z = ((c - m) / sd.replace(0, np.nan)).to_numpy()
    ok = (D.bar_of_day.values >= W) & ~D.last_bar.values
    pos = np.zeros(len(z))
    state = 0
    for i in range(len(z)):
        if not ok[i] or np.isnan(z[i]):
            state = 0
        elif state == 0:
            if z[i] > entry:
                state = -1      # spread rich: short spread (short y, long x)
            elif z[i] < -entry:
                state = 1       # spread cheap: long spread (long y, short x)
        elif state == 1 and z[i] >= -exit_k:
            state = 0
        elif state == -1 and z[i] <= exit_k:
            state = 0
        pos[i] = state
    pos = pd.Series(pos, index=D.close.index)
    return pos, b


def _pair_weights(pos: pd.Series, b: pd.Series, y: str, x: str, cols) -> pd.DataFrame:
    """Dollar-neutral legs: y gets +pos/(1+b), x gets -pos*b/(1+b); net dollars zero per unit."""
    out = pd.DataFrame(0.0, index=pos.index, columns=cols)
    out[y] = pos / (1 + b)
    out[x] = -pos * b / (1 + b)
    return out * 2.0  # gross 2 per unit (one dollar each side)


def pairs(D, x: str = "QQQ", W: int = 12, entry: float = 2.0, exit_k: float = 0.5, y: str = "SPY"):
    pos, b = _pair_state(D, y, x, W, entry, exit_k)
    return _pair_weights(pos, b, y, x, D.close.columns)


def pairs_daily(D, x: str = "QQQ", t_entry: int = 48, thr: float = 2.0, W: int = 48, y: str = "SPY"):
    """One decision per session: at bar t_entry, if the SPY-vs-x spread z-score (window W, causal)
    is beyond thr, take the reverting side and hold to the close. At most one round trip a day."""
    b = _causal_beta(D, y, x)
    s = np.log(D.close[y]) - b * np.log(D.close[x])
    c = s - s.groupby(D.date.values).transform("first")
    m = c.rolling(W, min_periods=W).mean()
    sd = c.rolling(W, min_periods=W).std()
    z = (c - m) / sd.replace(0, np.nan)
    bod = D.bar_of_day.values
    sig_at = pd.Series(np.where(bod == t_entry, z.values, np.nan), index=D.close.index)
    day = sig_at.groupby(D.date.values).first()           # one value per session, at t_entry
    day_pos = np.where(day.abs() > thr, -np.sign(day), 0.0)
    day_pos = pd.Series(day_pos, index=day.index)
    pos = pd.Series(D.date.map(day_pos).fillna(0.0).values, index=D.close.index)
    pos = pos.where((bod >= t_entry) & ~D.last_bar.values, 0.0)
    return _pair_weights(pos, b, y, x, D.close.columns)


SECTORS = ["XLF", "XLE", "XLK", "XLU"]


def sectors(D, W: int = 12, entry: float = 2.5, exit_k: float = 0.5):
    out = pd.DataFrame(0.0, index=D.close.index, columns=D.close.columns)
    for x in SECTORS:
        pos, b = _pair_state(D, "SPY", x, W, entry, exit_k)
        out = out + _pair_weights(pos, b, "SPY", x, D.close.columns) / len(SECTORS)
    return out


def leadlag(D, leader: str = "QQQ", sign: int = 1, H: int = 3, L: int = 3):
    """Relative lead-lag: over the last L bars the leader's move sets the direction of an
    SPY-vs-leader dollar-neutral pair (sign picks the convention). Decided every H bars,
    held until the next decision, flat at close."""
    lp = np.log(D.close)
    rL = lp - lp.groupby(D.date.values).shift(L)
    sig = np.sign(rL[leader]) * sign
    decide = ((D.bar_of_day.values + 1) % H == 0) & (D.bar_of_day.values >= L) & ~D.last_bar.values
    s = sig.where(pd.Series(decide, index=D.close.index))
    s = s.groupby(D.date.values).ffill().fillna(0.0).where(~D.last_bar, 0.0)
    out = pd.DataFrame(0.0, index=D.close.index, columns=D.close.columns)
    out["SPY"] = s
    out[leader] = -s
    return out


def run(name: str):
    D = load()
    if name == "pairs":
        grid = [dict(x=x, W=W, entry=e) for x in ["QQQ", "IWM"] for W in [12, 36] for e in [2.0, 3.0]]
        return evaluate(pairs, grid, name="pairs_spy_qqq_iwm", agent="ixa",
                        hypothesis="Beta-hedged SPY vs QQQ/IWM spread deviates from its last-hour mean "
                                   "intraday because of transient order-flow imbalances and reverts within the session.")
    if name == "sectors":
        grid = [dict(W=W, entry=e, exit_k=x) for W in [24, 48] for e in [2.5, 3.5] for x in [0.0, 0.5]]
        return evaluate(sectors, grid, name="sector_resid_vs_spy", agent="ixa",
                        hypothesis="Sector ETF residuals vs SPY (XLF/XLE/XLK/XLU) revert intraday as sector-specific "
                                   "flow pressure that is absorbed by market makers and reverses.")
    if name == "daily":
        grid = [dict(x=x, t_entry=t, thr=h) for x in ["QQQ", "IWM"] for t in [24, 48] for h in [1.5, 2.5]]
        return evaluate(pairs_daily, grid, name="pairs_daily_midday", agent="ixa",
                        hypothesis="Spread deviation between SPY and QQQ/IWM at midday partially reverts into the close "
                                   "because liquidity-driven dislocations are absorbed by the close auction; "
                                   "one round trip a day keeps costs near 4 bp per traded day.")
    if name == "leadlag":
        grid = [dict(leader=l, sign=s, H=h) for l in ["QQQ", "TLT"] for s in [1, -1] for h in [3, 6]]
        return evaluate(leadlag, grid, name="leadlag_15m", agent="ixa",
                        hypothesis="Leader (QQQ or TLT) 15-minute moves predict SPY relative moves over the next "
                                   "15-30 minutes because the leader's information is incorporated with a lag.")
    raise SystemExit(f"unknown experiment {name}")


if __name__ == "__main__":
    for arg in sys.argv[1:] or ["pairs"]:
        run(arg)
