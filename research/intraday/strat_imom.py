"""Intraday time-series momentum family (agent imom).

Run one experiment at a time:
    python3 -m strat_imom gao    # first-half-hour sign -> last-half-hour (Gao et al. 2018)
    python3 -m strat_imom vol    # same, only on high prior-realised-vol regimes (Baltussen et al. 2021)
    python3 -m strat_imom orb    # opening-range breakout, stop at the opposite side of the range
    python3 -m strat_imom combo  # ORB combined with the first-half-hour sign (agree / sum)

Causality: every position at bar i uses only bars <= i and sessions < current for scales.
Positions are set at the close of bar i and held to the close of bar i+1 (harness contract).
"""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
from iharness import load, evaluate

UNIV = ["SPY", "QQQ", "IWM", "DIA"]   # 1 bp/side cost tier
W = 0.5                              # weight per symbol per sleeve
FH_BAR = 5                           # 09:55 bar: its close is 10:00 (first half hour = 09:30-10:00)
LAST_HOLD = 76                       # bar 77 (15:55) is the last bar; harness is flat there
Z_FOR_LAST = 71                      # 15:25 bar: its close is 15:30 (last half hour = 15:30-16:00)


def _to_bars(D, daily: pd.DataFrame) -> pd.DataFrame:
    """Map a per-session table (index = session date) onto every bar of that session."""
    out = daily.reindex(pd.DatetimeIndex(D.date.values))
    return pd.DataFrame(out.values, index=D.close.index, columns=daily.columns)


def _signals(D) -> dict:
    c = D.close[UNIV]
    bod = D.bar_of_day
    dates = D.date.values
    last = c.groupby(dates).last()                 # final close of each session
    prev = last.shift(1)                           # previous session's final close (past only)
    pc = pd.DataFrame(prev.reindex(dates).values, index=c.index, columns=UNIV)
    r5 = (c / pc - 1).where(bod == FH_BAR)         # prior close -> 10:00 return, set at the 09:55 bar
    fh_daily = r5.groupby(dates).last()
    fh_bar = pd.DataFrame(r5.groupby(dates).ffill().values, index=c.index, columns=UNIV)
    # scale of the first-half-hour move: mean |move| over the previous 20 sessions (shifted, causal)
    sig_bar = _to_bars(D, fh_daily.abs().rolling(20, min_periods=10).mean().shift(1))
    # regime: prior-session realised vol relative to its trailing year (shifted one session)
    dret = last.pct_change()
    vr_bar = _to_bars(D, (dret.rolling(20, min_periods=15).std()
                          / dret.rolling(250, min_periods=120).std()).shift(1))
    return {"fh": fh_bar, "sig": sig_bar, "vr": vr_bar}


def _window(D, start: int, end: int) -> np.ndarray:
    b = D.bar_of_day.values[:, None]
    return ((b >= start) & (b <= end)).astype(float)


def _frame(D, arr) -> pd.DataFrame:
    out = pd.DataFrame(np.nan_to_num(arr), index=D.close.index, columns=UNIV)
    return out.reindex(columns=D.close.columns).fillna(0.0)


def _gao_leg(D, s, hold_bar: int, k: float, vmin=None) -> np.ndarray:
    fh = s["fh"].values
    ok = np.abs(fh) > k * s["sig"].values
    if vmin is not None:
        ok &= s["vr"].values >= vmin
    ok &= np.isfinite(fh) & np.isfinite(s["sig"].values)
    return np.sign(fh) * ok * _window(D, hold_bar, LAST_HOLD) * W


def imom_gao(D, hold_bar: int = 71, k: float = 0.0) -> pd.DataFrame:
    """Sign of prior-close-to-10:00 return, held from hold_bar to the close (Gao et al. 2018)."""
    s = _signals(D)
    return _frame(D, _gao_leg(D, s, hold_bar, k))


def imom_vol(D, vmin: float = 1.0, k: float = 0.0, hold_bar: int = 71) -> pd.DataFrame:
    """Gao leg gated on high prior realised-vol regime (Baltussen et al. 2021 gamma channel)."""
    s = _signals(D)
    return _frame(D, _gao_leg(D, s, hold_bar, k, vmin=vmin))


def _orb_col(h, l, c, b, or_bars: int, end_bar: int, min_w: float) -> np.ndarray:
    out = np.zeros(len(c))
    hi, lo = -np.inf, np.inf
    st, armed, init, ok = 0, True, False, False
    for j in range(len(c)):
        if np.isnan(c[j]) or np.isnan(h[j]) or np.isnan(l[j]):
            continue
        bj = b[j]
        if bj < or_bars:                       # opening range is built from these bars only
            hi, lo = max(hi, h[j]), min(lo, l[j])
            continue
        if not init:                           # range is complete once bar or_bars-1 has closed
            init = True
            ok = bool(np.isfinite(hi) and (hi - lo) / c[j] >= min_w)
        if st == 1 and l[j] < lo:              # stop at the opposite side of the range (bar-level)
            st, armed = 0, False
        elif st == -1 and h[j] > hi:
            st, armed = 0, False
        if st == 0 and armed and ok and bj <= end_bar:
            if c[j] > hi:
                st = 1
            elif c[j] < lo:
                st = -1
        out[j] = st
    return out * W


def _orb(D, or_bars: int, end_bar: int, min_w: float) -> np.ndarray:
    h, l, c = D.high[UNIV].values, D.low[UNIV].values, D.close[UNIV].values
    b, dates = D.bar_of_day.values, D.date.values
    out = np.zeros_like(c)
    cuts = np.r_[0, np.flatnonzero(dates[1:] != dates[:-1]) + 1, len(dates)]
    for s0, s1 in zip(cuts[:-1], cuts[1:]):
        for k in range(len(UNIV)):
            out[s0:s1, k] = _orb_col(h[s0:s1, k], l[s0:s1, k], c[s0:s1, k], b[s0:s1],
                                     or_bars, end_bar, min_w)
    return out


def imom_orb(D, or_bars: int = 6, end_bar: int = 42, min_w: float = 0.0) -> pd.DataFrame:
    """Opening-range breakout: long/short on a close beyond the first or_bars range, stop at the other side."""
    return _frame(D, _orb(D, or_bars, end_bar, min_w))


def imom_combo(D, mode: str = "agree", end_bar: int = 42, min_w: float = 0.0,
               or_bars: int = 6) -> pd.DataFrame:
    """ORB combined with the first-half-hour sign: 'agree' trades ORB only when the first half hour
    points the same way; 'sum' adds the Gao last-half-hour sleeve on top of ORB."""
    s = _signals(D)
    orb = _orb(D, or_bars, end_bar, min_w)
    if mode == "agree":
        fh_sign = np.sign(s["fh"].values)
        arr = orb * (np.sign(orb) == fh_sign)
    elif mode == "sum":
        arr = orb + _gao_leg(D, s, Z_FOR_LAST, 0.0)
    else:
        raise ValueError(mode)
    return _frame(D, arr)


EXPERIMENTS = {
    "gao": dict(
        fn=imom_gao, name="imom_gao_fh_to_last30", agent="imom",
        grid=[dict(hold_bar=h, k=k) for h in (69, 71) for k in (0.0, 0.5, 1.0, 1.5)],
        hypothesis=("Inventory-hedging flow from dealers who must rebalance gamma after the first half hour "
                    "pushes prices in the same direction in the last half hour, so the sign of the "
                    "prior-close-to-10:00 move predicts the 15:30-16:00 move in index ETFs (Gao et al. 2018)."),
    ),
    "vol": dict(
        fn=imom_vol, name="imom_gao_volgated", agent="imom",
        grid=[dict(vmin=v, k=k) for v in (0.8, 1.0, 1.2, 1.5) for k in (0.0, 1.0)],
        hypothesis=("The hedging-flow channel is strongest when dealers hold large short-gamma positions, which "
                    "proxies as high realised volatility, so the first-half-hour sign should only be traded when "
                    "prior-session realised vol is elevated relative to its trailing year (Baltussen et al. 2021)."),
    ),
    "orb": dict(
        fn=imom_orb, name="imom_orb_stop_other_side", agent="imom",
        grid=[dict(or_bars=o, end_bar=e, min_w=m) for o in (3, 6) for e in (18, 42) for m in (0.0, 0.002)],
        hypothesis=("A close outside the opening range reveals information that institutions trade in the "
                    "same direction for the rest of the morning, so a breakout with a stop at the opposite range "
                    "boundary captures continuation before liquidity fades."),
    ),
    "combo": dict(
        fn=imom_combo, name="imom_orb_x_fh_sign", agent="imom",
        grid=[dict(mode=m, end_bar=e, min_w=w) for m in ("agree", "sum") for e in (18, 42)
              for w in (0.0, 0.002)],
        hypothesis=("ORB breakouts and the first-half-hour sign both express intraday order-flow persistence, so "
                    "a breakout confirmed by the 10:00 direction (agree) or stacked on the last-half-hour Gao sleeve "
                    "(sum) should have higher Sharpe than either leg alone."),
    ),
}


if __name__ == "__main__":
    key = sys.argv[1] if len(sys.argv) > 1 else "gao"
    e = EXPERIMENTS[key]
    evaluate(e["fn"], e["grid"], name=e["name"], agent=e["agent"], hypothesis=e["hypothesis"])
