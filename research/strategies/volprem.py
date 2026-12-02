"""Volatility risk premium and VIX-term-structure timing (family: volprem).

Run one experiment at a time (each `evaluate` call is one trial batch):
    python3 strategies/volprem.py svxy_gate
    python3 strategies/volprem.py vix_spy
    python3 strategies/volprem.py ts_derisk

All signals use only data up to and including the close of date t and are
held close t -> close t+1 (mode "cc").
"""
import sys; sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from harness import evaluate, load, vol_target, TRADING_DAYS


def _aligned(d):
    """VIX, VIX3M and SPY realised vol on the close index, causal ffill only."""
    idx = d.close.index
    vix = d.vix.reindex(idx).ffill()
    v3 = d.vix3m.reindex(idx).ffill()
    return idx, vix, v3


def _zeros(d):
    return pd.DataFrame(0.0, index=d.close.index, columns=d.close.columns)


# ---------------------------------------------------------------- 1. SVXY gated on contango
def svxy_contango(d, margin=0.0, vt=0.0, **p):
    """Hold SVXY (short VIX futures) only when VIX3M / VIX - 1 > margin.
    Otherwise flat (cash). Optional causal vol target on the SVXY sleeve."""
    idx, vix, v3 = _aligned(d)
    slope = v3 / vix - 1.0
    on = ((slope > margin) & vix.notna() & v3.notna()).astype(float)
    w = _zeros(d)
    w["SVXY"] = on
    if vt > 0:
        w = vol_target(w, d, target=vt, lookback=63, mode="cc", max_lev=1.0)
    return w


# ---------------------------------------------------------------- 2. SPY scaled by VIX level
def vix_spy(d, target=0.16, smooth=1, **p):
    """SPY exposure = target implied vol / VIX (constant implied-vol targeting).
    High VIX (high premium but high crash risk) -> less equity. Capped at 1.5x."""
    idx, vix, _ = _aligned(d)
    v = vix.rolling(smooth, min_periods=1).mean() if smooth > 1 else vix
    lev = (target / (v / 100.0)).clip(upper=1.5).where(v.notna(), 0.0)
    w = _zeros(d)
    w["SPY"] = lev
    return w


# ---------------------------------------------------------------- 3. de-risk on term-structure inversion
def ts_derisk(d, off=0.0, vrp_gate=0, **p):
    """SPY at 100% while the VIX term structure is in contango (VIX3M > VIX) and
    the variance risk premium is positive; `off` fraction of SPY when inverted.
    vrp_gate=1 additionally requires VIX^2 - realised 21d var > 0."""
    idx, vix, v3 = _aligned(d)
    rv = d.close["SPY"].pct_change().rolling(21, min_periods=15).std() * np.sqrt(TRADING_DAYS)
    rv = rv.reindex(idx).ffill()
    vrp = (vix / 100.0) ** 2 - rv ** 2
    contango = (v3 > vix)
    ok = contango & vix.notna() & v3.notna()
    if vrp_gate:
        ok = ok & (vrp > 0)
    w = _zeros(d)
    w["SPY"] = np.where(ok, 1.0, off)
    w.loc[w.index < "2007-12-01", "SPY"] = 1.0  # VIX3M not available: default long
    return w


def ts_derisk_vt(d, target=0.12, off=0.0, vrp_gate=1, **p):
    """ts_derisk overlay, then causally vol-targeted (63d realised, leverage cap 2x)
    so that the de-risked sleeve can be levered back to a return target."""
    w = ts_derisk(d, off=off, vrp_gate=vrp_gate)
    return vol_target(w, d, target=target, lookback=63, mode="cc", max_lev=2.0)


EXPERIMENTS = {
    "ts_vt": dict(
        fn=ts_derisk_vt,
        grid=[dict(target=t) for t in [0.10, 0.12, 0.15, 0.18]],
        name="spy_ts_derisk_vt", mode="cc",
        hypothesis=("Same term-structure/VRP overlay, levered back to a constant realised "
                    "vol target: tests whether the overlay's Sharpe survives at a return "
                    "level near the 12% goal without adding crash beta."),
    ),
    "svxy_gate": dict(
        fn=svxy_contango,
        grid=[dict(margin=m, vt=v) for m in [0.0, 0.03, 0.06, 0.10] for v in [0.0, 0.20]],
        name="svxy_contango_gate", mode="cc",
        hypothesis=("The VIX futures curve roll-down in contango is a risk premium for "
                    "selling vol; holding SVXY only when VIX3M > VIX earns it and avoids "
                    "the inverted-curve spike episodes where short-vol blows up."),
    ),
    "vix_spy": dict(
        fn=vix_spy,
        grid=[dict(target=t, smooth=s) for t in [0.14, 0.18, 0.22] for s in [1, 21]],
        name="spy_vix_target", mode="cc",
        hypothesis=("Equity risk is compensated but its premium is front-loaded in calm, low-VIX "
                    "regimes; scaling SPY inversely to VIX keeps implied vol constant and "
                    "cuts exposure when crash risk is priced high (Moreira-Muir style)."),
    ),
    "ts_derisk": dict(
        fn=ts_derisk,
        grid=[dict(off=o, vrp_gate=g) for o in [0.0, 0.5] for g in [0, 1]],
        name="spy_ts_derisk", mode="cc",
        hypothesis=("A VIX term-structure inversion signals acute stress (spot vol above "
                    "expected vol); going to cash/half when inverted avoids the drawdown "
                    "without giving up much of the normal-regime equity premium."),
    ),
}


if __name__ == "__main__":
    key = sys.argv[1]
    e = EXPERIMENTS[key]
    evaluate(e["fn"], e["grid"], name=e["name"], family="volprem", agent="volprem",
             hypothesis=e["hypothesis"], mode=e["mode"])
