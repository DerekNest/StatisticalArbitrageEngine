"""Crypto sleeve strategies. Family: crypto. Agent: crypto.

Hypotheses (economic reasons):
  H1 (time-series trend): crypto is driven by herding, retail flows and slow
      adoption, so an asset's own trend persists (Moskowitz-Ooi-Pedersen style
      time-series momentum; Liu & Tsyvinski 2021 report momentum in crypto).
      Test: BTC/ETH long-or-cash on the sign of an N-day return, or price above
      its N-day mean. Sleeve capped at CAP of equity.
  H2 (cross-sectional momentum): among large coins, relative winners keep
      winning over 1-12 month horizons for the same herding reason. Test: long
      the top-k of 10 coins by trailing return, monthly rebalance, equal or
      inverse-vol weights, optional short bottom-k (borrow cost charged by harness).
  H3 (combination): the cross-sectional winners are most profitable in a bull
      regime, so gating the long book on BTC's own trend (price > 200d MA) cuts
      the 2018 and 2022 drawdowns. Tested as a mix of H2 and H1.

Coins sampled on NYSE dates (harness.load_crypto). Coins list before their
start are NaN and are treated as not eligible. The cross-sectional book needs
at least MIN_N eligible coins, so 2014-2017 (only BTC and LTC) stays flat cash.
"""
import sys; sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from harness import evaluate

CRYPTO = ["BTC", "ETH", "LTC", "XRP", "BCH", "ADA", "DOGE", "XLM", "LINK", "BNB"]
CAP = 0.25        # max gross crypto exposure (sleeve cap, fraction of equity)
TS_REBAL = 5      # weekly refresh for time-series trend
XS_REBAL = 21     # monthly refresh for cross-sectional book
MIN_N = 5         # minimum eligible coins before the cross-sectional book trades
IVOL_LB = 63      # trailing vol window for inverse-vol sizing


def _empty(d):
    return pd.DataFrame(0.0, index=d.close.index, columns=d.close.columns)


def _sample(w, every):
    """Refresh weights only every `every` trading days; hold in between (causal)."""
    return w.iloc[::every].reindex(w.index).ffill().fillna(0.0)


def btc_eth_trend(d, lookback=63, kind="mom", **_):
    """H1: long each of BTC/ETH with CAP/2 when in trend, else cash."""
    px = d.close[["BTC", "ETH"]]
    if kind == "mom":
        sig = (px / px.shift(lookback) - 1 > 0)
    else:  # price above its N-day average
        sig = px > px.rolling(lookback, min_periods=lookback).mean()
    sig = sig.fillna(False).astype(float)
    w = _empty(d)
    w[["BTC", "ETH"]] = sig * (CAP / 2)
    return _sample(w, TS_REBAL)


def xsec_mom(d, lookback=91, k=3, sizing="ew", short=False, gate=None, **_):
    """H2 / H3: long top-k coins by L-day return (optionally short bottom-k),
    sleeve gross = CAP per leg. gate='btc200' goes to cash when BTC < its 200d MA."""
    px = d.close[CRYPTO]
    mom = px / px.shift(lookback) - 1
    valid = mom.notna() & px.notna()
    enough = valid.sum(axis=1) >= MIN_N
    rk = mom.where(valid).rank(axis=1, ascending=False)
    longs = (rk <= k) & valid & enough.values[:, None]
    if sizing == "ew":
        raw = longs.astype(float)
    else:  # inverse-vol among the selected coins
        vol = px.pct_change().rolling(IVOL_LB, min_periods=30).std()
        raw = (1.0 / vol).where(longs, 0.0)
    wl = raw.div(raw.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0) * CAP
    w = _empty(d)
    w[CRYPTO] = wl
    if short:
        rkb = mom.where(valid).rank(axis=1, ascending=True)
        shorts = (rkb <= k) & valid & enough.values[:, None] & ~longs
        ws = shorts.astype(float)
        ws = ws.div(ws.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0) * CAP
        w[CRYPTO] = wl - ws
    if gate == "btc200":
        btc = d.close["BTC"]
        on = (btc > btc.rolling(200, min_periods=200).mean()).fillna(False)
        w = w.mul(on.astype(float), axis=0)
    return _sample(w, XS_REBAL)


def mix_ts_xs(d, ts_lb=63, xs_lb=91, **_):
    """H4 (mix): 50/50 blend of the BTC/ETH trend sleeve and the top-2 cross-sectional
    long book. Each leg is capped at CAP, so gross stays <= CAP. The two signals
    (time-series sign vs cross-sectional rank) are only partly correlated."""
    return 0.5 * btc_eth_trend(d, lookback=ts_lb, kind="mom") + \
           0.5 * xsec_mom(d, lookback=xs_lb, k=2)


if __name__ == "__main__":
    # Tests 1-4 were run once and are in ledger.jsonl (crypto_ts_btceth, crypto_xs_long,
    # crypto_xs_longshort, crypto_xs_mix_gate). Test 5 below is the only call in this block.
    evaluate(mix_ts_xs,
             [{"ts_lb": a, "xs_lb": b} for a in (63, 126) for b in (91, 182)],
             name="crypto_mix_ts_xs", family="crypto", agent="crypto", crypto=True,
             hypothesis="50/50 blend of BTC/ETH own-trend and top-2 cross-sectional momentum; the signals differ, so blending should lift Sharpe",
             note="grid = ts lookback {63,126} x xs lookback {91,182}; each leg capped at 25%")
