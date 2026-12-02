"""Family A: peer-residual short-term reversal (generalised pairs trade), plus shared peer model.

Peer model (refit at each month-end on 252 trailing days, applied the next month):
  * standardised daily returns of universe names, first principal component removed;
  * peers of i = the 10 names with highest residual correlation;
  * peer return p_i,t = equal-weight mean of peers' returns;
  * beta_i = cov(r_i, p_i) / var(p_i), clipped to [0.5, 2]; spy_beta_i likewise vs SPY.
Residual e_i,t = r_i,t - beta_i * p_i,t uses only returns known at close t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import ph

K_PEERS = 10
_CACHE: dict = {}


def _month_ends(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = dates.to_series()
    return pd.DatetimeIndex(s.groupby(dates.to_period("M")).max().values)


def peer_model(p: ph.Panel) -> dict:
    key = (id(p), len(p.dates))
    if key in _CACHE:
        return _CACHE[key]
    u = ph.universe(p)
    ret = np.log(p.close).diff()
    gap = np.log(p.open / p.close.shift(1))
    oc = np.log(p.close / p.open)
    spy = ret["SPY"]
    cols = list(p.close.columns)
    col_ix = {c: i for i, c in enumerate(cols)}
    n_days, n = ret.shape
    peer_r = np.full((n_days, n), np.nan)
    peer_gap = np.full((n_days, n), np.nan)
    peer_oc = np.full((n_days, n), np.nan)
    beta = np.full((n_days, n), np.nan)
    sbeta = np.full((n_days, n), np.nan)
    peers_by_month: dict = {}
    R, G, OC = ret.values, gap.values, oc.values
    mes = _month_ends(p.dates)
    for me in mes:
        i_me = p.dates.get_loc(me)
        if i_me < 251:
            continue
        names = [c for c in cols if u.at[me, c]] if me in u.index else []
        # month-end universe; use names in universe at me (liquidity/membership as known at me)
        names = [c for c in names if c != "SPY"]
        if len(names) < 50:
            continue
        idx = np.array([col_ix[c] for c in names])
        win = R[i_me - 251 : i_me + 1][:, idx]
        good = np.isfinite(win).sum(axis=0) >= 200
        idx, win = idx[good], win[:, good]
        win = np.nan_to_num(win)
        z = (win - win.mean(0)) / (win.std(0) + 1e-12)
        cov = z.T @ z / len(z)
        vals, vecs = np.linalg.eigh(cov)
        v1 = vecs[:, -1]
        f = z @ v1
        res = z - np.outer(f, v1)
        rc = np.corrcoef(res.T)
        np.fill_diagonal(rc, -np.inf)
        top = np.argsort(-rc, axis=1)[:, :K_PEERS]
        peer_ix = idx[top]  # (m, K) column indices
        peers_by_month[me] = (idx, peer_ix, rc[np.arange(len(idx))[:, None], top])
        # betas on the formation window
        pw = win[:, top].mean(axis=2)  # (T, m) peer returns
        b = ((win - win.mean(0)) * (pw - pw.mean(0))).mean(0) / (pw.var(0) + 1e-12)
        sw = np.nan_to_num(spy.values[i_me - 251 : i_me + 1])
        sb = ((win - win.mean(0)) * (sw - sw.mean())[:, None]).mean(0) / (sw.var() + 1e-12)
        # apply to the following month (days after me up to next month-end)
        nxt = mes[mes > me]
        i_end = p.dates.get_loc(nxt[0]) if len(nxt) else n_days - 1
        rows = slice(i_me + 1, i_end + 1)
        for arr_src, arr_dst in (
            (R, peer_r),
            (G.values if hasattr(G, "values") else G, peer_gap),
            (OC, peer_oc),
        ):
            blk = arr_src[rows][:, peer_ix]  # (d, m, K)
            arr_dst[rows, idx] = np.nanmean(blk, axis=2)
        beta[rows, idx] = np.clip(b, 0.5, 2.0)
        sbeta[rows, idx] = sb
    df = lambda a: pd.DataFrame(a, index=p.dates, columns=cols)  # noqa: E731
    out = {
        "u": u,
        "ret": ret,
        "beta": df(beta),
        "spy_beta": df(sbeta),
        "e": ret - df(beta) * df(peer_r),
        "e_gap": gap - df(beta) * df(peer_gap),
        "e_oc": oc - df(beta) * df(peer_oc),
        "peers": peers_by_month,
        "cols": cols,
    }
    _CACHE[key] = out
    return out


def news_block(p: ph.Panel, pm: dict, L: int) -> pd.DataFrame:
    """Inferred news days (volume > 3x 20d median and |gap residual z| > 2.5), blocked for the
    signal window L and for days 59..67 after the news day (projected next earnings)."""
    vol_med = p.volume.rolling(20, min_periods=10).median().shift(1)
    gz = pm["e_gap"] / pm["e_gap"].rolling(60, min_periods=40).std().shift(1)
    news = ((p.volume > 3 * vol_med) & (gz.abs() > 2.5)).astype(float)
    recent = news.rolling(L, min_periods=1).max()
    proj = news.shift(59).rolling(9, min_periods=1).max()
    return (recent.fillna(0) + proj.fillna(0)) > 0


def _targets(
    p: ph.Panel, score: pd.DataFrame, pm: dict, decile: float = 0.1, block: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Long top-decile score, short bottom-decile score among shortable names.
    Inverse-vol weights, 0.5 gross per side, short side rescaled toward SPY-beta neutrality."""
    u = pm["u"]
    short_ok = ph.shortable(p)
    s = score.where(u)
    if block is not None:
        s = s.where(~block)
    vol = pm["ret"].rolling(60, min_periods=40).std()
    inv = 1.0 / vol
    rk = s.rank(axis=1, pct=True)
    long_m = rk >= 1 - decile
    short_m = (rk <= decile) & short_ok
    wl = inv.where(long_m).fillna(0.0)
    ws = inv.where(short_m).fillna(0.0)
    wl = wl.div(wl.sum(axis=1).replace(0, np.nan), axis=0) * 0.5
    ws = ws.div(ws.sum(axis=1).replace(0, np.nan), axis=0) * 0.5
    sb = pm["spy_beta"].fillna(1.0)
    bl = (wl * sb).sum(axis=1)
    bs = (ws * sb).sum(axis=1)
    k = (bl / bs.replace(0, np.nan)).clip(0.7, 1.4).fillna(1.0)
    w = wl.fillna(0.0) - ws.fillna(0.0).mul(k, axis=0)
    return w.fillna(0.0)


def resid_reversal(
    p: ph.Panel,
    L: int = 5,
    H: int = 5,
    signal: str = "cc",
    news_filter: bool = False,
    disp_scale: bool = False,
) -> pd.DataFrame:
    pm = peer_model(p)
    e = pm["e_oc"] if signal == "oc" else pm["e"]
    sig = e.rolling(60, min_periods=40).std()
    score = -e.rolling(L, min_periods=L).sum() / (sig * np.sqrt(L))
    block = news_block(p, pm, L) if news_filter else None
    tgt = _targets(p, score, pm, block=block)
    if disp_scale:
        disp = pm["e"].where(pm["u"]).std(axis=1).rolling(20, min_periods=10).mean()
        med = disp.rolling(252, min_periods=120).median()
        tgt = tgt.mul((disp / med).clip(upper=2.0).fillna(1.0), axis=0)
    w = tgt.rolling(H, min_periods=1).mean()
    w = w.where(pm["u"], 0.0)
    if news_filter:
        w = w.where(~news_block(p, pm, 1), 0.0)
    return w


def gap_fade(p: ph.Panel, thr: float = 2.0) -> pd.DataFrame:
    """Family D: fade overnight peer-residual gaps, held open t -> close t (fill mode oc_gap).
    Weights indexed t may use open t; universe and shortability are as of close t-1."""
    pm = peer_model(p)
    eg = pm["e_gap"]
    z = eg / eg.rolling(60, min_periods=40).std().shift(1)
    u = pm["u"].shift(1, fill_value=False)
    short_ok = ph.shortable(p).shift(1, fill_value=False)
    z = z.where(u)
    longs = (z < -thr).astype(float)
    shorts = ((z > thr) & short_ok).astype(float)
    nl, ns = longs.sum(axis=1), shorts.sum(axis=1)
    wl = longs.div(nl.replace(0, np.nan), axis=0).fillna(0.0) * 0.5
    ws = shorts.div(ns.replace(0, np.nan), axis=0).fillna(0.0) * 0.5
    w = wl - ws
    w["SPY"] = -w.sum(axis=1)  # hedge any net dollar exposure with SPY
    return w
