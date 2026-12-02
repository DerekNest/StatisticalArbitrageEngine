"""Discrete pairs: Gatev distance control (#5) and share-class pairs (#8)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import ph
from strat_a import _month_ends


def gatev(
    p: ph.Panel, n_pairs: int = 20, form: int = 252, trade: int = 126, entry: float = 2.0
) -> pd.DataFrame:
    """Gatev, Goetzmann & Rouwenhorst (2006): SSD-matched pairs on normalised prices, formed each
    month-end on the prior 12 months; six overlapping 6-month portfolios, each 1/6 of capital."""
    u = ph.universe(p)
    c = p.close
    cols = list(c.columns)
    col_ix = {t: i for i, t in enumerate(cols)}
    C = c.values
    U = u.values
    n_days = len(p.dates)
    W = np.zeros((n_days, len(cols)))
    n_port = trade // 21
    slot = 1.0 / n_port / n_pairs
    for me in _month_ends(p.dates):
        i0 = p.dates.get_loc(me)
        if i0 < form - 1:
            continue
        names = [t for t in cols if U[i0, col_ix[t]]]
        idx = np.array([col_ix[t] for t in names])
        win = C[i0 - form + 1 : i0 + 1][:, idx]
        good = np.isfinite(win).all(axis=0)
        idx, win = idx[good], win[:, good]
        x = win / win[0]
        sq = (x * x).sum(0)
        ssd = sq[:, None] + sq[None, :] - 2 * x.T @ x
        iu = np.triu_indices(len(idx), 1)
        order = np.argsort(ssd[iu])[:n_pairs]
        for k in order:
            a, b = idx[iu[0][k]], idx[iu[1][k]]
            sd = np.std(x[:, iu[0][k]] - x[:, iu[1][k]])
            if sd <= 0:
                continue
            pos = 0
            for d in range(i0 + 1, min(i0 + trade + 1, n_days)):
                pa, pb = C[d, a] / C[i0, a], C[d, b] / C[i0, b]
                if not (np.isfinite(pa) and np.isfinite(pb)) or not (U[d, a] and U[d, b]):
                    pos = 0
                    continue
                s = pa - pb
                if pos == 0 and abs(s) > entry * sd:
                    pos = -1 if s > 0 else 1  # s>0: a rich -> short a, long b
                elif pos != 0 and np.sign(s) == pos:  # spread crossed zero
                    pos = 0
                if d == i0 + trade:
                    pos = 0
                if pos != 0:
                    W[d, a] += pos * 0.5 * slot
                    W[d, b] -= pos * 0.5 * slot
    return pd.DataFrame(W, index=p.dates, columns=cols)


def share_class(
    p: ph.Panel, L: int = 60, entry: float = 2.0, exit_: float = 0.5, stop: float = 4.0, max_hold: int = 20
) -> pd.DataFrame:
    """Same-issuer share classes: z of log price ratio vs its L-day mean; 1:1 dollar legs."""
    c = p.close
    dv = (c * p.volume).rolling(60, min_periods=40).median()
    jumpy = (c.pct_change(fill_method=None).abs() > 0.20).rolling(20, min_periods=1).max() > 0
    W = pd.DataFrame(0.0, index=p.dates, columns=c.columns)
    slot = 1.0 / len(ph.SHARE_CLASS_PAIRS)
    for a, b in ph.SHARE_CLASS_PAIRS:
        if a not in c or b not in c:
            continue
        x = np.log(c[a] / c[b])
        z = ((x - x.rolling(L, min_periods=L).mean()) / x.rolling(L, min_periods=L).std()).values
        ok = ((dv[a] >= 5e6) & (dv[b] >= 5e6) & ~jumpy[a] & ~jumpy[b]).values
        pos, held = 0, 0
        wa = np.zeros(len(x))
        for d in range(len(x)):
            if not ok[d] or not np.isfinite(z[d]):
                pos, held = 0, 0
                continue
            if pos == 0:
                if entry < abs(z[d]) < stop:
                    pos, held = (-1 if z[d] > 0 else 1), 0
            else:
                held += 1
                if abs(z[d]) < exit_ or abs(z[d]) > stop or held >= max_hold:
                    pos, held = 0, 0
            wa[d] = pos
        W[a] += wa * 0.5 * slot
        W[b] -= wa * 0.5 * slot
    return W


def coint_classic(
    p: ph.Panel,
    n_pairs: int = 20,
    form: int = 252,
    trade: int = 63,
    entry: float = 2.0,
    exit_: float = 0.5,
    stop: float = 4.0,
    min_corr: float = 0.6,
) -> pd.DataFrame:
    """The owner's design made honest: candidates = mutual top-10 residual peers (corr >= 0.6),
    Engle-Granger p < 0.05 and OU half-life 3-20 days on the formation window; beta and spread
    mean/std fixed from formation; three overlapping quarterly portfolios."""
    import strat_a
    from statsmodels.tsa.stattools import coint

    pm = strat_a.peer_model(p)
    u = pm["u"].values
    C = np.log(p.close.values)
    cols = pm["cols"]
    n_days = len(p.dates)
    W = np.zeros((n_days, len(cols)))
    n_port = trade // 21
    slot = 1.0 / n_port / n_pairs
    for me, (idx, peer_ix, pc) in pm["peers"].items():
        i0 = p.dates.get_loc(me)
        pos_of = {c: k for k, c in enumerate(idx)}
        cand = set()
        for k, a in enumerate(idx):
            for j, b in enumerate(peer_ix[k]):
                if pc[k, j] >= min_corr and b in pos_of and a in peer_ix[pos_of[b]]:
                    cand.add((min(a, b), max(a, b)))
        scored = []
        for a, b in cand:
            ya, xb = C[i0 - form + 1 : i0 + 1, a], C[i0 - form + 1 : i0 + 1, b]
            if not (np.isfinite(ya).all() and np.isfinite(xb).all()):
                continue
            pval = coint(ya, xb)[1]
            if pval >= 0.05:
                continue
            beta = np.polyfit(xb, ya, 1)[0]
            s = ya - beta * xb
            ds, sl = np.diff(s), s[:-1] - s[:-1].mean()
            phi = (sl @ ds) / (sl @ sl)
            hl = -np.log(2) / np.log(1 + phi) if -1 < phi < 0 else np.inf
            if 3 <= hl <= 20 and 0.2 <= beta <= 5:
                scored.append((pval, a, b, beta, s.mean(), s.std()))
        for _pval, a, b, beta, mu, sd in sorted(scored)[:n_pairs]:
            pos = 0
            for d in range(i0 + 1, min(i0 + trade + 1, n_days)):
                if not (u[d, a] and u[d, b]) or not np.isfinite(C[d, a] + C[d, b]):
                    pos = 0
                    continue
                z = (C[d, a] - beta * C[d, b] - mu) / sd
                if pos == 0 and entry < abs(z) < stop:
                    pos = -1 if z > 0 else 1
                elif pos != 0 and (abs(z) < exit_ or abs(z) > stop or np.sign(z) == pos):
                    pos = 0
                if d == i0 + trade:
                    pos = 0
                if pos != 0:
                    W[d, a] += pos * slot / (1 + beta)
                    W[d, b] -= pos * slot * beta / (1 + beta)
    return pd.DataFrame(W, index=p.dates, columns=cols)
