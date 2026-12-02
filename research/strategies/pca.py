"""Factor-residual statistical arbitrage on large-cap stocks (Avellaneda & Lee 2010 style).

Hypothesis: each stock's return = common factor(s) + idiosyncratic residual. Liquidity- and
order-flow-driven over-reactions push the cumulative residual away from its OU equilibrium;
it reverts over ~1-4 weeks. Trade the s-score of that cumulative residual (short if s > s_open,
long if s < -s_open, exit when |s| < s_close), hedged to be dollar- and factor-neutral.

Two factor models:
  kind="sector": residual vs the stock's own sector ETF (hedge = -beta * position in that ETF).
  kind="pca":    residual after top-k PCA eigenportfolios of standardised stock returns
                 (hedge = project stock weights onto the null space of factor exposures + $-neutral).

Causality: at each month-end t0 the window [t0-W+1, t0] is used to fit betas / eigenvectors and
the OU parameters (m, sigma_eq, kappa). Those are applied to days [t0, next month-end). The
cumulative residual is continued daily with the fixed betas, so the s-score at t uses data <= t.
Stocks without a complete window, or with kappa < kappa_min (AL's 8.4, not tuned), are not traded.
"""
import sys; sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from harness import evaluate, TRADING_DAYS
from universe import STOCKS

SECTOR_OF = {}
for etf, names in {
    "XLF": "JPM BAC WFC GS MS C BLK SCHW USB PNC AXP TRV CB ALL PGR MET PRU AFL AIG",
    "XLE": "XOM CVX COP SLB EOG PSX VLO OXY HAL DVN",
    "XLV": "JNJ UNH PFE ABBV MRK TMO ABT DHR BMY AMGN GILD",
    "XLU": "NEE DUK SO D AEP EXC SRE PEG XEL WEC ES ETR",
    "XLI": "HON MMM GE EMR ETN PH ITW DOV GWW CAT DE UNP UPS LMT RTX BA",
    "VNQ": "PLD AMT EQIX PSA SPG O EQR AVB",
    "XLP": "KO PEP PG WMT COST CL KMB MO PM",
    "XLY": "AMZN HD LOW NKE SBUX TGT MCD F GM DIS NFLX",
    "XLB": "LIN APD SHW ECL NEM FCX DOW NUE",
    "XLK": "AAPL MSFT NVDA INTC CSCO ORCL IBM TXN QCOM ADBE CRM GOOGL META",
}.items():
    for t in names.split():
        SECTOR_OF[t] = etf
# T, VZ, CMCSA have no communication-services ETF in the universe -> excluded in sector mode.


def _build(d, kind="sector", W=252, s_open=1.25, s_close=0.5, k=3, gross=1.0, kappa_min=8.4):
    close = d.close
    ret = close / close.shift(1) - 1
    cols = list(close.columns)
    col_idx = {c: i for i, c in enumerate(cols)}
    if kind == "sector":
        names = [t for t in STOCKS if t in col_idx and t in SECTOR_OF]
        etf_of = {t: SECTOR_OF[t] for t in names}
        etf_cols = np.array([col_idx[etf_of[t]] for t in names])
        E = ret[[etf_of[t] for t in names]].to_numpy(float)   # T x N sector ETF returns
    elif kind == "pca":
        names = [t for t in STOCKS if t in col_idx]
    else:
        raise ValueError(kind)
    R = ret[names].to_numpy(float)                            # T x N stock returns
    T, N = R.shape
    stock_cols = np.array([col_idx[t] for t in names])
    out = np.zeros((T, len(cols)))
    idx = close.index

    month_last = pd.Series(np.arange(T), index=idx).groupby(idx.to_period("M")).max().to_numpy()
    refits = [int(t) for t in month_last if t >= W]
    p = np.zeros(N)                                           # positions: -1, 0, +1

    for j, t0 in enumerate(refits):
        t1 = refits[j + 1] if j + 1 < len(refits) else T
        win = slice(t0 - W + 1, t0 + 1)
        Rw = R[win]
        elig = np.isfinite(Rw).all(0)
        if kind == "sector":
            Ew = E[win]
            elig &= np.isfinite(Ew).all(0)
        if elig.sum() < (3 if kind == "sector" else k + 5):
            ok = np.zeros(N, bool)
            m = sig_eq = Xend = np.zeros(N)
            fit = None
        else:
            Rw0 = np.where(elig, Rw, 0.0)
            if kind == "sector":
                Ew0 = np.where(elig, Ew, 0.0)
                mu_r, mu_e = Rw0.mean(0), Ew0.mean(0)
                dr, de = Rw0 - mu_r, Ew0 - mu_e
                var_e = (de * de).sum(0)
                ok_b = elig & (var_e > 0)
                beta = np.where(ok_b, (dr * de).sum(0) / np.where(var_e > 0, var_e, 1.0), 0.0)
                resid_w = np.where(elig, dr - beta * de, 0.0)
                fit = dict(mu_r=mu_r, mu_e=mu_e, beta=beta)
            else:
                mu_r = Rw0.mean(0)
                sd = Rw0.std(0, ddof=1)
                sd = np.where(elig & (sd > 0), sd, 1.0)
                Z = np.where(elig, (Rw0 - mu_r) / sd, 0.0)
                el = np.flatnonzero(elig)
                Ze = Z[:, el]
                C = Ze.T @ Ze / (W - 1)
                _, evecs = np.linalg.eigh(C)
                V = np.zeros((N, k)); V[el] = evecs[:, -k:]   # top-k eigenvectors (full index)
                Fw = Ze @ V[el]                                 # W x k factor returns
                Bm = np.linalg.solve(Fw.T @ Fw, Fw.T @ Ze)      # k x n_e exposures (z-space)
                B = np.zeros((k, N)); B[:, el] = Bm
                resid_w = np.zeros((W, N)); resid_w[:, el] = Ze - Fw @ Bm
                M = np.vstack([B * sd[None, :], elig.astype(float)[None, :]])  # factor + $ rows
                fit = dict(mu_r=mu_r, sd=sd, V=V, B=B, M=M, elig=elig)
            Xw = np.cumsum(resid_w, axis=0)
            x, y = Xw[:-1], Xw[1:]
            xm, ym = x.mean(0), y.mean(0)
            sxx = ((x - xm) ** 2).sum(0)
            b = ((x - xm) * (y - ym)).sum(0) / np.where(sxx > 0, sxx, np.inf)
            a = ym - b * xm
            eps = y - a - b * x
            s_eps = np.sqrt((eps ** 2).sum(0) / (W - 3))
            valid = elig & (b > 0) & (b < 1)
            bb = np.clip(b, 1e-6, 1 - 1e-6)
            kappa = -np.log(bb) * TRADING_DAYS
            m = a / (1 - bb)
            sig_eq = s_eps / np.sqrt(1 - bb ** 2)
            ok = valid & (kappa >= kappa_min) & np.isfinite(sig_eq) & (sig_eq > 0)
            m = np.where(ok, m, 0.0)
            sig_eq = np.where(ok, sig_eq, 1.0)
            Xend = Xw[-1]

        # ---- daily segment [t0, t1): s-score continued with fixed betas / OU params
        X = Xend.copy()
        for t in range(t0, t1):
            if t > t0 and fit is not None:
                rt = np.nan_to_num(R[t], nan=0.0)
                if kind == "sector":
                    et = np.nan_to_num(E[t], nan=0.0)
                    e = (rt - fit["mu_r"]) - fit["beta"] * (et - fit["mu_e"])
                    e = np.where(np.isfinite(R[t]) & np.isfinite(E[t]), e, 0.0)
                else:
                    z = np.where(fit["elig"] & np.isfinite(R[t]), (rt - fit["mu_r"]) / fit["sd"], 0.0)
                    e = z - fit["B"].T @ (fit["V"].T @ z)
                    e = np.where(fit["elig"], e, 0.0)
                X = X + e
            s = (X - m) / sig_eq
            enter_l = ok & (p == 0) & (s < -s_open)
            enter_s = ok & (p == 0) & (s > s_open)
            exit_l = (p == 1) & ((s > -s_close) | ~ok)
            exit_s = (p == -1) & ((s < s_close) | ~ok)
            p = p.copy()
            p[enter_l] = 1.0
            p[enter_s] = -1.0
            p[exit_l | exit_s] = 0.0
            if fit is None:
                continue
            if kind == "sector":
                longs, shorts = p > 0, p < 0
                nL, nS = longs.sum(), shorts.sum()
                if nL and nS:
                    w = np.zeros(N)
                    w[longs] = 0.5 * gross / nL
                    w[shorts] = -0.5 * gross / nS
                    out[t, stock_cols] = w
                    hedge = np.where(w != 0, -fit["beta"] * w, 0.0)
                    np.add.at(out[t], etf_cols, hedge)
            else:
                active = np.flatnonzero(p)
                if len(active) >= k + 2:
                    Ma = fit["M"][:, active]
                    wa = p[active]
                    proj = Ma.T @ np.linalg.pinv(Ma @ Ma.T) @ (Ma @ wa)
                    wadj = wa - proj                      # zero factor & dollar exposure
                    sa = np.abs(wadj).sum()
                    if sa > 0:
                        out[t, stock_cols[active]] = wadj * (gross / sa)
    return pd.DataFrame(out, index=idx, columns=cols)


def sector_resid(d, **p):
    return _build(d, kind="sector", **p)


def pca_resid(d, **p):
    return _build(d, kind="pca", **p)


if __name__ == "__main__":
    HYP_SEC = ("Large-cap stock residuals vs their sector ETF over-revert after liquidity-driven "
               "shocks; OU s-score trading with beta hedge captures reversion without market beta.")
    HYP_PCA = ("Residuals after top-k PCA eigenportfolios (market + industry factors) over-revert; "
               "factor- and dollar-neutral s-score trading captures it. Stocks: survivorship-biased.")
    grid_sec = [{"s_open": so, "s_close": sc} for so in (1.0, 1.25, 1.5) for sc in (0.25, 0.5)]
    grid_pca = [{"k": k, "s_open": so} for k in (3, 5) for so in (1.0, 1.25, 1.5)]
    which = sys.argv[1] if len(sys.argv) > 1 else "sector"
    if which == "sector":
        evaluate(sector_resid, grid_sec, name="sector_ou_sscore", family="pca", agent="pca",
                 hypothesis=HYP_SEC, mode="cc",
                 note="W=252, monthly refit, kappa_min=8.4 fixed, stock gross 1.0 + ETF hedge")
    elif which == "pca":
        evaluate(pca_resid, grid_pca, name="pca_resid_sscore", family="pca", agent="pca",
                 hypothesis=HYP_PCA, mode="cc",
                 note="W=252, monthly refit, kappa_min=8.4 fixed, projected factor+$ neutral, gross 1.0")
