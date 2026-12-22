"""Shared helpers for the rv2 relative-value round: data access, holdout lock, book metrics, trial ledger."""

from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("RV2_CACHE", "/tmp/rv2cache"))
HOLDOUT_START = pd.Timestamp("2024-01-01")
N_PROJECT_TRIALS = 705
TRIAL_SR_SD = 0.40
UA = {"User-Agent": "Mozilla/5.0"}
SEC_UA = {"User-Agent": "statarb-research research@example.com"}
ALPACA_DATA = "https://data.alpaca.markets/v2/stocks/bars"


def holdout_allowed() -> bool:
    """The 2024+ window is readable only when the one-shot holdout script sets RV2_HOLDOUT=1."""
    return os.environ.get("RV2_HOLDOUT") == "1"


def cut(df: pd.DataFrame | pd.Series) -> Any:
    """Drop every row dated in the locked holdout unless the holdout run is active."""
    if holdout_allowed():
        return df
    return df[df.index < HOLDOUT_START]


# ---------------------------------------------------------------- Yahoo (ETFs, ^IRX)


def yahoo(symbol: str, start: str = "1995-01-01") -> pd.DataFrame:
    """Daily close and adjusted close from Yahoo's chart API, cached whole, holdout-cut on every read."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"y_{symbol.replace('^', '_')}.parquet"
    if not path.exists():
        p1, p2 = int(pd.Timestamp(start).timestamp()), int(time.time())
        url = (
            f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?period1={p1}&period2={p2}"
            "&interval=1d&events=div%2Csplit&includeAdjustedClose=true"
        )
        js: dict[str, Any] = {}
        for attempt in range(5):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                    js = json.load(r)
                break
            except (urllib.error.URLError, TimeoutError):
                time.sleep(2**attempt)
        res = js["chart"]["result"][0]
        q = res["indicators"]["quote"][0]
        adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose") or q["close"]
        idx = (
            pd.to_datetime(res["timestamp"], unit="s", utc=True)
            .tz_convert("America/New_York")
            .tz_localize(None)
            .normalize()
        )
        df = pd.DataFrame({"close": q["close"], "adjclose": adj}, index=idx)
        df = df[~df.index.duplicated(keep="last")].dropna()
        df.to_parquet(path)
    return cut(pd.read_parquet(path))


def tbill_daily() -> pd.Series:
    """Daily T-bill return from ^IRX (annualised discount yield in percent), applied with a one-day lag."""
    irx = yahoo("^IRX")["close"]
    return (irx.shift(1) / 100 / 252).rename("cash")


# ---------------------------------------------------------------- Alpaca bars (incl. delisted)


def _alpaca_headers() -> dict[str, str]:
    return {
        "APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"],
        "APCA-API-SECRET-KEY": os.environ["ALPACA_API_SECRET"],
    }


def _alpaca_get(url: str, params: dict[str, Any]) -> dict[str, Any]:
    for attempt in range(8):
        r = requests.get(url, headers=_alpaca_headers(), params=params, timeout=90)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(min(2**attempt, 30))
            continue
        r.raise_for_status()
        out: dict[str, Any] = r.json()
        return out
    raise RuntimeError(f"Alpaca request failed: {params}")


def alpaca_bars(
    symbols: list[str], start: str, end: str, adjustment: str, asof: str | None = None
) -> pd.DataFrame:
    """Daily SIP bars for many symbols; `asof` maps a renamed/delisted symbol as of that date."""
    rows: list[dict[str, Any]] = []
    for i in range(0, len(symbols), 100):
        params: dict[str, Any] = {
            "symbols": ",".join(symbols[i : i + 100]),
            "timeframe": "1Day",
            "start": start,
            "end": end,
            "adjustment": adjustment,
            "feed": "sip",
            "limit": 10000,
        }
        if asof:
            params["asof"] = asof
        token = None
        while True:
            if token:
                params["page_token"] = token
            js = _alpaca_get(ALPACA_DATA, params)
            for sym, bars in (js.get("bars") or {}).items():
                for b in bars:
                    rows.append(
                        {"sym": sym, "t": b["t"][:10], "c": b["c"], "v": b["v"], "vw": b.get("vw", b["c"])}
                    )
            token = js.get("next_page_token")
            if not token:
                break
        params.pop("page_token", None)
    df = pd.DataFrame(rows)
    if not df.empty:
        df["t"] = pd.to_datetime(df["t"])
    return df


def cached_alpaca(
    name: str,
    symbols: list[str],
    start: str,
    end: str,
    adjustment: str,
    asof_by_sym: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Cache whole downloads under CACHE; apply the holdout cut on read. Returns long frame sym,t,c,v,vw."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"a_{name}_{adjustment}.parquet"
    if not path.exists():
        parts = [alpaca_bars([s for s in symbols if not (asof_by_sym or {}).get(s)], start, end, adjustment)]
        for sym, asof in (asof_by_sym or {}).items():
            if asof:
                parts.append(alpaca_bars([sym], start, end, adjustment, asof=asof))
        df = pd.concat([p for p in parts if not p.empty], ignore_index=True)
        df = df.drop_duplicates(["sym", "t"])
        df.to_parquet(path)
    df = pd.read_parquet(path)
    if not holdout_allowed():
        df = df[df["t"] < HOLDOUT_START]
    return df


# ---------------------------------------------------------------- metrics


def sharpe(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() / x.std() * math.sqrt(252)) if x.std() > 0 else float("nan")


def dsr(ex: pd.Series, n_trials: int = N_PROJECT_TRIALS) -> float:
    """Bailey & Lopez de Prado deflated Sharpe on daily excess returns; O(n) in the series length."""
    ex = ex.dropna()
    nd = NormalDist()
    n, sr = len(ex), ex.mean() / ex.std()
    g3 = float(((ex - ex.mean()) ** 3).mean() / ex.std() ** 3)
    g4 = float(((ex - ex.mean()) ** 4).mean() / ex.std() ** 4)
    sd = TRIAL_SR_SD / math.sqrt(252)
    em = 0.5772156649
    if n_trials > 1:
        sr0 = sd * ((1 - em) * nd.inv_cdf(1 - 1 / n_trials) + em * nd.inv_cdf(1 - 1 / (n_trials * math.e)))
    else:
        sr0 = 0.0
    z = (sr - sr0) * math.sqrt(n - 1) / math.sqrt(max(1e-12, 1 - g3 * sr + (g4 - 1) / 4 * sr**2))
    return float(nd.cdf(z))


def book_stats(r: pd.Series, spy: pd.Series, cash: pd.Series, n_family: int) -> dict[str, Any]:
    """Book vs SPY: CAGR, Sharpe, drawdown, CAPM alpha and t, deflated Sharpe, pre-registered gates."""
    r = r.dropna()
    spy, c = spy.reindex(r.index).fillna(0.0), cash.reindex(r.index).fillna(0.0)
    yrs = len(r) / 252
    eq, seq = (1 + r).cumprod(), (1 + spy).cumprod()
    ex, sx = r - c, spy - c
    beta = float(np.cov(ex, sx)[0, 1] / sx.var())
    resid = ex - beta * sx
    out: dict[str, Any] = {
        "start": str(r.index[0].date()),
        "end": str(r.index[-1].date()),
        "cagr": float(eq.iloc[-1] ** (1 / yrs) - 1),
        "sharpe": sharpe(ex),
        "maxdd": float((eq / eq.cummax() - 1).min()),
        "spy_cagr": float(seq.iloc[-1] ** (1 / yrs) - 1),
        "spy_sharpe": sharpe(sx),
        "spy_maxdd": float((seq / seq.cummax() - 1).min()),
        "beta": beta,
        "alpha_ann": float(resid.mean() * 252),
        "alpha_t": float(resid.mean() / resid.std() * math.sqrt(len(resid))),
        "dsr_project": dsr(ex),
        "dsr_family": dsr(ex, n_family),
    }
    out["gates"] = {
        "sharpe_plus_0.15": out["sharpe"] >= out["spy_sharpe"] + 0.15,
        "alpha_t_ge_2": out["alpha_t"] >= 2.0,
        "dd_within_10pt": out["maxdd"] >= out["spy_maxdd"] - 0.10,
    }
    out["finalist"] = all(out["gates"].values())
    return out


def sleeve_stats(s: pd.Series, spy_ex: pd.Series) -> dict[str, Any]:
    """Stand-alone stats of an excess-return sleeve: Sharpe, mean, vol, SPY correlation, positive years."""
    s = s.dropna()
    yearly = s.groupby(s.index.year).sum()
    return {
        "sharpe": sharpe(s),
        "ann_ret": float(s.mean() * 252),
        "ann_vol": float(s.std() * math.sqrt(252)),
        "corr_spy": float(s.corr(spy_ex.reindex(s.index))),
        "years_pos": f"{int((yearly > 0).sum())}/{len(yearly)}",
        "by_year": {int(k): round(float(v), 4) for k, v in yearly.items()},
    }


def log_trial(rec: dict[str, Any]) -> None:
    """Append one trial to the round ledger (every variant run is logged, pass or fail)."""
    rec = {"ts": pd.Timestamp.now(tz="UTC").isoformat(), "holdout": holdout_allowed(), **rec}
    path = ROOT / "trials.jsonl"
    if path.exists():
        # a re-run of the same trial is a reproduction, not a new trial: keep the first record only
        prior = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        key = (rec["family"], rec["trial"], rec["holdout"])
        if any((p["family"], p["trial"], p["holdout"]) == key and "superseded" not in p for p in prior):
            return
    with open(path, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")
