"""Pairs research harness: point-in-time S&P 500 universe, realistic costs, walk-forward, ledger.

Rules enforced here (see PREREGISTRATION.md):
  * Search loads data < 2024-01-01 only. load(holdout=True) is called once, for finalists.
  * Universe = S&P 500 members as of the prior month-end, liquidity filters on trailing data.
  * Decision at close t. Fills: "open" (open t+1 -> open t+2, headline), "close_next"
    (close t+1 -> close t+2, robustness), "same_close" (close t -> close t+1, gross upper bound),
    "oc_gap" (weights indexed t use open t, held open t -> close t).
  * Costs: per-side bps from an Abdi-Ranaldo spread estimate (floor 3bp, cap 25bp) + 1bp
    adverse selection + 0.15bp fees; borrow 0.5%/yr on shorts; idle cash earns nothing.
  * Delisting mid-position: exit at the last close; a crash delisting (20d return < -40%) costs
    longs 100% and shorts 1%.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LEDGER = ROOT / "ledger.jsonl"
OOS_DIR = ROOT / "oos"
HOLDOUT_START = pd.Timestamp("2024-01-01")
TEST_YEARS = list(range(2017, 2024))
TD = 252
GC_BORROW = 0.005
FEE_BPS = 0.15
ADVERSE_BPS = 1.0
SHARE_CLASS_PAIRS = [
    ("GOOG", "GOOGL"),
    ("FOX", "FOXA"),
    ("NWS", "NWSA"),
    ("UA", "UAA"),
    ("DISCA", "DISCK"),
    ("LEN", "LEN.B"),
    ("BF.A", "BF.B"),
    ("HEI", "HEI.A"),
    ("Z", "ZG"),
    ("LBTYA", "LBTYK"),
    ("LSXMA", "LSXMK"),
    ("CWEN", "CWEN.A"),
    ("BRK.A", "BRK.B"),
    ("LBRDA", "LBRDK"),
    ("FWONA", "FWONK"),
]
# less liquid class of same-issuer duplicates inside the S&P 500, dropped from the stock universe
DUP_CLASS_DROP = {
    "GOOG",
    "FOX",
    "NWS",
    "UA",
    "DISCK",
    "BF.A",
    "LEN.B",
    "HEI.A",
    "ZG",
    "LBTYK",
    "BRK.A",
    "LBRDA",
    "FWONA",
    "CWEN.A",
    "LSXMK",
}


@dataclass
class Panel:
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    member: pd.DataFrame  # bool, S&P 500 member (prior month-end), applied causally
    last_bar: pd.Series  # last date with a bar, per ticker
    extra: dict = field(default_factory=dict)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.close.index

    def truncate(self, end: pd.Timestamp) -> Panel:
        """Data up to `end` only, as if today were `end` (for look-ahead checks)."""
        f = lambda x: x.loc[:end]  # noqa: E731
        lb = self.last_bar.where(self.last_bar <= end)
        # a name still trading after `end` must look alive, not delisted
        return Panel(
            f(self.open),
            f(self.high),
            f(self.low),
            f(self.close),
            f(self.volume),
            f(self.member),
            lb.fillna(end),
            {},
        )


def _membership(dates: pd.DatetimeIndex, tickers: list[str]) -> pd.DataFrame:
    hist = pd.read_csv(DATA / "sp500_hist.csv", parse_dates=["date"]).sort_values("date")
    month_ends = pd.date_range(dates[0] - pd.offsets.MonthEnd(2), dates[-1], freq="ME")
    rows = {}
    for me in month_ends:
        snap = hist[hist.date <= me]
        if snap.empty:
            continue
        rows[me] = set(snap.iloc[-1].tickers.split(","))
    m = pd.DataFrame(False, index=dates, columns=tickers)
    col = {t: i for i, t in enumerate(tickers)}
    arr = np.zeros(m.shape, dtype=bool)
    for i, d in enumerate(dates):
        mem = rows.get(d.replace(day=1) - pd.Timedelta(days=1))
        if mem is None:
            continue
        for t in mem:
            j = col.get(t)
            if j is not None:
                arr[i, j] = True
    return pd.DataFrame(arr, index=dates, columns=tickers)


def load(holdout: bool = False) -> Panel:
    df = pd.concat(
        [pd.read_parquet(DATA / "alpaca_daily.parquet"), pd.read_parquet(DATA / "alpaca_extra.parquet")]
    ).drop_duplicates(["sym", "t"])
    if not holdout:
        df = df[df.t < HOLDOUT_START]
    piv = {k: df.pivot(index="t", columns="sym", values=k).sort_index() for k in "ohlcv"}
    spy_days = piv["c"]["SPY"].dropna().index
    piv = {k: v.reindex(spy_days) for k, v in piv.items()}
    last_bar = piv["c"].apply(lambda s: s.last_valid_index())
    first_bar = piv["c"].apply(lambda s: s.first_valid_index())
    # forward-fill only internal gaps (halts); never past the last bar
    alive = pd.DataFrame(
        {t: (spy_days >= first_bar[t]) & (spy_days <= last_bar[t]) for t in piv["c"].columns}, index=spy_days
    )
    c = piv["c"].ffill().where(alive)
    o = piv["o"].fillna(c).where(alive)
    h = piv["h"].fillna(c).where(alive)
    lo = piv["l"].fillna(c).where(alive)
    v = piv["v"].fillna(0.0).where(alive)
    tickers = list(c.columns)
    mem = _membership(spy_days, tickers)
    if not holdout:
        last_bar = last_bar.where(last_bar < spy_days[-1])  # alive at end of search = not delisted
        last_bar = last_bar.fillna(spy_days[-1])
    return Panel(o, h, lo, c, v, mem, last_bar, {"first_bar": first_bar})


# ---------------------------------------------------------------- universe and costs
def half_spread_bps(p: Panel, window: int = 60) -> pd.DataFrame:
    """Abdi-Ranaldo (2017) close-high-low spread estimator; value at t uses data <= t."""
    c = np.log(p.close)
    eta = (np.log(p.high) + np.log(p.low)) / 2
    x = 4 * (c.shift(1) - eta.shift(1)) * (c.shift(1) - eta)
    s2 = x.rolling(window, min_periods=20).mean().clip(lower=0)
    return np.sqrt(s2) / 2 * 1e4


def cost_bps(p: Panel, floor: float = 3.0, cap: float = 25.0) -> pd.DataFrame:
    hs = half_spread_bps(p).clip(lower=floor, upper=cap).fillna(cap)
    return hs + ADVERSE_BPS + FEE_BPS


def universe(p: Panel, min_price: float = 5.0, min_dv: float = 25e6) -> pd.DataFrame:
    """Tradable S&P 500 names at close t (bool). Liquidity checked at month-end, applied next month."""
    dv = (p.close * p.volume).rolling(60, min_periods=40).median()
    month_end = p.dates.to_series().groupby(p.dates.to_period("M")).transform("max") == p.dates
    ok = ((dv >= min_dv) & (p.close >= min_price)).astype(float)
    liq = ok[month_end.values].reindex(p.dates).ffill().shift(1)
    liq = liq.fillna(0.0).astype(bool)
    ret = p.close.pct_change(fill_method=None)
    jumpy = (ret.abs() > 0.20).rolling(20, min_periods=1).max().fillna(1.0).astype(bool)
    hist = p.close.notna().cumsum() >= 252
    u = p.member & liq & ~jumpy & hist & p.close.notna()
    drop = [
        t
        for t in u.columns
        if t in DUP_CLASS_DROP or t in {"SPY", "QQQ", "IWM", "DIA", "MDY"} or t.startswith("XL")
    ]
    u[drop] = False
    return u


def shortable(p: Panel) -> pd.DataFrame:
    """Hard-to-borrow proxy (causal): price < $5, >50% below 52w high, top-decile 60d vol."""
    ret = p.close.pct_change(fill_method=None)
    vol = ret.rolling(60, min_periods=40).std()
    vol_rank = vol.rank(axis=1, pct=True)
    hi = p.close.rolling(252, min_periods=60).max()
    htb = (p.close < 5) | (p.close < 0.5 * hi) | (vol_rank > 0.9)
    return ~htb & p.close.notna()


# ---------------------------------------------------------------- backtest
def _period_returns(p: Panel, fill: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per decision date t, and a flag for crash-delisting in that period."""
    c, o = p.close, p.open
    if fill == "same_close":
        start, end = c, c.shift(-1)
    elif fill == "open":
        start, end = o.shift(-1), o.shift(-2)
    elif fill == "close_next":
        start, end = c.shift(-1), c.shift(-2)
    elif fill == "oc_gap":
        start, end = o, c
    elif fill == "oc_5m":
        # entry at the 09:35-09:40 VWAP (scaled to the daily open), exit at the close
        ratio = p.extra["entry_ratio"].reindex(index=o.index, columns=o.columns)
        start, end = o * ratio, c
    else:
        raise ValueError(fill)
    r = end / start - 1
    # terminal delisting inside the period: exit at the last close
    last_close = c.ffill()
    if fill in ("oc_gap", "oc_5m"):
        return r, pd.DataFrame(False, index=r.index, columns=r.columns)
    fallback_end = {
        "same_close": last_close,
        "open": last_close.shift(-1),
        "close_next": last_close.shift(-1),
    }[fill]
    delist = r.isna() & start.notna()
    r = r.where(~delist, fallback_end / start - 1)
    r20 = c.ffill() / c.ffill().shift(20) - 1
    crash = delist & (r20 < -0.40)
    return r, crash


@dataclass
class BTResult:
    net: pd.Series
    gross: pd.Series
    cost: pd.Series
    turnover: pd.Series
    weights: pd.DataFrame


def backtest(
    p: Panel,
    w: pd.DataFrame,
    fill: str = "open",
    cost_mult: float = 1.0,
    flat_bps: float | None = None,
    costs: pd.DataFrame | None = None,
    borrow: float = GC_BORROW,
    extra_borrow: dict | None = None,
) -> BTResult:
    """Net daily returns indexed by the date the decision was made (t).

    Returns for decision t accrue over the fill period; turnover is |w_t - w_{t-1}|."""
    w = w.reindex(index=p.dates, columns=p.close.columns).fillna(0.0)
    r, crash = _period_returns(p, fill)
    tradable = r.notna()
    w = w.where(tradable, 0.0)
    pnl_mat = w * r.fillna(0.0)
    # crash delisting: longs lose 100%, shorts pay 1%
    pnl_mat = pnl_mat.where(~crash, np.where(w > 0, -w, -w.abs() * 0.01))
    gross_pnl = pnl_mat.sum(axis=1)
    if fill in ("oc_gap", "oc_5m"):
        turnover = 2 * w.abs()
    else:
        turnover = w.diff().abs().fillna(w.abs())
    if flat_bps is not None:
        cb = pd.DataFrame(flat_bps, index=w.index, columns=w.columns)
    else:
        cb = costs if costs is not None else cost_bps(p)
        cb = cb.reindex(index=w.index, columns=w.columns).fillna(25.0)
    tc = (turnover * cb * cost_mult / 1e4).sum(axis=1)
    b = pd.Series(borrow, index=w.columns)
    if extra_borrow:
        for k, v in extra_borrow.items():
            if k in b:
                b[k] = v
    days = 0.0 if fill in ("oc_gap", "oc_5m") else 1.0
    short_cost = (w.clip(upper=0).abs() * b / TD).sum(axis=1) * days * cost_mult
    net = gross_pnl - tc - short_cost
    return BTResult(net, gross_pnl, tc, turnover.sum(axis=1), w)


# ---------------------------------------------------------------- metrics
def _rf(index: pd.DatetimeIndex) -> pd.Series:
    """T-bill daily rate from BIL total return (search data only; approx)."""
    return pd.Series(0.0, index=index)


def metrics(r: pd.Series, spy: pd.Series | None = None) -> dict:
    r = r.dropna()
    if len(r) < 20 or r.std() == 0:
        return {"sharpe": 0.0, "n": len(r)}
    eq = (1 + r).cumprod()
    yrs = len(r) / TD
    out = {
        "sharpe": float(r.mean() / r.std() * math.sqrt(TD)),
        "ann_ret": float(r.mean() * TD),
        "cagr": float(eq.iloc[-1] ** (1 / yrs) - 1),
        "vol": float(r.std() * math.sqrt(TD)),
        "maxdd": float((eq / eq.cummax() - 1).min()),
        "skew": float(stats.skew(r)),
        "kurt": float(stats.kurtosis(r, fisher=False)),
        "n": len(r),
    }
    if spy is not None:
        s = spy.reindex(r.index).fillna(0.0)
        out["corr_spy"] = float(np.corrcoef(r, s)[0, 1])
        out["beta_spy"] = float(np.cov(r, s)[0, 1] / s.var())
    return out


def yearly(r: pd.Series) -> dict:
    return {int(y): round(float((1 + g).prod() - 1), 4) for y, g in r.groupby(r.index.year)}


def yearly_sharpe(r: pd.Series) -> dict:
    return {
        int(y): round(float(g.mean() / g.std() * math.sqrt(TD)), 2) if g.std() > 0 else 0.0
        for y, g in r.groupby(r.index.year)
    }


def deflated_sharpe(
    sr_ann: float, n_obs: int, n_trials: int, sr_var_ann: float, skew: float = 0.0, kurt: float = 3.0
) -> float:
    """Bailey & Lopez de Prado (2014) deflated Sharpe. Inputs annualised, converted to daily."""
    g = 0.5772156649
    sr = sr_ann / math.sqrt(TD)
    var = sr_var_ann / TD
    n = max(n_trials, 2)
    sr0 = math.sqrt(var) * ((1 - g) * stats.norm.ppf(1 - 1 / n) + g * stats.norm.ppf(1 - 1 / (n * math.e)))
    den = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr * sr, 1e-12))
    return float(stats.norm.cdf((sr - sr0) * math.sqrt(n_obs - 1) / den))


def psr(sr_ann: float, n_obs: int, bench_ann: float, skew: float = 0.0, kurt: float = 3.0) -> float:
    sr, b = sr_ann / math.sqrt(TD), bench_ann / math.sqrt(TD)
    den = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr * sr, 1e-12))
    return float(stats.norm.cdf((sr - b) * math.sqrt(n_obs - 1) / den))


# ---------------------------------------------------------------- look-ahead
def check_lookahead(fn, p: Panel, params: dict, cuts: tuple[str, ...] = ("2018-06-29", "2021-09-30")) -> None:
    full = fn(p, **params).reindex(columns=p.close.columns).fillna(0.0)
    for cut in map(pd.Timestamp, cuts):
        part = fn(p.truncate(cut), **params).reindex(columns=p.close.columns).fillna(0.0)
        common = part.index[part.index <= cut]
        diff = (full.loc[common] - part.loc[common]).abs().max(axis=1)
        if diff.max() > 1e-9:
            raise AssertionError(
                f"LOOK-AHEAD before {cut.date()}: max diff {diff.max():.3g} "
                f"first bad {diff[diff > 1e-9].index[0].date()}"
            )


# ---------------------------------------------------------------- walk-forward + ledger
def evaluate(
    fn,
    grid: list[dict],
    *,
    name: str,
    family: str,
    hypothesis: str,
    p: Panel,
    fill: str = "open",
    cost_kw: dict | None = None,
    check: bool = True,
    note: str = "",
) -> dict:
    """Walk-forward over test years 2017..2023: each year uses the grid point with the best
    Sharpe on all prior net returns (2017 uses grid[0]). Every grid point is a ledger trial."""
    t0 = time.time()
    if check:
        check_lookahead(fn, p, grid[0])
    cost_kw = cost_kw or {}
    res_by = {}
    for i, g in enumerate(grid):
        w = fn(p, **g)
        res_by[i] = backtest(p, w, fill=fill, **cost_kw)
    R = pd.DataFrame({i: b.net for i, b in res_by.items()}).loc["2016-01-01":"2023-12-31"]
    chosen, parts = {}, []
    for y in TEST_YEARS:
        train = R.loc["2016-01-01" : f"{y - 1}-12-31"]
        if y == TEST_YEARS[0] or len(train) < 120:
            best = 0
        else:
            sh = train.mean() / train.std().replace(0, np.nan)
            best = int(sh.fillna(-9).idxmax())
        chosen[y] = best
        parts.append(R.loc[f"{y}-01-01" : f"{y}-12-31", best])
    oos = pd.concat(parts)
    spy = _period_returns(p, fill)[0]["SPY"]  # same holding period as the strategy
    m = metrics(oos, spy)
    grid_sh = [round(metrics(R[c].loc["2017":])["sharpe"], 3) for c in R.columns]
    gross_parts = pd.concat([res_by[chosen[y]].gross.loc[str(y)] for y in TEST_YEARS])
    turnover = pd.concat([res_by[chosen[y]].turnover.loc[str(y)] for y in TEST_YEARS])
    res = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "family": family,
        "name": name,
        "hypothesis": hypothesis,
        "note": note,
        "fill": fill,
        "cost_kw": str(cost_kw),
        "n_trials": len(grid),
        "grid": grid,
        "oos": {k: round(v, 4) for k, v in m.items()},
        "oos_gross_sharpe": round(metrics(gross_parts)["sharpe"], 3),
        "avg_daily_turnover": round(float(turnover.mean()), 4),
        "oos_yearly": yearly(oos),
        "oos_yearly_sharpe": yearly_sharpe(oos),
        "years_positive": int(sum(v > 0 for v in yearly(oos).values())),
        "chosen": {y: i for y, i in chosen.items()},
        "grid_sharpes_2017_2023": grid_sh,
        "secs": round(time.time() - t0, 1),
    }
    with open(LEDGER, "a") as f:
        f.write(json.dumps(res, default=str) + "\n")
    OOS_DIR.mkdir(exist_ok=True)
    oos.to_frame("r").to_parquet(OOS_DIR / f"{family}__{name}.parquet")
    print(
        json.dumps(
            {
                k: res[k]
                for k in [
                    "name",
                    "oos",
                    "oos_gross_sharpe",
                    "avg_daily_turnover",
                    "oos_yearly",
                    "years_positive",
                    "chosen",
                    "grid_sharpes_2017_2023",
                ]
            },
            default=str,
        )
    )
    res["_oos"] = oos
    res["_res"] = res_by
    return res
