"""Candidate B: short both legs of a daily-reset leveraged bull/bear ETF pair, rebalanced monthly (pre-registered).

Run:  python3 research/carry/levetf_pair.py --split dev
      python3 research/carry/levetf_pair.py --split holdout     (refuses to run twice)

Complexity: one daily pass per pair and per borrow-fee setting, O(n) time and O(n) memory in the number of trading days.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from market_data import tbill_daily_rate, yahoo_cached  # noqa: E402
from stats_util import PROJECT_TRIALS, STUDY_TRIALS, deflated_sharpe, ledger_sharpe_variance, max_drawdown  # noqa: E402

HERE = Path(__file__).resolve().parent
SPLITS = {"dev": ("2010-01-01", "2023-12-31"), "holdout": ("2024-01-01", "2026-12-04")}
PAIR_SETS = {
    "core": {"SPXL_SPXS": ("SPXL", "SPXS"), "UPRO_SPXU": ("UPRO", "SPXU"), "TQQQ_SQQQ": ("TQQQ", "SQQQ")},
    "wave2": {"TNA_TZA": ("TNA", "TZA"), "UDOW_SDOW": ("UDOW", "SDOW"), "SOXL_SOXS": ("SOXL", "SOXS"),
              "FAS_FAZ": ("FAS", "FAZ"), "TMF_TMV": ("TMF", "TMV"), "ERX_ERY": ("ERX", "ERY"),
              "YINN_YANG": ("YINN", "YANG"), "LABU_LABD": ("LABU", "LABD")},
}
PAIRS = PAIR_SETS["core"]
SLIPPAGE = 0.0005          # per side on traded notional at each monthly rebalance
BORROW_GRID = (0.01, 0.03, 0.06, 0.10)
HEADLINE_BORROW = 0.03
LIQUIDATION_FRACTION = 0.30  # book is closed once equity falls below 30% of its peak (amendment 3, see PREREGISTRATION)
TD = 252


def load_returns(tickers: tuple[str, str]) -> tuple[pd.DataFrame, pd.Series]:
    """Daily total returns (adjusted close) for both legs on common dates, and the daily T-bill rate on those dates."""
    cols = {}
    for t in tickers:
        px = yahoo_cached(t)["adjclose"].copy()
        px.index = px.index.normalize()
        cols[t] = px[~px.index.duplicated(keep="last")]
    rets = pd.DataFrame(cols).dropna().pct_change().dropna()
    rf = tbill_daily_rate().reindex(rets.index, method="ffill").bfill() / TD
    return rets, rf


def simulate(rets: pd.DataFrame, rf: pd.Series, borrow: float) -> pd.DataFrame:
    """Equity path of the monthly-rebalanced short pair, net of borrow, slippage; excess over cash on equity.

    Equity E starts at 1. At the first trading day of each month each leg is reset to a short of 0.5 E. Between
    rebalances the dollar short in each leg drifts with the fund. Daily: short P&L = -N_i * r_i; interest on short
    proceeds at (rf - borrow) on total short notional; equity itself earns rf (collateral in bills). Reg T margin
    needs equity >= 1.5 x short notional, which holds with gross 1.0 at rebalance only; drift is flagged below.
    """
    equity = 1.0
    notional = np.zeros(2)
    month = None
    peak = 1.0
    liquidated = False
    out = []
    for date, r in rets.iterrows():
        m = (date.year, date.month)
        cost = 0.0
        if liquidated:                       # a broker would have closed the book; remaining equity sits in bills
            pnl = rf[date] * equity
            out.append((date, pnl / equity, equity + pnl, np.inf, rf[date]))
            equity += pnl
            continue
        if m != month:                       # first trading day of the month: reset legs to 0.5 E each
            target = np.full(2, 0.5 * equity)
            cost = SLIPPAGE * float(np.abs(target - notional).sum())
            notional = target
            month = m
        gross = float(notional.sum())
        pnl = -float(notional @ r.values) + (rf[date] - borrow / TD) * gross + rf[date] * equity - cost
        margin_ratio = equity / gross if gross > 0 else np.inf
        notional = notional * (1 + r.values)  # position value after today's move (short notional grows with the fund)
        equity += pnl
        out.append((date, pnl / (equity - pnl), equity, margin_ratio, rf[date]))
        peak = max(peak, equity)
        if equity < LIQUIDATION_FRACTION * peak:
            liquidated = True
            notional = np.zeros(2)
    res = pd.DataFrame(out, columns=["date", "ret", "equity", "margin_ratio", "rf"]).set_index("date")
    res["excess"] = res.ret - res.rf
    res.attrs["liquidated"] = liquidated
    return res


def summarise(res: pd.DataFrame, spy_ret: pd.Series) -> dict:
    years = (res.index[-1] - res.index[0]).days / 365.25
    growth = float(res.equity.iloc[-1])
    cagr = growth ** (1 / years) - 1 if growth > 0 else -1.0
    rf_cagr = float((1 + res.rf).prod() ** (1 / years) - 1)
    ex = res.excess
    monthly = (1 + res.ret).groupby([res.index.year, res.index.month]).prod() - 1
    spy = spy_ret.reindex(res.index).fillna(0)
    return {
        "cagr": cagr, "cash_cagr": rf_cagr, "excess_cagr": cagr - rf_cagr,
        "sharpe": float(ex.mean() / ex.std() * math.sqrt(TD)) if ex.std() > 0 else float("nan"),
        "maxdd": max_drawdown(res.ret), "spy_maxdd": max_drawdown(spy),
        "worst_month": float(monthly.min()), "worst_day": float(res.ret.min()),
        "min_equity_to_short_ratio": float(res.margin_ratio.min()), "liquidated": bool(res.attrs.get("liquidated", False)),
        "skew": float(stats.skew(ex)), "kurt": float(stats.kurtosis(ex, fisher=False)), "n": int(len(res)),
        "years": round(years, 2),
        "by_year": {int(y): float(v) for y, v in ((1 + res.ret).groupby(res.index.year).prod() - 1).items()},
    }


def breakeven_borrow(rets: pd.DataFrame, rf: pd.Series, spy_ret: pd.Series) -> float:
    """Annual borrow fee at which the excess CAGR over cash is zero (bisection; excess falls monotonically in borrow)."""
    lo, hi = 0.0, 0.60
    if summarise(simulate(rets, rf, lo), spy_ret)["excess_cagr"] <= 0:
        return 0.0
    for _ in range(30):
        mid = (lo + hi) / 2
        if summarise(simulate(rets, rf, mid), spy_ret)["excess_cagr"] > 0:
            lo = mid
        else:
            hi = mid
    return lo


def run(split: str, pair_set: str = "core") -> dict:
    pairs = PAIR_SETS[pair_set]
    start, end = (pd.Timestamp(x) for x in SPLITS[split])
    spy_px = yahoo_cached("SPY")["adjclose"]
    spy_px.index = spy_px.index.normalize()
    spy_ret = spy_px[~spy_px.index.duplicated(keep="last")].pct_change()
    out: dict = {"split": split, "window": [str(start.date()), str(end.date())], "pairs": {}}
    sr_head = {}
    headline_returns = {}
    for name, tickers in pairs.items():
        rets, rf = load_returns(tickers)
        rets, rf = rets.loc[start:end], rf.loc[start:end]
        if len(rets) < 60:
            continue
        per_b = {}
        for b in BORROW_GRID:
            per_b[f"{b:.2f}"] = summarise(simulate(rets, rf, b), spy_ret)
        sim_head = simulate(rets, rf, HEADLINE_BORROW)
        headline_returns[name] = sim_head
        sr_head[name] = per_b[f"{HEADLINE_BORROW:.2f}"]["sharpe"]
        out["pairs"][name] = {"start": str(rets.index[0].date()), "borrow_grid": per_b,
                              "breakeven_borrow": breakeven_borrow(rets, rf, spy_ret)}
    # Equal-weight average of the pairs' daily returns on dates where all pairs exist.
    if len(headline_returns) > 1:
        idx = None
        for s in headline_returns.values():
            idx = s.index if idx is None else idx.intersection(s.index)
        avg = pd.DataFrame({"ret": sum(headline_returns[k].loc[idx, "ret"] for k in headline_returns) / len(headline_returns)})
        avg["rf"] = list(headline_returns.values())[0].loc[idx, "rf"]
        avg["equity"] = (1 + avg.ret).cumprod()
        avg["excess"] = avg.ret - avg.rf
        avg["margin_ratio"] = np.inf
        avg.attrs["liquidated"] = any(s.attrs.get("liquidated", False) for s in headline_returns.values())
        out["pairs"]["EQUAL_WEIGHT_AVG"] = {"start": str(idx[0].date()), "borrow_grid": {f"{HEADLINE_BORROW:.2f}": summarise(avg, spy_ret)}}
    var_study = float(np.var(list(sr_head.values()))) if len(sr_head) > 1 else 1.0
    var_ledger = ledger_sharpe_variance(HERE.parent / "ledger.jsonl")
    out["dsr"] = {}
    for name, s in headline_returns.items():
        sm = out["pairs"][name]["borrow_grid"][f"{HEADLINE_BORROW:.2f}"]
        for label, n, var in ((f"n{STUDY_TRIALS}_study_var", STUDY_TRIALS, max(var_study, 1e-6)),
                              (f"n{PROJECT_TRIALS}_ledger_var", PROJECT_TRIALS, var_ledger)):
            out["dsr"].setdefault(name, {})[label] = deflated_sharpe(sm["sharpe"], sm["n"], n, var, sm["skew"], sm["kurt"], TD)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "holdout"], required=True)
    ap.add_argument("--set", dest="pair_set", choices=list(PAIR_SETS), default="core")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    suffix = "" if args.pair_set == "core" else f"_{args.pair_set}"
    guard = HERE / f"results_levetf{suffix}_holdout.json"
    if args.split == "holdout" and guard.exists() and not args.force:
        sys.exit(f"holdout already consumed ({guard.name} exists); not re-running")
    res = run(args.split, args.pair_set)
    (HERE / f"results_levetf{suffix}_{args.split}.json").write_text(json.dumps(res, indent=1, default=float))
    for name, p in res["pairs"].items():
        print(f"== {name} from {p['start']}  breakeven borrow={p.get('breakeven_borrow', float('nan')):.3f}")
        for b, s in p["borrow_grid"].items():
            print(f"  b={b} cagr={s['cagr']:+.3f} excess={s['excess_cagr']:+.3f} SR={s['sharpe']:.2f} maxDD={s['maxdd']:.2f} "
                  f"(SPY {s['spy_maxdd']:.2f}) worstM={s['worst_month']:.2f} worstD={s['worst_day']:.2f} minE/S={s['min_equity_to_short_ratio']:.2f}")
    print(json.dumps(res["dsr"], indent=1))
