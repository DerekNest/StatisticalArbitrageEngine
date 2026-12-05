"""Candidate C: perpetual-futures funding carry (long spot, short perpetual, collect funding), pre-registered.

Run:  python3 research/carry/funding_carry.py --venue deribit --split dev
      python3 research/carry/funding_carry.py --venue deribit --split holdout    (refuses to run twice)
      python3 research/carry/funding_carry.py --venue hl                         (refuses to run twice)

Complexity: hourly frame building and the daily loop are O(n) time and memory in the number of hours; each variant is a
vectorised pass over the daily table, so the six variants cost O(6 n).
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
from funding_data import deribit_cached, hl_cached  # noqa: E402
from market_data import alpaca_cached, tbill_daily_rate  # noqa: E402
from stats_util import PROJECT_TRIALS, STUDY_TRIALS, deflated_sharpe, ledger_sharpe_variance, max_drawdown  # noqa: E402

HERE = Path(__file__).resolve().parent
PERP_FEE = {"deribit": 0.0005, "hl": 0.00045}
SPOT_FEE = 0.0025
REHEDGE_FEE = 0.0005
CAPITAL_BASE = 1.25
GATE_EXCESS = 0.02
GATE_WINDOW_HOURS = 7 * 24
HOURS_PER_YEAR = 8760
DAYS_PER_YEAR = 365
SPLITS = {"dev": (None, "2022-12-31"), "holdout": ("2023-01-01", None)}
# Trial totals are STUDY_TRIALS / PROJECT_TRIALS from stats_util; funding adds 12 (6 Deribit + 6 Hyperliquid).
FUNDING_TRIALS = 12


def hourly_frame(venue: str, coin: str) -> pd.DataFrame:
    """Columns S (spot/index), F (perpetual), rate (funding paid by longs to shorts for the hour ending at the row time).

    Candle timestamps are bar-open times, so the price 'at' time t is the close of the bar stamped t - 1h.
    """
    if venue == "deribit":
        fund, perp = deribit_cached(coin)
        frame = pd.DataFrame({"S": fund["index_price"], "rate": fund["interest_1h"]})
        frame["F"] = perp["perp"].shift(1, freq="1h").reindex(frame.index)
    else:
        fund, _candles = hl_cached(coin)
        spot = alpaca_cached(f"{coin}/USD")["c"]
        frame = pd.DataFrame({"rate": fund["rate_1h"]})
        frame["S"] = spot.shift(1, freq="1h").reindex(frame.index)
        # Hyperliquid serves only its latest 5000 hourly candles, so the perp-minus-spot price component cannot be
        # measured over 2023-05 onward. Amendment 4 sets it to zero (mean-zero by construction of the funding mechanism)
        # and charges the re-hedge fee; this venue is a funding-rate replication, not a full P&L replication.
        frame["F"] = frame["S"]
    return frame.dropna()


def daily_table(frame: pd.DataFrame, venue: str) -> pd.DataFrame:
    """Per UTC day: hedge price component, funding, signal known at 00:00, daily T-bill rate."""
    f = frame.copy()
    f["hedge"] = (f.S / f.S.shift(1) - 1) - (f.F / f.F.shift(1) - 1)
    f["abs_spot"] = (f.S / f.S.shift(1) - 1).abs()
    gap = f.index.to_series().diff() != pd.Timedelta(hours=1)
    f.loc[gap, ["hedge", "abs_spot", "rate"]] = np.nan  # an hour after a data gap carries no usable return
    f["signal"] = f.rate.rolling(GATE_WINDOW_HOURS, min_periods=GATE_WINDOW_HOURS // 2).mean() * HOURS_PER_YEAR
    # The row stamped t covers the hour ending at t, so an interval belongs to the day of (t - 1h): rows 01:00..24:00.
    # The signal for day D is the trailing mean at the 00:00 stamp of D, which only uses intervals ended by then.
    day = (f.index - pd.Timedelta(hours=1)).normalize()
    midnight = f.signal[f.index.hour == 0]
    midnight.index = midnight.index.normalize()
    daily = pd.DataFrame({
        "hedge": f.hedge.groupby(day).sum(),
        "funding": f.rate.groupby(day).sum(),
        "abs_spot": f.abs_spot.groupby(day).sum(),
        "n_hours": f.rate.groupby(day).count(),
    })
    daily["signal"] = midnight.reindex(daily.index)
    daily = daily[daily.n_hours >= 20]
    rf = tbill_daily_rate()
    daily["rf_ann"] = rf.reindex(rf.index.union(daily.index)).ffill().reindex(daily.index).bfill()
    return daily


def run_variant(daily: pd.DataFrame, venue: str, always_on: bool) -> pd.DataFrame:
    """Daily net-of-cost excess over bills on the capital base for one coin."""
    d = daily.copy()
    on = pd.Series(True, index=d.index) if always_on else (d.signal - d.rf_ann) >= GATE_EXCESS
    prev_on = on.shift(1, fill_value=False)
    opens = on & ~prev_on
    closes = ~on & prev_on                            # position closed at the start of the first off day
    trade_cost = (PERP_FEE[venue] + SPOT_FEE) * (opens.astype(float) + closes.astype(float))
    rehedge = REHEDGE_FEE * d.abs_spot * on.astype(float)
    carry = d.hedge + d.funding - trade_cost - rehedge
    exit_cost = (PERP_FEE[venue] + SPOT_FEE) if bool(on.iloc[-1]) else 0.0   # liquidate at the end of the window
    trade_cost = trade_cost.copy()
    trade_cost.iloc[-1] += exit_cost
    carry = d.hedge + d.funding - trade_cost - rehedge
    d["on"] = on
    d["carry_net"] = np.where(on, carry, -trade_cost)  # closing cost lands on the first flat day
    d["excess"] = np.where(on, carry / CAPITAL_BASE - d.rf_ann / DAYS_PER_YEAR, -trade_cost / CAPITAL_BASE)
    d["own_ret"] = np.where(on, carry / CAPITAL_BASE, 0.0)
    return d


def summarise(daily_ex: pd.DataFrame, label: str, venue: str) -> dict:
    ex = daily_ex.excess
    years = len(ex) / DAYS_PER_YEAR
    by_year = ex.groupby(ex.index.year).sum()
    carry_year = daily_ex.carry_net.groupby(daily_ex.index.year).sum()
    sr = float(ex.mean() / ex.std() * math.sqrt(DAYS_PER_YEAR)) if ex.std() > 0 else float("nan")
    return {
        "label": label, "venue": venue, "days": int(len(ex)), "years": round(years, 2),
        "share_days_on": float(daily_ex.on.mean()),
        "excess_ann": float(ex.sum() / years), "sharpe": sr,
        "own_maxdd": max_drawdown(daily_ex.own_ret), "worst_day_net": float(daily_ex.carry_net.min()),
        "hedge_te_ann": float(daily_ex.hedge.std() * math.sqrt(DAYS_PER_YEAR)),
        "funding_ann_gross": float(daily_ex.funding.sum() / years),
        "by_year_excess": {int(k): float(v) for k, v in by_year.items()},
        "best_year_share_of_carry": float(carry_year.max() / carry_year.sum()) if carry_year.sum() > 0 else float("nan"),
        "positive_years": int((by_year > 0).sum()), "n_years": int(len(by_year)),
        "skew": float(stats.skew(ex)), "kurt": float(stats.kurtosis(ex, fisher=False)),
    }


def run(venue: str, split: str) -> dict:
    coins = ("BTC", "ETH")
    tables = {c: daily_table(hourly_frame(venue, c), venue) for c in coins}
    out: dict = {"venue": venue, "split": split, "variants": {}, "dsr": {}}
    sharpes = {}
    series: dict[str, pd.DataFrame] = {}
    for always_on in (True, False):
        tag = "always" if always_on else "gate2"
        per_coin = {}
        for c in coins:
            d = tables[c]
            lo, hi = SPLITS[split] if venue == "deribit" else (None, None)
            if lo:
                d = d[d.index >= lo]
            if hi:
                d = d[d.index <= hi]
            per_coin[c] = run_variant(d, venue, always_on)
        idx = per_coin["BTC"].index.intersection(per_coin["ETH"].index)
        for name, parts in ((f"BTC_{tag}", ["BTC"]), (f"ETH_{tag}", ["ETH"]), (f"BTC+ETH_{tag}", ["BTC", "ETH"])):
            if len(parts) == 1:
                tab = per_coin[parts[0]]
            else:
                a, b = per_coin["BTC"].loc[idx], per_coin["ETH"].loc[idx]
                tab = a.copy()
                for col in ("excess", "carry_net", "own_ret", "hedge", "funding"):
                    tab[col] = 0.5 * a[col] + 0.5 * b[col]
                tab["on"] = a.on | b.on
            res = summarise(tab, name, venue)
            out["variants"][name] = res
            sharpes[name] = res["sharpe"]
            series[name] = tab.excess
    var_study = float(np.var(list(sharpes.values()))) if len(sharpes) > 1 else 1.0
    var_ledger = ledger_sharpe_variance(HERE.parent / "ledger.jsonl")
    for name, res in out["variants"].items():
        out["dsr"][name] = {
            f"dsr_n{STUDY_TRIALS}_study_var": deflated_sharpe(res["sharpe"], res["days"], STUDY_TRIALS, max(var_study, 1e-6),
                                                              res["skew"], res["kurt"], DAYS_PER_YEAR),
            f"dsr_n{PROJECT_TRIALS}_ledger_var": deflated_sharpe(res["sharpe"], res["days"], PROJECT_TRIALS, var_ledger,
                                                                 res["skew"], res["kurt"], DAYS_PER_YEAR),
        }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--venue", choices=["deribit", "hl"], required=True)
    ap.add_argument("--split", choices=["dev", "holdout"], default="holdout")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.venue == "hl":
        args.split = "holdout"
    name = f"results_funding_{args.venue}_{args.split}.json"
    if args.split == "holdout" and (HERE / name).exists() and not args.force:
        sys.exit(f"{name} exists: holdout already consumed")
    res = run(args.venue, args.split)
    (HERE / name).write_text(json.dumps(res, indent=1, default=float))
    for n, r in res["variants"].items():
        print(f"{n:15s} days={r['days']} on={r['share_days_on']:.2f} excess/yr={r['excess_ann']*100:+.2f}% SR={r['sharpe']:.2f} "
              f"fund_gross={r['funding_ann_gross']*100:.1f}% ownDD={r['own_maxdd']*100:.1f}% worstDay={r['worst_day_net']*100:.1f}% "
              f"yrs+={r['positive_years']}/{r['n_years']} {({k: round(v*100, 1) for k, v in r['by_year_excess'].items()})}")
