"""Candidate A: CME bitcoin / ether futures basis carry (long spot, short front-month future), pre-registered.

Run:  python3 research/carry/basis_carry.py --split dev
      python3 research/carry/basis_carry.py --split holdout     (refuses to run twice)

Complexity: building the cycle table is O(n) in the number of daily rows (one pass per expiry window, each row visited
once); the variants then run in O(C) in the number of monthly cycles C. Memory O(n).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from market_data import alpaca_cached, tbill_daily_rate, yahoo_cached  # noqa: E402
from stats_util import PROJECT_TRIALS, STUDY_TRIALS, deflated_sharpe, ledger_sharpe_variance, mean_t_stat  # noqa: E402

HERE = Path(__file__).resolve().parent
SPLITS = {"dev": ("2021-01-01", "2023-12-31"), "holdout": ("2024-01-01", "2026-12-04")}

# Frictions fixed in PREREGISTRATION.md.
FUT_COST = 0.00035      # per side, per notional; applied once per roll because expiry is cash settled
SPOT_COST = 0.0010      # per side, per notional; applied when a continuous spot spell opens and closes
CAPITAL_BASE = 1.35     # spot 1.0 plus 0.35 futures margin buffer held in T-bills
MIN_EXCESS_BASIS = 0.03  # entry threshold for the conditional rule (annualised basis minus T-bill)
SPOT_CLOCK_HOUR_CT = 15  # spot sampled at 15:00 Central, chosen on 2021-2023 return correlation with the CME close


def last_friday(year: int, month: int) -> pd.Timestamp:
    day = pd.Timestamp(year, month, 1) + pd.offsets.MonthEnd(0)
    while day.weekday() != 4:
        day -= pd.Timedelta(days=1)
    return day


def expiry_calendar(first_year: int, last_year: int) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([last_friday(y, m) for y in range(first_year, last_year + 1) for m in range(1, 13)])


def matched_marks(coin: str) -> pd.DataFrame:
    """Daily futures settle (F) next to spot (S) sampled at 15:00 Central on the same date."""
    fut = yahoo_cached(f"{coin}=F")["close"].copy()
    fut.index = fut.index.normalize()
    hourly = alpaca_cached(f"{coin}/USD")
    hourly.index = hourly.index.tz_localize("UTC").tz_convert("America/Chicago")
    # Alpaca stamps bars by open time, so the bar opening at 14:00 closes at 15:00 Central.
    spot = hourly[hourly.index.hour == SPOT_CLOCK_HOUR_CT - 1]["c"].copy()
    spot.index = spot.index.tz_localize(None).normalize()
    return pd.concat([fut.rename("F"), spot.rename("S")], axis=1, sort=True).dropna()


def build_cycles(coin: str, entry_lag_days: int = 1) -> pd.DataFrame:
    """One row per expiry cycle. The entry signal is read on the first futures trading day after the previous expiry
    (index 0); the trade executes entry_lag_days later (default 1) at that day's marks.

    Why the lag (amendment of 2026-12-04, made on development data before the holdout was run): futures and spot are
    sampled about an hour apart, so each day's measured basis carries independent timing noise. Gating on the entry-day
    basis and then crediting the same entry-day basis as profit selects positive noise and manufactures a 100% hit rate.
    Reading the signal on day 0 and executing on day 1 breaks that circularity.

    The carry is realised ex ante as F0/S0 - 1 (the future converges to spot at cash settlement). The mark-to-market
    check uses the actual expiry-day marks: (S_T/S_0 - 1) - (F_T - F_0)/S_0.
    """
    marks = matched_marks(coin)
    rf = tbill_daily_rate()
    expiries = expiry_calendar(marks.index[0].year - 1, marks.index[-1].year + 1)
    rows = []
    for prev_exp, exp in zip(expiries[:-1], expiries[1:]):
        window = marks.loc[(marks.index > prev_exp) & (marks.index <= exp)]
        if len(window) < 10 or window.index[-1] < exp - pd.Timedelta(days=4):
            continue  # incomplete cycle: sample start, data gap, or a cycle still running
        entry_idx = min(entry_lag_days, len(window) - 2)
        entry = window.index[entry_idx]
        s0, f0 = float(window.S.iloc[entry_idx]), float(window.F.iloc[entry_idx])
        sig_days = max((exp - window.index[0]).days, 1)
        sig_basis = (float(window.F.iloc[0]) / float(window.S.iloc[0]) - 1) * 365 / sig_days
        s_t, f_t = float(window.S.iloc[-1]), float(window.F.iloc[-1])
        days = (exp - entry).days
        rf_ann = float(rf.reindex(rf.index.union([entry])).ffill().loc[entry])
        rows.append({
            "entry": entry, "expiry": exp, "days": days, "S0": s0, "F0": f0,
            "basis": f0 / s0 - 1, "ann_basis": (f0 / s0 - 1) * 365 / days, "sig_ann_basis": sig_basis, "rf_ann": rf_ann,
            "mtm_carry": (s_t / s0 - 1) - (f_t - f0) / s0,
        })
    return pd.DataFrame(rows).set_index("entry")


def apply_rule(cycles: pd.DataFrame, always_on: bool) -> pd.DataFrame:
    """Net excess return over T-bills per cycle, on the capital base, for one coin and one entry rule.

    Per cycle on spot notional 1: excess over bills = (carry - rf*days/365 - frictions) / CAPITAL_BASE, because the
    0.35 buffer earns the bill rate in both the strategy and the benchmark. Skipped cycles earn exactly the bill rate
    (excess 0). Spot costs are charged where a spot spell opens and where it closes.
    """
    c = cycles.copy()
    rf_cycle = c.rf_ann * c.days / 365
    on = pd.Series(True, index=c.index) if always_on else (c.sig_ann_basis - c.rf_ann) >= MIN_EXCESS_BASIS
    prev_on = on.shift(1, fill_value=False)
    next_on = on.shift(-1, fill_value=False)
    spot_cost = SPOT_COST * ((on & ~prev_on).astype(float) + (on & ~next_on).astype(float))
    fut_cost = FUT_COST * on.astype(float)
    net = (c.basis - rf_cycle - fut_cost - spot_cost) / CAPITAL_BASE
    c["on"] = on
    c["excess"] = np.where(on, net, 0.0)
    c["excess_mtm"] = np.where(on, (c.mtm_carry - rf_cycle - fut_cost - spot_cost) / CAPITAL_BASE, 0.0)
    return c


def summarise(c: pd.DataFrame, label: str) -> dict:
    """Annualised numbers from the cycle table (cycles are ~monthly, so 12 per year for Sharpe)."""
    years = (c.expiry.iloc[-1] - c.index[0]).days / 365.25
    ex = c.excess
    traded = c[c.on]
    by_year = c.groupby(c.index.year).excess.sum().round(5).to_dict()
    sr = float(ex.mean() / ex.std() * math.sqrt(12)) if ex.std() > 0 else float("nan")
    return {
        "label": label, "n_cycles": int(len(c)), "n_traded": int(len(traded)), "years": round(years, 2),
        "excess_ann": float(ex.sum() / years), "excess_ann_mtm": float(c.excess_mtm.sum() / years),
        "gross_basis_ann_mean": float(c.ann_basis.mean()), "rf_mean": float(c.rf_ann.mean()),
        "hit_rate_traded": float((traded.excess > 0).mean()) if len(traded) else float("nan"),
        "sharpe_cycle": sr, "t_stat_mean": mean_t_stat(ex), "worst_cycle": float(ex.min()),
        "by_year": {int(k): v for k, v in by_year.items()},
    }


@dataclass
class Variant:
    name: str
    coins: tuple[str, ...]
    always_on: bool


VARIANTS = [
    Variant(f"{'+'.join(coins)}_{'always' if on else 'gate3'}", coins, on)
    for coins in (("BTC",), ("ETH",), ("BTC", "ETH"))
    for on in (True, False)
]


def run(split: str, entry_lag_days: int = 1) -> dict:
    start, end = (pd.Timestamp(x) for x in SPLITS[split])
    cycles = {coin: build_cycles(coin, entry_lag_days) for coin in ("BTC", "ETH")}
    out: dict = {"split": split, "window": [str(start.date()), str(end.date())], "entry_lag_days": entry_lag_days,
                 "variants": {}}
    sharpes = {}
    for v in VARIANTS:
        parts = []
        for coin in v.coins:
            cc = apply_rule(cycles[coin], v.always_on)
            parts.append(cc[(cc.index >= start) & (cc.index <= end)])
        if len(v.coins) == 1:
            table = parts[0]
        else:
            # Equal-weight blend of the two books, joined on the common entry dates (cycles align by expiry date).
            idx = parts[0].index.intersection(parts[1].index)
            a, b = parts[0].loc[idx], parts[1].loc[idx]
            table = a.copy()
            for col in ("excess", "excess_mtm", "basis", "ann_basis", "mtm_carry"):
                table[col] = 0.5 * a[col] + 0.5 * b[col]
            table["on"] = a.on | b.on
        if table.empty:
            out["variants"][v.name] = {"label": v.name, "n_cycles": 0}
            continue
        res = summarise(table, v.name)
        sharpes[v.name] = res["sharpe_cycle"]
        out["variants"][v.name] = res
    # Sharpe variance across this study's 6 trials, and across the whole project ledger.
    var_study = float(np.var(list(sharpes.values()))) if len(sharpes) > 1 else 0.0
    var_ledger = ledger_sharpe_variance(HERE.parent / "ledger.jsonl")
    out["dsr"] = {}
    for name, res in out["variants"].items():
        if res.get("n_cycles", 0) < 6:
            continue
        sub = [v for v in VARIANTS if v.name == name][0]
        # Reconstruct the excess series for skew/kurtosis of the cycle returns of the variant.
        if len(sub.coins) == 1:
            cc = apply_rule(cycles[sub.coins[0]], sub.always_on)
            ex = cc[(cc.index >= start) & (cc.index <= end)].excess
        else:
            ex = None
        from scipy import stats as st

        skew = float(st.skew(ex)) if ex is not None and len(ex) > 3 else 0.0
        kurt = float(st.kurtosis(ex, fisher=False)) if ex is not None and len(ex) > 3 else 3.0
        sr = res["sharpe_cycle"]
        out["dsr"][name] = {
            f"dsr_n{STUDY_TRIALS}_study_var": deflated_sharpe(sr, res["n_cycles"], STUDY_TRIALS, max(var_study, 1e-6), skew, kurt, 12),
            f"dsr_n{PROJECT_TRIALS}_ledger_var": deflated_sharpe(sr, res["n_cycles"], PROJECT_TRIALS, var_ledger, skew, kurt, 12),
        }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "holdout"], required=True)
    ap.add_argument("--lag", type=int, default=1, help="entry delay in CME trading days (robustness, not a trial)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    target = HERE / f"results_basis_{args.split}_lag{args.lag}.json"
    if args.split == "holdout" and list(HERE.glob("results_basis_holdout_*.json")) and not args.force:
        sys.exit("holdout already consumed (a results_basis_holdout_*.json exists); not re-running")
    res = run(args.split, args.lag)
    target.write_text(json.dumps(res, indent=1, default=float))
    for name, r in res["variants"].items():
        if r.get("n_cycles", 0):
            print(f"{name:16s} cycles={r['n_cycles']:3d} traded={r['n_traded']:3d} excess/yr={r['excess_ann']:+.4f} "
                  f"mtm={r['excess_ann_mtm']:+.4f} hit={r['hit_rate_traded']:.2f} SR={r['sharpe_cycle']:.2f} "
                  f"avg_basis={r['gross_basis_ann_mean']:+.3f}")
    print(json.dumps(res["dsr"], indent=1))
