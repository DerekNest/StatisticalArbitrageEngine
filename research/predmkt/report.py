"""Descriptive out-of-sample report for the fixed (pre-specified) rules, per test year, cost sensitivity,
and a crude capacity estimate. Writes results.json. Research years only (<2025)."""
import json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pm_harness as H
HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_pickle(os.path.join(HERE, "data", "pm_markets.pkl"))
import datetime as dt
df = df[df.end_ts < dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc).timestamp()]
out = {}
rules = {
    "V1 longshot NO 5-15c, T-7d": dict(family="longshot", entry_days=7, lo=0.05, hi=0.15, side="no"),
    "V2 favourite 85-95c, T-7d": dict(family="favorite", entry_days=7, lo=0.85, hi=0.95, side="fav"),
    "V3.1 favourite (>50c), T-1d": dict(family="favorite", entry_days=1, lo=0.5, hi=1.0, side="fav"),
    "V3.7 favourite (>50c), T-7d": dict(family="favorite", entry_days=7, lo=0.5, hi=1.0, side="fav"),
    "V3.30 favourite (>50c), T-30d": dict(family="favorite", entry_days=30, lo=0.5, hi=1.0, side="fav"),
    "V4 fade 3d move>=10c, T-1d": dict(family="late_move", entry_days=1, lookback=3, move=0.10),
}
for name, rp in rules.items():
    for cost in (0.01, 0.02):
        for years in ([2023], [2024], [2023, 2024]):
            m = H.evaluate(df[df.year.isin(years)], dict(rp, cost=cost))
            tr = m.pop("_trades", None)
            key = f"{name} | cost={cost} | years={years}"
            out[key] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if k != "by_year"}
            if tr is not None and len(tr) and cost == 0.02 and years == [2023, 2024]:
                out[key]["capital_deployed_usd_total"] = round(float(tr.q.sum()), 1)
                out[key]["median_market_volume"] = float(tr.volume.median())
                out[key]["share_trades_volume_ge_100k"] = round(float((tr.volume >= 1e5).mean()), 3)
                # crude capacity: keep each order <= 1% of market volume (a crude liquidity proxy)
                out[key]["capacity_1pct_of_volume_usd"] = round(float((tr.volume * 0.01).sum()), 1)
    print(name, {k: out[f"{name} | cost=0.02 | years=[2023, 2024]"].get(k) for k in ("n", "roi_per_trade", "roi_se", "win_rate")})
json.dump(out, open(os.path.join(HERE, "results.json"), "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if "cost=0.02" in k and "[2023, 2024]" in k}, indent=1, default=str))
