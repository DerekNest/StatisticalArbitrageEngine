"""ONE-TIME Polymarket holdout: V1 longshot fade. Band chosen on ALL search markets (< 2025),
then evaluated once on markets resolving 2025-01-01 onward."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import pm_harness as H
bands = [(0.05, 0.15), (0.05, 0.10), (0.10, 0.20), (0.15, 0.30)]
grid = [dict(entry_days=7, lo=lo, hi=hi, side="no") for lo, hi in bands]
S = pd.read_pickle("data/pm_markets.pkl"); O = pd.read_pickle("data/pm_markets_holdout.pkl")
best = max(grid, key=lambda g: (H.evaluate(S, dict(family="longshot", **g))["roi_per_trade"]
                                if H.evaluate(S, dict(family="longshot", **g))["n"] >= 30 else -9))
res = {}
for lab, df in [("search_lt_2025", S), ("holdout_2025_now", O)]:
    m = H.evaluate(df, dict(family="longshot", **best)); m.pop("_trades", None); res[lab] = m
res["chosen"] = best; res["n_markets_holdout"] = len(O)
print(json.dumps(res, indent=1, default=str)); json.dump(res, open("holdout_pm_results.json", "w"), indent=1, default=str)
