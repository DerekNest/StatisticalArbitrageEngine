"""ONE-TIME evaluation of frozen finalists on the locked holdout (2024-01-01 onward).
Params are the ones the walk-forward chose for 2023 (last search fold), frozen.
Strategies run on the full history so indicators have warm-up; only 2024+ returns are scored."""
import json, sys
sys.path.insert(0, ".")
import pandas as pd
import harness
from harness import load, backtest, metrics, yearly
from strategies.etf_mr import ibs_reversal
from strategies.calendar import turn_of_month
from strategies.volprem import ts_derisk
from strategies.defensive import lowvol_sectors
from strategies.example_baseline import buy_hold_spy, sixty_forty

FINALISTS = [
    ("ibs_wide_trend200", ibs_reversal, {"ibs_entry": 0.1, "ibs_exit": 0.8, "universe": "wide"}),
    ("cal_turn_of_month", turn_of_month, {"ticker": "SPY", "n_before": 1, "n_after": 2}),
    ("spy_ts_derisk", ts_derisk, {"off": 0.0, "vrp_gate": 1}),
    ("defensive_lowvol_sectors", lowvol_sectors, {"lookback": 252, "k": 2}),
    ("spy_buy_hold", buy_hold_spy, {}),
    ("60_40", sixty_forty, {}),
]

if __name__ == "__main__":
    d = load("holdout")
    out = {}
    for name, fn, p in FINALISTS:
        r = backtest(d, fn(d, **p), "cc").loc["2024-01-01":]
        m = metrics(r, d)
        out[name] = {"params": p, "metrics": {k: round(v, 4) for k, v in m.items()}, "yearly": yearly(r)}
        print(name, json.dumps(out[name]))
    json.dump(out, open("holdout_results.json", "w"), indent=1)
