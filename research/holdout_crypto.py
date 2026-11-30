"""ONE-TIME crypto holdout (2024-01-01 onward). Frozen = walk-forward choice for 2023 (lookback 21, sma),
plus the parameter-free ensemble. Pre-registered in strategies/lead_round3.py."""
import json, sys
sys.path.insert(0, ".")
from harness import load_crypto, backtest
from scorecard import extra
from strategies.crypto_strats import btc_eth_trend
from strategies.lead_round3 import spy_plus_crypto, crypto_ensemble
from strategies.example_baseline import buy_hold_spy
P = dict(lookback=21, kind="sma")
d = load_crypto("holdout")
cases = {"crypto_trend_frozen": btc_eth_trend(d, **P), "crypto_trend_ensemble": crypto_ensemble(d),
         "spy100_plus_crypto_trend": spy_plus_crypto(d, core=1.0, **P),
         "spy75_plus_crypto_trend": spy_plus_crypto(d, core=0.75, **P), "spy": buy_hold_spy(d)}
out = {}
for per, sl in [("search_2016_2023", slice("2016", "2023")), ("holdout_2024_now", slice("2024", None))]:
    out[per] = {k: extra(backtest(d, w, "cc").loc[sl], d) for k, w in cases.items()}
    for k, m in out[per].items():
        print(per, f"{k:26s}", {x: m[x] for x in ("cagr", "sharpe", "sortino", "calmar", "maxdd", "corr_spy", "alpha_ann")})
json.dump(out, open("holdout_crypto_results.json", "w"), indent=1)
