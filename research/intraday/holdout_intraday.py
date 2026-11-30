"""ONE-TIME intraday holdout (2024-01-01 onward). Frozen params = walk-forward choice for 2023.
Indicators warm up on search data, which is concatenated before the holdout bars; only 2024+ is scored."""
import json, sys
from pathlib import Path
import pandas as pd
import iharness as H
from iharness import backtest_daily, SYMBOLS
from harness import metrics, yearly, load as load_daily
from strat_imr import imr_vwap_fade

FROZEN = {"thr": 1.5, "H": 12, "M": 2, "vol_lo": 1.2}

def load_both():
    for s in SYMBOLS:
        a = pd.read_parquet(H.ROOT / "data" / f"search_{s}.parquet")
        b = pd.read_parquet(H.ROOT / "data" / f"holdout_{s}.parquet")
        pd.concat([a, b[b.index > a.index.max()]]).to_parquet(H.ROOT / "data" / f"all_{s}.parquet")
    return H.load("all")

def score(r, dd):
    m = metrics(r, dd)
    ex = r - dd.rf.reindex(r.index).fillna(0)
    down = ex[ex < 0].std() * 252 ** 0.5
    m["sortino"] = ex.mean() * 252 / down; m["calmar"] = m["cagr"] / abs(m["maxdd"])
    return {k: round(float(v), 3) for k, v in m.items() if k not in ("n", "skew", "kurt")}

if __name__ == "__main__":
    D = load_both()
    dd = load_daily("holdout")
    fade = backtest_daily(D, imr_vwap_fade(D, **FROZEN))
    fade = fade + dd.rf.reindex(fade.index).fillna(0)   # flat overnight: cash earns T-bill
    spy = dd.close["SPY"].pct_change().reindex(fade.index).fillna(0)
    out = {}
    for per, sl in [("search_2018_2023", slice("2018", "2023")), ("holdout_2024_now", slice("2024", None))]:
        f, s = fade.loc[sl], spy.loc[sl]
        rf = dd.rf.reindex(f.index).fillna(0)
        out[per] = {
            "vwap_fade": score(f, dd), "spy": score(s, dd),
            "spy_plus_fade_overlay": score(s + (f - rf), dd),   # fade runs intraday on top of a SPY core
            "blend_70spy_30fade": score(0.7 * s + 0.3 * f, dd),
            "fade_yearly": yearly(f)}
        print(per, json.dumps(out[per], indent=1))
    json.dump(out, open("holdout_intraday_results.json", "w"), indent=1)
