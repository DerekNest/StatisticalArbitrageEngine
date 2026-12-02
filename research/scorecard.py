"""Extra lenses for frozen finalists: Calmar, Sortino, alpha/beta, 70/30 SPY blend,
and a vol-matched leveraged version. Leverage factor is fixed from the SEARCH period
(SPY vol / strategy vol over 2010-2023), never from holdout data."""
import json, math, sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from harness import load, backtest, metrics, TRADING_DAYS
from holdout import FINALISTS

def extra(r, d):
    m = metrics(r, d)
    ex = r - d.rf.reindex(r.index).fillna(0)
    down = ex[ex < 0].std() * math.sqrt(TRADING_DAYS)
    m["sortino"] = float(ex.mean() * TRADING_DAYS / down) if down > 0 else 0.0
    m["calmar"] = float(m["cagr"] / abs(m["maxdd"])) if m["maxdd"] < 0 else 0.0
    return {k: round(v, 3) for k, v in m.items() if k not in ("n", "skew", "kurt")}

def run(d, fn, p, scale=1.0):
    return backtest(d, fn(d, **p) * scale, "cc")

if __name__ == "__main__":
    d = load("holdout")
    spy_fn, spy_p = FINALISTS[4][1], {}
    spy = run(d, spy_fn, spy_p)
    rows = {}
    for name, fn, p in FINALISTS[:4]:
        base = run(d, fn, p)
        s_vol = base.loc["2010":"2023"].std(); spy_vol = spy.loc["2010":"2023"].std()
        k = float(min(spy_vol / s_vol, 6.0))
        lev = run(d, fn, p, k)  # harness caps gross at 3x and charges margin + borrow
        for period, sl in [("search_2010_2023", slice("2010", "2023")), ("holdout_2024_now", slice("2024", None))]:
            b = base.loc[sl]; sp = spy.loc[sl]
            blend = 0.7 * sp + 0.3 * b   # daily-rebalanced 70/30 approximation
            rows[(name, period)] = {
                "strategy": extra(b, d), f"levered_x{k:.1f}": extra(lev.loc[sl], d),
                "blend_70spy_30strat": extra(blend, d), "spy": extra(sp, d)}
    for (n, per), v in rows.items():
        print(f"\n== {n} | {per}")
        for lab, m in v.items():
            print(f"  {lab:22s} CAGR {m['cagr']:.3f} Sharpe {m['sharpe']:.2f} Sortino {m['sortino']:.2f} Calmar {m['calmar']:.2f} maxDD {m['maxdd']:.3f} beta {m.get('beta_spy',0):.2f} alpha {m.get('alpha_ann',0):.3f}")
    json.dump({f"{a}|{b}": v for (a, b), v in rows.items()}, open("scorecard.json", "w"), indent=1)
