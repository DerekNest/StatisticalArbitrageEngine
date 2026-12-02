import pickle

import numpy as np
import pandas as pd
import ph
import strat_a

p = pickle.load(open(ph.DATA / "panel_search.pkl", "rb"))
b = pd.read_parquet(ph.DATA / "gap_5m.parquet")
b["hm"] = pd.to_datetime(b.t).dt.tz_convert("America/New_York").dt.strftime("%H:%M")
o = b[b.hm == "09:30"].set_index(["day", "sym"]).o
v = b[b.hm == "09:35"].set_index(["day", "sym"]).vw
ratio = (v / o).dropna().unstack("sym")
ratio.index = pd.to_datetime(ratio.index)
p.extra["entry_ratio"] = ratio
print(
    "ratio coverage",
    ratio.notna().sum().sum(),
    "median abs move bps",
    float((np.log(ratio).abs().stack() * 1e4).median()),
)
cb = pd.DataFrame((12.3 + 3.0) / 2, index=p.dates, columns=p.close.columns)
cb["SPY"] = 1.0
res = ph.evaluate(
    strat_a.gap_fade,
    [dict(thr=1.5), dict(thr=2.5)],
    name="D10_gap_fade_5m_fills",
    family="D",
    hypothesis="Gap residual fade survives real 09:35 VWAP entry and measured costs",
    p=p,
    fill="oc_5m",
    cost_kw={"costs": cb},
    check=False,
)
pickle.dump({"oos": res["_oos"]}, open(ph.DATA / "d10_oos.pkl", "wb"))
for name, kw in [("2x", {"costs": cb, "cost_mult": 2.0}), ("flat10", {"flat_bps": 10.0})]:
    for g in [dict(thr=1.5), dict(thr=2.5)]:
        r = ph.backtest(p, strat_a.gap_fade(p, **g), fill="oc_5m", **kw).net.loc["2017":"2023"]
        print(name, g, round(ph.metrics(r)["sharpe"], 3), ph.yearly(r))
