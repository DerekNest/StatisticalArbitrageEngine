import pickle

import ph
import strat_pairs

p = pickle.load(open(ph.DATA / "panel_search.pkl", "rb"))
r = ph.evaluate(
    strat_pairs.coint_classic,
    [dict()],
    name="B7_coint_classic",
    family="B",
    hypothesis="Owner's cointegration z-score design, made point-in-time and honest",
    p=p,
    fill="open",
    note="run after G0 kill to answer the owner's question directly",
)
for kw in [{"fill": "same_close", "cost_mult": 0.0}, {"fill": "open", "flat_bps": 5.0}]:
    f = kw.pop("fill")
    x = ph.backtest(p, r["_res"][0].weights, fill=f, **kw).net.loc["2017":"2023"]
    print(f, kw, round(ph.metrics(x)["sharpe"], 3), ph.yearly(x))
