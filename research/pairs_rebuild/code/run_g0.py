import pickle
import time

import ph
import strat_a

p = pickle.load(open(ph.DATA / "panel_search.pkl", "rb"))
t = time.time()
r = ph.evaluate(
    strat_a.resid_reversal,
    [dict(L=5, H=5)],
    name="G0_resid_rev_gross_sameclose",
    family="A",
    hypothesis="Gate: a gross residual-reversal edge exists at all",
    p=p,
    fill="same_close",
    cost_kw={"cost_mult": 0.0},
)
print("secs", time.time() - t)
