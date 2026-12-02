import pickle

import ph
import strat_a
import strat_pairs

p = pickle.load(open(ph.DATA / "panel_search.pkl", "rb"))
ph.evaluate(
    strat_pairs.gatev,
    [dict()],
    name="C5_gatev_control",
    family="control",
    hypothesis="Gatev distance pairs ~0 net post-2010; calibrates harness",
    p=p,
    fill="open",
)
sc_cost = ph.cost_bps(p, floor=10.0)
sc_borrow = {t: 0.03 for pr in ph.SHARE_CLASS_PAIRS for t in pr}
ph.evaluate(
    strat_pairs.share_class,
    [dict(L=20), dict(L=60)],
    name="C8_share_class",
    family="C",
    hypothesis="Same-issuer share classes have structural parity",
    p=p,
    fill="open",
    cost_kw={"costs": sc_cost, "extra_borrow": sc_borrow},
)
ph.evaluate(
    strat_a.gap_fade,
    [dict(thr=1.5), dict(thr=2.5)],
    name="D9_gap_fade_openproxy",
    family="D",
    hypothesis="Overnight residual gaps revert intraday (optimistic open fill)",
    p=p,
    fill="oc_gap",
)
