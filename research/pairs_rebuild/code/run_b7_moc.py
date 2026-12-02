import pickle, json, ph, strat_pairs, strat_a

p = pickle.load(open(ph.DATA / "panel_search.pkl", "rb"))
out = {}
wb = strat_pairs.coint_classic(p)
wa = strat_a.resid_reversal(p, L=5, H=5)
for nm, w in [("B7_coint", wb), ("A_resid_rev", wa)]:
    for c in [2.5, 5.0]:
        x = ph.backtest(p, w, fill="close_next", flat_bps=c).net.loc["2017":"2023"]
        m = ph.metrics(x)
        out[f"{nm}_closenext_{c}bp"] = {
            "sharpe": round(m["sharpe"], 3),
            "ann_ret": round(m["ann_ret"], 4),
            "vol": round(m["vol"], 4),
            "yearly": ph.yearly(x),
        }
print(json.dumps(out, indent=1))
with open(ph.ROOT / "ledger.jsonl", "a") as f:
    f.write(
        json.dumps(
            {
                "name": "sensitivity_moc_close_next",
                "family": "B/A",
                "n_trials": 2,
                "note": "close-auction fill at close t+1 with measured-spread costs (2.5bp) and 5bp",
                "res": out,
            }
        )
        + "\n"
    )
