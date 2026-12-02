"""Meta walk-forward over sleeves: combine already-walk-forward OOS daily series.
Each year Y (2013..2023) the sleeve set and weights are chosen from sleeve OOS returns
before Y only. Trials are logged to the ledger as family 'combo'."""
import glob, json, math, sys, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from harness import load, metrics, yearly, LEDGER

d = load()
S = {}
for f in glob.glob("oos/*.parquet"):
    s = pd.read_parquet(f)["r"]
    if s.index.min() <= pd.Timestamp("2010-01-05") and s.index.max() >= pd.Timestamp("2023-12-28"):
        S[f.split("/")[-1][:-8]] = s
S = pd.DataFrame(S).loc["2010":"2023"].fillna(0)
spy = d.close["SPY"].pct_change().reindex(S.index).fillna(0)
rf = d.rf.reindex(S.index).fillna(0)
EX = S.sub(rf, axis=0)
print("sleeves:", S.shape[1])

def rule(kind, top=5, core=0.0, max_corr=None):
    out = []; picks = {}
    for y in range(2013, 2024):
        tr = EX.loc[: f"{y-1}-12-31"]
        sh = tr.mean() / tr.std() * math.sqrt(252)
        c = tr.corrwith(spy.loc[tr.index] - rf.loc[tr.index])
        ok = sh[sh > 0]
        if max_corr is not None:
            ok = ok[c[ok.index].abs() < max_corr]
        ok = ok.sort_values(ascending=False).head(top)
        vol = tr[ok.index].std()
        w = (1 / vol) / (1 / vol).sum()
        if kind == "voltarget":  # scale sleeve mix to SPY's trailing vol (cap 3x)
            mix_vol = (tr[ok.index] @ w).std(); lev = min(spy.loc[tr.index].std() / mix_vol, 3.0)
            w = w * lev
        yr = S.loc[str(y), ok.index] @ w
        extra_lev = max(w.sum() - 1, 0)  # financing for leverage above 1x
        yr = yr - extra_lev * (rf.loc[str(y)] + 0.01 / 252) + (w.sum() - 1 < 0) * 0
        if core:
            yr = core * spy.loc[str(y)] + (1 - core) * yr
        out.append(yr); picks[y] = list(ok.index)
    return pd.concat(out), picks

CASES = [
    ("combo_riskparity_top5", dict(kind="ivol", top=5)),
    ("combo_riskparity_top5_lowcorr", dict(kind="ivol", top=5, max_corr=0.5)),
    ("combo_top5_lowcorr_voltarget", dict(kind="voltarget", top=5, max_corr=0.5)),
    ("combo_spy70_top5_lowcorr", dict(kind="ivol", top=5, max_corr=0.5, core=0.7)),
    ("combo_all_positive_ivol", dict(kind="ivol", top=99)),
]
if __name__ == "__main__":
    sp = metrics(spy.loc["2013":], d); print("SPY 2013-2023", {k: round(v, 3) for k, v in sp.items()})
    for name, kw in CASES:
        r, picks = rule(**kw)
        m = metrics(r, d)
        res = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "agent": "lead", "family": "combo", "name": name,
               "hypothesis": "diversify across weak low-correlation sleeves", "mode": "meta", "n_trials": 1,
               "oos": {k: round(v, 4) for k, v in m.items()}, "oos_yearly": yearly(r),
               "folds_positive": sum(v > 0 for v in yearly(r).values()), "picks_2023": picks[2023],
               "grid_sharpes_2010_2023": [round(m["sharpe"], 3)]}
        open(LEDGER, "a").write(json.dumps(res, default=str) + "\n")
        r.to_frame("r").to_parquet(f"oos_combo_{name}.parquet")
        print(name, {k: round(v, 3) for k, v in m.items() if k in ("sharpe","cagr","vol","maxdd","corr_spy","alpha_ann")}, "folds+", res["folds_positive"], "\n   2024 picks:", picks[2023])
