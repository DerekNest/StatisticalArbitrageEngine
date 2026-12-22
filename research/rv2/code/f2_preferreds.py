"""F2 preferred-stock relative value: cheap same-issuer sibling (P1), 21-day losers (P2), or both (P3).

Universe is survivorship-widened (amendment 1): every ROOT.PR[A-Z] symbol with Alpaca bars, for every ROOT in
Alpaca's active or inactive preferred lists. Complexity: O(D * N) per trial for D days, N securities, plus
O(D * N * 63) for the rolling sibling z-scores.
"""

from __future__ import annotations

import gzip
import json
import string
import sys

import numpy as np
import pandas as pd
from rv2_common import (
    ROOT,
    book_stats,
    cached_alpaca,
    holdout_allowed,
    log_trial,
    sharpe,
    sleeve_stats,
    tbill_daily,
    yahoo,
)
from rv2_portfolio import ew_index, simulate_topn

START, END = "2015-06-01", "2026-12-10"
N_PICKS = 15
BORROW, LEVER_SPREAD = 0.005, 0.01


def candidate_symbols() -> list[str]:
    assets = json.load(gzip.open(ROOT / "data" / "alpaca_assets_2026-12-18.json.gz"))
    listed = {a[0] for st in ("active", "inactive") for a in assets[st] if ".PR" in a[0]}
    roots = {s.split(".PR")[0] for s in listed}
    probe = {f"{r}.PR{c}" for r in roots for c in string.ascii_uppercase}
    return sorted(listed | probe | {"SIVBP", "SBNYP", "PACWP"})


def split_reused(df: pd.DataFrame) -> pd.DataFrame:
    """Split a symbol at any gap > 20 calendar days (letter series reused after a call)."""
    df = df[df["v"] > 0].sort_values(["sym", "t"]).copy()  # Alpaca emits zero-volume filler bars
    gap = df.groupby("sym")["t"].diff().dt.days.fillna(0) > 20
    seg = gap.groupby(df["sym"]).cumsum()
    df["sid"] = np.where(seg > 0, df["sym"] + "#" + seg.astype(str), df["sym"])
    return df


def panel(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df.pivot(index="t", columns="sid", values=col).sort_index()


def main() -> None:
    syms = candidate_symbols()
    adj = split_reused(cached_alpaca("prefs", syms, START, END, "all"))
    raw = split_reused(cached_alpaca("prefs", syms, START, END, "raw"))
    px, rawc, vol = panel(adj, "c"), panel(raw, "c"), panel(raw, "v")
    traded = px.notna()
    days = px.index[px.index >= pd.Timestamp("2016-01-04")]
    ret = px.ffill().pct_change().where(px.ffill().notna()).loc[days]
    ret = ret.clip(-0.95, 3.0)  # guards against division artefacts only; no real daily move hits these bounds
    dv = (rawc * vol).rolling(20, min_periods=10).median()
    hist = traded.cumsum()
    issuer = pd.Series({c: c.split(".PR")[0] for c in px.columns})
    logp = np.log(px.ffill())

    def eligible(d: pd.Timestamp) -> pd.Index:
        ok = traded.loc[d] & (hist.loc[d] >= 126) & (dv.loc[d] >= 250_000) & (rawc.ffill().loc[d] >= 5)
        return ok[ok].index

    pos = {d: i for i, d in enumerate(px.index)}

    def p1(d: pd.Timestamp) -> pd.Series:
        el = eligible(d)
        i = pos[d]
        win = logp.iloc[i - 62 : i + 1][el]
        grp = issuer[el]
        multi = grp[grp.map(grp.value_counts()) >= 2]
        if multi.empty:
            return pd.Series(dtype=float)
        x = win[multi.index] - win[multi.index].T.groupby(multi).transform("mean").T
        z = (x.iloc[-1] - x.mean()) / x.std()
        return z.replace([np.inf, -np.inf], np.nan)

    def p2(d: pd.Timestamp) -> pd.Series:
        el = eligible(d)
        i = pos[d]
        r21 = px.ffill().iloc[i][el] / px.ffill().iloc[i - 21][el] - 1
        return r21 - r21.mean()

    def p3(d: pd.Timestamp) -> pd.Series:
        a, b = p1(d), p2(d)
        rb = b.rank(pct=True)
        ra = a.rank(pct=True).reindex(rb.index)
        return (ra.fillna(rb) + rb) / 2  # P2 rank alone where P1 is undefined

    spy = yahoo("SPY")["adjclose"].pct_change().reindex(days).fillna(0.0)
    pff = yahoo("PFF")["adjclose"].pct_change().reindex(days).fillna(0.0)
    cash = tbill_daily().reindex(days).ffill().fillna(0.0)
    ew = ew_index(ret, eligible)
    tag = "holdout" if holdout_allowed() else "dev"
    results = {}
    for tid, fn in (("P1", p1), ("P2", p2), ("P3", p3)):
        out = {}
        for cost in (0.0015, 0.0025):
            r, c, log = simulate_topn(ret, fn, N_PICKS, cost)
            r = r.iloc[1:]
            sleeve = (
                0.5 * (r - cash) - 0.5 * (pff - cash) - 0.5 * LEVER_SPREAD / 252 - 0.5 * BORROW / 252
            ).loc[r.index]
            book = spy.loc[r.index] + sleeve
            bs = book_stats(book, spy.loc[r.index], cash.loc[r.index], n_family=3)
            ss = sleeve_stats(sleeve, (spy - cash).loc[r.index])
            lo = (r - cash).loc[r.index]
            ex_ew = (ew - cash).loc[r.index]
            beta = float(np.cov(lo, ex_ew)[0, 1] / ex_ew.var())
            res = lo - beta * ex_ew
            extra = {
                "longonly_sharpe": sharpe(lo),
                "ew_universe_sharpe": sharpe(ex_ew),
                "pff_sharpe": sharpe((pff - cash).loc[r.index]),
                "alpha_vs_ew_ann": float(res.mean() * 252),
                "alpha_vs_ew_t": float(res.mean() / res.std() * np.sqrt(len(res))),
                "beta_vs_ew": beta,
                "turnover_per_year": float(log.turnover.sum() / (len(r) / 252)),
                "median_eligible": float(log.n_eligible.median()),
                "gross_alpha_vs_ew_ann": float((res + c.loc[r.index]).mean() * 252),
            }
            out[f"cost_{int(cost * 1e4)}bp"] = {"book": bs, "sleeve": ss, "longonly": extra}
            log.to_csv(ROOT / f"picks_{tid}_{tag}_{int(cost * 1e4)}bp.csv", index=False)
            print(
                tid,
                int(cost * 1e4),
                json.dumps(
                    {
                        "book": round(bs["sharpe"], 3),
                        "spy": round(bs["spy_sharpe"], 3),
                        "alpha_t": round(bs["alpha_t"], 2),
                        "sleeve_sh": round(ss["sharpe"], 3),
                        "yrs": ss["years_pos"],
                        **{k: round(v, 3) for k, v in extra.items()},
                        "finalist": bs["finalist"],
                    }
                ),
            )
        results[tid] = out
        log_trial(
            {
                "family": "F2",
                "trial": tid,
                "headline": out["cost_15bp"]["book"],
                "longonly": out["cost_15bp"]["longonly"],
                "sens_25bp_sharpe": out["cost_25bp"]["book"]["sharpe"],
            }
        )
    (ROOT / f"results_f2_{tag}.json").write_text(json.dumps(results, indent=1, default=float))
    print(
        "securities",
        px.shape[1],
        "with bars; eligible median",
        float(np.median([len(eligible(d)) for d in days[200::20]])),
    )


if __name__ == "__main__" and "--holdout" not in sys.argv:
    main()
