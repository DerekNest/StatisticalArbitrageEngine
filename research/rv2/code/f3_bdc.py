"""F3 BDC discount to NAV: buy BDCs whose price/NAV discount is unusually wide versus their own history.

NAV per share comes from SEC XBRL (us-gaap:NetAssetValuePerShare, 10-Q/10-K only), each value usable from the
session after its `filed` date. The first-filed fact per period end is used, converted to today's share
units with Alpaca's split factor so reverse splits do not create fake discounts.
Complexity: O(D * N) for the discount panel and O(D * N) per simulated trial.
"""

from __future__ import annotations

import gzip
import json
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

START, END = "2014-06-01", "2026-12-10"
EXCLUDE = {
    "SILO",
    "AFCG",
    "RVII",
}  # not operating BDCs in the dev window (pharma shell, mortgage REIT, 2026 fund)


def nav_panel(days: pd.DatetimeIndex, facts: list[dict], split_factor: pd.Series) -> pd.Series:
    """NAV in today's share units, as known at each close (filed strictly before the day)."""
    df = pd.DataFrame(facts)
    if df.empty:
        return pd.Series(np.nan, index=days)
    df["end"], df["filed"] = pd.to_datetime(df["end"]), pd.to_datetime(df["filed"])
    df = df.sort_values("filed").drop_duplicates("end", keep="first")  # original, not restated, figure
    sf = split_factor.reindex(split_factor.index.union(df["end"])).sort_index().bfill().ffill()
    df["nav_now_units"] = df["val"] * sf.reindex(df["end"]).to_numpy()
    known = df.sort_values("filed")
    # for each day keep the value with the latest period end among facts filed before that day
    ends = np.full(len(days), np.datetime64("NaT"), dtype="datetime64[ns]")
    vals = np.full(len(days), np.nan)
    for _, row in known.iterrows():
        idx = days.searchsorted(row["filed"], side="right")
        e = np.datetime64(row["end"])
        sl = slice(idx, len(days))
        better = np.isnat(ends[sl]) | (ends[sl] <= e)
        ends[sl] = np.where(better, e, ends[sl])
        vals[sl] = np.where(better, row["nav_now_units"], vals[sl])
    return pd.Series(vals, index=days)


def main() -> None:
    blob = json.load(gzip.open(ROOT / "data" / "bdc_navs.json.gz"))
    tick = {
        c: v["ticker"] for c, v in blob["map"].items() if v["ticker"] not in EXCLUDE and blob["navs"].get(c)
    }
    syms = sorted(set(tick.values()))
    adj = cached_alpaca("bdc", syms, START, END, "all")
    spl = cached_alpaca("bdc", syms, START, END, "split")
    adj, spl = adj[adj.v > 0], spl[spl.v > 0]
    px = adj.pivot(index="t", columns="sym", values="c").sort_index()
    sp = spl.pivot(index="t", columns="sym", values="c").reindex(px.index)
    vol = spl.pivot(index="t", columns="sym", values="v").reindex(px.index)
    rawsp = cached_alpaca("bdc", syms, START, END, "raw")
    rawsp = rawsp[rawsp.v > 0].pivot(index="t", columns="sym", values="c").reindex(px.index)
    days = px.index
    disc = pd.DataFrame(index=days, columns=px.columns, dtype=float)
    for c, t in tick.items():
        if t not in px.columns:
            continue
        factor = (sp[t] / rawsp[t]).dropna()  # split-adjusted / raw: converts old share units to today's
        nav = nav_panel(days, blob["navs"][c], factor)
        d = sp[t].ffill() / nav - 1
        disc[t] = d.where((d > -0.7) & (d < 1.0))  # sanity band: drops mismatched units / non-BDC periods
    traded = px.notna()
    dv = (sp * vol).rolling(20, min_periods=10).median()
    dhist = disc.notna().cumsum()
    z = {
        w: (disc - disc.rolling(w, min_periods=w // 2).mean()) / disc.rolling(w, min_periods=w // 2).std()
        for w in (252, 126)
    }
    test_days = days[days >= pd.Timestamp("2016-01-04")]
    ret = px.ffill().pct_change().where(px.ffill().notna()).loc[test_days]

    def eligible(d: pd.Timestamp, floor: float = 1_000_000) -> pd.Index:
        ok = traded.loc[d] & (dhist.loc[d] >= 252) & (dv.loc[d] >= floor) & disc.loc[d].notna()
        return ok[ok].index

    def score(w: int, floor: float):  # noqa: ANN202
        def f(d: pd.Timestamp) -> pd.Series:
            el = eligible(d, floor)
            return z[w].loc[d, el]

        return f

    spy = yahoo("SPY")["adjclose"].pct_change().reindex(test_days).fillna(0.0)
    cash = tbill_daily().reindex(test_days).ffill().fillna(0.0)
    ew = ew_index(ret, lambda d: eligible(d, 250_000))
    tag = "holdout" if holdout_allowed() else "dev"
    results = {}
    for tid, (w, floor, n) in {"B1": (252, 1e6, 8), "B2": (126, 1e6, 8), "B3": (252, 2.5e5, 12)}.items():
        out = {}
        for cost in (0.0010, 0.0025):
            r, c, log = simulate_topn(ret, score(w, floor), n, cost)
            r = r.iloc[1:]
            book = 0.5 * spy.loc[r.index] + 0.5 * r
            bs = book_stats(book, spy.loc[r.index], cash.loc[r.index], n_family=3)
            lo, ex_ew = (r - cash).loc[r.index], (ew - cash).loc[r.index]
            beta = float(np.cov(lo, ex_ew)[0, 1] / ex_ew.var())
            res = lo - beta * ex_ew
            ss = sleeve_stats(res, (spy - cash).loc[r.index])
            extra = {
                "longonly_sharpe": sharpe(lo),
                "ew_universe_sharpe": sharpe(ex_ew),
                "alpha_vs_ew_ann": float(res.mean() * 252),
                "alpha_vs_ew_t": float(res.mean() / res.std() * np.sqrt(len(res))),
                "beta_vs_ew": beta,
                "turnover_per_year": float(log.turnover.sum() / (len(r) / 252)),
                "median_eligible": float(log.n_eligible.median()),
                "gross_alpha_vs_ew_ann": float((res + c.loc[r.index]).mean() * 252),
            }
            out[f"cost_{int(cost * 1e4)}bp"] = {
                "book": bs,
                "alpha_vs_ew_by_year": ss["by_year"],
                "longonly": extra,
            }
            log.to_csv(ROOT / f"picks_{tid}_{tag}_{int(cost * 1e4)}bp.csv", index=False)
            print(
                tid,
                int(cost * 1e4),
                json.dumps(
                    {
                        "book": round(bs["sharpe"], 3),
                        "spy": round(bs["spy_sharpe"], 3),
                        "alpha_t": round(bs["alpha_t"], 2),
                        "dd": round(bs["maxdd"], 3),
                        "spy_dd": round(bs["spy_maxdd"], 3),
                        "yrs_alpha_pos": ss["years_pos"],
                        **{k: round(v, 3) for k, v in extra.items()},
                        "finalist": bs["finalist"],
                    }
                ),
            )
        results[tid] = out
        log_trial(
            {
                "family": "F3",
                "trial": tid,
                "headline": out["cost_10bp"]["book"],
                "longonly": out["cost_10bp"]["longonly"],
                "sens_25bp_sharpe": out["cost_25bp"]["book"]["sharpe"],
            }
        )
    (ROOT / f"results_f3_{tag}.json").write_text(json.dumps(results, indent=1, default=float))
    cov = disc.loc[test_days].notna().sum(axis=1)
    print(
        "BDCs with a discount series:",
        int((disc.notna().sum() > 0).sum()),
        "median per day",
        float(cov.median()),
    )


if __name__ == "__main__" and "--holdout" not in sys.argv:
    main()
