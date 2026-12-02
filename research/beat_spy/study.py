"""Run the pre-registered checks in PREREGISTRATION.md and write results.json.

Usage (from research/):  python3 -m beat_spy.study [--refresh]
Bootstrap cost: draws * window array of daily return indices, O(draws * window) time and space per window.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beat_spy.data import load  # noqa: E402
from beat_spy.sleeve import TD, Costs, backtest, metrics, weights  # noqa: E402

END = "2026-12-01"
PERIODS = {"2016_2023": ("2016-01-01", "2023-12-31"), "2024_now": ("2024-01-01", END), "full": ("2016-01-01", END),
           "last_12m": ("2025-12-01", END)}
REAL = Costs(spy_bps=2.0, crypto_bps=25.0, margin_spread=0.03)
HARNESS = Costs()
SEED = 20261202


def variants(df: pd.DataFrame, phase: int = 0) -> dict[str, pd.Series]:
    return {
        "S0": backtest(df, weights(df, 1.0, 0.0, phase), HARNESS),
        "L75": backtest(df, weights(df, 0.75, 0.25, phase), HARNESS),
        "L100": backtest(df, weights(df, 1.0, 0.25, phase), HARNESS),
        "L100h": backtest(df, weights(df, 1.0, 0.125, phase), HARNESS),
        "L100r": backtest(df, weights(df, 1.0, 0.25, phase, lag=1), REAL),
    }


def cagr(r: np.ndarray | pd.Series) -> float:
    r = np.asarray(r)
    return float(np.prod(1 + r) ** (TD / len(r)) - 1)


def stationary_paths(n: int, window: int, draws: int, mean_block: int, rng: np.random.Generator) -> np.ndarray:
    """Index paths of the stationary bootstrap (Politis-Romano): geometric blocks, wrap-around."""
    idx = np.empty((draws, window), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, draws)
    jump = rng.random((draws, window)) < 1.0 / mean_block
    fresh = rng.integers(0, n, (draws, window))
    for t in range(1, window):
        idx[:, t] = np.where(jump[:, t], fresh[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def bootstrap(spy: np.ndarray, book: np.ndarray, rf: np.ndarray, window: int, draws: int = 5000) -> dict[str, float]:
    rng = np.random.default_rng(SEED + window)
    idx = stationary_paths(len(spy), window, draws, 21, rng)
    s, b, f = spy[idx], book[idx], rf[idx]
    cs = np.prod(1 + s, axis=1) ** (TD / window) - 1
    cb = np.prod(1 + b, axis=1) ** (TD / window) - 1
    ss = (s - f).mean(axis=1) / (s - f).std(axis=1)
    sb = (b - f).mean(axis=1) / (b - f).std(axis=1)
    return {
        "p_cagr_beats": float((cb > cs).mean()),
        "p_sharpe_beats": float((sb > ss).mean()),
        "median_excess_cagr": float(np.median(cb - cs)),
        "p05_excess_cagr": float(np.quantile(cb - cs, 0.05)),
        "p95_excess_cagr": float(np.quantile(cb - cs, 0.95)),
    }


def breakeven_drag(spy: pd.Series, book: pd.Series) -> float:
    """Constant annual drag (fraction of equity) subtracted from the book at which its CAGR equals SPY's."""
    target = cagr(spy)
    lo, hi = 0.0, 0.5
    if cagr(book) <= target:
        return 0.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if cagr(book - mid / TD) > target:
            lo = mid
        else:
            hi = mid
    return float((lo + hi) / 2)


def best_year_out(spy: pd.Series, book: pd.Series, k: int = 1) -> dict[str, float]:
    ex = {y: cagr(book[book.index.year == y]) - cagr(spy[spy.index.year == y]) for y in sorted(set(book.index.year))}
    worst = sorted(ex, key=lambda y: ex[y], reverse=True)[:k]
    keep = ~book.index.year.isin(worst)
    return {"dropped": [int(y) for y in worst], "book_cagr": cagr(book[keep]), "spy_cagr": cagr(spy[keep])}


def deflated(sr_ann: float, n_obs: int, n_trials: int, sr_var_ann: float, skew: float, kurt: float) -> float:
    from scipy import stats

    g = 0.5772156649
    sr = sr_ann / math.sqrt(TD)
    var = sr_var_ann / TD
    n = max(n_trials, 2)
    sr0 = math.sqrt(var) * ((1 - g) * stats.norm.ppf(1 - 1 / n) + g * stats.norm.ppf(1 - 1 / (n * math.e)))
    den = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr * sr, 1e-12))
    return float(stats.norm.cdf((sr - sr0) * math.sqrt(n_obs - 1) / den))


def grid_sharpes(df: pd.DataFrame, rf: pd.Series) -> dict[str, float]:
    """Full-sample sleeve-alone Sharpe of the 8 lead-round grid members (lookback x sma/momentum), for the DSR variance."""
    from beat_spy.sleeve import COINS, REBAL

    res: dict[str, float] = {}
    px = df[list(COINS)]
    for kind in ("sma", "mom"):
        for lb in (21, 63, 126, 252):
            raw = (px > px.rolling(lb, min_periods=lb).mean()) if kind == "sma" else (px / px.shift(lb) - 1 > 0)
            keep = (np.arange(len(raw)) % REBAL) == 0
            sig = raw.fillna(False).astype(float).where(pd.Series(keep, index=raw.index), axis=0).ffill().fillna(0.0)
            w = pd.DataFrame(0.0, index=df.index, columns=["SPY", *COINS])
            for c in COINS:
                w[c] = sig[c] * 0.125
            r = backtest(df, w, HARNESS).loc["2016-01-01":END]
            ex = r - rf.reindex(r.index)
            res[f"{kind}{lb}"] = float(ex.mean() / ex.std() * math.sqrt(TD))
    return res


def main(refresh: bool = False) -> dict:
    from scipy import stats

    df = load(refresh).loc[:END]
    spy_ret = df["SPY"].pct_change()
    rf = df["rf"]
    out: dict = {"end": END, "table": {}, "phases": {}, "lag": {}, "crypto_bps": {}, "margin": {}}

    v = variants(df)
    for pname, (a, b) in PERIODS.items():
        out["table"][pname] = {k: metrics(r.loc[a:b], rf, spy_ret) for k, r in v.items()}

    # 2. refresh-phase robustness (L100r and L75 with their stated costs)
    for p in range(5):
        vp = variants(df, p)
        out["phases"][p] = {}
        for pname, (a, b) in PERIODS.items():
            out["phases"][p][pname] = {k: {x: metrics(vp[k].loc[a:b], rf)[x] for x in ("cagr", "sharpe", "maxdd")}
                                       for k in ("S0", "L75", "L100", "L100r")}

    # 3. execution lag, crypto cost and margin spread (L100, full sample)
    w100 = weights(df, 1.0, 0.25)
    for lag in (0, 1, 2):
        r = backtest(df, weights(df, 1.0, 0.25, lag=lag), HARNESS)
        out["lag"][lag] = {pn: metrics(r.loc[a:b], rf)["cagr"] for pn, (a, b) in PERIODS.items()}
    for bps in (10, 25, 50):
        r = backtest(df, w100, Costs(crypto_bps=bps))
        out["crypto_bps"][bps] = {pn: metrics(r.loc[a:b], rf)["cagr"] for pn, (a, b) in PERIODS.items()}
    for ms in (0.01, 0.03, 0.05):
        r = backtest(df, w100, Costs(margin_spread=ms))
        out["margin"][ms] = {pn: metrics(r.loc[a:b], rf)["cagr"] for pn, (a, b) in PERIODS.items()}

    # 4. calendar years and best-year-out (full sample, L100r vs S0)
    full = slice(*PERIODS["full"])
    s0, bk = v["S0"].loc[full], v["L100r"].loc[full]
    out["years"] = {int(y): {"S0": cagr(s0[s0.index.year == y]), "L75": cagr(v["L75"].loc[full][s0.index.year == y]),
                             "L100r": cagr(bk[bk.index.year == y])} for y in sorted(set(s0.index.year))}
    out["best_year_out"] = {k: best_year_out(s0, bk, k) for k in (1, 2)}

    # 5. break-even drag
    out["breakeven_drag"] = {pn: breakeven_drag(v["S0"].loc[a:b], v["L100r"].loc[a:b]) for pn, (a, b) in PERIODS.items()}

    # 6. bootstrap on the full sample
    ss, bb, ff = s0.to_numpy(), bk.to_numpy(), rf.reindex(s0.index).to_numpy()
    halved = bb - 0.5 * (bb - ss).mean()
    out["bootstrap"] = {}
    zero = bb - (bb - ss).mean()
    for label, series in (("L100r", bb), ("L100r_half_edge", halved), ("L100r_zero_edge", zero)):
        out["bootstrap"][label] = {f"{y}y": bootstrap(ss, series, ff, 252 * y) for y in (1, 3, 5)}

    # 7. deflated Sharpe of the sleeve alone (cap 25%, no core) over the full sample
    sl = backtest(df, weights(df, 0.0, 0.25), HARNESS).loc[full]
    ex = sl - rf.reindex(sl.index)
    sr = float(ex.mean() / ex.std() * math.sqrt(TD))
    ledger_sr = [json.loads(line)["oos"]["sharpe"] for line in open(Path(__file__).resolve().parents[1] / "ledger.jsonl")
                 if '"oos"' in line]
    sr_var = float(np.var(ledger_sr))
    grid = grid_sharpes(df, rf)
    out["grid_sharpes"] = grid
    sr_var_grid = float(np.var(list(grid.values())))
    out["deflated"] = {
        "sr_var_ann_grid": sr_var_grid,
        "dsr_grid_n8": deflated(sr, len(sl), 8, sr_var_grid, float(stats.skew(ex)), float(stats.kurtosis(ex, fisher=False))),
        "dsr_grid_n34": deflated(sr, len(sl), 34, sr_var_grid, float(stats.skew(ex)), float(stats.kurtosis(ex, fisher=False))),
        "sleeve_sharpe": sr, "n_obs": len(sl), "sr_var_ann_ledger": sr_var,
        "dsr_n34": deflated(sr, len(sl), 34, sr_var, float(stats.skew(ex)), float(stats.kurtosis(ex, fisher=False))),
        "dsr_n420": deflated(sr, len(sl), 420, sr_var, float(stats.skew(ex)), float(stats.kurtosis(ex, fisher=False))),
        "kurtosis": float(stats.kurtosis(ex, fisher=False)),
    }
    incr = (bk - s0)
    out["increment"] = {"mean_ann": float(incr.mean() * TD), "t_naive": float(incr.mean() / incr.std() * math.sqrt(len(incr)))}

    # 8. pre-registered decision rule
    def pass_rule(r: pd.Series, bench: pd.Series, rfs: pd.Series) -> dict[str, bool]:
        m, mb = metrics(r, rfs), metrics(bench, rfs)
        return {"cagr": m["cagr"] > mb["cagr"], "sharpe": m["sharpe"] > mb["sharpe"], "dd": m["maxdd"] > mb["maxdd"] - 0.05}

    rule = {pn: pass_rule(v["L100r"].loc[a:b], v["S0"].loc[a:b], rf) for pn, (a, b) in PERIODS.items() if pn in ("2024_now", "full")}
    byo = out["best_year_out"][1]
    rule["best_year_out_cagr"] = byo["book_cagr"] > byo["spy_cagr"]
    rule["bootstrap_3y_p>=0.70"] = out["bootstrap"]["L100r"]["3y"]["p_cagr_beats"] >= 0.70
    rule["worst_phase_beats_cagr_sharpe"] = all(
        out["phases"][p]["full"]["L100r"]["cagr"] > out["phases"][p]["full"]["S0"]["cagr"]
        and out["phases"][p]["full"]["L100r"]["sharpe"] > out["phases"][p]["full"]["S0"]["sharpe"] for p in range(5))
    out["rule"] = rule
    out["overall_pass"] = all(all(x.values()) if isinstance(x, dict) else x for x in rule.values())
    return out


if __name__ == "__main__":
    res = main("--refresh" in sys.argv)
    Path(__file__).with_name("results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("rule", "overall_pass", "breakeven_drag", "deflated", "increment")}, indent=1, default=float))
