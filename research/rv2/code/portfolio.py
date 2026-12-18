"""Weekly long-only top-N portfolio simulator shared by F2 (preferreds) and F3 (BDCs).

Timing: the score for rebalance day t uses data through the close of t-1; the book trades at the close of t and
holds with drifting weights until the next rebalance close. A security that stops trading is sold at its last
close (proceeds sit in the book at zero excess return until the next rebalance).
Complexity: O(D * N) time and memory for D days and N securities.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def week_starts(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """First trading day of each ISO week."""
    s = pd.Series(days, index=days)
    key = days.isocalendar().year.astype(str) + "-" + days.isocalendar().week.astype(str)
    return pd.DatetimeIndex(s.groupby(key.values).min().sort_values().values)


def simulate_topn(ret: pd.DataFrame, score_fn: Callable[[pd.Timestamp], pd.Series], n: int,
                  cost_per_side: float) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Return (daily net book return, daily turnover charge, holdings log).

    `ret` holds daily simple returns from forward-filled closes, so a day without a trade earns 0 and a delisted
    security earns 0 after its last close (sold there, in effect). `score_fn(prev_day)` returns scores for eligible
    securities using data through prev_day; the n LOWEST scores are bought.
    """
    days = ret.index
    rebal = set(week_starts(days)[1:])
    r = ret.fillna(0.0).to_numpy()
    cols = {c: i for i, c in enumerate(ret.columns)}
    w = np.zeros(ret.shape[1])
    out = np.zeros(len(days))
    costs = np.zeros(len(days))
    log = []
    for k in range(1, len(days)):
        out[k] = float((w * r[k]).sum())
        cash_share = 1.0 - w.sum()
        vals = w * (1 + r[k])
        tot = vals.sum() + cash_share
        w = vals / tot if tot > 0 else np.zeros_like(w)
        if days[k] in rebal:
            sc = score_fn(days[k - 1]).dropna()
            sc = sc[sc.index.isin(ret.columns)]
            picks = sc.nsmallest(n).index if len(sc) >= n else sc.index
            target = np.zeros_like(w)
            if len(picks):
                target[[cols[p] for p in picks]] = 1.0 / len(picks)
            turn = float(np.abs(target - w).sum())
            costs[k] = cost_per_side * turn
            out[k] -= costs[k]
            w = target
            log.append({"day": days[k], "picks": list(picks), "n_eligible": int(len(sc)), "turnover": turn})
    return pd.Series(out, index=days), pd.Series(costs, index=days), pd.DataFrame(log)


def ew_index(ret: pd.DataFrame, eligible_fn: Callable[[pd.Timestamp], pd.Index]) -> pd.Series:
    """Equal-weight index of eligible securities, membership refreshed weekly, daily rebalanced (benchmark only)."""
    days = ret.index
    rebal = week_starts(days)
    members: pd.Index = pd.Index([])
    out = []
    rb = set(rebal)
    for k, d in enumerate(days):
        if k > 0 and d in rb:
            members = eligible_fn(days[k - 1])
        row = ret.loc[d, members] if len(members) else pd.Series(dtype=float)
        out.append(float(row.mean()) if row.notna().any() else 0.0)
    return pd.Series(out, index=days)
