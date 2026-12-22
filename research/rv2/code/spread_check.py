"""Measure real NBBO half-spreads for F2 picks at the close (15:55-16:00 ET) from Alpaca SIP quotes.

Samples rebalance days at random (fixed seed) from the dev picks file and reports the median and mean quoted
half-spread in bp of mid, which the pre-registered 15 bp/side has to cover. Complexity: O(S) requests.
"""

from __future__ import annotations

import ast
import json
import sys

import numpy as np
import pandas as pd
from rv2_common import ROOT, _alpaca_get

QUOTES = "https://data.alpaca.markets/v2/stocks/quotes"


def half_spreads(sym: str, day: pd.Timestamp) -> list[float]:
    t0 = pd.Timestamp(day.date()).tz_localize("America/New_York") + pd.Timedelta(hours=15, minutes=55)
    js = _alpaca_get(
        QUOTES,
        {
            "symbols": sym,
            "start": t0.isoformat(),
            "end": (t0 + pd.Timedelta(minutes=5)).isoformat(),
            "feed": "sip",
            "limit": 10000,
        },
    )
    out = []
    for q in (js.get("quotes") or {}).get(sym, []):
        b, a = q.get("bp", 0), q.get("ap", 0)
        if b > 0 and a > b and (a - b) / ((a + b) / 2) < 0.2:
            out.append((a - b) / (a + b) * 1e4)  # half-spread in bp of mid
    return out


def main(trial: str = "P3", n_samples: int = 150) -> None:
    picks = pd.read_csv(ROOT / f"picks_{trial}_dev_15bp.csv")
    pairs = [(d, s) for d, p in zip(picks.day, picks.picks, strict=True) for s in ast.literal_eval(p)]
    rng = np.random.default_rng(7)
    sample = [pairs[i] for i in rng.choice(len(pairs), size=min(n_samples, len(pairs)), replace=False)]
    per = []
    for d, s in sample:
        hs = half_spreads(s.split("#")[0], pd.Timestamp(d))
        if hs:
            per.append(float(np.median(hs)))
    arr = np.array(per)
    res = {
        "trial": trial,
        "samples_with_quotes": len(arr),
        "of": len(sample),
        "median_half_spread_bp": float(np.median(arr)),
        "mean_half_spread_bp": float(arr.mean()),
        "p75_bp": float(np.percentile(arr, 75)),
        "p90_bp": float(np.percentile(arr, 90)),
    }
    print(json.dumps(res))
    (ROOT / f"spread_check_{trial}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["P3"]))
