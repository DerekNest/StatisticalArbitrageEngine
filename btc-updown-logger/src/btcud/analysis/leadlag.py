"""Does exchange spot lead the Polymarket Up quote? (or the other way round)

For horizon h, on a 100 ms grid inside each window, with non-overlapping blocks of length h:
  x_leads:  corr( exchange log-return over [t-h, t],  Up-mid change over [t, t+h] )
  pm_leads: corr( Up-mid change over [t-h, t],  exchange log-return over [t, t+h] )
A venue that leads shows x_leads clearly above pm_leads. All times are local receive times, so
the measured lead includes each feed's own network latency (see `btcud verify` for rx-ets).
Complexity: O(W * G) for W windows and G grid points per window, plus O(E log E) to load quotes.
"""

from __future__ import annotations

import math
from array import array
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
from numpy.typing import NDArray

from btcud.analysis.windows import WindowData
from btcud.storage import iter_stream

NS = 1_000_000_000
GRID_NS = 100_000_000
HORIZONS_S = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0)
TIME_BINS = ("all", "q1", "q2", "q3", "q4")
PRICE_BINS = ("all", "mid<0.1", "0.1-0.25", ">0.25")  # |Up mid - 0.5| buckets, capped at 0.4
STALE_NS = 2 * NS
# Pre-declared restriction: only look at Up mids in [0.1, 0.9], where the book is not pinned
# against the 0/1 bounds and moves are not truncated.
MAX_DIST_FROM_HALF = 0.4
_N = NormalDist()


def load_mids(root: Path, days: list[str], t_lo: int, t_hi: int) -> dict[str, tuple[Any, Any]]:
    """Per venue/symbol mid-price series (rx ns, mid) restricted to [t_lo, t_hi]."""
    rx: dict[str, array[int]] = defaultdict(lambda: array("q"))
    mid: dict[str, array[float]] = defaultdict(lambda: array("d"))
    for rec in iter_stream(root, "px", set(days)):
        if rec["t"] != "q" or not t_lo <= rec["rx"] <= t_hi:
            continue
        key = f"{rec['x']}:{rec['sym']}"
        rx[key].append(rec["rx"])
        mid[key].append((rec["bid"] + rec["ask"]) / 2)
    return {
        k: (np.frombuffer(rx[k], dtype=np.int64), np.frombuffer(mid[k], dtype=np.float64))
        for k in rx
    }


def grid_series(
    times: NDArray[np.int64], rx: NDArray[np.int64], val: NDArray[np.float64], max_stale: int | None
) -> NDArray[np.float64]:
    """Last known value at or before each grid time; NaN where older than `max_stale`."""
    idx = np.searchsorted(rx, times, side="right") - 1
    out = np.where(idx >= 0, val[np.clip(idx, 0, None)], np.nan)
    if max_stale is not None:
        age = times - rx[np.clip(idx, 0, None)]
        out = np.where((idx >= 0) & (age <= max_stale), out, np.nan)
    return out.astype(np.float64)


def up_mid(w: WindowData) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    tok = w.up
    mid = (tok.bbo_bid + tok.bbo_ask) / 2
    ok = np.isfinite(mid)
    return tok.bbo_rx[ok], mid[ok]


def block_samples(
    x: NDArray[np.float64], pm: NDArray[np.float64], k: int
) -> dict[str, NDArray[np.float64]]:
    """Non-overlapping block samples at stride k on one window's grid (vectorised)."""
    n = len(x)
    s = np.arange(k, n - k, k)
    if len(s) == 0:
        return {}
    return {
        "x_back": x[s] - x[s - k],
        "pm_fwd": pm[s + k] - pm[s],
        "pm_back": pm[s] - pm[s - k],
        "x_fwd": x[s + k] - x[s],
        "frac": s / n,
        "dist": np.abs(pm[s] - 0.5),
    }


def _bin_mask(sample: dict[str, NDArray[np.float64]], tbin: str, pbin: str) -> NDArray[np.bool_]:
    frac, dist = sample["frac"], sample["dist"]
    m = dist <= MAX_DIST_FROM_HALF
    if tbin != "all":
        q = int(tbin[1]) - 1
        m &= (frac >= q / 4) & (frac < (q + 1) / 4)
    if pbin == "mid<0.1":
        m &= dist < 0.1
    elif pbin == "0.1-0.25":
        m &= (dist >= 0.1) & (dist < 0.25)
    elif pbin == ">0.25":
        m &= dist >= 0.25
    return m


def corr_stats(a: NDArray[np.float64], b: NDArray[np.float64]) -> dict[str, float]:
    """Pearson r, regression slope of b on a, t-stat and two-sided p (normal approximation)."""
    n = len(a)
    if n < 30 or a.std() == 0 or b.std() == 0:
        return {
            "n": float(n),
            "r": math.nan,
            "se_r": math.nan,
            "beta": math.nan,
            "t": math.nan,
            "p_two_sided": 1.0,
            "std_a": math.nan,
            "move_cents": math.nan,
        }
    r = float(np.corrcoef(a, b)[0, 1])
    beta = float(np.cov(a, b)[0, 1] / a.var(ddof=1))
    t = r * math.sqrt((n - 2) / max(1e-12, 1 - r * r))
    std_a = float(a.std(ddof=1))
    return {
        "n": float(n),
        "r": r,
        "se_r": (1 - r * r) / math.sqrt(n - 1),
        "beta": beta,
        "t": t,
        "p_two_sided": 2 * (1 - _N.cdf(abs(t))),
        "std_a": std_a,
        # Expected change of the second series, in cents per share, after a one-sigma move of
        # the first; compare with the 1c minimum tick / typical spread.
        "move_cents": beta * std_a * 100,
    }


def run_leadlag(
    windows: list[WindowData], mids: dict[str, tuple[Any, Any]], kind: str
) -> list[dict[str, Any]]:
    """All (venue, horizon, time bin, price bin, direction) statistics for one window kind."""
    rows: list[dict[str, Any]] = []
    for venue, (vrx, vmid) in sorted(mids.items()):
        logmid = np.log(vmid)
        for h in HORIZONS_S:
            k = round(h * NS / GRID_NS)
            pooled: dict[str, list[NDArray[np.float64]]] = defaultdict(list)
            for w in windows:
                if w.kind != kind or w.degraded:
                    continue
                times = np.arange(w.start * NS, w.end * NS + 1, GRID_NS, dtype=np.int64)
                x = grid_series(times, vrx, logmid, STALE_NS)
                prx, pmid = up_mid(w)
                if len(prx) == 0:
                    continue
                pm = grid_series(times, prx, pmid, None)
                sample = block_samples(x, pm, k)
                if not sample:
                    continue
                ok = np.isfinite(sample["x_back"]) & np.isfinite(sample["pm_fwd"])
                ok &= np.isfinite(sample["pm_back"]) & np.isfinite(sample["x_fwd"])
                for key, arr in sample.items():
                    pooled[key].append(arr[ok])
            if not pooled:
                continue
            cat = {key: np.concatenate(v) for key, v in pooled.items()}
            for tbin in TIME_BINS:
                for pbin in PRICE_BINS:
                    mask = _bin_mask(cat, tbin, pbin)
                    for direction, (a_key, b_key) in {
                        "x_leads": ("x_back", "pm_fwd"),
                        "pm_leads": ("pm_back", "x_fwd"),
                    }.items():
                        st = corr_stats(cat[a_key][mask], cat[b_key][mask])
                        rows.append(
                            {
                                "kind": kind,
                                "venue": venue,
                                "h_s": h,
                                "tbin": tbin,
                                "pbin": pbin,
                                "direction": direction,
                                **st,
                            }
                        )
    return rows
