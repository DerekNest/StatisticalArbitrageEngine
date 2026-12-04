"""PAPER signal strategy: after a large exchange move, buy the Polymarket side it favors.

The rule is frozen in `spec/signal_v1.json` (content hash in `spec/signal_v1.sha256`); a test
fails if the defaults of `SignalParams` drift from it. Nothing here ever places an order.

Complexity per window and variant: O(G) time and space for the G points of the 100 ms grid
(about 9 000 for a 5 minute window plus the 30 minute sigma history), because the trailing
sigma is a rolling sum and the first trigger ends the scan.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from btcud.analysis.leadlag import GRID_NS, STALE_NS, grid_series
from btcud.analysis.makersim import bbo_at, level_size
from btcud.analysis.stats import moments, t_pvalue_one_sided
from btcud.analysis.windows import ASK, TokenData, WindowData, milli

NS = 1_000_000_000
MIN_SIGMA_RETURNS = 300  # of the 900 non-overlapping 2 s returns in 30 minutes
DEFAULT_FEE = {"rate": 0.05, "exponent": 1.0}
SPEC_PATH = Path(__file__).resolve().parents[3] / "spec" / "signal_v1.json"
F64 = NDArray[np.float64]


@dataclass(frozen=True)
class SignalParams:
    kind: str = "5m"
    venue: str = "cb:BTC-USD"
    lookback_s: float = 2.0
    threshold_sigma: float = 2.0
    sigma_window_s: float = 1800.0
    latency_s: float = 0.25  # signal to fill: feed delay, our order and the matcher
    size: float = 5.0  # paper shares, further limited by the displayed ask size
    min_mid: float = 0.1
    max_mid: float = 0.9
    no_entry_last_s: float = 15.0


@dataclass(frozen=True)
class FillModel:
    """How pessimistically the taker order at the displayed ask is assumed to execute.

    displayed: the order fills at the ask shown at t + latency (the original optimistic rule).
    competitor: it fills only if that ask level is still there, with no size reduction and no trade
        at its price, for `window_s` after t + latency (a faster competitor would have taken it).
    queue: size is what remains of the level shown at the signal after trades at its price between
        the signal and t + latency, capped by the size shown at t + latency.
    """

    mode: str = "displayed"
    window_s: float = 0.0


@dataclass
class SignalResult:
    slug: str
    entered: bool
    qty: float
    price: float  # ask paid per share
    fee_per_share: float
    won: bool
    n_trigger_episodes: int  # runs of consecutive trigger grid points in the eligible span
    t_signal_s: float = math.nan  # seconds after the window opened (diagnostics only)
    up_mid: float = math.nan  # Polymarket Up mid at the signal (diagnostics only)
    t_signal_ns: int = 0  # local receive-clock time of the signal (ns)
    up_favored: bool = False
    attempted: bool = False  # a valid trigger was found and an order would have been sent


def spec_sha256() -> str:
    return str(hashlib.sha256(SPEC_PATH.read_bytes()).hexdigest())


def load_spec() -> dict[str, Any]:
    spec: dict[str, Any] = json.loads(SPEC_PATH.read_text())
    return spec


def taker_fee_per_share(price: float, schedule: dict[str, Any] | None) -> float:
    s = schedule or DEFAULT_FEE
    fee: float = float(s["rate"]) * (price * (1.0 - price)) ** float(s["exponent"])
    return fee


def trailing_sigma(ret: F64, k: int, n_back: int) -> F64:
    """Rolling std of non-overlapping returns: sigma[j] uses ret[j-k], ret[j-2k], ..., ret[j-n_back*k].

    `ret[j]` is the k-step return ending at grid index j (NaN where undefined). The current
    return ret[j] is excluded, so a move never inflates its own threshold. NaN where fewer than
    MIN_SIGMA_RETURNS finite returns are available. Residue classes mod k are independent
    sub-series, each handled with cumulative sums: O(G) overall.
    """
    n = len(ret)
    sigma = np.full(n, np.nan)
    for c in range(k):
        r = ret[c::k]
        m = len(r)
        if m < 2:
            continue
        ok = np.isfinite(r)
        v = np.where(ok, r, 0.0)
        cnt = np.concatenate(([0], np.cumsum(ok)))
        s1 = np.concatenate(([0.0], np.cumsum(v)))
        s2 = np.concatenate(([0.0], np.cumsum(v * v)))
        idx = np.arange(m)
        lo = np.maximum(idx - n_back, 0)  # window is r[lo:idx], excluding r[idx]
        c_n = cnt[idx] - cnt[lo]
        a = s1[idx] - s1[lo]
        b = s2[idx] - s2[lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            var = (b - a * a / c_n) / (c_n - 1)
        out = np.where(c_n >= MIN_SIGMA_RETURNS, np.sqrt(np.clip(var, 0.0, None)), np.nan)
        sigma[c::k] = out
    return sigma


class GridCache:
    """Exchange log-mid on the 100 ms grid from `sigma_window_s` before a window to its end."""

    def __init__(self, mids: dict[str, tuple[Any, Any]]) -> None:
        self.mids = mids
        self._cache: dict[tuple[str, str, float], F64] = {}

    def get(self, w: WindowData, venue: str, sigma_window_s: float) -> F64:
        key = (w.slug, venue, sigma_window_s)
        if key not in self._cache:
            rx, mid = self.mids[venue]
            t0 = int((w.start - sigma_window_s) * NS)
            times = np.arange(t0, w.end * NS + 1, GRID_NS, dtype=np.int64)
            self._cache[key] = grid_series(times, rx, np.log(mid), STALE_NS)
        return self._cache[key]


def trades_at_price(tok: TokenData, price: float, t0: int, t1: int) -> float:
    """Total size traded at `price` in (t0, t1] (any side: both consume the level)."""
    lo = int(np.searchsorted(tok.trade_rx, t0, side="right"))
    hi = int(np.searchsorted(tok.trade_rx, t1, side="right"))
    if hi <= lo:
        return 0.0
    hit = np.abs(tok.trade_price[lo:hi] - price) < 5e-4
    return float(tok.trade_size[lo:hi][hit].sum())


def level_untouched(tok: TokenData, price: float, size0: float, t0: int, t1: int) -> bool:
    """The ask level never shrank below `size0` and nothing traded at it in (t0, t1]."""
    series = tok.levels.get((ASK, milli(price)))
    if series is not None:
        lo = int(np.searchsorted(series[0], t0, side="right"))
        hi = int(np.searchsorted(series[0], t1, side="right"))
        if hi > lo and bool((series[1][lo:hi] < size0 - 1e-9).any()):
            return False
    return trades_at_price(tok, price, t0, t1) == 0.0


def simulate_signal(
    w: WindowData, p: SignalParams, grid: GridCache, fill: FillModel | None = None
) -> SignalResult | None:
    """None if the window cannot be evaluated (no exchange history); else entered or flat."""
    fill = fill or FillModel()
    if p.venue not in grid.mids:
        return None
    x = grid.get(w, p.venue, p.sigma_window_s)
    k = round(p.lookback_s * NS / GRID_NS)
    j0 = round(p.sigma_window_s * NS / GRID_NS)  # grid index of the window start
    n_back = round(p.sigma_window_s / p.lookback_s)
    ret = np.full(len(x), np.nan)
    ret[k:] = x[k:] - x[:-k]
    sigma = trailing_sigma(ret, k, n_back)
    last = len(x) - 1 - round(p.no_entry_last_s * NS / GRID_NS)
    # The return must lie inside the window: its start index j - k is at or after j0.
    idx = np.arange(j0 + k, last + 1)
    thr = p.threshold_sigma * sigma[idx]
    fire = np.isfinite(ret[idx]) & np.isfinite(thr) & (thr > 0) & (np.abs(ret[idx]) >= thr)
    cand = idx[fire]
    if not np.isfinite(sigma[idx]).any():
        return None  # no usable sigma anywhere: not evaluable, not "no signal"
    episodes = int(fire[0]) + int(np.count_nonzero(fire[1:] & ~fire[:-1])) if len(fire) else 0
    t_start = int((w.start - p.sigma_window_s) * NS)
    flat = SignalResult(w.slug, False, 0.0, math.nan, 0.0, False, episodes)
    for j in cand:
        t = t_start + int(j) * GRID_NS
        bid_u, ask_u = bbo_at(w.up, t)
        mid_u = (bid_u + ask_u) / 2
        if not (p.min_mid <= mid_u <= p.max_mid):  # NaN fails this comparison too
            continue
        up_favored = bool(ret[j] > 0)
        tok = w.up if up_favored else w.down
        t_fill = t + round(p.latency_s * NS)
        _, ask = bbo_at(tok, t_fill)
        flat.attempted = True
        if not (0.0 < ask < 1.0):
            return flat  # first valid trigger found no usable ask: no second look this window
        shown = level_size(tok, ASK, milli(ask), t_fill)
        avail = shown
        if fill.mode == "competitor":
            if not level_untouched(tok, ask, shown, t_fill, t_fill + round(fill.window_s * NS)):
                return flat
        elif fill.mode == "queue":
            seen = level_size(tok, ASK, milli(ask), t)  # what the book showed when we decided
            if seen > 0:
                avail = min(shown, max(seen - trades_at_price(tok, ask, t, t_fill), 0.0))
        qty = min(p.size, avail)
        if qty < 1.0:
            return flat
        fee = taker_fee_per_share(ask, w.fee_schedule)
        won = (w.winner == "up") == up_favored
        t_sig = t / NS - w.start
        return SignalResult(
            w.slug,
            True,
            qty,
            float(ask),
            fee,
            won,
            episodes,
            t_sig,
            float(mid_u),
            t,
            up_favored,
            True,
        )
    return flat


def _bootstrap_ci(
    values: F64, weights: F64 | None, seed: int = 0, n_boot: int = 2000
) -> tuple[float, float]:
    """95% percentile bootstrap CI of sum(values) / sum(weights) (or the mean without weights)."""
    n = len(values)
    if n < 2:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, n, size=(n_boot, n))
    num = values[pick].sum(axis=1)
    den = weights[pick].sum(axis=1) if weights is not None else np.full(n_boot, float(n))
    stat = num / den
    return float(np.percentile(stat, 2.5)), float(np.percentile(stat, 97.5))


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    ph = k / n
    d = 1 + z * z / n
    centre = (ph + z * z / (2 * n)) / d
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


def summarize_signal(results: list[SignalResult]) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {"n_windows": 0}
    ent = [r for r in results if r.entered]
    out: dict[str, Any] = {
        "n_windows": n,
        "n_obs": len(ent),
        "entry_rate": len(ent) / n,
        "trigger_episodes_per_window": sum(r.n_trigger_episodes for r in results) / n,
        "windows_with_trigger": sum(1 for r in results if r.n_trigger_episodes > 0),
        "attempts": sum(1 for r in results if r.attempted),
        "fill_rate": len(ent) / max(sum(1 for r in results if r.attempted), 1),
    }
    if not ent:
        return out
    price = np.array([r.price for r in ent])
    fee = np.array([r.fee_per_share for r in ent])
    won = np.array([r.won for r in ent], dtype=float)
    qty = np.array([r.qty for r in ent])
    pnl_ps = won - price - fee  # net per share, dollars
    mean, std, skew, kurt = moments(pnl_ps)
    cost = qty * price
    pnl_usd = qty * pnl_ps
    lo, hi = _bootstrap_ci(pnl_ps, None)
    plo, phi = _bootstrap_ci(pnl_usd, cost)
    hlo, hhi = _wilson(int(won.sum()), len(ent))
    out.update(
        {
            "hit_rate": float(won.mean()),
            "hit_ci": [hlo, hhi],
            "avg_price": float(price.mean()),
            "avg_fee_per_share": float(fee.mean()),
            "gross_cents_per_share": float(100 * (won - price).mean()),
            "net_cents_per_share": 100 * mean,
            "net_cents_per_share_ci": [100 * lo, 100 * hi],
            "pnl_per_dollar": float(pnl_usd.sum() / cost.sum()),
            "pnl_per_dollar_ci": [plo, phi],
            "pnl_total_usd": float(pnl_usd.sum()),
            "avg_qty": float(qty.mean()),
            "pnl_std_per_share": std,
            "sr": mean / std if std > 0 else 0.0,
            "skew": skew,
            "kurt": kurt,
            "p_one_sided": t_pvalue_one_sided(mean, std, len(ent)),
        }
    )
    return out


def evaluate_signal(
    windows: list[WindowData], p: SignalParams, grid: GridCache, fill: FillModel | None = None
) -> dict[str, Any]:
    results = [
        r
        for w in windows
        if w.kind == p.kind and not w.degraded and w.winner
        if (r := simulate_signal(w, p, grid, fill)) is not None
    ]
    out = summarize_signal(results)
    out["n_windows_available"] = sum(1 for w in windows if w.kind == p.kind)
    return out


def signal_variants() -> list[SignalParams]:
    """The frozen primary rule plus its two latency sensitivities, as listed in the spec."""
    spec = load_spec()
    base = SignalParams(**spec["params"])
    extras = [SignalParams(**{**spec["params"], **e}) for e in spec["extra_trials"]]
    return [base, *extras]


FILLS_SPEC_PATH = SPEC_PATH.with_name("signal_v1_fills.json")


def fills_spec_sha256() -> str:
    return str(hashlib.sha256(FILLS_SPEC_PATH.read_bytes()).hexdigest())


def fill_variants(include_base: bool = True) -> list[tuple[str, SignalParams, FillModel]]:
    """Named (params, fill model) variants: the 3 original latency trials plus the pessimistic set.

    The pessimistic set is frozen in `spec/signal_v1_fills.json`; it only changes the latency and
    the fill model of the primary rule, never the rule itself.
    """
    spec = load_spec()
    out: list[tuple[str, SignalParams, FillModel]] = []
    if include_base:
        out += [(f"displayed_{v.latency_s:g}s", v, FillModel()) for v in signal_variants()]
    for item in json.loads(FILLS_SPEC_PATH.read_text())["variants"]:
        params = SignalParams(**{**spec["params"], "latency_s": item["latency_s"]})
        out.append((item["name"], params, FillModel(item["mode"], item.get("window_s", 0.0))))
    return out
