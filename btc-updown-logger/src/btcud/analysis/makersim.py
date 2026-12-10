"""PAPER passive maker simulator: a bid ladder on both tokens of each window, replayed on the
recorded book. Nothing here talks to any exchange; it only reads cached windows.

Fill rules (deliberately conservative):
  * an order joins the back of the queue: everything resting at its price at placement is ahead
    and is only removed by executed trades at that price (cancels ahead of us do not help);
  * a trade strictly below our price means every better bid, ours included, was consumed: full fill;
  * a best ask strictly below our price (book crossed through us) fills the remainder;
  * orders are post-only: an order that would be marketable at placement is not placed;
  * maker fee 0, taker fee from the market's own feeSchedule for any taker leg.
Complexity per window and variant: O(L log E + T) for L orders, E level changes and T trades.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from btcud.analysis.stats import deflated_sharpe, holm, moments, t_pvalue_one_sided
from btcud.analysis.windows import ASK, BID, TokenData, WindowData, milli

NS = 1_000_000_000


@dataclass(frozen=True)
class LadderParams:
    kind: str = "5m"
    top: float = 0.48  # highest bid price on each side
    step: float = 0.01  # spacing between ladder rungs
    levels: int = 3  # rungs per side
    size: float = 5.0  # shares per rung
    place_s: float = 0.0  # placement time, seconds after window start
    cancel_s: float = 270.0  # cancel unfilled rungs this many seconds after window start
    queue: str = "conservative"  # or "optimistic": cancels ahead of us advance our queue position
    taker_complete: bool = False  # lift the other side when the pair cost beats 1 - margin
    margin: float = 0.0


@dataclass
class WindowResult:
    slug: str
    kind: str
    start: int
    up_q: float
    dn_q: float
    up_cost: float
    dn_cost: float
    taker_q: float
    fees: float
    pnl: float

    @property
    def paired_q(self) -> float:
        return min(self.up_q, self.dn_q)

    @property
    def traded(self) -> float:
        return self.up_cost + self.dn_cost

    @property
    def pair_cost(self) -> float | None:
        if self.up_q > 0 and self.dn_q > 0:
            return self.up_cost / self.up_q + self.dn_cost / self.dn_q
        return None


def fee_per_share(price: float, schedule: dict[str, Any] | None) -> float:
    """Taker fee per share: rate * (p (1 - p))^exponent; zero when the market has no schedule."""
    if not schedule:
        return 0.0
    rate, exponent = float(schedule["rate"]), float(schedule["exponent"])
    return float(rate * (price * (1 - price)) ** exponent)


def level_size(tok: TokenData, side: int, price_milli: int, t: int) -> float:
    """Resting size at a price level as of time t (ns); 0 if the level was never seen."""
    series = tok.levels.get((side, price_milli))
    if series is None:
        return 0.0
    i = int(np.searchsorted(series[0], t, side="right")) - 1
    return float(series[1][i]) if i >= 0 else 0.0


def bbo_at(tok: TokenData, t: int) -> tuple[float, float]:
    i = int(np.searchsorted(tok.bbo_rx, t, side="right")) - 1
    if i < 0:
        return math.nan, math.nan
    return float(tok.bbo_bid[i]), float(tok.bbo_ask[i])


def order_fills(
    tok: TokenData, price: float, qty: float, t0: int, t1: int, queue_mode: str
) -> list[tuple[int, float]]:
    """Fills (time ns, shares) of one resting bid placed at t0 and cancelled at t1."""
    pm = milli(price)
    _, ask = bbo_at(tok, t0)
    if not math.isnan(ask) and ask <= price + 1e-9:
        return []  # would cross on arrival: post-only rejection
    queue = level_size(tok, BID, pm, t0)

    lo = int(np.searchsorted(tok.trade_rx, t0, side="right"))
    hi = int(np.searchsorted(tok.trade_rx, t1, side="right"))
    tr_rx, tr_px, tr_sz = tok.trade_rx[lo:hi], tok.trade_price[lo:hi], tok.trade_size[lo:hi]
    tr_pm = np.rint(tr_px * 1000).astype(np.int64)

    # Earliest evidence that every bid at our price was consumed or crossed.
    full_at = t1 + 1
    through = np.flatnonzero(tr_pm < pm)
    if len(through):
        full_at = int(tr_rx[through[0]])
    blo = int(np.searchsorted(tok.bbo_rx, t0, side="right"))
    bhi = int(np.searchsorted(tok.bbo_rx, t1, side="right"))
    crossed = np.flatnonzero(tok.bbo_ask[blo:bhi] < price - 1e-9)
    if len(crossed):
        full_at = min(full_at, int(tok.bbo_rx[blo + crossed[0]]))

    fills: list[tuple[int, float]] = []
    remaining = qty
    for i in np.flatnonzero(tr_pm == pm):
        t = int(tr_rx[i])
        if t >= full_at or remaining <= 0:
            break
        if queue_mode == "optimistic":
            queue = min(queue, level_size(tok, BID, pm, t - 1))
        size = float(tr_sz[i])
        ahead = min(queue, size)
        queue -= ahead
        take = min(remaining, size - ahead)
        if take > 0:
            fills.append((t, take))
            remaining -= take
    if remaining > 0 and full_at <= t1:
        fills.append((full_at, remaining))
    return fills


def simulate_window(w: WindowData, p: LadderParams) -> WindowResult | None:
    """Run the ladder on one window; None if the recording does not cover the placement time."""
    t0 = int((w.start + p.place_s) * NS)
    t1 = int((w.start + p.cancel_s) * NS)
    if w.first_rx > t0 or w.last_rx < t1:
        return None
    prices = [round(p.top - i * p.step, 3) for i in range(p.levels)]
    prices = [x for x in prices if x >= 0.01]

    fills: dict[str, list[tuple[int, float, float]]] = {"up": [], "dn": []}
    for name, tok in (("up", w.up), ("dn", w.down)):
        for price in prices:
            fills[name].extend(
                (t, price, q) for t, q in order_fills(tok, price, p.size, t0, t1, p.queue)
            )

    taker_q = 0.0
    fees = 0.0
    if p.taker_complete:
        all_fills = sorted((t, name, price) for name, lst in fills.items() for t, price, _ in lst)
        if all_fills:
            t_a, first_name, price_a = all_fills[0]
            other = w.down if first_name == "up" else w.up
            lo = int(np.searchsorted(other.bbo_rx, t_a, side="right"))
            hi = int(np.searchsorted(other.bbo_rx, t1, side="right"))
            for j in range(lo, hi):
                ask = float(other.bbo_ask[j])
                if math.isnan(ask):
                    continue
                if price_a + ask + fee_per_share(ask, w.fee_schedule) + p.margin <= 1.0:
                    tau = int(other.bbo_rx[j])
                    # Standing down at tau: later maker fills on both sides are cancelled.
                    for name in fills:
                        fills[name] = [f for f in fills[name] if f[0] <= tau]
                    net = sum(q for *_, q in fills["up"]) - sum(q for *_, q in fills["dn"])
                    need = abs(net)
                    avail = level_size(other, ASK, milli(ask), tau)
                    take = min(need, avail)
                    if take > 0 and (net > 0) == (first_name == "up"):
                        taker_q = take
                        fees = take * fee_per_share(ask, w.fee_schedule)
                        fills["dn" if net > 0 else "up"].append((tau, ask, take))
                    break

    up_q = sum(q for *_, q in fills["up"])
    dn_q = sum(q for *_, q in fills["dn"])
    up_cost = sum(price * q for _, price, q in fills["up"])
    dn_cost = sum(price * q for _, price, q in fills["dn"])
    payout = up_q if w.winner == "up" else dn_q
    pnl = payout - up_cost - dn_cost - fees
    return WindowResult(w.slug, w.kind, w.start, up_q, dn_q, up_cost, dn_cost, taker_q, fees, pnl)


def summarize(results: list[WindowResult]) -> dict[str, Any]:
    """Pair cost, completion, leg risk and PnL (per window and per dollar traded)."""
    n = len(results)
    if n == 0:
        return {"n_windows": 0}
    pnl = np.array([r.pnl for r in results])
    traded = sum(r.traded for r in results)
    filled = [r for r in results if r.up_q + r.dn_q > 0]
    paired = [r for r in results if r.paired_q > 0]
    total_q = sum(r.up_q + r.dn_q for r in results)
    resid_q = sum(abs(r.up_q - r.dn_q) for r in results)
    mean, std, skew, kurt = moments(pnl)
    sr = mean / std if std > 0 else 0.0
    pair_costs = [r.pair_cost for r in paired if r.pair_cost is not None]
    return {
        "n_windows": n,
        "n_filled": len(filled),
        "n_paired": len(paired),
        "pair_cost_mean": float(np.mean(pair_costs)) if pair_costs else None,
        "completion_rate_windows": len(paired) / len(filled) if filled else None,
        "completion_rate_shares": 1 - resid_q / total_q if total_q else None,
        "unhedged_share": resid_q / total_q if total_q else None,
        "pnl_total": float(pnl.sum()),
        "pnl_per_window": mean,
        "pnl_per_dollar": float(pnl.sum()) / traded if traded else None,
        "pnl_std": std,
        "pnl_worst": float(pnl.min()),
        "taker_share": sum(r.taker_q for r in results) / total_q if total_q else None,
        "sr": sr,
        "skew": skew,
        "kurt": kurt,
        "p_one_sided": t_pvalue_one_sided(mean, std, n),
    }


def evaluate(windows: list[WindowData], p: LadderParams) -> dict[str, Any]:
    results = [
        r
        for w in windows
        if w.kind == p.kind and not w.degraded and w.winner
        if (r := simulate_window(w, p)) is not None
    ]
    out = summarize(results)
    out["n_windows_available"] = sum(1 for w in windows if w.kind == p.kind)
    return out


def default_grid(kind: str) -> list[LadderParams]:
    """A small, pre-declared grid. Every point is logged as a trial regardless of outcome."""
    length = {"5m": 300, "15m": 900}[kind]
    grid = []
    for top in (0.48, 0.45, 0.40):
        for levels in (1, 3, 5):
            for taker in (False, True):
                grid.append(
                    LadderParams(
                        kind=kind,
                        top=top,
                        levels=levels,
                        taker_complete=taker,
                        cancel_s=length - 30.0,
                    )
                )
    return grid


def corrected_table(rows: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Holm-adjusted p and deflated Sharpe over every unique logged variant of the family."""
    ids = sorted(rows)
    mets = [rows[i]["metrics"] for i in ids]
    pvals = [m.get("p_one_sided", 1.0) for m in mets]
    adj = holm(pvals)
    srs = np.array([m.get("sr", 0.0) for m in mets])
    sr_var = float(srs.var(ddof=1)) if len(srs) > 1 else 0.0
    out = []
    for vid, m, p_adj in zip(ids, mets, adj, strict=True):
        dsr = deflated_sharpe(
            m.get("sr", 0.0),
            m.get("n_obs", m.get("n_windows", 0)),
            m.get("skew", 0.0),
            m.get("kurt", 3.0),
            sr_var,
            len(ids),
        )
        out.append({"id": vid, **rows[vid]["params"], **m, "p_holm": p_adj, "dsr": dsr})
    return sorted(out, key=lambda r: r["p_holm"])
