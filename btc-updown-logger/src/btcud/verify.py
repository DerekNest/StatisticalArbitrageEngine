"""`btcud verify`: sanity checks on recently captured data (counts, timestamps, windows)."""

from __future__ import annotations

import statistics
import time
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from typing import Any

from btcud.pmevents import asset_key, flatten
from btcud.storage import iter_lines, stream_files


def _recent(root: Path, stream: str, cutoff_ns: int) -> list[dict[str, Any]]:
    """Records whose rx >= cutoff, reading only the newest files that can contain them."""
    out: list[dict[str, Any]] = []
    for path in stream_files(root, stream)[-2:]:
        out.extend(r for r in iter_lines(path) if r.get("rx", 0) >= cutoff_ns)
    return out


def _pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def verify_exchanges(px: list[dict[str, Any]]) -> list[str]:
    lines = ["== exchange feeds =="]
    by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in px:
        by_key[(r["x"], r["sym"], r["t"])].append(r)
    span = (max(r["rx"] for r in px) - min(r["rx"] for r in px)) / 1e9 if px else 0.0
    for (x, sym, t), recs in sorted(by_key.items()):
        lat = [(r["rx"] - r["ets"]) / 1e6 for r in recs if r.get("ets")]
        text = f"{x:4s} {sym:14s} {t:2s} n={len(recs):7d} ({len(recs) / max(span, 1):6.1f}/s)"
        if lat:
            text += (
                f" rx-ets ms: p50={statistics.median(lat):7.1f} p95={_pct(lat, 0.95):7.1f} "
                f"neg={sum(v < 0 for v in lat) / len(lat):.1%}"
            )
        if t == "q":
            crossed = sum(r["bid"] >= r["ask"] for r in recs)
            text += f" crossed={crossed}"
        lines.append(text)
    # Cross-venue agreement: mid at the last quote of each second, in bps vs Coinbase.
    mids: dict[str, dict[int, float]] = defaultdict(dict)
    for r in px:
        if r["t"] == "q" and r["sym"] in ("BTC-USD", "BTCUSD", "BTC-USDT-SWAP", "BTCUSDT"):
            mids[f"{r['x']}:{r['sym']}"][r["rx"] // 1_000_000_000] = (r["bid"] + r["ask"]) / 2
    base = mids.get("cb:BTC-USD", {})
    for name, series in sorted(mids.items()):
        common = sorted(set(base) & set(series))
        if name != "cb:BTC-USD" and common:
            bps = [(series[s] / base[s] - 1) * 1e4 for s in common]
            lines.append(
                f"mid vs Coinbase {name:20s} median {statistics.median(bps):+7.2f} bps, "
                f"p95 abs {_pct([abs(b) for b in bps], 0.95):6.2f} bps"
            )
    return lines


def verify_polymarket(pm: list[dict[str, Any]], full_meta: list[dict[str, Any]]) -> list[str]:
    lines = ["== polymarket =="]
    events = [e for rec in pm for e in flatten(rec)]
    counts = Counter((e["src"], e["t"]) for e in events)
    lines.append("events: " + ", ".join(f"{s}/{t}={n}" for (s, t), n in sorted(counts.items())))
    rxs = [rec["rx"] for rec in pm]
    lines.append(f"rx monotonic in file order: {all(a <= b for a, b in pairwise(rxs))}")
    lag = [(e["rx"] - e["ets"] * 1_000_000) / 1e6 for e in events if e["ets"] and e["src"] == "ws"]
    if lag:
        lines.append(
            f"rx - exchange_ts ms: p50={statistics.median(lag):.0f} p95={_pct(lag, 0.95):.0f} "
            f"min={min(lag):.0f} (negative = local clock ahead of Polymarket's)"
        )

    # Which side of the book do reported trades hit? Compare to the last seen best bid/ask.
    best: dict[str, tuple[float | None, float | None]] = {}
    hits: Counter[tuple[str, str]] = Counter()
    for e in events:
        if e["t"] == "pc":
            best[asset_key(e["asset"])] = (e["best_bid"], e["best_ask"])
        elif e["t"] == "trade" and asset_key(e["asset"]) in best:
            bid, ask = best[asset_key(e["asset"])]
            where = (
                "at_ask"
                if ask is not None and e["price"] >= ask - 1e-9
                else ("at_bid" if bid is not None and e["price"] <= bid + 1e-9 else "inside")
            )
            hits[(str(e["side"]), where)] += 1
    lines.append(
        "trade side vs book: " + ", ".join(f"{k[0]}@{k[1]}={n}" for k, n in sorted(hits.items()))
    )

    asset_to_slug: dict[str, str] = {}
    markets: dict[str, dict[str, Any]] = {}
    for rec in full_meta:
        if rec.get("type") == "market":
            markets[rec["slug"]] = rec
            asset_to_slug[asset_key(rec["up_token"])] = rec["slug"]
            asset_to_slug[asset_key(rec["down_token"])] = rec["slug"]
    winners = {r["slug"]: r["winner"] for r in full_meta if r.get("type") == "resolution"}
    span: dict[str, list[int]] = {}
    per_market: Counter[str] = Counter()
    for e in events:
        slug = asset_to_slug.get(asset_key(e["asset"]))
        if slug:
            per_market[slug] += 1
            lo_hi = span.setdefault(slug, [e["rx"], e["rx"]])
            lo_hi[0], lo_hi[1] = min(lo_hi[0], e["rx"]), max(lo_hi[1], e["rx"])
    now = time.time()
    lines.append("windows (events; first/last event relative to window start/end; outcome):")
    for slug in sorted(markets, key=lambda s: markets[s]["start"]):
        m = markets[slug]
        if m["end"] < (time.time_ns() - 3600e9) / 1e9 and slug not in span:
            continue
        lo, hi = span.get(slug, [0, 0])
        rel = (
            f"first {lo / 1e9 - m['start']:+7.1f}s last {hi / 1e9 - m['end']:+6.1f}s"
            if lo
            else "no events"
        )
        state = "ongoing" if m["end"] > now else f"outcome={winners.get(slug, 'PENDING')}"
        lines.append(f"  {slug:28s} n={per_market[slug]:6d} {rel} {state}")
    return lines


def verify_health(health: list[dict[str, Any]]) -> list[str]:
    lines = ["== health =="]
    counts = Counter(r["ev"] for r in health)
    lines.append(", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    for r in health:
        if r["ev"] in ("gap", "error", "stall", "closed"):
            body = {k: v for k, v in r.items() if k not in ("rx", "ev")}
            lines.append(f"  {r['ev']}: {body}")
    return lines[:40]


def print_verify(root: Path, minutes: float) -> None:
    cutoff = time.time_ns() - int(minutes * 60e9)
    px = _recent(root, "px", cutoff)
    pm = _recent(root, "pm", cutoff)
    health = _recent(root, "health", cutoff)
    full_meta = [r for p in stream_files(root, "meta")[-2:] for r in iter_lines(p)]
    print(f"verifying last {minutes:.0f} min: px={len(px)} pm={len(pm)} health={len(health)}")
    for block in (
        verify_exchanges(px) if px else ["no exchange data"],
        verify_polymarket(pm, full_meta) if pm else ["no polymarket data"],
        verify_health(health),
    ):
        print("\n".join(block))
