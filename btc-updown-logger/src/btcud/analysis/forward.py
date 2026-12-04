"""Forward paper log: what the ask actually was when our order would have arrived.

For every 5m window that has closed since the last run, find the frozen rule's trigger and write
one JSON row to `results/signal_forward.jsonl` with the displayed ask and size at several order
arrival times and under the pessimistic fill models. Rows hold NO outcome and no P&L: the windows
are new data that the locked holdout will include, so looking at their results now would spend it.
Outcome join and scoring happen only after the holdout decision.

Only the tail of the raw files is read (binary search on the receive time in a plain file), so a
run costs O(M log F + tail lines) for M windows and file size F, not a pass over all history.
"""

from __future__ import annotations

import gzip
import json
import math
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from btcud.analysis.latency import rx_of_line
from btcud.analysis.signal import (
    FillModel,
    GridCache,
    SignalParams,
    SignalResult,
    fill_variants,
    simulate_signal,
    spec_sha256,
)
from btcud.analysis.windows import (
    CLOSE_AFTER_NS,
    WindowData,
    _WindowAcc,
    load_market_meta,
    load_pm_gaps,
)
from btcud.pmevents import asset_key, flatten
from btcud.storage import stream_files

NS = 1_000_000_000
LOG_NAME = "signal_forward.jsonl"


def seek_start(fh: Any, since_ns: int) -> None:
    """Position a binary file at or shortly before the first line with rx >= since_ns.

    rx is non-decreasing, so a binary search over byte offsets needs O(log F) reads; callers still
    filter lines by rx because the landing point can be up to one 64 KiB step early.
    """
    fh.seek(0, 2)
    lo, hi = 0, fh.tell()
    while hi - lo > 1 << 16:
        mid = (lo + hi) // 2
        fh.seek(mid)
        fh.readline()  # drop the partial line
        rx = rx_of_line(fh.readline().decode("utf-8", "replace"))
        if rx is None or rx < since_ns:
            lo = mid
        else:
            hi = mid
    fh.seek(lo)
    if lo:
        fh.readline()


def tail_lines(path: Path, since_ns: int) -> Iterator[str]:
    """Lines of one stream file with rx >= since_ns (gz files are scanned, plain ones sought)."""
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as gz:
            for line in gz:
                rx = rx_of_line(line)
                if rx is not None and rx >= since_ns:
                    yield line
        return
    with path.open("rb") as fh:
        seek_start(fh, since_ns)
        for raw in fh:
            line = raw.decode("utf-8", "replace")
            rx = rx_of_line(line)
            if rx is not None and rx >= since_ns:
                yield line


def _days_for(since_ns: int) -> set[str]:
    day0 = time.strftime("%Y-%m-%d", time.gmtime(since_ns / NS))
    day1 = time.strftime("%Y-%m-%d", time.gmtime(time.time()))
    return {day0, day1}


def recent_windows(root: Path, since_ns: int, until_ns: int) -> list[WindowData]:
    """Whole 5m windows inside [since, until - 1 min], built from the raw tail; winner unknown."""
    markets, _ = load_market_meta(root)
    gaps = load_pm_gaps(root)
    wanted = {
        s: m
        for s, m in markets.items()
        if m.kind == "5m" and m.start * NS >= since_ns and m.end * NS + CLOSE_AFTER_NS <= until_ns
    }
    by_suffix = {}
    for slug, m in wanted.items():
        by_suffix[asset_key(m.up_token)] = (slug, True)
        by_suffix[asset_key(m.down_token)] = (slug, False)
    accs = {s: _WindowAcc(m) for s, m in wanted.items()}
    days = _days_for(since_ns)
    for path in stream_files(root, "pm"):
        if path.name.split(".")[0] not in days:
            continue
        for line in tail_lines(path, since_ns):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            for ev in flatten(rec):
                hit = by_suffix.get(asset_key(ev["asset"]))
                if hit is not None:
                    acc = accs[hit[0]]
                    acc.feed(acc.up if hit[1] else acc.down, ev)
    out = []
    for slug, acc in accs.items():
        m = acc.market
        if acc.n == 0:
            continue
        s_ns, e_ns = m.start * NS, m.end * NS
        degraded = acc.rest_rows > 0 or any(a < e_ns and b > s_ns for a, b in gaps)
        out.append(
            WindowData(
                slug, m.kind, m.start, m.end, None, m.fee_schedule, m.tick_size,
                acc.up.build(), acc.down.build(), acc.first_rx, acc.last_rx, degraded, acc.n,
            )
        )  # fmt: skip
    return sorted(out, key=lambda w: w.start)


def recent_mids(root: Path, venue_key: str, since_ns: int) -> dict[str, tuple[Any, Any]]:
    """Coinbase BTC-USD quote mids since `since_ns`, shaped like analysis.leadlag.load_mids."""
    exch, sym = venue_key.split(":")
    rx: list[int] = []
    mid: list[float] = []
    days = _days_for(since_ns)
    needle = f'"x":"{exch}"'
    for path in stream_files(root, "px"):
        if path.name.split(".")[0] not in days:
            continue
        for line in tail_lines(path, since_ns):
            if needle not in line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("t") == "q" and rec.get("sym") == sym:
                rx.append(rec["rx"])
                mid.append((rec["bid"] + rec["ask"]) / 2)
    if not rx:
        return {}
    return {venue_key: (np.array(rx, dtype=np.int64), np.array(mid))}


def row_for(
    w: WindowData, results: dict[str, SignalResult | None], spec_hash: str
) -> dict[str, Any]:
    """One log row; contains the arrival ask under each variant and never the outcome."""
    first = next((r for r in results.values() if r is not None and r.attempted), None)
    return {
        "logged_ns": time.time_ns(),
        "slug": w.slug,
        "window_start": w.start,
        "degraded": w.degraded,
        "spec_sha256": spec_hash,
        "signal_ns": first.t_signal_ns if first else None,
        "up_favored": first.up_favored if first else None,
        "up_mid_at_signal": None if first is None or math.isnan(first.up_mid) else first.up_mid,
        "variants": {
            name: None
            if r is None
            else {
                "attempted": r.attempted,
                "filled": r.entered,
                "ask": None if math.isnan(r.price) else r.price,
                "qty": r.qty,
                "fee_per_share": r.fee_per_share,
            }
            for name, r in results.items()
        },
    }


def run_paper_log(root: Path, results_dir: Path, hours: float = 2.0) -> int:
    """Log every closed 5m window of the last `hours` not yet in the log; returns rows written."""
    log_path = results_dir / LOG_NAME
    done: set[str] = set()
    if log_path.exists():
        done = {json.loads(line)["slug"] for line in log_path.read_text().splitlines() if line}
    until = time.time_ns()
    since = until - int(hours * 3600 * NS)
    variants = fill_variants()
    history = max(p.sigma_window_s for _, p, _ in variants)
    windows = [w for w in recent_windows(root, since, until) if w.slug not in done]
    if not windows:
        return 0
    mids = recent_mids(root, variants[0][1].venue, since - int((history + 120) * NS))
    grid = GridCache(mids)
    spec_hash = spec_sha256()
    rows = []
    for w in windows:
        res = {name: simulate_signal(w, p, grid, fm) for name, p, fm in variants}
        rows.append(row_for(w, res, spec_hash))
    results_dir.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return len(rows)


__all__ = ["FillModel", "SignalParams", "run_paper_log"]
