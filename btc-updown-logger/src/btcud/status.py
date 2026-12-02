"""`btcud status`: is the collector alive, what is it receiving, how big is the data."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from btcud.storage import iter_lines, stream_files


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def print_status(data_dir: Path) -> None:
    path = data_dir / "status.json"
    if not path.exists():
        print(f"no status file at {path}: collector has not run here")
        return
    snap = json.loads(path.read_text())
    age = (time.time_ns() - snap["updated_ns"]) / 1e9
    alive = _alive(snap["pid"]) and age < 20
    up_h = (snap["updated_ns"] - snap["started_ns"]) / 3.6e12
    print(
        f"collector pid {snap['pid']}: {'RUNNING' if alive else 'NOT RUNNING'} "
        f"(status {age:.0f}s old, up {up_h:.2f} h)"
    )
    clock = snap.get("clock") or {}
    if clock.get("ok"):
        print(
            f"clock offset vs NTP: {clock['offset_ms']:+.1f} ms (spread {clock['spread_ms']:.1f} ms)"
        )
    print(
        f"subscribed tokens: {snap['subscribed_tokens']}; active: {', '.join(snap['active_markets'])}"
    )
    print(f"markets resolved this run: {snap['resolved_this_run']}")
    print(
        f"{'source':8s} {'count':>10s} {'age_s':>7s} {'reconn':>6s} {'gaps':>5s} {'maxgap_s':>8s}"
    )
    for name, s in sorted(snap["sources"].items()):
        age_s = "-" if s["age_s"] is None else f"{s['age_s']:.1f}"
        print(
            f"{name:8s} {s['count']:10d} {age_s:>7s} {s['reconnects']:6d} {s['gaps']:5d} "
            f"{s['longest_gap_s']:8.1f}"
        )
    total = 0
    for stream in ("pm", "px", "meta", "health"):
        size = sum(p.stat().st_size for p in stream_files(data_dir, stream))
        total += size
        print(f"  {stream:7s} {size / 1e6:10.1f} MB")
    print(f"data total {total / 1e6:.1f} MB")
    health = stream_files(data_dir, "health")
    if health:
        recent = [
            r for r in iter_lines(health[-1]) if r["ev"] in ("gap", "error", "stall", "silent")
        ]
        for r in recent[-5:]:
            body = {k: v for k, v in r.items() if k not in ("rx", "ev")}
            print(f"  recent {r['ev']}: {body}")
