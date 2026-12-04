"""Raw-tail reading, interval lookup, clock-domain lag analysis and the outcome-free paper log."""

import gzip
import json
import math
from pathlib import Path

import numpy as np

from btcud.analysis.forward import row_for, seek_start, tail_lines
from btcud.analysis.latency import (
    Extract,
    IntervalIndex,
    Target,
    analyse,
    rx_of_line,
    value_at,
)
from btcud.analysis.signal import SignalResult
from btcud.analysis.windows import TokenData, WindowData

NS = 1_000_000_000


def write_lines(path: Path, rxs: list[int]) -> None:
    path.write_text("".join(json.dumps({"rx": rx, "x": "cb"}) + "\n" for rx in rxs))


def test_rx_of_line() -> None:
    assert rx_of_line('{"rx":1796398272862904000,"src":"ws"}') == 1796398272862904000
    assert rx_of_line("not json") is None
    assert rx_of_line('{"rx":abc,') is None


def test_seek_and_tail_lines_plain_and_gz(tmp_path: Path) -> None:
    rxs = [1_000_000 * i for i in range(1, 20_001)]  # more than one 64 KiB seek step
    plain = tmp_path / "2026-12-04.jsonl"
    write_lines(plain, rxs)
    cut = rxs[12_345]
    got = [json.loads(line)["rx"] for line in tail_lines(plain, cut)]
    assert got == rxs[12_345:]
    assert [json.loads(line)["rx"] for line in tail_lines(plain, 0)] == rxs
    assert list(tail_lines(plain, rxs[-1] + 1)) == []
    gz = tmp_path / "2026-12-03.jsonl.gz"
    with gzip.open(gz, "wt") as fh:
        fh.write(plain.read_text())
    assert [json.loads(line)["rx"] for line in tail_lines(gz, cut)] == rxs[12_345:]
    with plain.open("rb") as fh:
        seek_start(fh, cut)
        landed = json.loads(fh.readline())["rx"]
        assert landed <= cut and cut - landed < 70_000 * 1_000_000


def test_interval_index_handles_overlap() -> None:
    idx = IntervalIndex([(0, 10), (5, 20), (30, 40)])
    assert sorted(idx.hits(7)) == [0, 1]
    assert idx.hits(25) == []
    assert idx.hits(35) == [2]
    assert idx.hits(20) == [1]


def pm_event(is_up: bool, rx: float, ets: float, bid: float, ask: float) -> dict[str, object]:
    return {
        "t": "pc", "rx": int(rx * NS), "ets": ets * 1000.0, "src": "ws", "is_up": is_up,
        "best_bid": bid, "best_ask": ask,
    }  # fmt: skip


def test_lag_analysis_uses_server_time_not_receive_time() -> None:
    """PM events arrive 0.3 s late on our clock; in server time the move starts right at e_cb."""
    t0 = 1000.0
    target = Target("s", int((t0 + 0.05) * NS), True, "u", "d")
    cb = [{"rx": int((t0 + 0.05) * NS), "ets": int(t0 * NS), "bid": 1.0, "ask": 1.0}]
    pm = []
    for server_t, price in [(t0 - 3, 0.50), (t0 + 0.5, 0.55), (t0 + 5.0, 0.60)]:
        pm.append(pm_event(True, server_t + 0.3, server_t, price - 0.01, price + 0.01))
    ex = Extract(pm={0: pm}, cb={0: cb})
    lags, summary = analyse(ex, [target], 0, (-1.0, 0.0, 1.0, 5.0))
    assert summary["pm_feed_delay_ms"]["p50"] == 300.0
    assert summary["n_lags"] == 1
    path = lags[0].path
    assert math.isclose(path[0.0], 0.0, abs_tol=1e-9)  # nothing has moved yet at e_cb
    assert math.isclose(path[1.0], 5.0, abs_tol=1e-6)  # the +0.5 s update is in by +1 s
    assert math.isclose(path[5.0], 10.0, abs_tol=1e-6)
    assert lags[0].t_half_s == 1.0
    assert math.isnan(value_at(np.array([1.0]), np.array([2.0]), 0.5))


def make_window() -> WindowData:
    empty = TokenData(
        np.array([], dtype=np.int64), np.array([]), np.array([]), {},
        np.array([], dtype=np.int64), np.array([]), np.array([]),
    )  # fmt: skip
    return WindowData("w", "5m", 1, 301, None, None, 0.01, empty, empty, 0, 0, False, 0)


def test_paper_log_row_has_arrival_ask_and_no_outcome() -> None:
    hit = SignalResult(
        "w", True, 5.0, 0.55, 0.0111, True, 3, 12.0, 0.5, 1_800_000_012 * NS, True, True
    )  # won=True must not leak into the row
    flat = SignalResult("w", False, 0.0, math.nan, 0.0, False, 3, attempted=True)
    row = row_for(make_window(), {"a": hit, "b": flat, "c": None}, "abc")
    text = json.dumps(row)
    assert '"won"' not in text and "winner" not in text and "pnl" not in text
    assert row["variants"]["a"] == {
        "attempted": True, "filled": True, "ask": 0.55, "qty": 5.0, "fee_per_share": 0.0111,
    }  # fmt: skip
    assert row["variants"]["b"]["filled"] is False and row["variants"]["b"]["ask"] is None
    assert row["variants"]["c"] is None
    assert row["up_favored"] is True and row["signal_ns"] == 1_800_000_012 * NS
