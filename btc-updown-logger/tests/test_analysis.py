import math
from pathlib import Path

import numpy as np
import pytest

from btcud.analysis.leadlag import corr_stats, run_leadlag
from btcud.analysis.makersim import (
    LadderParams,
    corrected_table,
    fee_per_share,
    order_fills,
    simulate_window,
    summarize,
)
from btcud.analysis.stats import benjamini_hochberg, deflated_sharpe, expected_max_sharpe, holm
from btcud.analysis.variants import HoldoutLock, VariantLog, split_days
from btcud.analysis.windows import ASK, BID, TokenData, WindowData

NS = 1_000_000_000
START = 1_800_000_000


def token(
    bbo: list[tuple[float, float, float]],
    levels: dict[tuple[int, int], list[tuple[float, float]]],
    trades: list[tuple[float, float, float]],
) -> TokenData:
    """Build a TokenData from (t_seconds_after_start, ...) tuples."""

    def ns(t: float) -> int:
        return int((START + t) * NS)

    return TokenData(
        np.array([ns(t) for t, _, _ in bbo], dtype=np.int64),
        np.array([b for _, b, _ in bbo]),
        np.array([a for _, _, a in bbo]),
        {
            k: (np.array([ns(t) for t, _ in v], dtype=np.int64), np.array([s for _, s in v]))
            for k, v in levels.items()
        },
        np.array([ns(t) for t, _, _ in trades], dtype=np.int64),
        np.array([p for _, p, _ in trades]),
        np.array([s for _, _, s in trades]),
    )


def window(up: TokenData, down: TokenData, winner: str = "up") -> WindowData:
    return WindowData(
        "w",
        "5m",
        START,
        START + 300,
        winner,
        {"rate": 0.05, "exponent": 1},
        0.01,
        up,
        down,
        (START - 10) * NS,
        (START + 300) * NS,
        False,
        10,
    )


def test_fee_formula() -> None:
    assert fee_per_share(0.5, {"rate": 0.05, "exponent": 1}) == pytest.approx(0.0125)
    assert fee_per_share(0.5, None) == 0.0


def test_queue_ahead_is_conservative() -> None:
    tok = token(
        [(-5, 0.47, 0.50)], {(BID, 470): [(-5, 100.0)]}, [(10, 0.47, 60.0), (20, 0.47, 60.0)]
    )
    fills = order_fills(tok, 0.47, 30.0, START * NS, (START + 270) * NS, "conservative")
    # 100 shares ahead: first trade eats 60, second eats 40 of queue then fills 20 for us.
    assert fills == [(int((START + 20) * NS), 20.0)]


def test_trade_through_fills_everything_and_cross_fills() -> None:
    tok = token([(-5, 0.47, 0.50)], {(BID, 470): [(-5, 1000.0)]}, [(30, 0.46, 1.0)])
    fills = order_fills(tok, 0.47, 5.0, START * NS, (START + 270) * NS, "conservative")
    assert fills == [(int((START + 30) * NS), 5.0)]
    crossed = token([(-5, 0.47, 0.50), (40, 0.40, 0.46)], {}, [])
    assert order_fills(crossed, 0.47, 5.0, START * NS, (START + 270) * NS, "conservative") == [
        (int((START + 40) * NS), 5.0)
    ]


def test_marketable_order_is_rejected() -> None:
    tok = token([(-5, 0.40, 0.47)], {}, [(10, 0.40, 5.0)])
    assert order_fills(tok, 0.47, 5.0, START * NS, (START + 270) * NS, "conservative") == []


def test_pair_pnl_and_leg_risk() -> None:
    # Both sides fill at 0.45: pair cost 0.90, locked profit 0.10 per share regardless of outcome.
    up = token([(-5, 0.44, 0.50)], {}, [(10, 0.45, 5.0)])
    dn = token([(-5, 0.44, 0.50)], {}, [(20, 0.45, 5.0)])
    params = LadderParams(top=0.45, levels=1, size=5.0)
    res = simulate_window(window(up, dn, "up"), params)
    assert res is not None and res.pair_cost == pytest.approx(0.90)
    assert res.pnl == pytest.approx(5 * (1 - 0.90))
    # Only the up leg fills and Down wins: lose the whole leg.
    lone = simulate_window(window(up, token([(-5, 0.44, 0.50)], {}, []), "down"), params)
    assert lone is not None and lone.pnl == pytest.approx(-5 * 0.45)
    stats = summarize([res, lone])
    assert stats["n_paired"] == 1 and stats["completion_rate_windows"] == 0.5


def test_taker_completion_pays_fee_and_stands_down() -> None:
    up = token([(-5, 0.44, 0.50)], {}, [(10, 0.45, 5.0)])
    dn = token([(-5, 0.40, 0.60), (50, 0.50, 0.52)], {(ASK, 520): [(0, 100.0)]}, [])
    params = LadderParams(top=0.45, levels=1, size=5.0, taker_complete=True, margin=0.0)
    res = simulate_window(window(up, dn, "up"), params)
    assert res is not None and res.taker_q == 5.0
    fee = 5 * fee_per_share(0.52, {"rate": 0.05, "exponent": 1})
    assert res.fees == pytest.approx(fee)
    assert res.pnl == pytest.approx(5 * 1 - 5 * 0.45 - 5 * 0.52 - fee)


def test_uncovered_window_is_skipped() -> None:
    w = window(token([(-5, 0.44, 0.50)], {}, []), token([(-5, 0.44, 0.50)], {}, []))
    w.first_rx = (START + 100) * NS
    assert simulate_window(w, LadderParams()) is None


def test_multiple_testing_tools() -> None:
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert benjamini_hochberg([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.04, 0.04])
    assert expected_max_sharpe(0.01, 1) == 0.0
    assert expected_max_sharpe(0.01, 100) > expected_max_sharpe(0.01, 10) > 0
    # With one trial the deflated Sharpe is the probabilistic Sharpe ratio against zero.
    assert deflated_sharpe(0.0, 100, 0.0, 3.0, 0.0, 1) == pytest.approx(0.5)
    assert deflated_sharpe(0.3, 100, 0.0, 3.0, 0.01, 50) < deflated_sharpe(
        0.3, 100, 0.0, 3.0, 0.01, 1
    )


def test_corrected_table_orders_by_adjusted_p() -> None:
    rows = {
        "a": {"params": {"x": 1}, "metrics": {"p_one_sided": 0.001, "sr": 0.4, "n_windows": 200}},
        "b": {"params": {"x": 2}, "metrics": {"p_one_sided": 0.4, "sr": 0.0, "n_windows": 200}},
    }
    table = corrected_table(rows)
    assert table[0]["id"] == "a" and table[0]["p_holm"] == pytest.approx(0.002)


def test_split_and_holdout_lock(tmp_path: Path) -> None:
    days = [f"2026-12-{d:02d}" for d in range(1, 11)]
    search, hold = split_days(days)
    assert (len(search), len(hold)) == (8, 2) and hold[0] > search[-1]
    with pytest.raises(ValueError):
        split_days(days[:3])
    lock = HoldoutLock(tmp_path)
    lock.acquire(["a"], {"days": hold})
    with pytest.raises(RuntimeError):
        lock.acquire(["a"], {"days": hold})


def test_variant_log_counts_unique_trials(tmp_path: Path) -> None:
    log = VariantLog(tmp_path)
    p = LadderParams()
    log.record("maker", p, {"p_one_sided": 0.5}, {})
    log.record("maker", p, {"p_one_sided": 0.4}, {})  # re-run of the same variant
    log.record("maker", LadderParams(top=0.4), {"p_one_sided": 0.5}, {})
    assert log.n_trials("maker") == 2
    assert log.latest_by_id("maker")[next(iter(log.latest_by_id("maker")))]["metrics"]


def test_leadlag_detects_exchange_leading() -> None:
    rng = np.random.default_rng(0)
    steps = 3000
    walk = np.cumsum(rng.normal(0, 1e-4, steps))
    lag = 5  # Polymarket copies the exchange 0.5 s later (5 grid steps of 100 ms)
    pm_path = 0.5 + 40 * np.concatenate([np.zeros(lag), walk[:-lag]]) - 40 * walk[0]
    grid = START * NS + np.arange(steps, dtype=np.int64) * 100_000_000
    mids = {"cb:BTC-USD": (grid, 60_000 * np.exp(walk))}
    up = TokenData(
        grid,
        pm_path - 0.005,
        pm_path + 0.005,
        {},
        np.array([], dtype=np.int64),
        np.array([]),
        np.array([]),
    )
    w = window(up, up)
    rows = run_leadlag([w], mids, "5m")
    pick = {
        r["direction"]: r
        for r in rows
        if r["h_s"] == 0.5 and r["tbin"] == "all" and r["pbin"] == "all"
    }
    assert pick["x_leads"]["r"] > 0.6 > 0.3 > abs(pick["pm_leads"]["r"])


def test_corr_stats_small_sample_is_not_significant() -> None:
    out = corr_stats(np.arange(5.0), np.arange(5.0))
    assert out["p_two_sided"] == 1.0 and math.isnan(out["r"])
