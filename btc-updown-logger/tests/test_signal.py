"""Tests of the frozen exchange-lead taker rule: causality, entry rules, fees and settlement."""

import hashlib
import math
from dataclasses import asdict

import numpy as np
import pytest

from btcud.analysis.makersim import corrected_table
from btcud.analysis.signal import (
    SPEC_PATH,
    FillModel,
    GridCache,
    SignalParams,
    SignalResult,
    evaluate_signal,
    load_spec,
    signal_variants,
    simulate_signal,
    summarize_signal,
    taker_fee_per_share,
    trailing_sigma,
)
from btcud.analysis.windows import ASK, TokenData, WindowData, milli

NS = 1_000_000_000
START = 1_800_000_000
STEP_SD = 1e-5  # per 100 ms; a 2 s non-overlapping return then has sd = STEP_SD * sqrt(20)
JUMP = 5e-4  # about 11 sigma of a 2 s return


def exchange(jumps: list[tuple[float, float]], seed: int = 1, history: float = 1800.0) -> GridCache:
    """Coinbase mid every 100 ms on the grid, a seeded random walk plus jumps (seconds after START)."""
    rng = np.random.default_rng(seed)
    n = int((history + 300) * 10) + 1
    rx = (START - history) * NS + np.arange(n, dtype=np.int64) * 100_000_000
    steps = rng.normal(0.0, STEP_SD, n)
    steps[round((history - 20) * 10) :] = 0.0  # quiet inside the window so only the jumps trigger
    for t, size in jumps:
        steps[round((t + history) * 10)] += size
    mid = 100_000.0 * np.exp(np.cumsum(steps))
    return GridCache({"cb:BTC-USD": (rx, mid)})


def ns(t: float) -> int:
    return round((START + t) * NS)


def token(
    bbo: list[tuple[float, float, float]], ask_sizes: dict[float, float] | None = None
) -> TokenData:
    """bbo rows are (seconds after START, bid, ask); ask_sizes maps an ask price to its size."""
    sizes = ask_sizes or {}
    levels = {
        (ASK, milli(p)): (np.array([ns(-100)], dtype=np.int64), np.array([s]))
        for p, s in sizes.items()
    }
    empty = np.array([], dtype=np.int64)
    return TokenData(
        np.array([ns(t) for t, _, _ in bbo], dtype=np.int64),
        np.array([b for _, b, _ in bbo]),
        np.array([a for _, _, a in bbo]),
        levels,
        empty,
        np.array([]),
        np.array([]),
    )


def window(
    up: TokenData, down: TokenData, winner: str | None = "up", fee: bool = True
) -> WindowData:
    return WindowData(
        "w", "5m", START, START + 300, winner, {"rate": 0.05, "exponent": 1} if fee else None,
        0.01, up, down, ns(-10), ns(300), False, 10,
    )  # fmt: skip


def flat_books() -> tuple[TokenData, TokenData]:
    up = token([(-10, 0.49, 0.51)], {0.51: 100.0})
    down = token([(-10, 0.47, 0.49)], {0.49: 100.0})
    return up, down


def test_trailing_sigma_is_causal_and_matches_numpy() -> None:
    rng = np.random.default_rng(0)
    ret = rng.normal(0.0, 1.0, 1000)
    sigma = trailing_sigma(ret, 1, 400)
    j = 700
    assert sigma[j] == pytest.approx(np.std(ret[j - 400 : j], ddof=1))
    changed = ret.copy()
    changed[j] = 50.0  # the current return must not feed its own threshold
    changed[j + 5] = 50.0  # nor may the future
    assert trailing_sigma(changed, 1, 400)[j] == pytest.approx(sigma[j])
    assert math.isnan(sigma[100])  # fewer than 300 past returns


def test_trailing_sigma_non_overlapping_classes() -> None:
    rng = np.random.default_rng(3)
    ret = rng.normal(0.0, 1.0, 20 * 1000)
    sigma = trailing_sigma(ret, 20, 900)
    j = 20 * 950 + 7
    past = ret[j - 20 * 900 : j : 20]  # returns ending at j-900k ... j-k
    assert len(past) == 900
    assert sigma[j] == pytest.approx(np.std(past, ddof=1))


def test_up_move_buys_up_at_ask_after_latency() -> None:
    up = token(
        [(-10, 0.49, 0.51), (100.1, 0.52, 0.55), (100.5, 0.60, 0.70)],
        {0.51: 100.0, 0.55: 100.0, 0.70: 100.0},
    )
    down = token([(-10, 0.47, 0.49)], {0.49: 100.0})
    w = window(up, down, "up")
    r = simulate_signal(w, SignalParams(), exchange([(100.0, JUMP)]))
    assert r is not None and r.entered and r.attempted
    assert r.price == pytest.approx(
        0.55
    )  # the ask 250 ms after the signal, not the stale 0.51 nor the later 0.70
    assert r.won
    assert r.n_trigger_episodes == 1
    zero = simulate_signal(w, SignalParams(latency_s=0.0), exchange([(100.0, JUMP)]))
    assert zero is not None and zero.price == pytest.approx(
        0.51
    )  # the quote that stood at the signal
    slow = simulate_signal(w, SignalParams(latency_s=0.5), exchange([(100.0, JUMP)]))
    assert slow is not None and slow.price == pytest.approx(0.70)


def test_down_move_buys_down_token_and_settles_on_winner() -> None:
    up, down = flat_books()
    r = simulate_signal(window(up, down, "down"), SignalParams(), exchange([(100.0, -JUMP)]))
    assert r is not None and r.entered and r.won and r.price == pytest.approx(0.49)
    lost = simulate_signal(window(up, down, "up"), SignalParams(), exchange([(100.0, -JUMP)]))
    assert lost is not None and lost.entered and not lost.won


def test_quiet_exchange_gives_flat_window_not_none() -> None:
    up, down = flat_books()
    r = simulate_signal(window(up, down), SignalParams(), exchange([]))
    assert r is not None and not r.entered and r.n_trigger_episodes == 0


def test_no_exchange_history_is_not_evaluable() -> None:
    up, down = flat_books()
    short = exchange([(100.0, JUMP)], history=60.0)  # under 300 returns of history
    assert simulate_signal(window(up, down), SignalParams(), short) is None
    assert simulate_signal(window(up, down), SignalParams(venue="okx:none"), exchange([])) is None


def test_one_entry_per_window_first_trigger_only() -> None:
    up = token(
        [(-10, 0.49, 0.51), (100.1, 0.52, 0.55), (150.1, 0.40, 0.42)],
        {0.55: 100.0, 0.42: 100.0, 0.51: 100.0},
    )
    down = token([(-10, 0.47, 0.49), (150.1, 0.57, 0.59)], {0.49: 100.0, 0.59: 100.0})
    ex = exchange([(100.0, JUMP), (150.0, -JUMP)])
    r = simulate_signal(window(up, down, "up"), SignalParams(), ex)
    assert r is not None and r.entered and r.price == pytest.approx(0.55)
    assert r.n_trigger_episodes == 2  # both are triggers, only the first is traded


def test_mid_band_skips_pinned_books_and_takes_next_in_band_trigger() -> None:
    up = token(
        [(-10, 0.93, 0.95), (140, 0.49, 0.51), (150.1, 0.55, 0.57)],
        {0.95: 100.0, 0.51: 100.0, 0.57: 100.0},
    )
    down = token([(-10, 0.04, 0.06)], {0.06: 100.0})
    ex = exchange([(100.0, JUMP), (150.0, JUMP)])
    r = simulate_signal(window(up, down), SignalParams(), ex)
    assert (
        r is not None and r.entered and r.price == pytest.approx(0.57)
    )  # first trigger had mid 0.94
    pinned = token([(-10, 0.93, 0.95)], {0.95: 100.0})
    flat = simulate_signal(window(pinned, down), SignalParams(), exchange([(100.0, JUMP)]))
    assert flat is not None and not flat.entered


def test_no_entry_near_window_end_and_before_window_start() -> None:
    up, down = flat_books()
    late = simulate_signal(window(up, down), SignalParams(), exchange([(290.0, JUMP)]))
    assert late is not None and not late.entered  # inside the last 15 s
    early = simulate_signal(window(up, down), SignalParams(), exchange([(-1.0, JUMP)]))
    assert early is not None and not early.entered  # the return starts before the window opens


def test_size_limited_by_displayed_ask_size() -> None:
    up = token([(-10, 0.49, 0.51)], {0.51: 2.5})
    down = token([(-10, 0.47, 0.49)], {0.49: 100.0})
    r = simulate_signal(window(up, down), SignalParams(), exchange([(100.0, JUMP)]))
    assert r is not None and r.entered and r.qty == pytest.approx(2.5)
    thin = token([(-10, 0.49, 0.51)], {0.51: 0.4})
    none = simulate_signal(window(thin, down), SignalParams(), exchange([(100.0, JUMP)]))
    assert none is not None and not none.entered
    big = token([(-10, 0.49, 0.51)], {0.51: 1000.0})
    capped = simulate_signal(window(big, down), SignalParams(), exchange([(100.0, JUMP)]))
    assert capped is not None and capped.qty == pytest.approx(5.0)


def test_empty_book_side_leaves_window_flat() -> None:
    up = token([(-10, 0.49, 0.51), (100.1, 0.49, 1.0)])  # ask of 1.0 is not a usable price
    down = token([(-10, 0.47, 0.49)], {0.49: 100.0})
    r = simulate_signal(window(up, down), SignalParams(), exchange([(100.0, JUMP)]))
    assert r is not None and not r.entered


def test_fee_formula_and_default_schedule() -> None:
    assert taker_fee_per_share(0.5, {"rate": 0.05, "exponent": 1}) == pytest.approx(0.0125)
    assert taker_fee_per_share(0.5, None) == pytest.approx(0.0125)  # default 0.05 when no schedule
    assert taker_fee_per_share(0.5, {"rate": 0.1, "exponent": 1}) == pytest.approx(
        0.025
    )  # the market's own wins
    assert taker_fee_per_share(0.1, {"rate": 0.05, "exponent": 1}) == pytest.approx(0.0045)


def test_summary_settlement_and_fee_math() -> None:
    fee = taker_fee_per_share(0.55, None)
    res = [
        SignalResult("a", True, 5.0, 0.55, fee, True, 1),
        SignalResult("b", True, 5.0, 0.55, fee, False, 1),
        SignalResult("c", False, 0.0, math.nan, 0.0, False, 0),
    ]
    m = summarize_signal(res)
    assert m["n_windows"] == 3 and m["n_obs"] == 2
    assert m["hit_rate"] == pytest.approx(0.5)
    # win: 1 - 0.55 - fee, loss: -0.55 - fee; mean = 0.5 - 0.55 - fee
    assert m["net_cents_per_share"] == pytest.approx(100 * (0.5 - 0.55 - fee))
    assert m["gross_cents_per_share"] == pytest.approx(-5.0)
    assert m["pnl_total_usd"] == pytest.approx(5 * (0.5 - 0.55 - fee) * 2)
    assert m["pnl_per_dollar"] == pytest.approx((0.5 - 0.55 - fee) / 0.55)
    assert m["trigger_episodes_per_window"] == pytest.approx(2 / 3)
    assert summarize_signal([]) == {"n_windows": 0}


def test_evaluate_skips_degraded_unresolved_and_other_kinds() -> None:
    up, down = flat_books()
    good = window(up, down)
    unresolved = window(up, down, winner=None)
    degraded = window(up, down)
    degraded.degraded = True
    m15 = window(up, down)
    m15.kind = "15m"
    m = evaluate_signal(
        [good, unresolved, degraded, m15], SignalParams(), exchange([(100.0, JUMP)])
    )
    assert m["n_windows"] == 1 and m["n_obs"] == 1


def test_corrected_table_uses_entries_for_signal_family() -> None:
    res = [SignalResult("a", True, 5.0, 0.5, 0.0125, i % 2 == 0, 1) for i in range(40)]
    rows = {"x": {"params": {"latency_s": 0.25}, "metrics": summarize_signal(res)}}
    out = corrected_table(rows)
    assert len(out) == 1 and "dsr" in out[0]


def test_spec_is_frozen_and_matches_defaults() -> None:
    pinned = (SPEC_PATH.with_suffix(".sha256")).read_text().strip()
    assert hashlib.sha256(SPEC_PATH.read_bytes()).hexdigest() == pinned
    spec = load_spec()
    assert asdict(SignalParams()) == spec["params"]
    variants = signal_variants()
    assert [v.latency_s for v in variants] == [0.25, 0.5, 1.0]
    assert all(v.threshold_sigma == 2.0 and v.venue == "cb:BTC-USD" for v in variants)


def token_full(
    bbo: list[tuple[float, float, float]],
    levels: dict[float, list[tuple[float, float]]],
    trades: list[tuple[float, float, float]],
) -> TokenData:
    """Ask-level size series {price: [(t, size)]} and trades [(t, price, size)], t in seconds."""
    return TokenData(
        np.array([ns(t) for t, _, _ in bbo], dtype=np.int64),
        np.array([b for _, b, _ in bbo]),
        np.array([a for _, _, a in bbo]),
        {
            (ASK, milli(p)): (
                np.array([ns(t) for t, _ in v], dtype=np.int64),
                np.array([sz for _, sz in v]),
            )
            for p, v in levels.items()
        },
        np.array([ns(t) for t, _, _ in trades], dtype=np.int64),
        np.array([pr for _, pr, _ in trades]),
        np.array([sz for _, _, sz in trades]),
    )


def run_fill(
    levels: list[tuple[float, float]],
    trades: list[tuple[float, float, float]],
    fill: FillModel,
    latency: float = 0.25,
) -> SignalResult | None:
    """Jump at t=100 s; the Up ask is 0.51 until 100.1 s, then 0.55 with the given size series."""
    up = token_full([(-10, 0.49, 0.51), (100.1, 0.52, 0.55)], {0.55: levels}, trades)
    down = token([(-10, 0.47, 0.49)], {0.49: 100.0})
    return simulate_signal(
        window(up, down), SignalParams(latency_s=latency), exchange([(100.0, JUMP)]), fill
    )


def test_competitor_window_requires_untouched_level() -> None:
    base = [(-100.0, 10.0)]
    comp = FillModel("competitor", 0.5)  # level must survive 100.25 .. 100.75 s
    ok = run_fill(base, [], comp)
    assert ok is not None and ok.entered and ok.qty == pytest.approx(5.0)
    shrunk = run_fill([(-100.0, 10.0), (100.4, 6.0)], [], comp)
    assert shrunk is not None and not shrunk.entered and shrunk.attempted
    late = run_fill([(-100.0, 10.0), (100.9, 6.0)], [], comp)  # after the window: still ours
    assert late is not None and late.entered
    grew = run_fill([(-100.0, 10.0), (100.4, 12.0)], [], comp)  # more size is not a threat
    assert grew is not None and grew.entered
    traded = run_fill(base, [(100.5, 0.55, 1.0)], comp)  # a trade at our price consumed it
    assert traded is not None and not traded.entered
    other_price = run_fill(base, [(100.5, 0.60, 1.0)], comp)
    assert other_price is not None and other_price.entered


def test_competitor_window_zero_equals_displayed_fills() -> None:
    levels = [(-100.0, 10.0), (100.3, 2.0)]
    a = run_fill(levels, [(100.3, 0.55, 8.0)], FillModel("competitor", 0.0))
    b = run_fill(levels, [(100.3, 0.55, 8.0)], FillModel())
    assert a is not None and b is not None
    assert (a.entered, a.qty, a.price) == (b.entered, b.qty, b.price)


def test_longer_competitor_window_never_fills_more() -> None:
    levels = [(-100.0, 10.0), (100.6, 4.0)]
    entered = [
        (r := run_fill(levels, [], FillModel("competitor", w))) is not None and r.entered
        for w in (0.0, 0.25, 0.5, 1.0)
    ]
    assert entered == [True, True, False, False]  # monotone: the 100.6 s cut hits 0.5 s and up


def test_queue_mode_subtracts_trades_since_signal() -> None:
    queue = FillModel("queue")
    levels = [(-100.0, 3.0)]  # three shares showed when we decided, and when the order lands
    clean = run_fill(levels, [], queue)
    assert clean is not None and clean.qty == pytest.approx(3.0)
    eaten = run_fill(levels, [(100.1, 0.55, 2.0)], queue)  # trade between signal and fill
    assert eaten is not None and eaten.qty == pytest.approx(1.0)
    gone = run_fill(levels, [(100.1, 0.55, 2.5)], queue)  # 0.5 left, below one share
    assert gone is not None and not gone.entered and gone.attempted
    before = run_fill(
        levels, [(99.0, 0.55, 2.5)], queue
    )  # trade before the signal is not ours to count
    assert before is not None and before.qty == pytest.approx(3.0)
    refilled = run_fill([(-100.0, 3.0), (100.2, 10.0)], [(100.1, 0.55, 1.0)], queue)
    assert refilled is not None and refilled.qty == pytest.approx(2.0)  # seen 3 - traded 1


def test_attempts_and_fill_rate_in_summary() -> None:
    res = [
        SignalResult("a", True, 5.0, 0.55, 0.01, True, 1, attempted=True),
        SignalResult("b", False, 0.0, math.nan, 0.0, False, 1, attempted=True),
        SignalResult("c", False, 0.0, math.nan, 0.0, False, 0),
    ]
    m = summarize_signal(res)
    assert m["attempts"] == 2 and m["fill_rate"] == pytest.approx(0.5)


def test_fills_spec_is_frozen_and_declares_only_extra_trials() -> None:
    import json

    from btcud.analysis.signal import FILLS_SPEC_PATH, fill_variants

    pinned = FILLS_SPEC_PATH.with_suffix(".sha256").read_text().strip()
    assert hashlib.sha256(FILLS_SPEC_PATH.read_bytes()).hexdigest() == pinned
    spec = json.loads(FILLS_SPEC_PATH.read_text())
    assert len(spec["variants"]) == 9
    base = SignalParams()
    for name, params, fill in fill_variants(include_base=False):
        # only the latency and the fill model differ from the frozen rule
        assert {**asdict(params), "latency_s": base.latency_s} == asdict(base), name
        assert fill.mode in ("displayed", "competitor", "queue")
    assert len(fill_variants()) == 12
