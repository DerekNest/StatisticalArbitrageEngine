"""Tests for the SPY + crypto-trend-sleeve study (research/beat_spy) and the live scorecard. No network."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RESEARCH = Path(__file__).resolve().parents[1] / "research"
sys.path.insert(0, str(RESEARCH))
sys.path.insert(0, str(RESEARCH / "paper"))

from beat_spy.sleeve import Costs, backtest, trend_signal, weights  # noqa: E402
from beat_spy.study import best_year_out, breakeven_drag, cagr  # noqa: E402
from live_scorecard import compare, equity_by_trading_date  # noqa: E402


def make_df(n: int = 400, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    spy = 100 * np.cumprod(1 + rng.normal(0.0004, 0.01, n))
    btc = 1000 * np.cumprod(1 + rng.normal(0.001, 0.04, n))
    eth = 100 * np.cumprod(1 + rng.normal(0.001, 0.05, n))
    return pd.DataFrame({"SPY": spy, "BTC": btc, "ETH": eth, "rf": 0.04 / 252}, index=idx)


def test_signal_is_causal() -> None:
    df = make_df()
    full = trend_signal(df[["BTC", "ETH"]])
    cut = 250
    trunc = trend_signal(df[["BTC", "ETH"]].iloc[:cut])
    pd.testing.assert_frame_equal(full.iloc[:cut], trunc)


def test_signal_refreshes_only_on_phase_rows() -> None:
    df = make_df()
    sig = trend_signal(df[["BTC", "ETH"]], rebal=5, phase=2)
    changes = sig.diff().abs().sum(axis=1).to_numpy()
    changed_rows = np.flatnonzero(changes)
    assert all((i - 2) % 5 == 0 for i in changed_rows)


def test_lag_delays_the_signal() -> None:
    df = make_df()
    w0 = weights(df, 1.0, 0.25)
    w1 = weights(df, 1.0, 0.25, lag=1)
    delayed = w1["BTC"].iloc[1:].reset_index(drop=True)
    original = w0["BTC"].iloc[:-1].reset_index(drop=True)
    pd.testing.assert_series_equal(delayed, original, check_names=False)


def test_cash_only_earns_the_bill() -> None:
    df = make_df()
    w = pd.DataFrame(0.0, index=df.index, columns=["SPY", "BTC", "ETH"])
    r = backtest(df, w)
    assert np.allclose(r.to_numpy(), df["rf"].iloc[:-1].to_numpy())


def test_margin_is_charged_only_on_borrowed_cash() -> None:
    df = make_df()
    flat = pd.DataFrame({"SPY": 1.0, "BTC": 0.0, "ETH": 0.0}, index=df.index)
    lev = pd.DataFrame({"SPY": 1.0, "BTC": 0.125, "ETH": 0.125}, index=df.index)
    # same SPY leg; the crypto legs are held flat so the gap is price P&L plus financing on the 25% borrowed
    base = backtest(df, flat, Costs(margin_spread=0.0))
    cheap = backtest(df, lev, Costs(crypto_bps=0.0, margin_spread=0.0))
    dear = backtest(df, lev, Costs(crypto_bps=0.0, margin_spread=0.05))
    assert base.index.equals(cheap.index)
    gap = (cheap - dear).iloc[5:]   # skip the entry day where costs would differ
    assert np.allclose(gap, 0.25 * 0.05 / 252)


def test_trading_costs_reduce_return() -> None:
    df = make_df()
    w = weights(df, 1.0, 0.25)
    assert backtest(df, w, Costs(crypto_bps=50)).sum() < backtest(df, w, Costs(crypto_bps=0)).sum()


def test_breakeven_drag_zero_when_book_already_loses() -> None:
    idx = pd.bdate_range("2021-01-01", periods=300)
    spy = pd.Series(0.0005, index=idx)
    assert breakeven_drag(spy, spy - 0.001) == 0.0


def test_breakeven_drag_equates_cagr() -> None:
    idx = pd.bdate_range("2021-01-01", periods=300)
    spy = pd.Series(0.0004, index=idx)
    book = spy + 0.0006
    d = breakeven_drag(spy, book)
    assert d > 0
    assert cagr(book - d / 252) == pytest.approx(cagr(spy), abs=1e-6)


def test_best_year_out_drops_the_biggest_winner() -> None:
    idx = pd.bdate_range("2020-01-01", "2022-12-30")
    spy = pd.Series(0.0003, index=idx)
    book = spy.copy()
    book[book.index.year == 2021] += 0.003
    res = best_year_out(spy, book, 1)
    assert res["dropped"] == [2021]
    assert res["book_cagr"] == pytest.approx(res["spy_cagr"])


def test_compare_basic_and_missing_start() -> None:
    eq = {"2026-12-01": 100.0, "2026-12-02": 101.0, "2026-12-03": 102.0}
    spy = {"2026-12-01": 50.0, "2026-12-02": 50.0, "2026-12-03": 51.0}
    res = compare(eq, spy, "2026-12-01")
    assert res["account"] == pytest.approx(0.02)
    assert res["spy"] == pytest.approx(0.02)
    assert res["excess"] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        compare(eq, spy, "2026-11-30")


def test_history_timestamps_map_to_session_date_not_utc_date() -> None:
    # Real Alpaca daily points: stamped 01:00 UTC the day AFTER the session they close (20:00 New York).
    ts = [1796173200, 1796432400]  # 2026-12-02T01:00Z and 2026-12-05T01:00Z
    out = equity_by_trading_date(ts, [102240.78, 100683.96])
    assert out == {"2026-12-01": 102240.78, "2026-12-04": 100683.96}
    # Zero/None equity (no session) is dropped.
    assert equity_by_trading_date(ts, [0, None]) == {}


def test_scorecard_baseline_is_the_dec1_close_regression() -> None:
    # Dec 2026 bug: UTC-date keys made the baseline the Nov 30 close and ended the account a session early,
    # reporting +0.61% vs SPY -1.48% when the true account/SPY returns were about -2.5% / -2.4%.
    ts = [1796086800, 1796173200, 1796259600, 1796346000, 1796432400]  # 01:00Z stamps, 12-01 .. 12-05
    eq = equity_by_trading_date(ts, [101603.70, 102240.78, 102181.61, 102219.05, 100683.96])
    eq["2026-12-07"] = 99682.69  # live equity appended for today
    spy = {"2026-12-01": 739.05, "2026-12-02": 738.86, "2026-12-03": 739.18, "2026-12-04": 728.08}
    spy["2026-12-07"] = 721.14
    res = compare(eq, spy, "2026-12-01")
    assert res["account"] == pytest.approx(99682.69 / 102240.78 - 1)
    assert res["spy"] == pytest.approx(721.14 / 739.05 - 1)
