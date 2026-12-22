"""Tests for research/rv2 (relative-value round): timing and no-look-ahead of each block. No network."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RV2 = Path(__file__).resolve().parents[1] / "research" / "rv2" / "code"
sys.path.insert(0, str(RV2))

import f1_auctions as f1  # noqa: E402
import f3_bdc as f3  # noqa: E402
import f4_eap as f4  # noqa: E402
import rv2_common as rc  # noqa: E402
import rv2_portfolio as rp  # noqa: E402

DAYS = pd.bdate_range("2023-01-02", periods=40)


def test_window_signal_offsets_skip_auction_day() -> None:
    sig = f1.window_signal(DAYS, pd.Series([DAYS[10]]), range(-5, 0), range(1, 6))
    assert (sig.iloc[5:10] == -1).all()
    assert sig.iloc[10] == 0
    assert (sig.iloc[11:16] == 1).all()
    assert sig.abs().sum() == 10


def test_window_signal_nets_overlapping_auctions() -> None:
    sig = f1.window_signal(DAYS, pd.Series([DAYS[10], DAYS[14]]), range(-5, 0), range(1, 6))
    # day 11-13: post of first (+1) and pre of second (-1) cancel
    assert (sig.iloc[11:14] == 0).all()


def test_sleeve_charges_trading_and_borrow() -> None:
    idx = DAYS[:4]
    pos = pd.Series([0.0, -1.0, -1.0, 1.0], index=idx)
    r = pd.Series(0.0, index=idx)
    s = f1.sleeve_returns(pos, r, pd.Series(0.0, index=idx))
    assert s.iloc[0] == 0
    assert s.iloc[1] == pytest.approx(-f1.COST_PER_SIDE - f1.BORROW / 252)
    assert s.iloc[2] == pytest.approx(-f1.BORROW / 252)
    assert s.iloc[3] == pytest.approx(-2 * f1.COST_PER_SIDE - f1.LEVER_SPREAD / 252)


def test_topn_buys_at_close_and_misses_that_days_return() -> None:
    ret = pd.DataFrame(0.0, index=DAYS[:15], columns=["A", "B"])
    first_rebal = rp.week_starts(ret.index)[1]
    k = ret.index.get_loc(first_rebal)
    ret.loc[first_rebal, "A"] = 0.10  # jump on the rebalance day itself: must not be earned
    ret.iloc[k + 1, 0] = 0.05  # next day: earned
    seen: list[pd.Timestamp] = []

    def score(d: pd.Timestamp) -> pd.Series:
        seen.append(d)
        return pd.Series({"A": 0.0, "B": 1.0})

    out, _, _ = rp.simulate_topn(ret, score, 1, 0.0)
    assert seen[0] == ret.index[k - 1]  # score uses data through the previous close
    assert out.iloc[k] == 0.0
    assert out.iloc[k + 1] == pytest.approx(0.05)


def test_event_session_uses_close_cutoff() -> None:
    ev = pd.DataFrame(
        {
            "sym": ["X", "X", "X"],
            "accept": ["2023-01-04T20:59:00.000Z", "2023-01-04T21:01:00.000Z", "2023-01-07T10:00:00.000Z"],
        }
    )
    s = f4.event_sessions(ev, DAYS)
    assert list(s.d0) == [pd.Timestamp("2023-01-04"), pd.Timestamp("2023-01-05"), pd.Timestamp("2023-01-09")]


def test_nav_known_only_after_filing_day() -> None:
    facts = [
        {"end": "2023-01-06", "val": 10.0, "filed": "2023-01-11"},
        {"end": "2023-01-13", "val": 11.0, "filed": "2023-01-18"},
    ]
    nav = f3.nav_panel(DAYS, facts, pd.Series(1.0, index=DAYS))
    assert nav.loc[:"2023-01-11"].isna().all()
    assert nav.loc["2023-01-12"] == 10.0
    assert nav.loc["2023-01-19"] == 11.0


def test_holdout_cut_hides_2024_unless_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    s = pd.Series(1.0, index=pd.to_datetime(["2023-12-29", "2024-01-02"]))
    monkeypatch.delenv("RV2_HOLDOUT", raising=False)
    assert list(rc.cut(s).index) == [pd.Timestamp("2023-12-29")]
    monkeypatch.setenv("RV2_HOLDOUT", "1")
    assert len(rc.cut(s)) == 2


def test_dsr_falls_with_more_trials() -> None:
    rng = np.random.default_rng(0)
    ex = pd.Series(rng.normal(0.0004, 0.01, 2000))
    assert rc.dsr(ex, 1) > rc.dsr(ex, 10) > rc.dsr(ex, 700)


def test_event_session_follows_daylight_saving() -> None:
    days = pd.bdate_range("2023-07-03", periods=5)
    ev = pd.DataFrame({"sym": ["X", "X"], "accept": ["2023-07-05T19:59:00.000Z", "2023-07-05T20:01:00.000Z"]})
    s = f4.event_sessions(ev, days)
    assert list(s.d0) == [pd.Timestamp("2023-07-05"), pd.Timestamp("2023-07-06")]
