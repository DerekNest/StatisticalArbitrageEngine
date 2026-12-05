"""Tests for the carry study (research/carry): expiry calendar, costs, short-pair simulation. No network."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CARRY = Path(__file__).resolve().parents[1] / "research" / "carry"
sys.path.insert(0, str(CARRY))

import basis_carry as bc  # noqa: E402
import levetf_pair as lp  # noqa: E402
from stats_util import deflated_sharpe, max_drawdown  # noqa: E402


def test_last_friday_is_friday_in_month_and_last() -> None:
    for year, month in [(2021, 2), (2022, 4), (2023, 12), (2024, 5)]:
        day = bc.last_friday(year, month)
        assert day.weekday() == 4 and day.month == month
        assert (day + pd.Timedelta(days=7)).month != month


def make_cycles(basis: list[float], days: int = 28, rf_ann: float = 0.0) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=len(basis), freq="30D")
    ann = np.array(basis) * 365 / days
    return pd.DataFrame(
        {"expiry": idx + pd.Timedelta(days=days), "days": days, "basis": basis, "ann_basis": ann,
         "sig_ann_basis": ann, "rf_ann": rf_ann, "mtm_carry": basis},
        index=idx,
    )


def test_always_on_charges_futures_every_cycle_and_spot_once() -> None:
    cycles = make_cycles([0.01] * 4)
    out = bc.apply_rule(cycles, always_on=True)
    expected_total = (4 * 0.01 - 4 * bc.FUT_COST - 2 * bc.SPOT_COST) / bc.CAPITAL_BASE
    assert out.excess.sum() == pytest.approx(expected_total)


def test_gate_skips_low_basis_and_charges_spot_per_spell() -> None:
    # annualised basis 0.01*365/28 = 13% passes the 3% gate; 0.001 -> 1.3% does not.
    cycles = make_cycles([0.01, 0.001, 0.01])
    out = bc.apply_rule(cycles, always_on=False)
    assert out.on.tolist() == [True, False, True]
    assert out.excess.iloc[1] == 0.0
    # two separate spells, each paying spot cost on open and on close
    expected = (2 * 0.01 - 2 * bc.FUT_COST - 4 * bc.SPOT_COST) / bc.CAPITAL_BASE
    assert out.excess.sum() == pytest.approx(expected)


def test_bills_rate_is_netted_out_of_excess() -> None:
    cycles = make_cycles([0.01], days=30, rf_ann=0.12)
    out = bc.apply_rule(cycles, always_on=True)
    rf_cycle = 0.12 * 30 / 365
    expected = (0.01 - rf_cycle - bc.FUT_COST - 2 * bc.SPOT_COST) / bc.CAPITAL_BASE
    assert out.excess.iloc[0] == pytest.approx(expected)


def flat_pair(n: int = 60) -> tuple[pd.DataFrame, pd.Series]:
    idx = pd.bdate_range("2024-01-02", periods=n)
    return pd.DataFrame(0.0, index=idx, columns=["BULL", "BEAR"]), pd.Series(0.0, index=idx)


def test_short_pair_flat_prices_pays_only_borrow_and_slippage() -> None:
    rets, rf = flat_pair(30)
    res = lp.simulate(rets, rf, borrow=0.0252)  # 0.0252/252 = 1bp a day on gross 1.0
    first_day_cost = lp.SLIPPAGE * 1.0              # opening 0.5 + 0.5 notional
    assert res.ret.iloc[0] == pytest.approx(-1e-4 - first_day_cost)
    assert res.equity.iloc[-1] < 1.0
    assert not res.attrs["liquidated"]


def test_short_pair_gains_when_both_legs_decay() -> None:
    idx = pd.bdate_range("2024-01-02", periods=20)
    rets = pd.DataFrame(-0.01, index=idx, columns=["BULL", "BEAR"])
    res = lp.simulate(rets, pd.Series(0.0, index=idx), borrow=0.0)
    assert res.equity.iloc[-1] > 1.05


def test_short_pair_liquidates_after_one_way_blowup() -> None:
    idx = pd.bdate_range("2024-01-02", periods=10)
    rets = pd.DataFrame({"BULL": 0.0, "BEAR": 0.0}, index=idx)
    rets.iloc[2, 1] = 3.0   # the shorted bear fund quadruples in a day: loss of 1.5 x equity
    res = lp.simulate(rets, pd.Series(0.0, index=idx), borrow=0.0)
    assert res.attrs["liquidated"]
    after = res.equity.iloc[3:]
    assert after.nunique() == 1  # equity is frozen (zero rate) once the book is closed


def test_max_drawdown_and_deflated_sharpe_monotone() -> None:
    assert max_drawdown(pd.Series([0.1, -0.5, 0.2])) == pytest.approx(-0.5)
    lo = deflated_sharpe(1.0, 120, 10, 0.25, 0.0, 3.0, 12)
    hi = deflated_sharpe(1.0, 120, 1000, 0.25, 0.0, 3.0, 12)
    assert 0 <= hi < lo <= 1
    assert math.isfinite(lo)


def make_daily(n: int = 10, funding: float = 0.001, rf_ann: float = 0.0, signal: float = 0.5) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {"hedge": 0.0, "funding": funding, "abs_spot": 0.0, "signal": signal, "rf_ann": rf_ann,
         "n_hours": 24},
        index=idx,
    )


def test_funding_always_on_pays_open_and_close_costs_once() -> None:
    import funding_carry as fc

    out = fc.run_variant(make_daily(10), "deribit", always_on=True)
    fee = fc.PERP_FEE["deribit"] + fc.SPOT_FEE
    expected = (10 * 0.001 - 2 * fee) / fc.CAPITAL_BASE
    assert out.excess.sum() == pytest.approx(expected)


def test_funding_gate_stays_flat_below_threshold_and_nets_bills() -> None:
    import funding_carry as fc

    flat = fc.run_variant(make_daily(10, signal=0.01), "deribit", always_on=False)
    assert not flat.on.any() and flat.excess.sum() == 0.0
    on = fc.run_variant(make_daily(10, funding=0.0, rf_ann=0.365, signal=0.5), "deribit", always_on=True)
    # zero funding and 36.5% bills: each day loses 0.1% of capital to the bill hurdle (plus trading costs)
    assert on.excess.iloc[1] == pytest.approx(-0.001)
