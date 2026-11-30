import numpy as np
import pandas as pd
import pytest

from statarb.metrics import portfolio_risk_report


def test_constant_growth_curve():
    idx = pd.bdate_range("2020-01-01", periods=253)
    eq = pd.Series(100_000 * 1.0004 ** np.arange(253), idx)
    m = portfolio_risk_report(eq)
    assert m["total_return_pct"] == pytest.approx((1.0004 ** 252 - 1) * 100, abs=0.01)
    assert m["max_drawdown_pct"] == 0.0
    assert m["n_trading_days"] == 252


def test_drawdown_measured_peak_to_trough():
    eq = pd.Series([100.0, 120.0, 90.0, 110.0], pd.bdate_range("2020-01-01", periods=4))
    assert portfolio_risk_report(eq)["max_drawdown_pct"] == pytest.approx(-25.0)


def test_single_point_curve_does_not_crash():
    m = portfolio_risk_report(pd.Series([100.0], pd.bdate_range("2020-01-01", periods=1)))
    assert m["n_trading_days"] == 0 and m["sharpe_ratio"] == 0.0
