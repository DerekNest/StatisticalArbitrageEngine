import math

import pytest

from statarb.config import RiskConfig
from statarb.sizing import (
    DrawdownMonitor,
    compute_trade_cost,
    kelly_from_stats,
    kelly_size,
    pair_loss_breached,
    passes_quality_gate,
    size_pair_legs,
    target_notional,
)


def test_kelly_size_known_value():
    # b = 2, p = 0.6 → f* = (2*0.6 - 0.4) / 2 = 0.4; half Kelly = 0.2
    assert kelly_size(0.6, 0.002, -0.001, 0.5) == pytest.approx(0.2)


def test_kelly_size_capped_and_floored():
    assert kelly_size(0.99, 0.05, -0.001, 1.0) == 0.25
    assert kelly_size(0.2, 0.001, -0.002, 0.5) == 0.0
    assert kelly_size(0.6, 0.002, 0.001, 0.5) == 0.0     # avg_loss must be negative
    assert kelly_size(0.6, -0.002, -0.001, 0.5) == 0.0   # avg_win must be positive


def test_kelly_from_stats_handles_no_losses():
    stats = {"win_rate": 100.0, "avg_win": 0.01, "avg_loss": math.nan}
    # assumed avg_loss = -0.005 → b = 2, p = 1 → f* = 1 → half = 0.5 → cap 0.25
    assert kelly_from_stats(stats, 0.5) == 0.25
    stats0 = {"win_rate": 60.0, "avg_win": 0.002, "avg_loss": 0.0}
    assert kelly_from_stats(stats0, 0.5) == pytest.approx(kelly_size(0.6, 0.002, -0.001, 0.5))


def test_target_notional_formula_cap_and_minimum():
    cfg = RiskConfig()
    # 100k * 0.2 * 1.0 * 0.015 / 0.02 = 15k
    assert target_notional(100_000, 0.2, 1.0, cfg) == pytest.approx(15_000)
    assert target_notional(100_000, 0.2, 0.5, cfg) == pytest.approx(7_500)
    assert target_notional(100_000, 0.2, 1.0, cfg, max_pair_notional_frac=0.12) == pytest.approx(12_000)
    assert target_notional(1_000, 0.2, 1.0, cfg) == 0.0      # below $500 minimum
    assert target_notional(100_000, 0.0, 1.0, cfg) == 0.0


def test_size_pair_legs_current_rule():
    # Documents the CURRENT rule (shares_x = β · shares_y). The backtest-correctness
    # work changes this to a dollar ratio; update this test with that change.
    sy, sx = size_pair_legs(10_000, price_y=50.0, price_x=200.0, hedge_ratio=0.8)
    assert sy == pytest.approx(200.0)
    assert sx == pytest.approx(160.0)
    assert size_pair_legs(0, 50, 200, 0.8) == (0.0, 0.0)


def test_trade_cost_is_four_fills():
    assert compute_trade_cost(10_000, 10_000, 0.001, 0.0005) == pytest.approx(0.0015 * 20_000 * 4)


def test_pair_loss_breached_uses_realised_plus_unrealised():
    assert not pair_loss_breached(-1_000, -1_000, 100_000, 0.025)
    assert pair_loss_breached(-1_500, -1_100, 100_000, 0.025)


def test_drawdown_monitor_soft_hard_and_recovery():
    mon = DrawdownMonitor.from_risk_config(RiskConfig(max_drawdown=0.12))
    assert mon.update(100_000) == 1.0
    assert mon.update(95_000) == 1.0                     # 5% < 6% soft
    assert mon.update(91_000) == pytest.approx(0.5)      # 9%: halfway between 6% and 12%
    assert mon.update(88_000) == 0.0 and mon.halted      # 12% hard limit
    assert mon.update(96_000) == 0.0                     # 4% — still halted (needs < 3%)
    assert mon.update(98_000) == 1.0 and not mon.halted  # 2% → resume


def test_quality_gate():
    ok, _ = passes_quality_gate({"n_trades": 0, "profit_factor": 1.0},
                                min_trades=0, min_adf_pvalue_threshold=0.1, adf_pvalue=0.05)
    assert ok
    bad, reason = passes_quality_gate({"n_trades": 3}, min_trades=0,
                                      min_adf_pvalue_threshold=0.1, adf_pvalue=0.2)
    assert not bad and "ADF" in reason
    inf_pf, _ = passes_quality_gate({"n_trades": 3, "profit_factor": float("inf")},
                                    min_trades=0, min_adf_pvalue_threshold=0.1, adf_pvalue=0.0)
    assert inf_pf
