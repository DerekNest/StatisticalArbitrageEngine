"""
Performance and risk metrics computed from an equity curve.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

_METRIC_KEYS = (
    "total_return_pct", "ann_return_pct", "ann_vol_pct", "sharpe_ratio",
    "sortino_ratio", "calmar_ratio", "max_drawdown_pct", "win_days_pct",
)


# ---------------------------------------------------------------------------
# Portfolio-level risk summary
# ---------------------------------------------------------------------------

def portfolio_risk_report(equity_curve: pd.Series) -> dict[str, Any]:
    """
    Compute standard performance and risk metrics from an equity curve.

    Metrics:
      Sharpe ratio    : annualised return / annualised vol (risk-free = 0)
      Sortino ratio   : annualised return / downside deviation
      Calmar ratio    : annualised return / max drawdown
      Max drawdown    : largest peak-to-trough decline
      Win rate        : % of days with positive P&L
    """
    returns = equity_curve.pct_change().dropna()
    if returns.empty:
        return dict.fromkeys(_METRIC_KEYS, 0.0) | {"n_trading_days": 0}
    n_years = len(returns) / 252

    total_return   = (equity_curve.iloc[-1] / equity_curve.iloc[0]) - 1
    ann_return     = (1 + total_return) ** (1 / n_years) - 1
    ann_vol        = returns.std() * np.sqrt(252)
    sharpe         = ann_return / ann_vol if ann_vol > 0 else 0

    # Sortino: only penalise downside volatility
    downside_ret   = returns[returns < 0]
    sortino_denom  = downside_ret.std() * np.sqrt(252) if len(downside_ret) > 0 else 1e-9
    sortino        = ann_return / sortino_denom

    # Max drawdown
    rolling_max    = equity_curve.cummax()
    drawdown       = (equity_curve - rolling_max) / rolling_max
    max_dd         = float(drawdown.min())

    calmar         = ann_return / abs(max_dd) if max_dd != 0 else 0
    win_days       = (returns > 0).mean()

    return {
        "total_return_pct":   round(float(total_return) * 100, 2),
        "ann_return_pct":     round(float(ann_return) * 100, 2),
        "ann_vol_pct":        round(float(ann_vol) * 100, 2),
        "sharpe_ratio":       round(float(sharpe), 3),
        "sortino_ratio":      round(float(sortino), 3),
        "calmar_ratio":       round(float(calmar), 3),
        "max_drawdown_pct":   round(max_dd * 100, 2),
        "win_days_pct":       round(float(win_days) * 100, 1),
        "n_trading_days":     len(returns),
    }
