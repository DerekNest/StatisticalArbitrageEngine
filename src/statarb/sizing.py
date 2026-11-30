"""
Position sizing and portfolio risk controls — shared by the backtester,
walk-forward validation and the live trader.

CONCEPT: Kelly Criterion
  The Kelly formula tells you the optimal fraction of capital to bet
  given your edge and odds. For a bet with win probability p, win
  return b, and loss return 1:

      f* = (bp - q) / b      where q = 1 - p

  Full Kelly maximises long-run wealth but produces large drawdowns.
  We use HALF Kelly (kelly_fraction=0.5) which halves the position
  but dramatically smooths the equity curve — a standard industry practice.

  For a pairs trade we adapt Kelly to spread P&L:
      f* = (E[spread_pnl] * kelly_fraction) / Var[spread_pnl]

CONCEPT: Volatility targeting
  Instead of fixed-dollar positions, we size so that EACH pair
  contributes equal daily vol to the portfolio. A pair with tight
  spread (low σ) gets a bigger notional than a pair with a wide,
  noisy spread — because both should feel the same to the portfolio.

  Target vol per pair = (total_portfolio_vol_target) / sqrt(n_pairs)
  Dollar size = target_vol_per_pair / spread_daily_vol

CONCEPT: Drawdown control
  We monitor rolling drawdown on the live equity curve.
  When drawdown exceeds a soft limit (50% of max_DD), we scale all
  new positions by 50%. When it exceeds the hard limit, we go flat
  on ALL positions and cease trading until drawdown recovers.
  This is called a "circuit breaker" — essential for real capital.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from .config import RiskConfig

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Kelly position sizing
# ---------------------------------------------------------------------------

def kelly_size(
    win_rate: float,
    avg_win: float,
    avg_loss: float,
    kelly_fraction: float = 0.5,
) -> float:
    """
    Fractional Kelly for spread trades.

    Parameters
    ----------
    win_rate      : historical win rate (0-1)
    avg_win       : average spread P&L on winning trades (positive)
    avg_loss      : average spread P&L on losing trades (negative)
    kelly_fraction: scaling factor (0.5 = half-Kelly)

    Returns
    -------
    f : fraction of capital to allocate (capped at 0.25 per pair)
    """
    if avg_loss >= 0 or avg_win <= 0 or win_rate <= 0:
        return 0.0

    q = 1.0 - win_rate
    b = abs(avg_win / avg_loss)   # win/loss ratio
    f_full = (b * win_rate - q) / b
    f_kelly = max(0.0, f_full * kelly_fraction)

    # Hard cap: never bet more than 25% of capital on one pair
    return min(f_kelly, 0.25)


def volatility_target_size(
    capital: float,
    spread_daily_vol: float,
    portfolio_vol_target: float = 0.10,
    n_pairs: int = 5,
    price_y: float = 100.0,
) -> int:
    """
    Size a pair position so that its daily vol contribution equals
    portfolio_vol_target / sqrt(n_pairs).

    Returns number of shares of the Y leg (X leg is hedge_ratio * shares_y).
    """
    per_pair_vol_target = (portfolio_vol_target / np.sqrt(n_pairs)) / np.sqrt(252)
    # Dollar target such that dollar * spread_daily_vol = per_pair_vol_target * capital
    dollar_target = (per_pair_vol_target * capital) / spread_daily_vol
    shares = max(1, int(dollar_target / price_y))
    return shares


# ---------------------------------------------------------------------------
# Transaction cost model
# ---------------------------------------------------------------------------

def compute_trade_cost(
    notional_y: float,
    notional_x: float,
    commission_pct: float = 0.001,
    slippage_pct: float = 0.0005,
) -> float:
    """
    Estimate total round-trip cost for one pair trade.

    We trade TWO legs (Y and X), each entry and exit → 4 fills total.
    Cost = (commission + slippage) * notional * 4 fills
    """
    total_notional = notional_y + notional_x
    cost_per_fill  = (commission_pct + slippage_pct) * total_notional
    return cost_per_fill * 4   # 4 fills per round-trip


# ---------------------------------------------------------------------------
# Drawdown monitor
# ---------------------------------------------------------------------------

class DrawdownMonitor:
    """
    Tracks peak equity and current drawdown in real time.
    Returns a 'scale' factor (0-1) that the backtester multiplies
    position sizes by — providing smooth de-risking rather than binary on/off.
    """

    def __init__(self, soft_limit: float = 0.10, hard_limit: float = 0.20):
        self.soft_limit = soft_limit
        self.hard_limit = hard_limit
        self.peak_equity: float | None = None
        self.current_dd  = 0.0
        self.halted      = False

    @classmethod
    def from_risk_config(cls, cfg: RiskConfig) -> DrawdownMonitor:
        """Soft limit at half the max drawdown, hard limit at the max drawdown."""
        return cls(soft_limit=cfg.max_drawdown * 0.5, hard_limit=cfg.max_drawdown)

    def update(self, equity: float) -> float:
        """
        Update with current equity. Returns position scale factor (0-1).
        """
        if self.peak_equity is None:
            self.peak_equity = equity
        else:
            self.peak_equity = max(self.peak_equity, equity)

        self.current_dd = (self.peak_equity - equity) / self.peak_equity

        if self.current_dd >= self.hard_limit:
            self.halted = True
            return 0.0   # go flat

        # Recovery: only resume when DD < soft_limit / 2
        if self.halted and self.current_dd < self.soft_limit / 2:
            self.halted = False

        if self.halted:
            return 0.0

        if self.current_dd >= self.soft_limit:
            # Linear scale: 1.0 at soft_limit, 0.0 at hard_limit
            scale = 1.0 - (self.current_dd - self.soft_limit) / (self.hard_limit - self.soft_limit)
            return max(0.0, scale)

        return 1.0   # normal sizing

    @property
    def summary(self) -> str:
        peak = self.peak_equity or 0.0
        return f"DD={self.current_dd:.1%} | Peak=${peak:,.0f} | Halted={self.halted}"


# ---------------------------------------------------------------------------
# Pair quality gate
# ---------------------------------------------------------------------------

def passes_quality_gate(
    pair_stats: Mapping[str, Any],
    min_trades: int = 5,
    min_adf_pvalue_threshold: float = 0.05,
    adf_pvalue: float = 1.0,
) -> tuple[bool, str]:
    """
    Hard filters applied before allocating capital to a pair.

    Returns (passes: bool, reason: str)
    """
    n = pair_stats.get("n_trades", 0)
    pf = pair_stats.get("profit_factor", 0)

    if n < min_trades:
        return False, f"too few trades ({n} < {min_trades})"

    if adf_pvalue > min_adf_pvalue_threshold:
        return False, f"ADF p-value too high ({adf_pvalue:.3f})"

    # NOTE: pf can be NaN/inf for 100% win-rate pairs (no losing trades).
    # We do NOT reject these — a pair with zero losses is a valid signal.
    # We only reject if pf is a real negative number (returns are consistently negative).
    if pf is not None and not np.isnan(pf) and not np.isinf(pf) and pf < 0:
        return False, f"negative profit factor ({pf:.2f})"

    return True, "ok"


# ---------------------------------------------------------------------------
# Pair position sizing — the ONE sizing path for backtest, walk-forward and live
# ---------------------------------------------------------------------------

def kelly_from_stats(pair_stats: Mapping[str, Any], kelly_fraction: float) -> float:
    """
    Fractional Kelly from a pair's signal statistics (see signals.signal_stats).

    win_rate is stored in percent. A pair with no losing trades has
    avg_loss = NaN or 0; we then assume losses are half the size of wins
    so Kelly stays finite.
    """
    win_rate = float(pair_stats["win_rate"]) / 100.0
    avg_win  = float(pair_stats["avg_win"])
    raw_loss = float(pair_stats["avg_loss"])

    if math.isnan(raw_loss) or raw_loss == 0.0:
        avg_loss = -abs(avg_win) * 0.5
    else:
        avg_loss = raw_loss

    return kelly_size(win_rate, avg_win, avg_loss, kelly_fraction)


def target_notional(
    equity: float,
    kelly_f: float,
    scale: float,
    cfg: RiskConfig,
    max_pair_notional_frac: float | None = None,
) -> float:
    """
    Dollar notional for the Y leg of a new pair trade.

        notional_y = equity * kelly_f * scale * risk_per_trade / sizing_reference_risk

    capped at ``max_pair_notional_frac * equity``. Returns 0.0 when Kelly is
    non-positive or the result is below ``cfg.min_pair_notional``.
    """
    if kelly_f <= 0:
        return 0.0
    cap_frac = cfg.max_pair_notional_frac if max_pair_notional_frac is None \
        else max_pair_notional_frac
    notional_y = equity * kelly_f * scale * cfg.risk_per_trade / cfg.sizing_reference_risk
    notional_y = min(notional_y, equity * cap_frac)
    if notional_y < cfg.min_pair_notional:
        return 0.0
    return notional_y


def size_pair_legs(
    notional_y: float,
    price_y: float,
    price_x: float,
    hedge_ratio: float,
) -> tuple[float, float]:
    """
    Unsigned share quantities (shares_y, shares_x) for a pair trade.

    The hedge ratio is fitted on LOG prices:  log Y = a + β · log X.
    Differentiating, dY/Y = β · dX/X, so β relates RETURNS, not share
    counts: hedging $N of Y needs $(β · N) of X. In shares that is

        shares_x = β · notional_y / price_x

    (The engine previously used shares_x = β · shares_y, which is only right
    when price_x == price_y and otherwise leaves a net directional exposure.)
    """
    if notional_y <= 0 or price_y <= 0 or price_x <= 0:
        return 0.0, 0.0
    shares_y = notional_y / price_y
    shares_x = hedge_ratio * notional_y / price_x
    return shares_y, shares_x


# Name used by the look-ahead fix; kept as an alias.
hedge_leg_shares = size_pair_legs


def pair_loss_breached(
    realised_pnl: float,
    unrealised_pnl: float,
    capital: float,
    max_loss_frac: float,
) -> bool:
    """Per-pair circuit breaker on realised + unrealised P&L."""
    return (realised_pnl + unrealised_pnl) < -(capital * max_loss_frac)
