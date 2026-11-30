"""
The shared pair model: one function that turns "a screened pair, the prices
we were allowed to see, and the prices we are about to trade" into signals,
sizing statistics and quality metrics.

The backtester's quarterly rescreen, every walk-forward fold and the live
trader all call ``build_pair_model``. Before this module existed each of them
carried its own copy of this logic and the copies had drifted apart.

Flow for one pair (Y, X):

  1. Fit the hedge ratio β on the LOOKBACK window (rolling OLS, last value).
  2. Build spread + z-score on the FORWARD window with β fixed
     (spread.build_forward_spread, optionally seeded with lookback bars).
  3. Detect regimes and generate signals on the forward window.
  4. Compute the signal statistics used for Kelly sizing and the spread
     quality used by the approval gate, from ``stats_source``:
       - "lookback": statistics from the lookback window only
                     (what the backtester rescreen and live trader use)
       - "forward":  statistics from the forward window
                     (what walk-forward has historically used — this uses
                     information from the window being evaluated)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd
from statsmodels.tsa.stattools import adfuller

from .config import Config
from .signals import extract_trades, generate_signals, signal_stats
from .spread import (
    build_forward_spread,
    compute_spread,
    detect_regime,
    fit_ou_process,
    last_hedge_ratio,
)

log = logging.getLogger(__name__)

StatsSource = Literal["lookback", "forward"]


@dataclass
class PairModel:
    """Everything the engine needs to trade one pair over a forward window."""
    pair:        str
    ticker_y:    str
    ticker_x:    str
    hedge_ratio: float
    signals:     pd.DataFrame        # generate_signals() output over the forward window
    stats:       dict[str, Any]      # signal_stats() — feeds Kelly sizing
    quality:     dict[str, Any]      # {"pair", "adf_pvalue", "half_life_days"}


def spread_quality(spread: pd.Series, pair_name: str) -> dict[str, Any]:
    """ADF p-value and OU half-life of a spread — inputs to the approval gate."""
    spread = spread.dropna()
    ou = fit_ou_process(spread)
    adf_p = float(adfuller(spread, maxlag=5, autolag="AIC")[1])
    return {"pair": pair_name, "adf_pvalue": adf_p, "half_life_days": ou["half_life"]}


def build_pair_model(
    ticker_y: str,
    ticker_x: str,
    lookback_prices: pd.DataFrame,
    forward_prices: pd.DataFrame,
    cfg: Config,
    *,
    seed_bars: int = 0,
    min_forward_bars: int = 1,
    stats_source: StatsSource = "lookback",
) -> PairModel | None:
    """
    Build signals, sizing stats and quality for one pair.

    Returns None when the pair cannot be modelled (no hedge ratio, or fewer
    than ``min_forward_bars`` usable forward bars).
    """
    pair_name = f"{ticker_y}/{ticker_x}"
    sig_cfg = cfg.signal

    # ── 1. Hedge ratio fixed at the end of the lookback window ───────────
    lookback_spread_df = compute_spread(
        lookback_prices[ticker_y], lookback_prices[ticker_x],
        window=sig_cfg.zscore_window,
        hedge_method=sig_cfg.hedge_method,
        ema_span=sig_cfg.zscore_ema_span,
    )
    hedge = last_hedge_ratio(lookback_spread_df)
    if hedge is None:
        return None

    # ── 2. Spread + z-score on the forward window with β fixed ───────────
    fwd_spread_df = build_forward_spread(
        lookback_prices[ticker_y], lookback_prices[ticker_x],
        forward_prices[ticker_y], forward_prices[ticker_x],
        hedge_ratio=hedge,
        window=sig_cfg.zscore_window,
        seed_bars=seed_bars,
        ema_span=sig_cfg.zscore_ema_span,
    )
    if len(fwd_spread_df) < min_forward_bars:
        return None

    # ── 3. Signals on the forward window ─────────────────────────────────
    sig_df = generate_signals(fwd_spread_df, sig_cfg, detect_regime(fwd_spread_df))

    # ── 4. Sizing statistics + quality ───────────────────────────────────
    if stats_source == "lookback":
        lb = lookback_spread_df.dropna(subset=["zscore_smoothed"])
        stats_sig_df = generate_signals(lb, sig_cfg, detect_regime(lb))
        stats_trades = extract_trades(
            stats_sig_df, pair_name,
            lookback_prices[ticker_y], lookback_prices[ticker_x], sig_cfg.stop_z,
        )
        quality_spread = lookback_spread_df["spread"]
    elif stats_source == "forward":
        stats_sig_df = sig_df
        stats_trades = extract_trades(
            sig_df, pair_name,
            forward_prices[ticker_y], forward_prices[ticker_x], sig_cfg.stop_z,
        )
        quality_spread = fwd_spread_df["spread"]
    else:
        raise ValueError(f"unknown stats_source: {stats_source!r}")

    stats = signal_stats(stats_sig_df, stats_trades, pair_name)
    quality = spread_quality(quality_spread, pair_name)

    return PairModel(
        pair=pair_name,
        ticker_y=ticker_y,
        ticker_x=ticker_x,
        hedge_ratio=hedge,
        signals=sig_df,
        stats=stats,
        quality=quality,
    )
