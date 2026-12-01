"""
The shared pair model.

Everything the engine trades for a pair is decided from a LOOKBACK window
(prices it was allowed to see) and then applied, unchanged, to a FORWARD
window (prices it is about to trade):

  1. Pair selection — cointegration screen on the lookback window.
  2. Hedge ratio β — the cointegrating OLS coefficient of log Y on log X
     from that screen, held fixed going forward.
  3. Minimum holding period — from lookback z-score volatility.
  4. Spread quality (ADF p-value, OU half-life) — lookback spread.
  5. Kelly sizing statistics — the trades the chosen thresholds would have
     made on the lookback window.
  6. Forward signals — spread + z-score with β fixed, the rolling stats and
     regime detector seeded with the last lookback bars (all causal).

The backtester's quarterly rescreen, every walk-forward fold (including the
nested threshold tuning) and the live trader all go through these functions,
so they cannot drift apart.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from .config import Config, SignalConfig
from .data import build_sector_universe
from .screening import screen_all_sectors
from .signals import estimate_min_hold, extract_trades, generate_signals, signal_stats
from .spread import detect_regime, fit_ou_process, fixed_hedge_spread, seeded_forward_spread

log = logging.getLogger(__name__)

MIN_LOOKBACK_BARS = 60     # usable lookback z-score bars needed to model a pair
MIN_FORWARD_BARS  = 20     # forward bars needed before a pair's signals are used


@dataclass
class PairModel:
    """A pair fitted on one lookback window. Contains nothing from the forward window."""
    pair:             str
    ticker_y:         str
    ticker_x:         str
    hedge_ratio:      float
    min_hold:         int
    lookback_spread:  pd.DataFrame = field(repr=False)
    lookback_regimes: pd.Series    = field(repr=False)
    quality:          dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Fitting on the lookback window
# ---------------------------------------------------------------------------

def screen_lookback(lookback_prices: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Cointegration screen on the lookback window, filtered by p-value."""
    universe = build_sector_universe(lookback_prices, cfg.sectors)
    ranked = screen_all_sectors(
        universe, cfg.screen,
        top_n_per_sector=cfg.backtest.top_n_per_sector, lookback_days=None,
    )
    if ranked.empty:
        return ranked
    return ranked[
        ranked["coint_pvalue"] < cfg.screen.coint_pvalue_threshold
    ].reset_index(drop=True)


def fit_pair_model(
    ticker_y: str,
    ticker_x: str,
    hedge_ratio: float,
    lookback_prices: pd.DataFrame,
    cfg: Config,
) -> PairModel | None:
    """
    Fit min-hold, regimes and spread quality for one pair with β fixed.

    Returns None when the lookback window has fewer than MIN_LOOKBACK_BARS
    usable z-score bars.
    """
    pair_name = f"{ticker_y}/{ticker_x}"
    spread_df = fixed_hedge_spread(
        np.log(lookback_prices[ticker_y]), np.log(lookback_prices[ticker_x]),
        hedge_ratio, cfg.signal.zscore_window, cfg.signal.zscore_ema_span,
    ).dropna(subset=["zscore_smoothed"])
    if len(spread_df) < MIN_LOOKBACK_BARS:
        return None

    spread = spread_df["spread"].dropna()
    ou = fit_ou_process(spread)
    adf_p = float(adfuller(spread, maxlag=5, autolag="AIC")[1])
    return PairModel(
        pair=pair_name, ticker_y=ticker_y, ticker_x=ticker_x,
        hedge_ratio=hedge_ratio,
        min_hold=estimate_min_hold(spread_df["zscore"]),
        lookback_spread=spread_df,
        lookback_regimes=detect_regime(spread_df),
        quality={"pair": pair_name, "adf_pvalue": adf_p, "half_life_days": ou["half_life"]},
    )


def fit_pair_models(
    lookback_prices: pd.DataFrame,
    cfg: Config,
    ranked: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, PairModel]]:
    """
    Screen (unless ``ranked`` is given) and fit every surviving pair.

    β for each pair is the cointegrating hedge ratio the screener reported.
    Returns (ranked restricted to modelled pairs, {pair: PairModel}).
    """
    if ranked is None:
        ranked = screen_lookback(lookback_prices, cfg)
    if ranked.empty:
        return ranked, {}

    models: dict[str, PairModel] = {}
    for _, row in ranked.iterrows():
        ty, tx = row["ticker_y"], row["ticker_x"]
        if ty not in lookback_prices.columns or tx not in lookback_prices.columns:
            continue
        m = fit_pair_model(ty, tx, float(row["hedge_ratio"]), lookback_prices, cfg)
        if m is not None:
            models[m.pair] = m
    ranked = ranked[ranked["pair"].isin(models)].reset_index(drop=True)
    return ranked, models


def lookback_signal_stats(
    model: PairModel,
    lookback_prices: pd.DataFrame,
    signal_cfg: SignalConfig,
) -> dict[str, Any]:
    """Kelly inputs: the trades ``signal_cfg`` would have made on the lookback window."""
    sig = generate_signals(model.lookback_spread, signal_cfg, model.lookback_regimes,
                           min_hold=model.min_hold)
    trades = extract_trades(sig, model.pair, lookback_prices[model.ticker_y],
                            lookback_prices[model.ticker_x], signal_cfg.stop_z)
    return signal_stats(sig, trades, model.pair)


def signal_stats_table(
    models: dict[str, PairModel],
    lookback_prices: pd.DataFrame,
    signal_cfg: SignalConfig,
) -> pd.DataFrame:
    return pd.DataFrame([lookback_signal_stats(m, lookback_prices, signal_cfg)
                         for m in models.values()])


def quality_table(models: dict[str, PairModel]) -> pd.DataFrame:
    return pd.DataFrame([m.quality for m in models.values()])


# ---------------------------------------------------------------------------
# Applying to the forward window
# ---------------------------------------------------------------------------

def forward_signals(
    model: PairModel,
    history_prices: pd.DataFrame,
    forward_prices: pd.DataFrame,
    signal_cfg: SignalConfig,
    seed_bars: int,
    min_forward_bars: int = MIN_FORWARD_BARS,
) -> pd.DataFrame | None:
    """Signals on ``forward_prices`` using β, min-hold and thresholds fixed beforehand."""
    fwd, regimes = seeded_forward_spread(
        history_prices[model.ticker_y], history_prices[model.ticker_x],
        forward_prices[model.ticker_y], forward_prices[model.ticker_x],
        model.hedge_ratio, signal_cfg.zscore_window, seed_bars=seed_bars,
        ema_span=signal_cfg.zscore_ema_span,
    )
    if len(fwd) < min_forward_bars:
        return None
    sig = generate_signals(fwd, signal_cfg, regimes, min_hold=model.min_hold)
    sig["regime"] = regimes.reindex(sig.index)
    return sig


def build_forward_signals(
    models: dict[str, PairModel],
    history_prices: pd.DataFrame,
    forward_prices: pd.DataFrame,
    signal_cfg: SignalConfig,
    seed_bars: int,
    min_forward_bars: int = MIN_FORWARD_BARS,
) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for name, m in models.items():
        sig = forward_signals(m, history_prices, forward_prices, signal_cfg,
                              seed_bars, min_forward_bars)
        if sig is not None:
            out[name] = sig
    return out
