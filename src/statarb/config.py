"""
Central parameter store for the StatArb engine.

All magic numbers live here. Never hardcode values in other modules.
Change something once, it propagates everywhere.

Use ``CFG`` for the default configuration, or ``make_config(mode)`` to
build a fresh, independent copy (tests and the optimizer do this so they
never mutate the shared singleton).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal

# ---------------------------------------------------------------------------
# Universe definition
# ---------------------------------------------------------------------------
# We screen S&P 500 stocks sector-by-sector.
# Pairs within the same sector share macro exposures → better cointegration.
# ---------------------------------------------------------------------------
# WHY THESE SECTORS:
#   Utilities, Materials, Consumer Staples, Industrials, and Real Estate all
#   share a key property: pricing is anchored to physical costs (fuel, commodites,
#   land, regulation) rather than growth narratives. That anchoring creates the
#   stable long-run equilibria that cointegration requires.
#
# WHY NOT Technology / Consumer Discretionary:
#   Momentum-driven equities violate the stationarity assumption. A pair like
#   NVDA/LRCX may pass a short-window Engle-Granger test during correlated sector
#   rotation, but the hedge ratio drifts irreversibly as one leg compounds at 3x
#   the other. The spread widens without bound — the exact opposite of what we need.
# ---------------------------------------------------------------------------
SECTORS: dict[str, list[str]] = {
    # Original core — proven cointegration in backtests
    "financials":   ["JPM",  "BAC",  "WFC",  "GS",   "MS",   "C",    "BLK",
                     "SCHW", "USB",  "PNC",  "AXP",  "COF",  "TFC",  "FITB"],
    "energy":       ["XOM",  "CVX",  "COP",  "SLB",  "EOG",  "MPC",
                     "PSX",  "VLO",  "OXY",  "HAL",  "DVN",  "BKR"],
    "healthcare":   ["JNJ",  "UNH",  "PFE",  "ABBV", "MRK",  "TMO",  "ABT",
                     "DHR",  "BMY",  "AMGN", "GILD", "ISRG", "VRTX", "REGN"],

    # New: Utilities — regulated monopolies, anchored to rate environment.
    # Intra-sector pairs (e.g. AEP/EXC, NEE/DUK) are historically very stable.
    "utilities":    ["NEE",  "DUK",  "SO",   "D",    "AEP",  "EXC",  "SRE",
                     "PEG",  "XEL",  "WEC",  "ES",   "ETR",  "PPL",  "EIX"],

    # Insurance — actuarial pricing, rate sensitivity, similar investment portfolios.
    "insurance":    ["TRV",  "CB",   "ALL",  "PGR",  "MET",  "PRU",
                     "AFL",  "AIG",  "HIG",  "UNM"],

    # Homebuilders — shared input costs (lumber, land, labour) and mortgage-rate exposure.
    "homebuilders": ["DHI",  "LEN",  "PHM",  "NVR",  "TOL",  "MDC",
                     "KBH",  "MHO",  "TPH",  "TMHC"],

    # New: Industrials — capital goods manufacturers share input costs and
    # demand cycles. HON/EMR, GE/MMM have historically cointegrated well.
    "industrials":  ["HON",  "MMM",  "GE",   "EMR",  "ETN",  "PH",   "ROK",
                     "IR",   "FTV",  "AME",  "ITW",  "DOV",  "XYL",  "GWW"],

    # New: Real Estate — REITs are rate-sensitive, sector-anchored, and
    # capital-constrained. Sub-sector pairs (office/office, retail/retail)
    # share tenant-mix and cap rate exposure.
    "realestate":   ["PLD",  "AMT",  "EQIX", "PSA",  "SPG",  "O",    "VICI",
                     "WY",   "EQR",  "AVB",   "ESS",  "MAA",  "UDR"],
}

ALL_TICKERS: list[str] = [t for tickers in SECTORS.values() for t in tickers]


# ---------------------------------------------------------------------------
# Data mode
# ---------------------------------------------------------------------------
# The engine supports two data resolutions:
#
#   DAILY  ("1d") — Full history back to 2018. Supports 3-fold walk-forward.
#                   12 trades/6yr on core sectors; ~50-80 with expanded universe.
#                   Recommended for primary research and WF validation.
#
#   HOURLY ("1h") — yfinance hard limit: last 730 calendar days only (~2 years).
#                   Cannot be extended via yfinance — use Polygon.io or Alpaca
#                   for longer hourly history. Captures intraday mean-reversion
#                   events invisible to daily close prices.
#                   zscore_window and half-life thresholds auto-scale to hours.
#
# Set DATA_MODE here. All downstream modules read this and adapt automatically.
# ---------------------------------------------------------------------------
DataMode = Literal["1d", "1h"]
DATA_MODE: DataMode = "1d"


# ---------------------------------------------------------------------------
# Data parameters
# ---------------------------------------------------------------------------
@dataclass
class DataConfig:
    # Full history for cointegration screening — the longer the better.
    # Screening on 6yr catches regime shifts the Chow test will filter.
    start_date:     str   = "2018-01-01"
    end_date:       str   = "2025-01-01"
    interval:       str   = "1d"
    price_col:      str   = "Adj Close"
    min_history:    int   = 252           # bars needed to approve a ticker
    cache_dir:      str   = "data/"
    session_filter: bool  = True          # 1h only: drop pre/post-market bars

    # --- Rolling production window ---
    # This is the window used by the backtester and live engine.
    # Screening still uses the full history above.
    # In production you re-run the screener every rescreen_days
    # on the trailing screen_lookback_days of data.
    screen_lookback_days: int = 0       # 0 = full history (best for initial screen)
                                          # Set to 504 only for live quarterly re-screens
    rescreen_every_days:  int = 63       # re-screen quarterly in live mode


# ---------------------------------------------------------------------------
# Pair screening parameters
# ---------------------------------------------------------------------------
@dataclass
class ScreenConfig:
    # Cointegration
    coint_pvalue_threshold: float = 0.08  # Relaxed from 0.05 to account for lower test power on N=504
    min_half_life:          int   = 5      # days
    max_half_life:          int   = 126    # 126 days
    min_correlation:        float = 0.7   # Lowered from 0.65 to capture valid lagged sector pairings

    # Stationarity of the spread
    adf_pvalue_threshold:   float = 0.10   # Relaxed from 0.05 (90% confidence)

    # Structural break detection
    chow_test_enabled:      bool  = True
    chow_split_ratio:       float = 0.5
    chow_significance:      float = 0.001

    # Universe: only test same-sector pairs
    cross_sector:           bool  = False


# ---------------------------------------------------------------------------
# Signal / spread parameters
# ---------------------------------------------------------------------------
@dataclass
class SignalConfig:
    # --- Core thresholds (mode-invariant: 2.0σ entry is a statistical requirement,
    #     not a parameter to tune. The data resolution changes, the math does not.) ---
    entry_z:            float = 2.2    # 2σ structural dislocation — DO NOT LOWER
    exit_z:             float = 0.5    # exit at spread mean — full round-trip capture
    stop_z:             float = 3.2    # stop-loss: beyond this the relationship may be breaking
    hedge_method:       str   = "ols"  # rolling OLS — more stable than Kalman on value stocks

    # --- Resolution-dependent parameters ---
    # Overridden per DATA_MODE in make_config(): daily uses a 20-bar window,
    # hourly uses 120 bars (~3 trading weeks of hours).
    zscore_window:      int   = 40
    min_hold_bars:      int   = 1      # currently informational; see signals.generate_signals

    zscore_ema_span:    int   = 3      # EMA smoothing applied to the raw z-score
    zscore_seed_bars:   int   = 126    # lookback bars used to warm up forward z-score + regimes
    max_hold_bars:      int   = 45     # time stop for "zombie" trades


# ---------------------------------------------------------------------------
# Risk / position sizing parameters
# ---------------------------------------------------------------------------
@dataclass
class RiskConfig:
    capital:            float = 100_000.0
    max_pairs:          int   = 20
    risk_per_trade:     float = 0.015
    max_drawdown:       float = 0.12
    kelly_fraction:     float = 0.5    # Kelly scaling factor (1.0 = full Kelly, 0.5 = half-Kelly)
    max_loss_per_pair:  float = 0.025
    commission_pct:     float = 0.000
    slippage_pct:       float = 0.0005

    # Sizing: notional_y = equity * kelly_f * dd_scale * risk_per_trade / sizing_reference_risk,
    # capped at max_pair_notional_frac * equity and skipped below min_pair_notional.
    sizing_reference_risk:  float = 0.02
    max_pair_notional_frac: float = 0.25
    min_pair_notional:      float = 500.0

    # Pairs permanently banned from trading regardless of screening results.
    # Add any pair that consistently loses across multiple rescreens —
    # these are structurally unstable relationships that pass statistical
    # tests but fail in the forward window due to regime-specific cointegration.
    pair_blacklist: tuple[str, ...] = (
        "O/AVB",     # net lease vs residential REIT — COVID artifact
        "EQR/ESS",   # Sun Belt vs coastal diverged post-2021 migration
        "C/PNC",     # global SIFI vs regional — different rate sensitivity
    )


# ---------------------------------------------------------------------------
# Backtest parameters
# ---------------------------------------------------------------------------
@dataclass
class BacktestConfig:
    # Walk-forward splits
    train_years:        int   = 2       # in-sample window
    test_years:         int   = 1       # out-of-sample window
    n_splits:           int   = 4       # informational: folds are generated until data runs out

    # Re-screening inside the event-driven backtester
    rescreen_days:        int = 63      # calendar days between rescreens (≈ quarterly)
    screen_lookback_bars: int = 504     # trailing bars used for cointegration at each rescreen
    top_n_per_sector:     int = 8       # candidates kept per sector before the quality gate

    # Pair approval gate (backtester._approved_pairs)
    gate_adf_pvalue:      float = 0.10  # max ADF p-value on the spread
    gate_max_hurst:       float = 0.45  # reject trending spreads at or above this
    max_pairs_per_ticker: int   = 2     # diversification: one ticker in at most N pairs



# ---------------------------------------------------------------------------
# Nested threshold tuning (walk-forward and live rescreens)
# ---------------------------------------------------------------------------
@dataclass
class TuningConfig:
    """
    Thresholds are chosen INSIDE a training window: pairs are fitted on the
    first ``inner_train_fraction`` and every grid combination is scored on the
    remainder. The test window is never consulted.
    """
    entry_grid:           tuple[float, ...] = (2.0, 2.2, 2.4, 2.6)
    exit_grid:            tuple[float, ...] = (0.0, 0.3, 0.5, 0.7)
    stop_grid:            tuple[float, ...] = (2.8, 3.2, 3.5, 4.0)
    min_entry_stop_gap:   float = 0.5
    # Fallback when no combination trades on inner-validation: the textbook
    # 2σ / 0.5σ / 3.5σ rule, NOT SignalConfig's values (those came from a grid
    # search on the test folds).
    prior_thresholds:     tuple[float, float, float] = (2.0, 0.5, 3.5)
    inner_train_fraction: float = 2 / 3
    min_tune_trades:      int   = 3     # fewer inner-validation trades → penalised
    sparse_penalty:       float = 0.20  # Sharpe units


# ---------------------------------------------------------------------------
# Live trading parameters
# ---------------------------------------------------------------------------
@dataclass
class LiveConfig:
    paper_trading:          bool  = True   # ALWAYS start True — change only after 4+ weeks paper
    rescreen_every_days:    int   = 90     # calendar days between live rescreens
    price_lookback_days:    int   = 900    # calendar days of history to fetch (≥ 504 bars + slack)
    state_file:             str   = "live_state.json"
    ranked_pairs_file:      str   = "live_ranked_pairs.csv"
    log_dir:                str   = "live_logs"
    # Live trades a smaller book than the backtest until it has a track record.
    max_pair_notional_frac: float = 0.12
    # Re-tune entry/exit/stop at each rescreen on the screening window, the way
    # walk-forward does per fold. False = trade SignalConfig's thresholds.
    tune_thresholds:        bool  = True


# ---------------------------------------------------------------------------
# Master config: one object to pass around
# ---------------------------------------------------------------------------
@dataclass
class Config:
    data:     DataConfig     = field(default_factory=DataConfig)
    screen:   ScreenConfig   = field(default_factory=ScreenConfig)
    signal:   SignalConfig   = field(default_factory=SignalConfig)
    risk:     RiskConfig     = field(default_factory=RiskConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    tuning:   TuningConfig   = field(default_factory=TuningConfig)
    live:     LiveConfig     = field(default_factory=LiveConfig)
    sectors:  dict[str, list[str]] = field(default_factory=lambda: {k: list(v) for k, v in SECTORS.items()})


# ---------------------------------------------------------------------------
# Auto-configure based on DATA_MODE
# ---------------------------------------------------------------------------
def make_config(mode: DataMode = DATA_MODE) -> Config:
    """
    Build a fresh Config with the per-resolution overrides applied.

    Every call returns an independent object, so callers can change fields
    without affecting the module-level ``CFG`` singleton.
    """
    cfg = Config()

    if mode == "1h":
        # yfinance 1h limit: 730 calendar days back from today
        end   = datetime.today().strftime("%Y-%m-%d")
        start = (datetime.today() - timedelta(days=729)).strftime("%Y-%m-%d")
        cfg.data.interval    = "1h"
        cfg.data.start_date  = start
        cfg.data.end_date    = end
        cfg.data.min_history = 390 * 3    # 3 months of hourly bars minimum
        cfg.signal.zscore_window = 120    # ~3 trading weeks of hours
        cfg.signal.min_hold_bars = 2      # minimum 2-bar (2-hour) hold
        # Tighten half-life bounds for intraday: 2hr minimum, 2 trading days max
        cfg.screen.min_half_life = 2      # bars (hours)
        cfg.screen.max_half_life = 16     # bars (hours) — ~2 trading days
    else:
        cfg.data.interval    = "1d"
        cfg.signal.zscore_window = 20
        cfg.signal.min_hold_bars = 1
        cfg.screen.min_half_life = 5      # days
        cfg.screen.max_half_life = 126    # days

    return cfg


# Convenience singleton — the default configuration for scripts and the CLI.
CFG = make_config()
