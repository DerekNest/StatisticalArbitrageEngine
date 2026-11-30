"""
statarb — S&P 500 pairs-trading research and execution engine.

Modules
-------
config        central parameter store (CFG, make_config)
data          price download, caching and validation
screening     cointegration screening with structural-break detection
spread        hedge ratios, spread / z-score construction, OU fit, regimes
signals       z-score → entry/exit state machine, trade extraction, stats
sizing        Kelly sizing, costs, drawdown monitor, per-pair loss cap
strategy      the shared pair model: fit on lookback, apply to forward window
backtest      event-driven backtester with quarterly rescreening
walk_forward  nested walk-forward (thresholds tuned inside each train window)
optimizer     threshold sensitivity grid (scores on test folds, NOT OOS)
metrics       equity-curve performance metrics
report        Plotly HTML dashboard
live          Alpaca end-of-day trader
"""

__version__ = "0.2.0"
