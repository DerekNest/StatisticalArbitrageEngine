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
strategy      build_pair_model — the shared spread/signal/stats path
backtest      event-driven backtester with quarterly rescreening
walk_forward  rolling train/test validation
optimizer     grid search over signal thresholds
metrics       equity-curve performance metrics
report        Plotly HTML dashboard
live          Alpaca end-of-day trader
"""

__version__ = "0.2.0"
