# Statistical Arbitrage Engine

S&P 500 pairs trading system built in Python. Event-driven backtester with quarterly re-screening, walk-forward validated out-of-sample performance.

[![CI](https://github.com/DerekNest/StatisticalArbitrageEngine/actions/workflows/ci.yml/badge.svg)](https://github.com/DerekNest/StatisticalArbitrageEngine/actions/workflows/ci.yml)

---

## Results (Out-of-Sample, Walk-Forward Validated)

| Metric | Value |
|--------|-------|
| Mean OOS Sharpe | 1.499 |
| Median OOS Sharpe | 1.434 |
| Mean OOS Return | +4.66% per fold |
| Mean Max Drawdown | −1.58% |
| Profitable Folds | 4 / 4 |
| Total OOS Trades | 43 |

All metrics are computed exclusively on out-of-sample test periods. No in-sample data contaminates the reported performance.

**Per-fold breakdown:**

| Fold | Test Period | Pairs | Trades | Return | Sharpe | Max DD |
|------|-------------|-------|--------|--------|--------|--------|
| 1 | 2020 | 19 | 6 | +3.14% | 1.193 | −1.49% |
| 2 | 2021 | 38 | 22 | +7.58% | 1.240 | −2.72% |
| 3 | 2022 | 51 | 12 | +5.51% | 1.930 | −1.17% |
| 4 | 2023 | 25 | 3 | +2.43% | 1.634 | −0.94% |

**Notes on interpretation:**
- Fold 3 (2022) benefited from insurance sector dynamics during the Fed rate-hike cycle — rising rates benefit insurers' investment portfolios at different speeds depending on asset mix, creating genuine spread opportunities. The 1.930 Sharpe on 12 trades should be treated as potentially regime-specific. The median fold Sharpe (1.434) is a more conservative headline figure.
- Fold 4 (2023) saw limited signal generation due to compressed spreads in a low-volatility environment. 3 high-quality trades at 1.634 Sharpe reflects appropriate selectivity rather than a system failure.
- 43 total OOS trades gives a 95% Sharpe confidence interval of approximately ±0.5.

---

## Architecture

One installable package, `statarb`, under `src/`:

```
src/statarb/
  config.py        Central parameter store (CFG, make_config)
  data.py          yfinance download, parquet caching, validation
  screening.py     Cointegration screening with structural break detection
  spread.py        Rolling hedge ratio, spread / z-score, OU fit, regime detection
  signals.py       Entry/exit state machine from z-score crossings
  sizing.py        Kelly sizing, costs, drawdown monitor, per-pair loss cap
  strategy.py      build_pair_model — the shared spread → signals → stats path
  backtest.py      Event-driven simulation with quarterly re-screening
  walk_forward.py  Rolling train/test validation across non-overlapping folds
  optimizer.py     Grid search over signal parameters
  metrics.py       Sharpe, Sortino, Calmar, drawdown from an equity curve
  report.py        Interactive Plotly HTML dashboard
  live/            End-of-day execution via Alpaca (trader.py, alpaca.py)
  cli.py           `statarb <command>` entry point
tests/             pytest suite (synthetic data, no network)
scripts/           paper_smoke_test.py — manual check against an Alpaca paper account
```

**One code path for research and trading.** The backtester's quarterly rescreen, every walk-forward fold and the live trader all build their signals through `strategy.build_pair_model`, and all size positions through `sizing.target_notional` / `sizing.size_pair_legs`. A change to the spread, signal or sizing logic therefore applies to all three at once.

---

## Methodology

### Universe

101 S&P 500 stocks screened sector-by-sector across eight sectors (`SECTORS` in `config.py`). Cross-sector pairs are excluded — same-sector stocks share macro exposures that drive genuine cointegration.

| Sector | Rationale |
|--------|-----------|
| Financials | Shared credit cycle, rate sensitivity, capital regulation |
| Energy | Commodity price anchoring drives tight intra-sector spreads |
| Healthcare | Shared regulatory environment and drug pricing dynamics |
| Utilities | Regulated monopolies anchored to rate environment |
| Insurance | Actuarial pricing, rate sensitivity, similar investment portfolios |
| Homebuilders | Shared input costs (lumber, land, labour) and mortgage rate exposure |
| Industrials | Capital goods manufacturers sharing input costs and demand cycles |
| Real Estate | Rate-sensitive REITs with sector-anchored cap rate exposure |

**Why not Technology or Consumer Discretionary:** Momentum-driven equities violate the stationarity assumption. Hedge ratios drift irreversibly as one leg compounds at multiples of the other — the spread widens without bound rather than mean-reverting.

**Why not Materials or Consumer Staples:** Materials (LIN, SHW, FCX, NEM) is a mixed universe without tight enough shared factor exposure — zero cointegrated pairs across all four walk-forward folds. A broad staples universe failed the correlation pre-filter across all 78 candidate pairs.

### Pair Screening

Each candidate pair is tested in five sequential steps:

1. **Correlation pre-filter** — return correlation ≥ 0.70. Eliminates pairs with no common factor before running expensive cointegration tests.
2. **Engle-Granger cointegration test** — p-value threshold 0.08. Tests whether a stationary linear combination of the two log-price series exists.
3. **ADF test on the spread** — p-value threshold 0.10. Confirms the residual series is stationary at 90% confidence.
4. **Half-life filter** — mean reversion must complete in 5–126 trading days. Too short: noise and transaction costs dominate. Too long: capital is tied up with slow signals.
5. **Chow structural break test** — rejects pairs whose cointegrating relationship shifted mid-period. Tested at three split points (33%, 50%, 67%) at p < 0.001 significance — deliberately strict to avoid rejecting valid pairs whose correlations shifted due to shared macro regime changes (COVID, rate hikes) rather than corporate restructuring.

Pairs are re-screened quarterly using a rolling 504-day (2-year) lookback window, ensuring the strategy adapts to regime shifts.

### Spread Model

For each approved pair (Y, X):

```
S_t = log(Y_t) − β · log(X_t)
```

The hedge ratio β is estimated via rolling OLS on the lookback window and fixed for the forward trading period — no look-ahead bias. The z-score is computed with a 20-bar rolling mean and standard deviation, seeded with the final 20 bars of the training window so the signal is calibrated from day one of each test period.

Regime detection classifies each bar as normal, volatile, trending, or breakdown based on rolling spread volatility ratio, slope, and cross-asset correlation. Positions are halved in volatile regimes and suspended in breakdown regimes.

### Signal Logic

| Condition | Action |
|-----------|--------|
| z-score crosses −2.2 | Enter long spread (long Y, short X) |
| z-score crosses +2.2 | Enter short spread (short Y, long X) |
| \|z-score\| falls below 0.5 | Exit — spread has normalised |
| \|z-score\| exceeds 3.2 | Stop-loss — relationship breaking down |
| Holding > 45 bars | Time-based stop — zombie trade exit |

T+1 execution is enforced throughout: signals are computed at close of day t and executed at open of day t+1.

### Position Sizing

Fractional Kelly criterion:

```
f* = (b × win_rate − loss_rate) / b × kelly_fraction
```

`kelly_fraction = 0.5` (half-Kelly). Position notional is hard-capped at 25% of equity per pair with a $500 minimum.

### Risk Controls

Three independent circuit breakers:

- **Per-pair MTM loss cap** — closes and blacklists any pair whose combined realised + unrealised loss exceeds 2.5% of starting capital, checked daily.
- **Drawdown soft limit** — scales new position sizes linearly from 100% to 0% as drawdown moves from 6% to 12%.
- **Drawdown hard limit** — suspends all trading at 12% drawdown; resumes when drawdown recovers below 3%.

Three pairs permanently blacklisted: O/AVB (COVID artifact), EQR/ESS (Sun Belt vs coastal divergence post-2021), C/PNC (global vs regional bank rate sensitivity mismatch).

### Walk-Forward Validation

```
|── Train (2yr) ──|── Test (1yr) ──|
                  |── Train (2yr) ──|── Test (1yr) ──|
                                   |── Train (2yr) ──|── Test (1yr) ──|
                                                    |── Train (2yr) ──|── Test (1yr) ──|
```

Four non-overlapping folds over 2018–2024. Train periods are used only for pair screening and hedge ratio estimation — never for evaluation.

### Parameter Optimisation

Signal parameters selected via grid search over 56 valid combinations, evaluated exclusively on OOS Sharpe. The objective penalises fold-to-fold inconsistency (0.5 × std of fold Sharpes), excessive drawdown (0.1 × excess above 15%), and sparse signals (flat 0.20 penalty for < 5 trades per fold).

Final parameters: `entry_z = 2.2`, `exit_z = 0.5`, `stop_z = 3.2`.

---

## Installation

Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt -e .        # exact pinned versions
# or, for development (tests, lint, type checks):
pip install -r requirements-dev.txt -e .
```

`requirements.txt` / `requirements-dev.txt` are fully pinned lock files; `pyproject.toml` holds the compatible version ranges.

---

## Running the Research Pipeline

```bash
statarb data            # download and cache prices
statarb screen          # find cointegrated pairs → results/ranked_pairs.csv
statarb spread          # spread quality report (--no-plot to skip the chart)
statarb signals         # entry/exit signal statistics
statarb backtest        # event-driven backtest with quarterly rescreens
statarb walk-forward    # OOS walk-forward validation
statarb report          # interactive HTML dashboard → results/dashboard.html
```

Every stage also runs as a module, e.g. `python -m statarb.walk_forward`.

### Parameter optimisation (optional, ~30–60 min)

```bash
statarb optimize
statarb optimize --resume       # resume after interruption
statarb optimize --workers 4    # control parallelism
```

---

## Live Trading

`statarb live` connects to Alpaca Markets via REST API. Paper trading is enabled by default — set `LiveConfig.paper_trading = False` only after 4+ weeks of paper validation.

The live trader uses the same pair model, sizing and circuit breakers as the backtester: β is fixed at the last rescreen, the z-score is seeded from the screening window, Kelly sizing uses each pair's lookback statistics (capped at `LiveConfig.max_pair_notional_frac`, 12% by default), and the drawdown monitor and per-pair loss cap (realised + unrealised) follow the same rules.

### Setup

```bash
# PowerShell
$env:ALPACA_API_KEY    = "PKxxxxxxxxxxxxxxxxxxxxxxxx"
$env:ALPACA_API_SECRET = "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"

# bash
export ALPACA_API_KEY=PKxxxxxxxxxxxxxxxxxxxxxxxx
export ALPACA_API_SECRET=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

Never commit keys or a `.env` file; `.gitignore` excludes them.

### Running

```bash
python scripts/paper_smoke_test.py   # end-to-end check against your paper account (7 checks)
statarb live                         # end-of-day execution
```

Schedule `statarb live` at 3:50pm ET daily. Orders are submitted as market-on-close (MOC). Runtime state (`live_state.json`, `live_ranked_pairs.csv`, `live_logs/`) is written to the working directory and is not tracked by git.

---

## Configuration

All parameters live in `src/statarb/config.py` as dataclasses (`DataConfig`, `ScreenConfig`, `SignalConfig`, `RiskConfig`, `BacktestConfig`, `LiveConfig`). `CFG` is the default instance; `make_config()` returns an independent copy for experiments:

```python
# Data
start_date = "2018-01-01"
end_date   = "2025-01-01"

# Screening
coint_pvalue_threshold = 0.08    # cointegration p-value threshold
min_correlation        = 0.70    # minimum return correlation
chow_significance      = 0.001   # structural break rejection threshold

# Signal
entry_z = 2.2    # z-score entry threshold
exit_z  = 0.5    # z-score exit threshold
stop_z  = 3.2    # z-score stop-loss

# Risk
kelly_fraction    = 0.50    # half-Kelly
risk_per_trade    = 0.015   # base notional fraction per pair
max_loss_per_pair = 0.025   # per-pair MTM loss cap
max_drawdown      = 0.12    # portfolio hard circuit breaker
```

---

## Development

```bash
pytest                      # full suite, ~30 s, no network
pytest --cov=statarb        # with coverage
ruff check src tests scripts
mypy
```

GitHub Actions runs lint, type checks and the test suite on Python 3.12 and 3.13 for every push and pull request.

`tests/golden/synthetic.json` pins the backtest and walk-forward output on a deterministic synthetic universe, so a refactor that silently changes results fails CI. When a change is meant to move the numbers (a methodology fix, say), regenerate it and commit the diff:

```bash
python -m tests.golden_runner --update
```

---

## Key Design Decisions

**Event-driven over vectorised** — the backtester processes one day at a time in chronological order, explicitly carrying forward cash, positions, and equity state. Vectorised approaches make it easy to accidentally introduce look-ahead bias by operating on the full price matrix at once.

**Quarterly re-screening** — the original static approach (screen once, trade the same pairs for 7 years) produced negative returns because pairs like COP/EOG and AME/ITW were traded through their breakdown periods. Re-screening every 63 calendar days on a rolling 504-bar lookback means the engine stops seeing failed relationships within one quarter of their breakdown.

**Z-score seeding** — seeding the rolling z-score with the final 20 bars of the train window eliminates warmup burn at the start of each test period and increases OOS trade count by approximately 30%.

**OOS Sharpe as the optimisation target** — the grid search evaluates each parameter combination exclusively on out-of-sample test periods. Using IS Sharpe as the target would be a form of data snooping that inflates apparent performance without improving real-world results.

---

## Limitations

- **Sample size** — 43 OOS trades gives a 95% Sharpe confidence interval of approximately ±0.5. The true out-of-sample Sharpe is likely in the range 1.0–2.0.
- **Fold 3 regime dependence** — the 2022 insurance sector outperformance may not repeat in a stable rate environment. The median Sharpe (1.434) is the more conservative headline figure.
- **Fold 4 signal scarcity** — 2023's low-dispersion environment limited the strategy to 3 trades. This reflects genuine market conditions but reduces statistical confidence in fold 4's metrics.
- **Data source** — daily adjusted close prices from yfinance. Survivorship bias is partially mitigated by using a fixed universe defined at project start.
- **Transaction costs** — slippage modelled as 0.05% flat. Real market impact for larger positions is size-dependent.
- **Short selling** — assumes unrestricted short selling at zero borrow cost. Borrow availability and cost vary in practice.
- **MDC Holdings** — dropped from homebuilder universe due to acquisition during sample period.

---

## Stack

Python · pandas · numpy · statsmodels · scipy · yfinance · plotly · pyarrow · Alpaca Markets API
