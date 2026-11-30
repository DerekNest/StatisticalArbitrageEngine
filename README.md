# Statistical Arbitrage Engine

S&P 500 pairs trading system built in Python. Event-driven backtester with quarterly re-screening and nested walk-forward out-of-sample validation (which currently shows no edge, see Results).

---

## Results

**Honest out-of-sample walk-forward (nested tuning, no look-ahead), run 2026-11-30 on Yahoo Finance daily prices 2018-01-01 to 2025-01-01:**

| Fold | Test year | Thresholds (entry / exit / stop z) | Pairs | Trades | Return | Sharpe | Max DD |
|------|-----------|------------------------------------|-------|--------|--------|--------|--------|
| 1 | 2020 | 2.4 / 0.7 / 3.2 | 17 | 11 | +2.51% | 0.48 | -5.43% |
| 2 | 2021 | 2.0 / 0.0 / 2.8 | 34 | 65 | +3.03% | 0.40 | -8.60% |
| 3 | 2022 | 2.0 / 0.0 / 3.2 | 49 | 41 | -2.36% | -0.34 | -9.91% |
| 4 | 2023 | 2.4 / 0.3 / 3.2 | 23 | 14 | -6.52% | -1.54 | -8.03% |

| Aggregate | Value |
|-----------|-------|
| Profitable folds | 2 of 4 |
| Mean / median fold Sharpe | -0.25 / 0.03 |
| Stitched OOS Sharpe (2020–2023) | -0.15 |
| Stitched OOS total return | -3.6% |
| Stitched OOS max drawdown | -15.1% |
| OOS trades | 131 |

**Verdict: no demonstrated edge.** The strategy made a little money in 2020–2021 and lost it in 2022–2023; over four out-of-sample years it is slightly negative.
Costs modelled are 5 bp slippage and zero commission (`config.py`), with no borrow cost for shorts, so these numbers are if anything optimistic.
The universe is also a hand-picked list of today's S&P 500 names, which adds some survivorship bias in the strategy's favour.

The previously published figures (mean OOS Sharpe 1.499, 4/4 profitable folds, 43 trades) were **not** out-of-sample:
the old walk-forward sized positions and gated pairs using statistics from the *test-window* trades, the entry/exit/stop
thresholds were picked by grid search on the same test folds, the pair blacklist was written with hindsight, and the
hedge leg was sized as a share ratio instead of a dollar ratio. All four are fixed (see *Walk-Forward Validation* below).
Reproduce with `python walk_forward.py`; per-fold output is written to `results/wf_fold_summary.csv`.

---

## Architecture

```
pair_screener.py     — Cointegration screening with structural break detection
spread_model.py      — Rolling hedge ratio, z-score, OU process fitting, regime detection
signal_generator.py  — Entry/exit signal generation from z-score crossings
backtester.py        — Event-driven simulation with quarterly re-screening
risk_manager.py      — Kelly sizing, drawdown monitor, MTM circuit breakers
walk_forward.py      — Rolling train/test validation across non-overlapping folds
param_optimizer.py   — Grid search over signal parameters, evaluated on OOS Sharpe
dashboard.py         — Interactive Plotly HTML dashboard
config.py            — Central parameter store
data_pipeline.py     — yfinance download, caching, validation
live_trader.py       — End-of-day live execution via Alpaca Markets
```

---

## Methodology

### Universe

118 S&P 500 stocks screened sector-by-sector across ten sectors. Cross-sector pairs are excluded — same-sector stocks share macro exposures that drive genuine cointegration.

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
| Telecom | Regulated duopoly (T/VZ) with near-identical capex cycle and revenue mix |
| Consumer Staples | Tight sub-sector pairs (KO/PEP, PG/CL) anchored to commodity input costs |

**Why not Technology or Consumer Discretionary:** Momentum-driven equities violate the stationarity assumption. Hedge ratios drift irreversibly as one leg compounds at multiples of the other — the spread widens without bound rather than mean-reverting.

**Why not Materials or broad Consumer Staples:** Materials (LIN, SHW, FCX, NEM) is a mixed universe without tight enough shared factor exposure — zero cointegrated pairs across all four walk-forward folds. A broad staples universe failed the correlation pre-filter across all 78 candidate pairs. The staples universe here is restricted to tight sub-sectors (beverages, HPC/food) where shared factor exposure is genuine.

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

The hedge ratio β is the cointegrating OLS coefficient of log Y on log X over the training window (the same β the screener tests), held fixed for the forward trading period. Because β is fitted on log prices it relates *returns*, so each $1 of Y is hedged with $β of X: `shares_x = β · notional_y / price_x`. The z-score is computed with a 20-bar rolling mean and standard deviation, seeded with the final 20 bars of the training window so the signal is calibrated from day one of each test period.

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

Three pairs are blacklisted in live trading and the in-sample backtest (ignored by walk-forward, since the list was written with hindsight): O/AVB (COVID artifact), EQR/ESS (Sun Belt vs coastal divergence post-2021), C/PNC (global vs regional bank rate sensitivity mismatch).

### Walk-Forward Validation

```
|── Train (2yr) ──|── Test (1yr) ──|
                  |── Train (2yr) ──|── Test (1yr) ──|
                                   |── Train (2yr) ──|── Test (1yr) ──|
                                                    |── Train (2yr) ──|── Test (1yr) ──|
```

Four non-overlapping folds over 2018–2024. Everything the test year uses is fitted on its train window alone: pair selection, β, entry/exit/stop thresholds, Kelly sizing statistics, the ADF/half-life quality gate and the minimum holding period. Thresholds are tuned by **nested** walk-forward: inside each train window, pairs are fitted on the first two-thirds and each threshold combination is scored on the last third; the winner is then applied to the test year. The hindsight pair blacklist is ignored unless `--keep-blacklist` is passed. `tests/test_no_lookahead.py` checks that replacing every test-window price leaves the fitted fold model unchanged.

### Parameter Optimisation

Thresholds are chosen inside each training window by `walk_forward.py` (see above). `param_optimizer.py` still exists as a sensitivity study, but it scores combinations on the test folds, so its winner is in-sample and must not be reported as OOS.

---

## Live Trading

`live_trader.py` connects to Alpaca Markets via REST API. Paper trading enabled by default — set `PAPER_TRADING = False` only after 4+ weeks of paper validation.

### Setup

```bash
pip install requests pandas numpy yfinance

# PowerShell
$env:ALPACA_API_KEY    = "PKxxxxxxxxxxxxxxxxxxxxxxxx"
$env:ALPACA_API_SECRET = "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```

### Running

```bash
python test_live_trader.py   # end-to-end test (7 checks, all paper)
python live_trader.py        # end-of-day execution
```

Schedule `live_trader.py` at 3:50pm ET daily. Orders are submitted as market-on-close (MOC).

---

## Running the Research Pipeline

### Prerequisites

```bash
pip install pandas numpy statsmodels scipy yfinance plotly pyarrow
```

### Pipeline

```bash
python data_pipeline.py    # download and cache prices
python pair_screener.py    # find cointegrated pairs
python spread_model.py     # build spreads and z-scores
python signal_generator.py # generate entry/exit signals
python backtester.py       # event-driven IS backtest
python walk_forward.py     # nested OOS walk-forward validation
python -m pytest tests     # look-ahead regression tests
python dashboard.py        # interactive HTML dashboard
```

### Parameter optimisation (optional, ~30–60 min)

```bash
python param_optimizer.py
python param_optimizer.py --resume     # resume after interruption
python param_optimizer.py --workers 4  # control parallelism
```

---

## Configuration

All parameters in `config.py`:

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

## Key Design Decisions

**Event-driven over vectorised** — the backtester processes one day at a time in chronological order, explicitly carrying forward cash, positions, and equity state. Vectorised approaches make it easy to accidentally introduce look-ahead bias by operating on the full price matrix at once.

**Quarterly re-screening** — the original static approach (screen once, trade the same pairs for 7 years) produced negative returns because pairs like COP/EOG and AME/ITW were traded through their breakdown periods. Re-screening every 63 calendar days on a rolling 504-bar lookback means the engine stops seeing failed relationships within one quarter of their breakdown.

**Z-score seeding** — seeding the rolling z-score with the final 20 bars of the train window eliminates warmup burn at the start of each test period and increases OOS trade count by approximately 30%.

**Nested tuning instead of OOS-Sharpe optimisation** — picking parameters by their Sharpe on the test folds turns the test folds into training data. Tuning is done inside each training window instead, so the test year is touched exactly once.

---

## Limitations

- **Sample size** — four one-year folds with a few dozen trades cannot pin down a Sharpe ratio; a ±0.5 band or wider is typical at this size.
- **Universe hindsight** — the sector list was refined after seeing results (e.g. Materials dropped for producing no pairs), and tickers are today's S&P 500 members. Both make the backtest look better than a strategy designed in 2018 would have.
- **Fold 4 signal scarcity** — 2023's low-dispersion environment limited the strategy to 3 trades. This reflects genuine market conditions but reduces statistical confidence in fold 4's metrics.
- **Data source** — daily adjusted close prices from yfinance. Survivorship bias is partially mitigated by using a fixed universe defined at project start.
- **Transaction costs** — slippage modelled as 0.05% flat. Real market impact for larger positions is size-dependent.
- **Short selling** — assumes unrestricted short selling at zero borrow cost. Borrow availability and cost vary in practice.
- **MDC Holdings** — dropped from homebuilder universe due to acquisition during sample period.

---

## Stack

Python · pandas · numpy · statsmodels · scipy · yfinance · plotly · pyarrow · Alpaca Markets API
