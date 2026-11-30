# Defensive family (agent = defensive)

Code: `strategies/defensive.py`. Mode `cc` throughout. Only ETFs used (no single stocks, so no survivorship concern). All weights causal; monthly rebalances are triggered on the first trading day of the month and use data through t-1. All tests passed the harness look-ahead check.

Evaluate calls used: 6 of 8 (call 5 failed inside evaluate on a pandas alignment bug, before logging; counted; fixed and rerun as call 6). Grids: 3, 6, 3, 3, 4 combos.

## Tests

| # | name | hypothesis | grid | OOS Sharpe | CAGR | maxDD | corr_spy | beta | alpha/yr | folds+ |
|---|------|-----------|------|-----------|------|-------|----------|------|----------|--------|
| 1 | defensive_risk_parity | Inverse-vol risk parity over SPY/TLT/GLD/DBC earns a diversified premium with low equity beta; vol target 10% | lookback 63/126/252 | 0.52 | 6.0% | -28.4% | 0.46 | 0.28 | 1.9% | 9/14 |
| 2 | defensive_lowvol_sectors | Low-vol anomaly: long the k lowest-vol sectors, monthly, vol target 10% | lookback 126/252 x k 2/3/4 | 0.82 | 9.6% | -17.7% | 0.77 | 0.48 | 2.6% | 13/14 |
| 3 | defensive_credit_rotation | HYG/IEF relative momentum leads equity risk appetite: SPY when up, IEF when down; vol target 12% | lookback 63/126/252 | 0.37 | 5.0% | -28.9% | 0.41 | 0.32 | 0.8% | 11/14 |
| 4 | defensive_tsmom | Cross-asset time-series momentum over SPY/EFA/TLT/IEF/GLD/DBC, inverse-vol among positive-momentum assets; vol target 10% | lookback 63/126/252 | 0.37 | 4.5% | -24.3% | 0.37 | 0.23 | 1.1% | 10/14 |
| 5/6 | defensive_lowvol_ls_sectors | Betting against vol: long lowest-vol sectors, short highest-vol sectors, removes beta | lookback 126/252 x k 2/3 | -0.07 | -0.4% | -29.9% | -0.44 | -0.27 | 2.7% | 7/14 |

Benchmark for reference: SPY buy and hold OOS Sharpe 0.74, CAGR 13.0%, maxDD -33.7%.

Chosen parameters (walk-forward) varied across folds within each grid; the grid members' full-period Sharpes were close (e.g. lowvol 0.68 to 0.88, risk parity 0.505 to 0.519), so the choice among them is not informative.

## Per-test notes

1. **Risk parity.** Diversified and the least SPY-correlated of the set, but the OOS Sharpe is only 0.52. Losses cluster in 2013 (rates shock hitting TLT and GLD), 2015 and 2018. Levering to 10% vol does not fix a low-return base.
2. **Low-vol sectors.** The best Sharpe of the batch, and the most consistent (13 of 14 folds positive). But it is essentially a low-beta equity tilt: corr 0.77 and beta 0.48 to SPY, far outside the brief's |corr| < 0.4 interest bar. The 2.6% alpha is measured against SPY and is not enough to call this a diversifier. Its maxDD of -18% is the real benefit, and that is largely the lower equity exposure.
3. **Credit rotation.** The hypothesis (credit leads equity) has weak support in this form. Sharpe 0.37, and 2022 is a large loss (-26%) because HYG and IEF both fell in the rate shock and the signal did not switch away from SPY in time. Not promising.
4. **Defensive TSMOM.** Weak, Sharpe 0.37, no cross-asset crisis-hedging premium visible at this granularity and over this sample.
5/6. **Betting against vol (sector L/S).** Failed. The sector volatility ranking is largely a beta ranking, so the long and short legs cancel the anomaly and leave a negative-beta bet on the market, which lost money. The low-vol anomaly does not survive in a within-sector-ETF long/short form on this data.

## Verdict

**Weak / none for the defensive family.** No candidate has OOS Sharpe > 0.8 with |corr_spy| < 0.4.

- Closest on the correlation criterion: defensive_risk_parity (corr 0.46, Sharpe 0.52).
- Highest Sharpe: defensive_lowvol_sectors (Sharpe 0.82, CAGR 9.6%, maxDD -17.7%), but it is a beta tilt (corr 0.77), so it does not meet the diversification criterion.

**Best candidate name: `defensive_lowvol_sectors`** (highest Sharpe, but it is equity beta, not an independent edge). If the lead wants a diversifier, `defensive_risk_parity` is the better fit, though its Sharpe is weak.

OOS return series are saved in `oos/defensive__<name>.parquet`. Ledger entries are tagged `agent: defensive`.

## Operational notes for the lead

- Running `python3 strategies/defensive.py` by path fails because a `strategies/calendar.py` file (not mine) shadows the stdlib `calendar` module on sys.path. Use `python3 -m strategies.defensive <key>` as the brief says. I did not touch that file.
