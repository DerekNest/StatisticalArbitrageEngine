# Beat-the-S&P study: results (2026-12-02)

Pre-registered in [PREREGISTRATION.md](PREREGISTRATION.md) before the stress runs. Code: `sleeve.py`, `study.py`;
raw numbers: `results.json`. The backtest reproduces `holdout_crypto_results.json` for 2016-2023 to three decimals.
All numbers are net daily returns. Data: Yahoo (SPY adjusted close, BTC-USD, ETH-USD, ^IRX), data through 2026-12-01.

## Bottom line
- **Yes on the pre-registered rule, no on proof.** SPY at 100% plus the frozen BTC/ETH trend sleeve (<=25% gross, margin
  funded) beats SPY on CAGR and Sharpe over 2016-2026 and over 2024+ even with 25 bp crypto fees, T-bill+3% margin and a
  one-day signal lag. Every item of the decision rule passed.
- **The edge is the sleeve, not a new strategy.** Nothing else in about 420 trials beat SPY. The overlay adds about
  12% a year (naive t = 3.6) on a crypto-trend history of roughly one boom/bust pair.
- **Recent evidence is negative.** Over the last 12 months the realistic overlay returned 3.2% against SPY 9.3%; 2026
  is the first year the sleeve lost to SPY since 2022. One year is noise, but it is the first year since 2022 that the overlay trailed SPY.
- **If the sleeve has no edge going forward, the overlay does not beat SPY**: with the sleeve's mean removed, the chance of
  beating SPY over 3 years is 44%.

### Full 2016 to 2026-12-01
| Book | CAGR | Sharpe | Max DD | Beta | Alpha/yr |
|---|---|---|---|---|---|
| SPY buy and hold |  14.4% | 0.71 |  -33.7% | 1.00 |   0.0% |
| 75% SPY + sleeve (live book) |  28.0% | 1.30 |  -29.0% | 0.84 |  13.5% |
| 100% SPY + sleeve, harness costs |  31.0% | 1.22 |  -36.3% | 1.09 |  13.4% |
| 100% SPY + half-size sleeve |  22.6% | 1.03 |  -34.9% | 1.04 |   6.7% |
| **100% SPY + sleeve, realistic frictions** |  28.0% | 1.12 |  -36.8% | 1.08 |  11.1% |

### 2016-2023 (search window)
| Book | CAGR | Sharpe | Max DD | Beta | Alpha/yr |
|---|---|---|---|---|---|
| SPY buy and hold |  13.2% | 0.68 |  -33.7% | 1.00 |   0.0% |
| 75% SPY + sleeve (live book) |  29.7% | 1.36 |  -29.0% | 0.83 |  16.0% |
| 100% SPY + sleeve, harness costs |  32.6% | 1.27 |  -36.3% | 1.08 |  15.9% |
| 100% SPY + half-size sleeve |  22.7% | 1.04 |  -34.9% | 1.04 |   8.0% |
| **100% SPY + sleeve, realistic frictions** |  29.8% | 1.18 |  -36.8% | 1.07 |  13.8% |

### 2024 to 2026-12-01 (holdout, already spent)
| Book | CAGR | Sharpe | Max DD | Beta | Alpha/yr |
|---|---|---|---|---|---|
| SPY buy and hold |  17.7% | 0.83 |  -18.8% | 1.00 |  -0.0% |
| 75% SPY + sleeve (live book) |  23.4% | 1.12 |  -16.0% | 0.86 |   6.6% |
| 100% SPY + sleeve, harness costs |  26.7% | 1.08 |  -20.3% | 1.11 |   6.5% |
| 100% SPY + half-size sleeve |  22.2% | 0.99 |  -19.0% | 1.06 |   3.2% |
| **100% SPY + sleeve, realistic frictions** |  23.2% | 0.94 |  -20.8% | 1.12 |   3.6% |

### Last 12 months (2025-12-01 to 2026-12-01)
| Book | CAGR | Sharpe | Max DD | Beta | Alpha/yr |
|---|---|---|---|---|---|
| SPY buy and hold |   9.3% | 0.42 |  -11.5% | 1.00 |   0.0% |
| 75% SPY + sleeve (live book) |   7.4% | 0.31 |  -10.1% | 0.87 |  -1.0% |
| 100% SPY + sleeve, harness costs |   8.4% | 0.33 |  -12.9% | 1.12 |  -1.1% |
| 100% SPY + half-size sleeve |   8.9% | 0.38 |  -12.2% | 1.06 |  -0.6% |
| **100% SPY + sleeve, realistic frictions** |   3.2% | 0.05 |  -13.1% | 1.11 |  -6.1% |

## Robustness
**Refresh phase** (which weekday the 5-day refresh lands on). 2024+ CAGR by phase:

| Phase | SPY | L75 | L100r |
|---|---|---|---|
| 0 | 17.7% | 23.4% | 23.2% |
| 1 | 17.7% | 19.8% | 24.2% |
| 2 | 17.7% | 20.0% | 21.2% |
| 3 | 17.7% | 16.2% | 20.5% |
| 4 | 17.7% | 20.2% | 23.4% |

The live 75% book falls below SPY for phase 3; the 100% overlay beats SPY in all five phases.

**Execution and costs (L100, full sample CAGR):** lag 0/1/2 days 31.0% / 28.8% / 28.6%;
crypto fee 10/25/50 bp 31.0% / 30.5% / 29.7%;
margin spread 1/3/5% 31.0% / 30.7% / 30.4%. Costs are not what decides this.

**Calendar years:**

| Year | SPY | L75 | L100r |
|---|---|---|---|
| 2016 | 12.0% | 18.6% | 22.2% |
| 2017 | 21.8% | 63.9% | 66.2% |
| 2018 | -4.6% | -6.5% | -6.5% |
| 2019 | 31.2% | 42.0% | 45.7% |
| 2020 | 18.3% | 80.8% | 77.7% |
| 2021 | 28.7% | 67.3% | 65.9% |
| 2022 | -18.2% | -24.4% | -28.5% |
| 2023 | 26.4% | 35.6% | 38.0% |
| 2024 | 24.9% | 39.1% | 38.2% |
| 2025 | 17.9% | 22.9% | 26.9% |
| 2026 | 10.2% | 8.8% | 5.1% |

Single best year removed (2020): overlay 23.8% vs SPY 14.0%. Two best removed (2020, 2017): 19.8% vs 13.1%.
In the two SPY down years (2018, 2022) the overlay lost more than SPY (2022: -28.5% vs -18.2%): the sleeve itself lost money in both
(about -8% in 2018 and -11% in 2022 at 25% gross, per research/notes/crypto.md) on top of the full SPY beta.

**Break-even drag** (constant annual cost the sleeve could bear before the overlay's CAGR equals SPY's): full sample 11.3%/yr, 2024+ 4.6%/yr, last 12 months 0 (already behind).

## Statistical confidence (window = 1 / 3 / 5 years; each cell is P(beats SPY on CAGR) / P(beats SPY on Sharpe))
Stationary block bootstrap, mean block 21 days, 5000 paths, joint SPY and book returns, full 2016-2026 sample:

| Scenario | 1y | 3y | 5y |
|---|---|---|---|
| History repeats (L100r) | 81% / 72% | 94% / 89% | 98% / 95% |
| Sleeve edge halved | 63% / 51% | 76% / 61% | 82% / 66% |
| Sleeve edge zero | 44% / 32% | 44% / 28% | 41% / 24% |

These resample the same decade, so they measure luck within a regime, not the chance the regime changes.

**Deflated Sharpe of the sleeve alone** (Sharpe 1.30, kurtosis 13). Two readings, both reported:
- Against the 8 grid members of its own family (Sharpe spread 0.87 to 1.30): DSR 0.999 at N = 34. The rule is not a lone lucky parameter.
- Against the dispersion of Sharpes across the whole project ledger (about 420 trials): DSR 0.00001. If you treat the sleeve as the best of
  everything tried, it does not clear selection. It was chosen on an economic prior (crypto trend), but this is why 2024+ not counting as fresh matters.

## Verdict
The only structure here that is more profitable than the S&P is **SPY plus a margin-funded crypto trend overlay**, and it
is better than the live 75% book because that book is deliberately under-invested in SPY whenever the sleeve is off.
It is a bet that BTC/ETH trend-following keeps paying. The backtest supports that bet; the last 12 months and the
project-wide deflation do not. Forward paper results (`research/paper/live_scorecard.py`, baseline close 2026-12-01) are the
only fresh test, and they need months, not days.
