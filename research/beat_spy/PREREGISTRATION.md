# Beat-the-S&P study: pre-registration (2026-12-02)

Written before the stress runs below were executed. The only thing run beforehand was a replication check:
my standalone backtest reproduces `holdout_crypto_results.json` for 2016-2023 to three decimals (SPY, frozen
sleeve, 75% and 100% core), so the code under test is the same rule the harness evaluated.

## Question
Does the frozen BTC/ETH 21-day-SMA trend sleeve, put on top of an SPY core, give a book that is more
profitable than SPY **after realistic costs**, and how confident can we honestly be?

No new signal is searched. Every rule is frozen from `research/holdout_crypto.py`:
BTC and ETH each CAP/2 of equity when close > 21-sample SMA (NYSE-date samples), refreshed every 5th NYSE date.

## What is already spent (stated so nobody over-reads the numbers)
- Daily ETF/stock holdout 2024+ and crypto holdout 2024+ were consumed on 2026-11-30. The 2024+ window below is
  therefore **reported, not a fresh test**. The sleeve family had 26 grid trials (crypto round) + 8 (lead round 3),
  ~420 project trials in total.
- The only genuinely fresh evidence is forward data from 2026-11-30 (paper account), which is days old.

## Variants (5, fixed, no tuning)
| id | core SPY | sleeve cap | financing | note |
|----|----------|-----------|-----------|------|
| S0 | 100% | 0 | none | benchmark |
| L75 | 75% | 25% | cash earns T-bill | the live paper book |
| L100 | 100% | 25% | margin: T-bill + 1% (harness) | SPY plus overlay |
| L100h | 100% | 12.5% | margin: T-bill + 1% | half-size overlay |
| L100r | 100% | 25% | **realistic**: crypto 25 bp/side (Alpaca taker), margin T-bill + 3%, sleeve signal lagged 1 NYSE day | the headline candidate |

## Checks (all on net daily returns, 2016-2023, 2024-2026-12-01, and full 2016-2026-12-01)
1. CAGR, vol, Sharpe, max drawdown, Calmar, beta, alpha vs SPY.
2. Refresh-phase robustness: the 5 possible weekly phases (live script uses a different phase than the harness).
3. Execution lag 0/1/2 days; crypto cost 10/25/50 bp per side; margin spread 1/3/5%.
4. Calendar-year table, and result with the single best year removed.
5. Break-even decay: constant annual drag on the sleeve at which L100r stops beating SPY on CAGR.
6. Stationary block bootstrap (mean block 21 days, 5000 draws) of joint daily returns: probability that L100r beats SPY
   over 1-, 3- and 5-year windows, on CAGR and on Sharpe. Also with the sleeve's mean return halved.
7. Deflated Sharpe of the sleeve with N = 34 (family) and N = 420 (project) trials.

## Decision rule (fixed now)
"Beats the S&P" is declared for L100r only if ALL hold on the full 2016-2026 sample **and** on 2024+:
(a) CAGR above SPY, (b) Sharpe above SPY, (c) max drawdown no more than 5 points worse than SPY,
(d) CAGR still above SPY with the best calendar year removed, (e) bootstrap P(beat SPY over 3 years) >= 70%,
(f) the worst of the 5 refresh phases still passes (a) and (b).
If any fails, the claim is downgraded and the failing item is reported. Failing (e) alone means "likely but not proven".

## Not claimed regardless of outcome
This tests an allocation, not a new edge. Crypto history is about one boom-bust cycle pair; the sleeve's Sharpe has
fat tails (kurtosis ~21 in the search sample); live expectations should be below any backtest number.
