# Family: crypto (sleeve for an SPY core)

Agent: crypto (round 3). Code: `strategies/crypto_strats.py`, run as `python3 -m strategies.crypto_strats`. Data: `harness.load_crypto()` (ETFs/stocks plus BTC, ETH, LTC, XRP, BCH, ADA, DOGE, XLM, LINK, BNB on NYSE dates; weekend moves land in Monday's bar). `crypto=True` in every `evaluate`. Costs: 10 bps/side (harness), 10%/yr short borrow (harness). Mode "cc". No data downloaded. The 2024+ crypto holdout was not touched.

Sleeve design: gross crypto capped at 25% of equity in every test (crypto vol ~70%, so 25% is roughly a 17% vol sleeve). Cash earns T-bill. Sharpe is roughly scale-invariant, so the cap mainly sets CAGR and maxDD.

Economic hypothesis (base): crypto prices show time-series momentum (herding, retail flows, slow adoption), and cross-sectional winners among large coins keep winning over 1-12 months (Liu & Tsyvinski 2021 report momentum in crypto; literature points are from memory, no web lookup done).

## Tests (5 of 6 evaluate calls used; 26 grid trials total)

Early folds: BTC starts 2014-09, LTC 2014-09, the other 8 coins 2017-11. Test years 2010-2013 are flat cash in every test. The cross-sectional books also need at least 5 eligible coins, so they stay flat until about 2017-11. Harness `folds_positive` counts a flat-cash year as positive (cash earns rf), so the trustworthy count is the traded years, 2014-2023 (10 folds).

| # | name | signal / sizing | grid | OOS Sharpe (14 folds) | CAGR | maxDD | corr_spy | alpha ann | folds + (harness, of 14) | traded folds + (of 10, 2014-2023) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | crypto_ts_btceth | BTC and ETH each CAP/2 when in trend (sign of N-day return, or price above N-day MA), else cash; weekly refresh | 8 (lookback 21/63/126/252 x mom/sma) | 0.93 | 9.5% | -15.7% | 0.15 | +7.5% | 11 | 7 |
| 2 | crypto_xs_long | top-k of 10 coins by N-day return, equal weight, long only, monthly | 8 (lookback 28/91/182/364 x k 2/4) | 0.41 | 6.3% | -46.4% | 0.21 | +4.0% | 12 | 8 |
| 3 | crypto_xs_longshort | long top-k, short bottom-k, each leg CAP, borrow charged | 6 (lookback 28/91/182 x k 2/3) | -0.10 | -1.1% | -37.0% | 0.02 | -1.4% | 11 | 7 |
| 4 | crypto_xs_mix_gate | top-3 long, ew or inverse-vol sizing, optional gate: cash if BTC < 200d MA | 8 (lookback 91/182 x sizing x gate) | 0.41 | 5.4% | -29.5% | 0.16 | +3.6% | 12 | 8 |
| 5 | crypto_mix_ts_xs | 50/50 blend of test 1 and test 2 (top-2 book), each leg capped | 4 (ts lookback 63/126 x xs lookback 91/182) | 0.80 | 9.4% | -20.7% | 0.21 | +7.0% | 12 | 8 |

Traded-period metrics (2014-09-17 onward, from the saved OOS series; not a new backtest): test 1 Sharpe 1.15, CAGR 14.6%, maxDD -15.7%, corr_spy 0.18. Test 5 Sharpe 0.98, CAGR 14.5%, maxDD -20.7%. Test 2 Sharpe 0.50. Test 3 Sharpe -0.12. Test 4 Sharpe 0.50.

Notes on each test:
1. Hypothesis: BTC and ETH trend persists. Walk-forward picked 21-day sma (and other short lookbacks) in recent years. Result is the best of the family: OOS Sharpe 0.93 vs SPY 0.74, corr to SPY 0.15. Traded-year folds: 7 of 10 positive. Negative years: 2014 (partial year, -1.2%), 2018 (-8.1%), 2022 (-10.6%). Verdict: the best candidate, but a 9-year, two-coin sample. Kurtosis is 21, so the Sharpe depends on a few trend years (2017, 2020, 2021).
2. Hypothesis: cross-sectional winners keep winning. Long-only top-k has the highest vol and a -46% maxDD (2018). The walk-forward chose the 182-day lookback, top-2. Verdict: weak. Sharpe is below SPY and the drawdown is too large for a sleeve.
3. Hypothesis: adding a short leg on the bottom-k coins earns the spread. It does not: the net long-short result is negative (Sharpe -0.10, skew -1.4, maxDD -37%) after the 10%/yr borrow and 10 bps/side. Verdict: none. Dead end at these costs.
4. Hypothesis: inverse-vol sizing plus a BTC trend gate removes the 2018 and 2022 losses. The gate lowered maxDD from -46% to -30% and tail risk, but CAGR and Sharpe are the same as test 2. Verdict: weak. The gate is useful for risk, not for edge.
5. Hypothesis (mix): the time-series sign signal and the cross-sectional rank signal are only partly correlated, so a 50/50 blend should lift Sharpe. It did: 0.80 (full) vs 0.93 for test 1 alone, with maxDD -21%. The blend did not beat test 1 on Sharpe, so the cross-sectional leg adds risk without adding edge. Verdict: weak versus test 1, not a better candidate.

## Caveats (read before using any number above)
- Survivorship bias, severe for crypto: the 10 coins are the 2026 top-10 by market cap. Coins that died or fell out of the top 10 are absent. Test 2-5 (cross-sectional) are the most affected. Test 1 uses only BTC and ETH, which are the least affected.
- Short history: the traded years are 2014-2023, about 9 bull and bear cycles. The 2024+ crypto holdout is untouched and is the only real OOS check.
- Data is Yahoo daily on NYSE dates, not exchange data. Weekend moves are in Monday's bar. Costs (10 bps/side, 10%/yr borrow) are harness assumptions, not measured.
- Harness folds_positive is inflated for crypto (flat-cash years count as positive). Use the traded-fold counts.
- Grid selection: the walk-forward picked different lookbacks year to year. Sharpe 0.93 is an OOS number from 8 trials, but the family as a whole used 26 trials, so the deflated Sharpe is lower than 0.93.

## Verdict
Weak-to-moderate edge, not proven. Best candidate: `crypto_ts_btceth` (agent crypto), OOS Sharpe 0.93, CAGR 9.5% at a 25% gross cap (vol about 9%), maxDD -15.7%, corr_spy 0.15, alpha +7.5%/yr, 7 of 10 traded folds positive. It meets the brief's bar on paper (Sharpe above 0.74, |corr| below 0.4) and the blend `crypto_mix_ts_xs` is a second-best. It is a sleeve candidate only: a 9-year, two-coin sample with fat tails. The lead should run it once on the untouched 2024+ crypto holdout before any allocation. Its OOS return series is at `oos/crypto__crypto_ts_btceth.parquet`. Evaluate calls used: 5 of 6 (no further tests planned).
