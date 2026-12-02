# imr notes: intraday mean reversion / liquidity provision

Family: intraday_imr. Universe traded: SPY, QQQ, IWM, DIA only (HYG not used). Each symbol is traded
independently at weight +/-1, flat at 15:45 ET, no entries before 10:00 or after 15:25. Costs and walk-forward
come from `evaluate` (1 bp/side on index ETFs). All signals are causal (session cumsum VWAP, trailing rolling vol,
trailing median of vol). evaluate calls used: 4 of 6. Trials logged to ledger: 32 (4 grids of 8).

Code: `/home/user/StatisticalArbitrageEngine/research/intraday/strat_imr.py`
(run `python3 -m strat_imr vwap | gate | hivol | hivol_nb`).

## Signal
- Cumulative session VWAP from typical price x volume, reset each day (`groupby(date).cumsum`).
- `dev` = log(close / cumulative VWAP). `z` = dev / (sigma_5m x sqrt(bars elapsed + 1)),
  sigma_5m = trailing 390-bar std of within-session 5m log returns. z is the displacement in
  units of the diffusive volatility expected at this point in the session.
- Enter short if z >= thr, long if z <= -thr. Exit when dev crosses back through zero (VWAP reversion),
  after H bars (time stop), or at 15:45. Max 2 entries per symbol per day.
- Regime variable: `sig_rel` = trailing sigma_5m / its trailing 20-session median (1.0 = typical recent vol).

## Tests

### T1. vwap_fade_time_stop (evaluate call 1)
- Hypothesis: a large vol-scaled displacement from session VWAP is flow-driven and reverts as liquidity providers
  absorb it; a time stop limits information-driven moves.
- Grid: thr {1.5, 2.0, 2.5, 3.0} x H {6, 12} bars, M = 2.
- OOS (walk-forward 2018-2023): Sharpe 0.277, CAGR 4.4%, maxDD -20.5%, corr_spy -0.015,
  folds positive 5/6 (2023 = -7.0%). Skew -2.6, kurtosis 59 (tail-heavy losses).
- Trades per day (signal count, all 4 ETFs, H = 12, M = 2): thr 1.5 about 1.3/day, thr 2.0 about 0.4/day, thr 3.0 about 0.04/day.
- Verdict: fails the 0.8 bar. Negative skew is the problem. Kept as the baseline for the regime tests.

### T2. vwap_fade_calm_gate (evaluate call 2)
- Hypothesis (my first, a priori): reversion works only in calm regimes (sig_rel <= 1.0), where displacement is
  transient flow pressure. Entries blocked when vol is elevated.
- Grid: gate {inf, 1.0} x thr {1.5, 2.0, 2.5, 3.0}, H = 12, M = 2.
- Result: walk-forward chose the ungated version every year, so OOS is identical to T1's chosen config
  (Sharpe 0.277). Fixed-parameter Sharpes (2018-2023) with the calm gate: -0.50, -0.09, 0.25, 0.01 across thr.
- Verdict: REJECTED. The calm-regime hypothesis is wrong in this sample. The reverse direction is what the data showed,
  so I tested it next. Note this is a post-hoc reversal, not a confirmation.

### T3. vwap_fade_stress_floor (evaluate call 3)
- Hypothesis (reversed after T2): displacement in stressed regimes (sig_rel >= 1.0-1.2) reflects large liquidity-demand
  shocks; providers are paid to absorb them and the overshoot reverts within the hour. In calm regimes the
  displacement is small noise, so entries are blocked there.
- Grid: vol_lo {1.0, 1.2} x thr {1.5, 2.0, 2.5, 3.0}, H = 12, M = 2.
- OOS (walk-forward 2018-2023): Sharpe 1.391, CAGR 15.5%, maxDD -8.9%, corr_spy -0.036, beta -0.016,
  alpha 13.1%/yr, folds positive 6/6. Yearly: 2018 7.1%, 2019 3.5%, 2020 73.9%, 2021 12.1%, 2022 9.3%, 2023 0.4%.
  Skew +5.5, kurtosis 69.
- Fixed-parameter Sharpes (2018-2023, in-sample): 0.71 to 1.54 across all 8 combos.
- Trades per day (signal count, all 4 ETFs, thr 1.5, H = 12): vol_lo 1.0 about 0.51/day (median 0),
  vol_lo 1.2 about 0.28/day. 77% and 87% of days have no entry. Turnover is not the binding constraint.
- Concentration check (on the saved OOS series): 2020 contributes most of the return. Excluding Feb-May 2020,
  the approximate daily Sharpe (raw daily returns, rf not netted) is about 1.05 against about 1.6 for the full raw
  series. The result does not depend only on March 2020. Weakest years: 2023 (Sharpe about 0.1) and 2019 (about 0.7).
- Verdict: PROMISING, passes the 0.8 bar. Main risks, listed below.

### T4. vwap_fade_stress_floor_nb (evaluate call 4, neighbourhood of T3)
- Grid: vol_lo {1.0, 1.2} x thr {1.5, 2.0} x H {6, 24}, M = 2.
- OOS: Sharpe 1.119, CAGR 11.6%, maxDD -8.5%, corr_spy -0.038, folds positive 6/6.
  Yearly: 2018 5.4%, 2019 1.0%, 2020 43.7%, 2021 7.1%, 2022 16.9%, 2023 0.6%. Skew +4.4.
- Fixed-parameter Sharpes (2018-2023): 0.39 to 1.52, seven of eight above 0.75. The plateau supports T3.
- Verdict: CONFIRMS T3 as a region, not a single spike.

## Best candidate
`vwap_fade_stress_floor` (T3, thr chosen per year, H 12, M 2, vol_lo 1.0 or 1.2). OOS Sharpe 1.39, CAGR 15.5%,
maxDD -8.9%, corr_spy -0.04, 6/6 folds positive, about 0.3-0.5 entries per day across the four ETFs. Neighbourhood
variant (T4) gives Sharpe 1.12.

## Honest caveats
1. Holdout not available: the walk-forward is over 2018-2023, which is the search data. Parameter choice is walk-forward,
   but my research direction (T2 reversal) was chosen after seeing the T1/T2 results. Treat as a search result until
   tested on 2024+ data.
2. Regime-sensitive tail: positive skew (+4 to +5) comes from fading stress that reverted quickly. The sample
   contains one sharp V-shaped stress (2020) that reverted. A stress that persisted (a prolonged bear leg, or a
   sustained one-direction crash) would lose on the same logic and is not well represented in 2016-2023.
   2022 (Sharpe about 1) is the closest test and was positive, but it was not a sustained crash.
3. Small number of trades (about 0.3-0.5/day across four ETFs, a few hundred trades in the OOS window). Results rest on
   fewer independent episodes than the Sharpe suggests; 2020 dominates the mean.
4. Deflation: 32 trials logged in this family. Deflated Sharpe will be harsher than the raw OOS values.
5. Exposure: each of four ETFs at weight 1 when active, so gross can reach 4x (harness cap). Correlation to SPY is about
   zero, but the four ETFs move together in stress, so simultaneous entries are likely to be correlated. The
   harness does not model that correlation penalty.
6. The 1 bp/side cost on index ETFs is a modelling assumption. Turnover is low, so the cost sensitivity is likely small.

## Not tested (remaining budget: 2 evaluate calls)
- Time-of-day split within the day (e.g. whether the 14:00-15:25 window is stronger). Not tested; no a priori reason to prefer it.
- Five-to-thirty-minute move fades in units of trailing vol (the brief's second idea). Not tested in this run.
- Combining with the calm/stress distinction inside each symbol relative to the others (pair or cross-ETF version).
