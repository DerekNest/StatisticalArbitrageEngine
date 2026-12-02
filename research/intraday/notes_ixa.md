# ixa notes: intraday relative value and cross-asset lead-lag

Code: `/home/user/StatisticalArbitrageEngine/research/intraday/strat_ixa.py` (run `python3 -m strat_ixa <pairs|sectors|leadlag|daily>`).
Evaluate calls used: 5 of 6. Trials logged: 40 (8 per call), including one buggy run (see Test 1a). HYG was never used.
Metrics are OOS 2018-2023 after costs, from `evaluate`. "Trade bars/day" is in-sample 2016-2017 (computed from the strategy's weights, no performance look).

## Summary

No candidate reaches OOS Sharpe 0.8. Every family is negative after costs. The gross in-sample edge of the
one-hour SPY vs QQQ/IWM reversion is positive (about +370 bps/yr on 2x gross), but turnover cost (about 2,860 bps/yr)
dominates. The only variant with low turnover (once a session) is near zero and loses slightly.

Best of this family by the brief's criteria: `pairs_daily_midday` (OOS Sharpe -0.41, 5 of 6 folds positive, corr_spy -0.01).
It is a weak lead for follow-up, not a candidate.

## Test 1a: pairs_spy_qqq_iwm, sign bug (INVALID, kept in ledger)

- Hypothesis: beta-hedged SPY vs QQQ/IWM spread reverts intraday.
- Bug: the state machine set +1 for a cheap spread (long spread), but the leg weights shorted y for +1. Every trade was inverted.
- OOS Sharpe -1.007, CAGR +0.13%, maxDD -10.0%, corr_spy +0.15, folds positive 4/6. Not a result; invalid.
- Logged to ledger as the first `pairs_spy_qqq_iwm` row (ts 06:05:34). Count it in the deflated Sharpe.

## Test 1b: pairs_spy_qqq_iwm, fixed sign (grid: x in {QQQ,IWM}, W in {12,36}, entry in {2,3}; exit 0.5)

- Hypothesis: SPY vs QQQ/IWM log spread (causal daily beta, 60-session window) deviates from its last-W-bar mean within the session and reverts (transient order-flow dislocations).
- OOS Sharpe -1.18, CAGR +0.37%, vol 1.3%, maxDD -8.4%, corr_spy -0.007, beta_spy -0.0004, folds positive 3/6.
- Chosen params: QQQ W=12 e=3 (2018-19), QQQ W=36 e=3 (2020), IWM W=36 e=3 (2021-23).
- Grid Sharpes (2018-23, in order QQQ12e2, QQQ12e3, QQQ36e2, QQQ36e3, IWM12e2, IWM12e3, IWM36e2, IWM36e3): -10.4, -0.37, -4.5, -1.2, -4.9, +0.06, -2.9, -0.69.
- Trades: W=12 e=2 trades 5.7 bars/day (99% of days). Gross in-sample +369 bps/yr vs cost 2,858 bps/yr.
- Verdict: scrapped. The reversion effect exists gross but is too small per unit of turnover at 1-hour windows. Lowering turnover (W=36, e=3) gives near-zero gross and still loses.

## Test 2: sector_resid_vs_spy (grid: W in {24,48}, entry in {2.5,3.5}, exit in {0,0.5}; XLF/XLE/XLK/XLU each vs SPY, equal weight)

- Hypothesis: sector residuals vs SPY revert intraday (sector-specific flow absorbed by market makers).
- OOS Sharpe -0.54, CAGR +1.4%, vol 0.9%, maxDD -2.6%, corr_spy -0.06, folds positive 4/6.
- Chosen: mostly W=24/48, entry 3.5, exit 0 or 0.5.
- Grid Sharpes: -3.5, -3.9, -0.70, -0.43, -2.8, -2.8, -1.0, -1.0.
- Trades: 5.0 bars/day at W=24 entry 2.5 exit 0.5 (in-sample 2016-17).
- Verdict: scrapped. Low vol and low correlation are real, but the edge does not cover turnover. Diversifying across four pairs does not change the cost-to-gross ratio.

## Test 3: leadlag_15m (grid: leader in {QQQ,TLT}, sign in {+1,-1}, H in {3,6} bars; L=3 bars; dollar-neutral SPY vs leader, decided every H bars)

- Hypothesis: the leader's 15-minute move predicts SPY's relative move over the next 15-30 minutes.
- OOS Sharpe -5.3, CAGR -59%, maxDD -99.5%, corr_spy -0.04, folds positive 0/6. Chosen TLT, sign +1, H=6 in every year.
- Grid Sharpes range -24 to -5. Trades: 8.1 bars/day (TLT, H=6), as the sign of a 15-minute move flips often.
- Verdict: scrapped, and the test is spent. The loss is almost entirely turnover (a sign flip on both legs costs about 6 bp). The signal's gross edge was not measured; with costs this large a sub-bp edge would not show. The brief's "probably arbitraged away" stands for these horizons at these costs.

## Test 4: pairs_daily_midday (grid: x in {QQQ,IWM}, t_entry in {bar 24 = 11:30, bar 48 = 13:30}, thr in {1.5,2.5}; W=48; one decision per session, hold to close)

- Hypothesis: SPY vs x deviation at midday partially reverts into the close, because liquidity-driven dislocations are absorbed by the closing auction. One round trip a day keeps costs near 4 bp per traded day.
- OOS Sharpe -0.41, CAGR +1.0%, vol 2.2%, maxDD -5.1%, corr_spy -0.01, folds positive 5/6 (2018 +2.5%, 2019 +0.5%, 2020 +2.4%, 2021 -3.7%, 2022 +2.4%, 2023 +2.0%).
- Chosen: IWM t=48 in every year (thr 1.5 in 2019-23, 2.5 in 2018).
- Grid Sharpes: -1.25, -0.43, -0.82, +0.16, -1.17, -0.24, -0.71, +0.24. Best grid point is IWM, t=48, thr=2.5 at 0.24 (in-sample, 2018-23).
- Trades: 0.45 bars/day, traded on 23% of days.
- Verdict: not a candidate (Sharpe well below 0.8). Most promising in this family because it is uncorrelated and folds are mostly positive. Next step if pursued: a single, economic extension (e.g., exit pattern or a close-only spread), not a larger grid.

## Process notes

- A look-ahead bug in my causal-beta session mapping was caught by the harness on the first evaluate call (before any logged row). The fix uses the last completed session's value, which is causal under truncation. That first aborted call is not in the ledger.
- `evaluate` labels the grid Sharpes "2010_2023" but computes them on 2018-2023. Minor harness mislabel; numbers above use the 2018-2023 values.
- Remaining budget: 1 evaluate call (not used). No candidate meets the bar, so I recommend no more calls from this family unless a new economic idea appears.
