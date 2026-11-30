# events notes: scheduled FOMC announcement effects (SPY, 5-minute bars)

Family: intraday_events. Universe: SPY only. Code: `/home/user/StatisticalArbitrageEngine/research/intraday/strat_events.py`
(run `python3 -m strat_events drift | react | rev`). evaluate calls used: 3 of 6. Trials logged: 22 (6 + 8 + 8).

## Calendar (unverified)
- 63 scheduled FOMC statement dates 2016-2023, second day of each meeting. Written from memory: www.federalreserve.gov
  was not reachable from this session (DNS/allowlist refusal), so the list is unverified. All 63 map to sessions in the data.
- Unscheduled actions (2020-03-03, 2020-03-15) and the cancelled March 2020 meeting are excluded.
- CPI/NFP not tested: I did not have verified release dates, and budget was spent on FOMC first.

## Constraint and how I handled it
- The harness forces flat at every close, so the Lucca-Moench pre-announcement drift (14:00 the day before to 14:00
  on the statement day) cannot be tested as one position. I split it into intraday legs only:
  - `dayb`: 14:00 close to 15:55 close on the day before the statement. The overnight gap is lost.
  - `fomc_am`: 09:35 to 14:00 on the statement day.
- The reaction tests use the 14:00 price (close of bar 53) as reference and decide at the close of bar 59 (14:30, press
  conference start) or nearby bars, holding to 15:55.

## T1. drift_fomc (evaluate call 1)
- Hypothesis: pre-FOMC risk premium shows up intraday as a long drift into and before the statement.
- Grid: leg {dayb, fomc_am, both} x dir {+1, -1}.
- OOS (walk-forward 2018-2023): Sharpe 0.27, CAGR 2.2%, maxDD -2.5%, corr_spy 0.08, folds positive 4/6
  (2018 2.4%, 2019 0.9%, 2020 -1.1%, 2021 -0.6%, 2022 5.1%, 2023 6.8%).
- Event days in OOS: 78 active days, mean 2.4 bp per event, t = 0.66, hit rate 0.44. Not significant.
- Fixed-parameter grid Sharpes (2018-2023): dayb long -0.05, dayb short -0.28, fomc_am long 0.72, fomc_am short -1.04,
  both long 0.46, both short -0.93. The fomc_am long leg looks best in-sample, but walk-forward picks it in only one year.
- Verdict: FAILS the 0.8 bar. The intraday legs capture a small, noisy part of the effect. The overnight leg, where most
  of the published drift sits, is untestable in this harness.

## T2. react_fomc (evaluate call 2)
- Hypothesis: the 14:00-14:30 move after the statement and press conference either continues (mom) or reverts (rev) to the close.
- Grid: mode {mom, rev} x end {59, 65} x thr {0, 10 bp}.
- OOS: Sharpe -0.48, CAGR 0.5%, maxDD -8.6%, corr_spy 0.00, folds positive 3/6. Skew -3.7.
- Walk-forward flips sign year to year (mom in 2018-2020 and 2022, rev in 2021 and 2023), which cancels out.
- Fixed-parameter grid Sharpes (2018-2023): mom at 14:30 about -0.4 to -0.2; rev at 14:30 +0.33 and +0.32 (thr 0 and 10 bp);
  rev at 14:45 +0.06 and -0.07 (thr 0 and 10 bp).
- Verdict: FAILS as specified. The sign choice is unstable. The reversal branch is the only positive region, which led to T3.

## T3. rev_fomc_nb (evaluate call 3, reversal only, neighbourhood)
- Hypothesis (chosen after T2 showed the sign flip; post-hoc, not a confirmation): the 14:00 to ~14:30 post-statement move
  overshoots on the statement and fades into the close.
- Grid: end bar {56..63} (14:15-14:50), thr 0.
- OOS (walk-forward 2018-2023): Sharpe 0.51, CAGR 3.3%, maxDD -3.0%, corr_spy 0.03, beta 0.005, alpha 1.4%/yr,
  folds positive 5/6. Yearly: 2018 0.8%, 2019 2.4%, 2020 2.9%, 2021 -1.7%, 2022 9.8%, 2023 6.4%.
  Chosen end bars drift across years (56-60), so the window is not stable.
- Event days in OOS: 47, mean 18.3 bp per event, t = 1.25, hit 0.51. Excluding 2022: 39 days, t = 0.24.
- Fixed-parameter Sharpes 2018-2023 across end 56..63: 0.53, 0.41, 0.46, 0.33, 0.58, 0.47, 0.39, 0.07. Seven of eight positive.
  This plateau is fixed-parameter but was measured on 2018-2023 after choosing the reversal sign on that same data, so it is not out-of-sample.
- Trades: about 8 event days a year at most, roughly 0.04 trades per trading day, so costs are negligible. Turnover is not the issue.
- Verdict: BELOW THE BAR (0.51 < 0.8). The t-stat is weak (1.25 on 47 days) and almost all of the excess comes from 2022
  (ex-2022 t = 0.24). Not a candidate. Worth keeping as a hypothesis to re-test on 2024+ data only if it is pre-registered as
  reversal with end bar 59, and only after the 2022 concentration is examined. The 2024+ holdout is not on disk, so no further test is possible here.

## Overall
- No candidate passes the OOS Sharpe > 0.8 bar. Best is T3 at 0.51, with weak statistics and 2022 concentration.
- The overnight pre-FOMC drift is the core published effect, and this harness cannot test it.
- CPI/NFP opening-gap tests not run (no verified dates).
