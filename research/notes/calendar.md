# Calendar / day-trading-style effects (agent: calendar, family: calendar)

Code: `strategies/calendar.py` (run with `python3 -m strategies.<file>` style, the file name shadows the stdlib `calendar` module if run as a script).
All tests went through `harness.evaluate`. 8 of 8 evaluate calls used, 33 grid trials in total (ledger rows with `agent="calendar"`).
Data: ETFs only (SPY, QQQ, IWM, DIA). No single stocks, so no survivorship issue.

## Cost check (mode "co" / "oc")
The harness charges 2 bp per side on SPY/QQQ/IWM, and in mode "co" or "oc" it charges turnover = 2*|w| every day. A full-exposure daily overnight or intraday strategy therefore pays 4 bp per day, about 10%/yr. That is the main reason the overnight and intraday results below look the way they do. Gross returns were not measured separately; the figure above is the cost arithmetic, not an output of the harness.

## Tests

Hypotheses are listed in the ledger `hypothesis` field. Metrics are OOS (walk-forward stitched, 2010-2023).

| name | mode | grid (trials) | OOS Sharpe | CAGR | vol | maxDD | corr_spy | folds+ /14 | chosen |
|---|---|---|---|---|---|---|---|---|---|
| cal_overnight_etf | co | ticker SPY/QQQ/IWM (3) | 0.07 | 1.0% | 12.9% | -28% | 0.64 | 9 | IWM, QQQ |
| cal_intraday_etf | oc | ticker SPY/QQQ/IWM (3) | -0.24 | -4.6% | 17.0% | -63% | 0.69 | 5 | IWM, QQQ |
| cal_gap_fade_down | oc_gap | ticker x gap thr 0.25/0.5/0.75/1.0% (12) | 0.16 | 1.8% | 6.5% | -17% | 0.27 | 10 | QQQ, 1.0% |
| cal_turn_of_month | cc | SPY, last n_before (1,2) x first n_after (2,3,4) (6) | **0.62** | 4.9% | 6.6% | -12% | **0.38** | 10 | SPY, 1 before, 2 after |
| cal_pre_holiday | cc | SPY (1) | 0.04 | 1.0% | 3.1% | -6% | 0.18 | 10 | SPY |
| cal_tom_robust_etfs | cc | fixed window 1/3, SPY/QQQ/IWM/DIA (4) | 0.57 | 6.0% | 9.3% | -12% | 0.42 | 10 | QQQ, SPY, DIA, IWM (varies by year) |
| cal_tom_voltarget10 | cc | TOM 1/3 on SPY, 10% vol target (1) | 0.47 | 6.0% | 11.8% | -23% | 0.41 | 9 | SPY |
| cal_gap_fade_up_short | oc_gap | ticker SPY/QQQ/IWM at +1% gap (3) | -0.54 | -1.5% | 4.4% | -26% | -0.32 | 5 | SPY |

### Details by test

1. **Overnight drift (cal_overnight_etf).** Hypothesis: the overnight premium (Cliff, Cooke & Hendricks 2008; Lou, Polk & Skouras 2019) is compensation for holding risk and news overnight. Result: OOS Sharpe 0.07, alpha -5%/yr vs SPY. The gross premium looks far too small to survive 10%/yr of daily cost drag. Verdict: none at this cost level. Under this harness it is a cost-killed effect, not a refuted one.
2. **Intraday only (cal_intraday_etf).** Hypothesis: complement of (1), open-to-close returns of index ETFs are near zero, so the daily cost makes it negative. Result: Sharpe -0.24, maxDD -63%. Verdict: none. Confirms the complement is not a hidden edge.
3. **Gap-down fade (cal_gap_fade_down).** Hypothesis: gap-downs in broad ETFs partly revert intraday (overreaction or liquidity). Walk-forward chose QQQ, 1.0% gap. The full-period grid Sharpes rise with the threshold: SPY is -0.35 to +0.06 across thresholds, QQQ and IWM are positive only at 0.75% to 1.0%. Small gaps (0.25%) lose money, so the effect is about big gaps only. OOS Sharpe 0.16, low correlation (0.27), but exposure is tiny (about 6.5% vol) and CAGR 1.8%. Verdict: weak. The best threshold sits at the edge of the grid (1.0%), so higher thresholds may work better, but I did not test them, because that would be extending the grid after seeing results.
4. **Turn-of-month (cal_turn_of_month). Best candidate.** Hypothesis: month-end and month-start pension and salary flows create a predictable abnormal return (Ariel 1987; Lakonishok & Smidt 1988). Held long only in the window (last 1-2 trading days and first 2-4 trading days), cash otherwise, in mode "cc", about 2 round trips a month. OOS Sharpe 0.62, CAGR 4.9%, maxDD -12%, corr_spy 0.38, beta 0.14, alpha +2.2%/yr, 10 of 14 folds positive. Every grid point is positive (0.42 to 0.66), so the result is not a single lucky window. The walk-forward chose SPY, 1 day before, 2 after in every fold. Verdict: weak to moderate edge. Sharpe is below 0.74 (SPY buy & hold) and well below 0.8, but its correlation to SPY is under 0.4, so it is a candidate diversifier rather than a standalone strategy. Caveat: the effect has been reported to weaken since about 2000, and this test covers the post-2010 period only.
5. **Pre-holiday (cal_pre_holiday).** Hypothesis: abnormal returns on the trading day before NYSE holidays (Lakonishok & Smidt 1988). Holidays detected from gaps in the trading-day index (about 9.5 flagged days/yr; the first months were spot-checked by hand against known NYSE holidays, not every year). OOS Sharpe 0.04. Verdict: none in this sample. The effect is widely reported to have decayed, and at about 1 day in 25 the exposure is too small to matter.
6. **Turn-of-month across ETFs (cal_tom_robust_etfs).** Same fixed window (1 before, 3 after) on SPY, QQQ, IWM, DIA. Full-period Sharpes: SPY 0.63, QQQ 0.57, IWM 0.37, DIA 0.64. OOS Sharpe 0.57, corr 0.42 (just above the 0.4 limit). Verdict: consistent with the SPY result, weakest on IWM. It is a broad-market effect, not an SPY-specific artifact.
7. **Turn-of-month with 10% vol target (cal_tom_voltarget10).** Same window, scaled by `harness.vol_target` (63-day trailing vol, causal, max 3x gross). Result: Sharpe falls to 0.47, vol 11.8%, maxDD -23%, CAGR 6.0%. Leverage does not give a clean scale-up: trailing-vol scaling adds risk into the window after calm periods and takes it out after shocks, which hurts Sharpe. If leverage is needed for a portfolio, it is better applied at the portfolio level from the unlevered TOM series.
8. **Gap-up fade, i.e. short the open after a +1% gap, cover at close (cal_gap_fade_up_short).** Result: Sharpe -0.54, corr -0.32. Gap-ups continue intraday rather than reverse, so the gap-down fade does not work symmetrically. Verdict: no. Asymmetric behaviour of gaps is itself a finding: only the down-gap reversal showed any edge, and it is weak.

## Not tested
- Day-of-week: not run. The Monday effect is a well-known decayed anomaly and testing 5 weekday trials on daily data would be data mining.
- Gap-down fade with thresholds above 1.0%, or with a VIX filter: not run. Both are sensible next steps, but the 8-call budget was used.
- Pre-holiday detection uses gaps in the trading-day index. Unplanned closures (e.g. 2001 9/11, Hurricane Sandy) are counted as holidays. These are a handful of days and do not change the verdict.

## Verdict
No calendar effect clears a Sharpe of 0.8. The most useful result is `cal_turn_of_month` (SPY, 1 day before, 2 after): OOS Sharpe 0.62, corr 0.38, maxDD -12%, positive across all ETFs tested and every window in the grid. Treat it as a weak but low-correlation sleeve. The overnight and intraday splits are cost-dominated under this harness's daily round-trip charge. The gap-down fade is weak and its best threshold sits at the grid edge. The gap-up short loses.

Best candidate name: `cal_turn_of_month` (OOS series: `oos/calendar__cal_turn_of_month.parquet`).
