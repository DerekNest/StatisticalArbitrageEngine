# imom notes: intraday time-series momentum family

Code: `strat_imom.py` (run one experiment per argument: `gao`, `vol`, `orb`, `combo`).
Universe: SPY, QQQ, IWM, DIA (1 bp/side), 0.5 weight per symbol per sleeve. HYG not used.
Every result below comes from `evaluate()`, so each grid point is logged in `../ledger.jsonl` (agent `imom`).
Evaluate calls used: 4 of 6. All OOS figures are walk-forward 2018-2023, net of costs.

Reference bar: SPY open-to-close, Sharpe -0.15. Target: OOS Sharpe > 0.8.

## Test 1: Gao first-half-hour sign -> last half hour (`imom_gao_fh_to_last30`)
- Hypothesis: dealer gamma-hedging flow after the first half hour pushes prices in the same direction
  in the last half hour, so the sign of the prior-close-to-10:00 move predicts the 15:30-16:00 move (Gao et al. 2018).
- Implementation: the 10:00 return uses the previous session's final close (causal shift). Position = sign(move),
  set from the 15:25 bar (or 15:15) to the 16:00 close. Optional gate: |move| > k x mean |move| over the prior 20 sessions.
- Grid: hold bar {15:15, 15:25} x k {0, 0.5, 1.0, 1.5} (8 points).
- OOS: Sharpe -0.58, CAGR -2.8%, maxDD -29.5%, corr_spy 0.003, folds positive 2/6.
- Trades: about 4 entries per day across the four symbols, nearly every day.
- Grid Sharpes (2018 onward; the ledger label says 2010_2023, but the harness computes from 2018): all eight
  points between -1.30 and -0.44.
- Verdict: fails. The sign of the first-half-hour move has no positive predictive value here; every grid point is
  negative. The sign of this result is a finding in itself, see "Observations" below.

## Test 2: Gao leg gated on high prior realised-vol regime (`imom_gao_volgated`)
- Hypothesis: the hedging-flow channel is strongest when dealers hold large short-gamma positions, which proxies
  as high realised volatility. So the first-half-hour sign should be traded only when prior-session realised vol
  (20-day std over the 250-day std, shifted one session) is elevated (Baltussen et al. 2021).
- Grid: vmin {0.8, 1.0, 1.2, 1.5} x k {0, 1.0} (8 points), hold bar 15:25.
- OOS: Sharpe 0.02, CAGR 1.7%, maxDD -14.1%, corr_spy 0.056, folds positive 3/6.
- Trades: about 1.1 entries per day across the four symbols; a position on 40% of days.
- Grid Sharpes: -0.51 to +0.16. The best points are on the high-vol gate (vmin 1.2 and 1.5), which is the direction the
  economic hypothesis predicts, but the effect is far too small.
- Verdict: best of the four, but not a candidate. Sharpe is about zero, although the drawdown is shallow and the correlation
  to SPY is near zero. It is a regime filter that needs a real signal to filter.

## Test 3: Opening-range breakout, stop at opposite range side (`imom_orb_stop_other_side`)
- Hypothesis: a close outside the opening range reveals information that institutions keep trading in the same direction
  for the rest of the morning, so a breakout with a stop at the other side of the range captures continuation.
- Implementation: the range is the high and low of the first 3 or 6 bars. Entry on a close beyond the range until
  11:00 or 13:00 (one entry per symbol per day). The stop is hit when a bar's low (long) or high (short) crosses the
  opposite boundary; the position then exits at that bar's close, and there is no re-entry that day. Held to the
  close otherwise. The stop is approximated at the close of the bar where it is hit, not at the exact level.
- Grid: or_bars {3, 6} x end bar {11:00, 13:00} x min range width {0, 0.2%} (8 points).
- OOS: Sharpe -0.27, CAGR -5.5%, maxDD -59.1%, corr_spy 0.014, folds positive 4/6.
- Trades: about 3.8 entries per day across the four symbols, nearly every day.
- Grid Sharpes: -0.50 to -0.24. The result is negative at every grid point.
- Verdict: fails. Breakouts on these liquid ETFs reverse on average, and the 2020 drawdown is large (-39% in that year).

## Test 4: ORB combined with the first-half-hour sign (`imom_orb_x_fh_sign`)
- Hypothesis: breakouts and the first-half-hour direction both express intraday order-flow persistence, so a breakout
  confirmed by the 10:00 direction ("agree") or stacked on the last-half-hour Gao sleeve ("sum") should beat either leg.
- Grid: mode {agree, sum} x end bar {11:00, 13:00} x min range width {0, 0.2%} (8 points). Or_bars = 6.
- OOS: Sharpe -0.03, CAGR 0.5%, maxDD -34.5%, corr_spy -0.008, folds positive 3/6.
- Trades: "agree" about 2.2 entries per day across the four symbols (84% of days in position). The "sum" mode was not
  counted separately.
- Grid Sharpes: "agree" points -0.03 to -0.18 (near zero); "sum" points -0.90 to -0.99.
- Verdict: fails. Confirmation by the first-half-hour direction takes the ORB Sharpe from -0.27 to about zero, which is
  the best ORB variant. It is still not a candidate.

## Observations (not tested further)
- In every experiment the OOS result is at or below zero. The best candidate by Sharpe is the vol-gated Gao leg at 0.02,
  with OOS maxDD -14%, corr_spy 0.06. No candidate reaches the 0.8 bar.
- Across all Gao grid points the Sharpe is negative. That is a reversal pattern (the last 30 min tend to fade the
  first-half-hour move on these ETFs), which the published momentum evidence does not predict. I did not run a flipped-sign
  variant. Testing the reverse direction after seeing these losses would be post-hoc search on the same 2018-2023 data,
  and no unused out-of-sample period is on disk (the 2024+ holdout is locked). If the lead wants it, it needs a fresh
  pre-registered hypothesis with its own out-of-sample test, not a sign flip here.
- Trade count is a real cost. The Gao and ORB legs trade nearly every symbol every day, so the 2 bp round trip costs
  about 4 bp of notional per day across the four ETFs (about 10% a year at full weight) before any alpha. The vol-gated
  variant trades 40% of days and has the smallest drawdown, which is why it is the least bad.
- Stops in ORB are approximated at the bar close, not the stop price, so intrabar stop execution is not modelled.
  The exit price can be better or worse than the real stop fill, so this approximation does not explain the negative results.

## Verdict for the family
Intraday time-series momentum on SPY, QQQ, IWM and DIA does not produce a deployable edge in 2018-2023 under this
harness. The published first-half-hour to last-half-hour effect does not replicate at the sign predicted by the literature,
and the vol-gated version is about zero. No candidate to carry forward from this family.
