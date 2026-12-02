# volprem: volatility risk premium and VIX term-structure timing

Agent: volprem. Code: `strategies/volprem.py`. Mode: cc (signal at close t, held t to t+1).
Evaluate calls used: 4 of 8. Grid points logged: 8 + 6 + 4 + 4 = 22.

Data: search window only (< 2024). Walk-forward per harness. SVXY trades from 2011, so
2010 is flat cash for that test. Single stocks not used. Only ETF/ETP and index signals.

## Tests

### 1. svxy_contango_gate (SVXY only when VIX3M/VIX - 1 > margin, else cash)
- Hypothesis: VIX futures roll yield in contango is a premium for selling vol. Holding
  SVXY only in contango earns it and avoids inverted-curve spike episodes.
- Grid: margin {0, 0.03, 0.06, 0.10} x optional causal vol target {none, 0.20} (max 1x).
- OOS: Sharpe 0.60, CAGR 13.2%, vol 23.8%, maxDD -39.3%, corr_spy 0.40, beta 0.54,
  alpha 7.4%/yr, skew -1.9, kurt 24.
- Folds positive: 9 of 14. Worst years 2018 (-12%, Volmageddon), 2022 (-28%).
- Verdict: weak. Lowest correlation of the three, but Sharpe is below the SPY benchmark
  and the drawdown and tail risk are severe. Not a candidate on its own. The margin and
  vol-target choices drifted to 0.10 and 0.20 in most folds.

### 2. spy_vix_target (SPY weight = target / VIX, capped at 1.5x)
- Hypothesis: constant implied-vol targeting (Moreira-Muir style). Exposure falls when the
  market prices high crash risk.
- Grid: target {0.14, 0.18, 0.22} x VIX smoothing {1, 21} days.
- OOS: Sharpe 0.70, CAGR 9.6%, vol 12.9%, maxDD -20.1%, corr_spy 0.91, beta 0.68,
  alpha 0.4%/yr, folds positive 10 of 14.
- Verdict: none beyond beta. Lower drawdown than SPY, but the alpha is about zero and the
  Sharpe is below the benchmark (0.74). It is a de-risked SPY, not an edge.

### 3. spy_ts_derisk (SPY at 100% when VIX3M > VIX and VRP > 0, else off)
- Hypothesis: a VIX term-structure inversion means spot vol is above expected vol (acute
  stress). Going to cash avoids the drawdown. The VRP gate (VIX^2 - realised 21d variance
  > 0) requires a positive premium before holding equity.
- Grid: off {0, 0.5} x VRP gate {0, 1}.
- OOS: Sharpe 0.85, CAGR 11.4%, vol 12.6%, maxDD -21.7%, corr_spy 0.73, beta 0.53,
  alpha 3.9%/yr, skew -0.3, folds positive 13 of 14.
- Chosen per fold: off = 0 in every fold, VRP gate on in 13 of 14 folds.
- Verdict: edge over SPY on risk-adjusted terms, but it is mostly timed equity exposure.
  Correlation to SPY is 0.73, above the 0.4 interest threshold. Best candidate in this
  family.

### 4. spy_ts_derisk_vt (test 3 overlay, levered to a constant 63d realised vol target, cap 2x)
- Hypothesis: the same overlay at a return level near the goal, to check if its Sharpe
  survives levering.
- Grid: target {0.10, 0.12, 0.15, 0.18}.
- OOS: Sharpe 0.84, CAGR 9.7%, vol 10.5%, maxDD -14.2%, corr_spy 0.69, beta 0.42,
  alpha 3.5%/yr, folds positive 13 of 14.
- Chosen target: 0.10 in every fold. The walk-forward always picks the lowest vol target,
  which has the highest Sharpe and the lowest CAGR. Full-period grid Sharpes (2010-2023, for
  variance only, not selection) were 0.84, 0.83, 0.81, 0.80 for targets 0.10 to 0.18.
- Verdict: same Sharpe as test 3 with less drawdown, but less return. The walk-forward
  shows no benefit to leverage here.

## Summary and verdict

- Best candidate: `spy_ts_derisk` (OOS Sharpe 0.85, CAGR 11.4%, maxDD -21.7%, corr_spy 0.73,
  13 of 14 folds positive). The gain over SPY is risk reduction plus a small alpha. It is
  not a low-correlation diversifier.
- Lowest correlation: `svxy_contango_gate` (corr 0.40) but Sharpe 0.60 and maxDD -39%.
- Verdict: weak edge, mostly beta timing. The VIX term-structure and VRP gate reduces
  drawdown and gives a Sharpe a little above the benchmark. The SVXY carry is not a
  robust out-of-sample edge in this harness.
- Caveats: the SVXY history includes the 2018 leverage change (-1x to -0.5x). The harness
  does not model SVXY-specific rebalancing or intraday rebalancing costs beyond the
  10 bps slippage. The alpha numbers use the in-sample beta of the same series. The
  overlay's few signal switches are not crisis-tuned, but 14 folds of one gate are a
  small sample for a regime-switch rule.
