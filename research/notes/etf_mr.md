# etf_mr: short-horizon mean reversion on ETFs

Strategy file: `strategies/etf_mr.py`. Evaluate calls used: 5 of 8. Grid trials used: 48 (8 + 12 + 12 + 12 + 4).
Universe: ETFs only (no single stocks). The ETF lists in `universe.py` are used as given.

Best candidate: **`ibs_wide_trend200`** (weak edge, not deployable on its own).

## Tests

### 1. `sector_rev_dollarneutral` (cross-sectional reversal, sector ETFs)
- Hypothesis: sector ETFs overreact to short-horizon shocks (flow and liquidity driven), so 1-10 day losers beat winners. Dollar neutral, gross 1.
- Grid: lookback {1,3,5,10} x hold {1,5} (8 combos; hold = rolling mean of weights).
- OOS: Sharpe -0.46, CAGR -1.1%, maxDD -18.8%, corr_spy 0.20, alpha -2.6%/yr. Folds positive: 5/14.
- Turnover: about 0.63 one-way per day (weights). Costs are small per ETF, but the signal is negative even before costs.
- Verdict: **none**. The cross-sectional sector reversal does not hold. Every grid point is negative (-0.34 to -0.94). Industry-level reversal is weaker than stock-level, and the 1-day reversal is likely already arbitraged or eaten by sector flows.

### 2. `rsi2_dip_trend200` (Connors RSI(2) dip buying, trend filter)
- Hypothesis: a short-term panic inside an uptrend (close > SMA200) is a liquidity-provision premium. Buy RSI(2) < entry, exit when RSI(2) > exit or the trend breaks.
- Grid: entry {5,10,15} x exit {55,70} x universe {SPY, SPY/QQQ/IWM} (12 combos).
- OOS: Sharpe 0.37, CAGR 3.0%, maxDD -13.4%, corr_spy 0.37, alpha 0.6%/yr. Folds positive: 11/14.
- Grid Sharpes range 0.27 to 0.69. Low exposure (vol 6%). Skew -1.5.
- Verdict: **weak**. The sign is consistent across folds, but the edge is small and the strategy is mostly flat.

### 3. `ibs_dip_trend200` (internal bar strength reversal, index ETFs)
- Hypothesis: closing near the day's low marks intraday selling pressure that reverses at the next close. The effect is stronger in an uptrend (close > SMA200).
- Grid: IBS entry {0.1,0.2,0.3} x exit {0.5,0.8} x universe {SPY, SPY/QQQ/IWM} (12 combos).
- OOS: Sharpe 0.62, CAGR 4.2%, maxDD -13.7%, corr_spy 0.34, alpha 2.0%/yr. Folds positive: 12/14.
- Grid Sharpes range 0.25 to 0.92. Median about 0.6, so the result is not one lucky point. Chosen params per year sit at the grid edge (entry 0.1, exit 0.5).
- Verdict: **edge, but weak in size**. Robust across parameters and folds.

### 4. `ibs_wide_trend200` (same IBS rule, wide ETF universe)  <- best candidate
- Hypothesis: the IBS closing-weakness reversal is a general ETF liquidity effect. Applying it to more liquid ETFs (index, international, sector) adds independent bets and raises Sharpe without adding beta.
- Universe `wide`: SPY, QQQ, IWM, DIA, MDY, EFA, EEM, VGK, EWJ plus the 9 sector ETFs (18 tickers). Each ticker gets a 1/K share when active, with a trend filter per ticker. Unused capital is cash.
- Grid: IBS entry {0.1,0.2,0.3} x exit {0.5,0.8} x universe {index4, wide} (12 combos).
- OOS: **Sharpe 0.76, CAGR 3.7%, vol 3.7%, maxDD -7.2%, corr_spy 0.44, beta 0.09, alpha 1.6%/yr**. Folds positive: 12/14.
- Grid Sharpes range 0.44 to 0.82. The wide universe is better than index4 at every setting.
- Exposure: average gross is only about 0.10 of the book, and turnover is about 0.12 one-way per day (weights). Costs at 2bp are a small part of the drag, so the strategy is cheap to run.
- Verdict: **weak-to-moderate**. Sharpe is below the 0.8 bar and corr_spy is just above 0.4. Most of the return is lost to low exposure.

### 5. `ibs_wide_trend200_vt10` (wide IBS scaled to a 10% vol target)
- Hypothesis: check whether leverage (up to 3x gross) converts the small native edge into a practical CAGR.
- Grid: entry {0.1,0.2} x exit {0.5,0.8}, target fixed at 0.10 (4 combos; target was not a grid dimension).
- OOS: Sharpe 0.56, CAGR 5.9%, vol 9.3%, maxDD -18.3%, corr_spy 0.44, skew -2.8. Folds positive: 11/14.
- Verdict: **no**. Leverage lowers Sharpe and deepens drawdown. The vol target amplifies the losing years (2018, 2015, 2022). It does not reach the 12% target.

## Verdict

- Edge: small but real for IBS-based dip buying in uptrending ETFs (tests 3 and 4). It is consistent across folds and parameters, and it is not beta (alpha about 1.6-2%/yr).
- Not enough: best OOS Sharpe 0.76 with corr_spy 0.44 and CAGR about 4%. Leverage does not fix it.
- Cross-sectional sector reversal (test 1) does not work. RSI(2) (test 2) has a weaker version of the same signal.
- Caveats: the trend filter and IBS parameters were chosen by the grid, and the chosen parameters sit at the grid edge. Stocks were not used, so survivorship bias is not an issue here. ETF slippage is modelled at 2bp (4bp for country and commodity ETFs). The `ledger.jsonl` note for test 4 says "9 broad+sector ETFs... 18 total". The correct count is 9 broad plus 9 sector, 18 total. The ledger cannot be edited.
- Possible next step, not tested: combine the IBS signal with the cross-sectional sector signal to fill more of the book, or use a time-based exit to raise exposure. Both are untested here and would need new trials.
