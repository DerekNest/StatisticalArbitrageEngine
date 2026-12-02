# evolve: round 2 evolution of ibs_wide_trend200 and cal_turn_of_month

Strategy file: `strategies/evolve.py`. Evaluate calls used: 3 of 6 (grids of 8 each, 24 trials in total).
Starting points: `etf_mr.ibs_wide_trend200` (OOS Sharpe 0.76, CAGR 3.7%, corr 0.44) and
`calendar.cal_turn_of_month` (OOS Sharpe 0.62, CAGR 4.9%, corr 0.38). Both are in the ledger.

## Tests

### 1. `evolve_ibs_sized_wide` (per-position inverse-vol sizing, same wide universe)
- Hypothesis: the IBS closing-weakness reversal is a liquidity-provision premium. Its risk should be set per ETF (each
  position sized at entry to tgt / sigma_i, sigma_i = trailing 40d vol, cap 1.0 per name, total gross capped at 3x),
  not by a strategy-level vol target that cannot work under intermittent exposure.
- Grid: entry {0.1, 0.2} x per-position target {10%, 15%, 20%, 25%}. Exit IBS fixed at 0.5 (round-1 choices sat at that edge).
- OOS: **Sharpe 0.42, CAGR 8.2%, vol 22%, maxDD -50%, corr_spy 0.46, beta 0.59, alpha 1.8%/yr. Folds positive: 11/14.**
- Average OOS gross (from chosen weights): 0.86x; invested on 44% of days.
- Verdict: **no**. CAGR rises but only by taking beta. Sharpe falls from 0.76 to 0.42 and maxDD goes from -7% to -50%.
  Sizing each name at 1.0 on a 15% target means the held names all sit in the same market-wide dips (2018 -29%, 2022 -9%).

### 2. `evolve_ibs_sized_broad` (same sizing, universe adds country and bond ETFs)
- Hypothesis: the same short-term liquidity reversal should hold in country and bond ETFs, giving more independent bets.
- Grid: as test 1, universe = broad (wide + 16 country ETFs + 9 bond ETFs).
- OOS: **Sharpe 0.21, CAGR 2.8%, vol 28%, maxDD -70%, corr_spy 0.47, beta 0.75, alpha -4.0%/yr. Folds positive: 8/14.**
- Average OOS gross: 2.04x; invested on 83% of days.
- Verdict: **no**. The extra ETFs did not add independent bets. They added beta (2020 +65%, 2022 -48%, 2018 -33%),
  and the trend filter does not stop the bond and country dips from falling together. Country and bond ETFs do not
  show the diversification the economic story implied.

### 3. `evolve_book_broad_tom` (combined book: broad IBS sized first, TOM SPY fills the unused gross up to G)
- Hypothesis: IBS and turn-of-month are different triggers, so a book that gives IBS priority and lets TOM use only the
  leftover gross should raise average exposure without adding leverage beyond G.
- Grid: entry {0.1, 0.2} x target {15%, 25%} x total gross cap G {1.0, 2.0} (8 combos).
- OOS: **Sharpe 0.34, CAGR 5.9%, vol 20%, maxDD -58%, corr_spy 0.50, beta 0.59, alpha -0.6%/yr. Folds positive: 8/14.**
- Chosen params: G = 1.0 in 2010-2014 and G = 2.0 later. Average OOS gross 1.50x; invested on 87% of days.
- Verdict: **no**. The book is worse than either sleeve on its own. The IBS sleeve's drawdowns fall in the same years
  as the TOM and SPY exposure (2018, 2022), so combining them adds drawdown rather than diversification. The
  walk-forward chose G=2 for most years, which is the most levered setting.

## What the round tells us
- Sizing is the wrong lever. The round-1 IBS edge (alpha about 2%/yr at about 10% gross) does not scale: multiplying its
  exposure by 10x adds beta and drawdown, not Sharpe. The round-1 strategy-level vol target lost for the same reason.
- Universe expansion to country and bond ETFs hurt, and the trend filter did not fix it.
- The turn-of-month SPY sleeve did not add value inside the book. It was never tested on its own at the same gross cap.
- Nothing reached the bar (CAGR about 12%, Sharpe clearly above SPY's 0.74, corr_spy below 0.5). Best OOS Sharpe here is
  0.42 with corr 0.46, and that candidate also has maxDD -50%.

## Caveats
- Only 3 of 6 evaluate calls were used. I stopped because all three results are clearly negative and a further run
  would be tuning, not an economic change. I did not test a fixed gross-1x IBS book with the round-1 equal-share sizing
  beside the TOM sleeve as a separate sleeve evaluation, nor a sizing that is correlation-aware.
- Sizing used 40-day trailing vol and a 1.0 cap per name, both fixed (not in the grid). A different lookback could change
  the sizing, but the mechanism (correlated dips) would be the same.
- ETFs only, no stocks, so survivorship bias is not a factor. Costs follow the harness (2bp ETF, 4bp country and commodity).

## Verdict
No edge that survives scaling. The IBS signal is real at low exposure (round 1), but it does not become a 12% strategy
by per-trade sizing, a wider ETF universe, or a combined book. Nothing here is deployable.

Best candidate by OOS Sharpe: `evolve_ibs_sized_wide` (Sharpe 0.42, CAGR 8.2%, maxDD -50%, corr 0.46, 11/14 folds positive).
This is not a candidate. Its OOS series is `oos/evolve__evolve_ibs_sized_wide.parquet`.
