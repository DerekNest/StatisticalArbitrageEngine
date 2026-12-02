# Pairs / stat-arb rebuild: results (2026-12-02)

**Verdict: no edge. The 1.4 Sharpe is not legitimate, and nothing in this program beats it or the paper book.**
No configuration passed the finalist gate (net Sharpe >= 0.5 and >= 5 of 7 years positive), so the 2024+ holdout was
**not touched** and stays available for a future pairs-family finalist.

## Setup (all pre-registered in PREREGISTRATION.md before any run)
- Universe: point-in-time S&P 500 (fja05680 history), ~490 tradable names a day, incl. delisted names (SIVB, FRC, CELG...).
  99.6% of member-days matched to Alpaca daily bars. Liquidity filters on trailing data only.
- Search 2017-2023 OOS (2016 formation). Walk-forward parameter choice on prior data only. Truncation look-ahead check
  passes for every strategy.
- Fills: decision at close t, fill at next open (headline). Costs: spread estimate (floor 3 bp) + 1 bp adverse + fees,
  0.5%/yr borrow, hard-to-borrow names unshortable, crash delistings cost longs 100%.
- Spread check: 400 real NBBO samples. Half-spread at 09:36 median 7.5 bp (mean 11.3); at 15:59 median 1.2 bp.

## Results, 2017-2023 (Sharpe on daily net returns; SPY same period: Sharpe 0.76, 13.3%/yr)
| # | Strategy | Trials | Gross Sharpe | Net Sharpe | Years + | Note |
|---|---|---|---|---|---|---|
| G0 | Peer-residual reversal, zero cost, same-close fill | 1 | 0.94 | (gross gate) | 7/7 | Gate was gross >= 1.0: failed, so A and B families stopped. 2020 = 12.8% of the 3.5%/yr |
| 5 | Gatev distance pairs (control) | 1 | 0.18 | -0.34 | 3/7 | Matches literature (~0 net): harness calibrated |
| 8 | Share-class pairs (GOOG/GOOGL etc.) | 2 | 0.78 | -1.65 | 0/7 | Costs and borrow eat it |
| 9 | Overnight-gap residual fade, open-print proxy | 2 | 2.98 | -2.16 | 1/7 | Proxy fill flatters it |
| 10 | Same, real 09:35-09:40 VWAP fills | 2 | 0.20 | -3.21 | 0/7 | The 2.98 was opening-print bounce, not edge |
| B7 | Your design: Engle-Granger + half-life screen, fixed beta, z 2/0.5/4, point-in-time peers | 1 | 0.86 (0.96 same-close) | -0.53 | 3/7 | Gross ceiling < 1.0 even at zero cost |
| S | B7 with close-auction fills at measured 2.5 bp | 1 | | 0.48 | 3/7 | Best realistic case: 0.6%/yr at 1.3% vol |
| S | Residual reversal, close-auction, 2.5 bp | 1 | | 0.13 | 3/7 | |

Best realistic result (0.48): deflated Sharpe ~0.26 at 22 family trials (~0.05 counting all ~420 project trials);
PSR vs 0.5 = 0.48. Indistinguishable from a lucky draw.

## Why it fails
1. The ceiling is the gross edge. With zero costs and perfect same-close fills, the best daily equity stat-arb here is
   Sharpe ~0.95. No cost model can make net beat gross, so a net 1.4 is impossible in this design space.
2. The gross edges that exist live at horizons where turnover x spread exceeds them (reversal: 0.35 turnover/day).
3. The old 1.5 came from look-ahead (Kelly stats and thresholds fit on test folds, hindsight universe), not edge.

## Trial accounting
This program: 11 grid points + 2 sensitivity views = 13. Prior pairs-family pipelines: 9. N_family = 22.
Ledger: research/pairs_rebuild/ledger.jsonl (engine branch claude/project-thread-4zwpvp).

## What to do instead (proposals, not run)
- Keep the live paper book (75% SPY + BTC/ETH trend, holdout Sharpe ~0.9-1.0) as the core. It already beats SPY risk-adjusted.
- If a market-neutral sleeve is still wanted, the binding constraint is costs, so look where frictions protect the
  edge rather than in S&P 500 equities: crypto perp funding / basis carry, or cross-venue prediction-market arb.
- Do not paper-trade the 0.48 close-auction sleeve: 3/7 years positive and ~0.6%/yr is not worth the operational risk.
