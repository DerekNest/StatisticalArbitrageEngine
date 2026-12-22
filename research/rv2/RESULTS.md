# rv2 relative-value round: results (2026-12-18)

**Verdict: no edge. 0 of 10 valid trials reached finalist status, so the 2024+ holdout was not run and stays
unspent for these families.** Pre-registration: `PREREGISTRATION.md` (committed before any return was computed,
plus three amendments). Ledger: `trials.jsonl`. Code: `code/`. Tests: `tests/test_research_rv2.py`.

Gates (dev window, all required): book Sharpe >= SPY + 0.15, CAPM alpha t >= 2, max drawdown within 10 points of
SPY. Deflated Sharpe is reported at the family trial count (`DSR fam`); at the project count (N = 705) no trial
is above 0.08.

## F1 Treasury auction cycle (2004-2023, IEF/TLT vs T-bills, 2 bp/side; book = 100% SPY + 1x sleeve)

| Trial | Book Sharpe (SPY 0.51) | Alpha t | Sleeve Sharpe net / gross | Sleeve ret/yr | Years + | DSR fam |
|---|---|---|---|---|---|---|
| T1 10y, IEF, short A-5..A-1, long A+1..A+5 | 0.54 | 0.91 | 0.22 / 0.47 | +1.1% | 14/20 | 0.70 |
| T2 10y, IEF, tight windows | 0.52 | 0.49 | 0.12 / 0.43 | +0.4% | 9/20 | 0.67 |
| T3 30y, TLT, as T1 | 0.61 | 1.62 | 0.36 / 0.47 | +3.5% | 14/20 | 0.81 |
| T4 all coupon auctions, duration-weighted, IEF | 0.52 | 0.48 | 0.12 / 0.50 | +0.4% | 11/20 | 0.67 |

The effect the paper describes is there in direction: TLT's average excess return is -5.5 bp/day on the five days
before a 30-year auction versus +2.7 bp on ordinary days (t = -2.3 for the difference; IEF around 10-year auctions:
-2.8 vs +2.1 bp, t = -3.1). But the post-auction recovery is not stronger than an
ordinary day (+4.1 bp), and being short bonds 5 days a month during a 20-year bond bull market costs the drift. Best
case T3 is a 0.36-Sharpe sleeve; it adds a little to SPY (0.61 vs 0.51) but alpha t 1.6 is not significant.

## F2 Preferred-stock relative value (2016-2023, long-only picks, weekly; book = SPY + 50% picks - 50% PFF)

Universe: 697 preferred series with Alpaca bars, including delisted and called series (the 2023 First Republic and
SVB preferreds are in), about 170 eligible per week after the $250k/day liquidity floor.

| Trial | Book Sharpe (SPY 0.69) | Alpha t | Max DD (SPY -34%) | Alpha vs preferred universe, gross / net of 15 bp | Turnover/yr | Book at 25 bp |
|---|---|---|---|---|---|---|
| P1 sibling discount z | 0.65 | -0.31 | -34% | +6.4% / -2.2% | 57x | 0.49 |
| P2 21-day reversal | 0.61 | 0.03 | -45% | +8.3% / +0.5% | 52x | 0.51 |
| P3 combo | 0.74 | 0.76 | -41% | +12.0% / +3.7% (t 1.05) | 55x | 0.61 |

This was the strongest *gross* signal of the round: the cheap-sibling and loser preferreds do outperform their peers
by 6-12% a year before costs, like the CEF discount effect. But the signal needs ~55x annual turnover, and real
spreads are wide. Measured on 147 sampled P3 picks at 15:55-16:00 ET (Alpaca SIP quotes): median half-spread
**10.9 bp, mean 21.1 bp, 90th percentile 35.7 bp**. So the pre-registered 15 bp was generous, and at realistic costs
the net alpha is roughly zero. P2 and P3 books also draw down more than SPY (-45% and -41%), failing that gate.

## F3 BDC discount to NAV: dropped (untestable)

BDCs only had to file XBRL financials from 2022. SEC's XBRL API therefore holds just annual NAVs for 2016-2020,
first filed in 2022-2023 as comparatives (ARCC's 2016-2019 NAVs are all `filed` 2023-02-07). With point-in-time
dating that leaves about one eligible BDC per day, so the three logged runs are marked invalid and no conclusion is
drawn. Testing it properly needs NAVs parsed from each 10-Q's HTML.

## F4 Earnings-announcement premium (Oct 2016-2023, PIT S&P 500; book = SPY + 50% basket - 50% SPY)

Predicted dates (last year's 8-K 2.02 session + 364 days) are good: the actual report landed inside the E1 window
67% of the time, and on the exact predicted day 45% of the time.

These are the corrected numbers. The first run read index membership 2-10 days ahead of the position and treated
SEC's UTC filing stamps as Eastern time (amendment 3). Fixing both moved every trial slightly lower (E1 book 0.43 to
0.42) and changed no verdict.

| Trial | Book Sharpe (SPY 0.68) | Alpha t | Sleeve gross return/yr | Years + |
|---|---|---|---|---|
| E1 window -5..+1 | 0.42 | -2.05 | -1.0% | 2/8 |
| E2 window -10..+1 | 0.50 | -1.84 | -0.7% | 1/8 |
| E3 window -2..+2 | 0.42 | -1.56 | -0.5% | 3/8 |

No premium in large caps in this period, even before costs. This fits round 2's PEAD result: announcement-related
anomalies look gone in S&P 500 names since 2016.

## What this adds to the project's picture

- Across ~700 variants, the only relative-value edges with a pulse are in retail-dominated, hard-to-arbitrage
  instruments (CEF discounts; preferred-sibling mispricing gross). In both, the gross edge is real but sits close
  to the cost of crossing the spread, so the result hinges on execution, not on the signal.
- Trial count: this round adds 10 valid trials (F1 4, F2 3, F4 3). Project total ~700.

## Ideas not run here (would need a new pre-registration)

- Preferreds with passive execution (limit orders at the bid on the cheap sibling): the gross 6-12% alpha only
  needs half the spread captured back to survive. This is an execution test, best done as a forward shadow log
  with real quotes, not a backtest.
- BDC NAVs from 10-Q HTML (about 1,600 filings) to make F3 testable.
