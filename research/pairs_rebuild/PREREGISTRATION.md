# Pairs / stat-arb rebuild: pre-registered plan (written 2026-12-02 17:15 UTC, before any backtest)

Merged from two independent planning passes (universe/signals; validation/costs). Nothing below may change after results are seen
without being logged as a new trial.

## Data and universe
- Prices: Alpaca daily SIP bars, adjustment=all, 2015-12 to now, every S&P 500 member since 2015-06 (asof = last membership date, so delisted and renamed names are included).
- Membership: fja05680/sp500 point-in-time history, as of prior month-end, applied from the next trading day.
- Filters (causal, month-end): adjusted close >= $5, 60-day median dollar volume >= $25M; drop the less liquid of same-issuer share classes.
- Event filter: a name with |1-day return| > 20% in the last 20 days is not held (deal / spin-off / bad-adjustment proxy).
- Search window: OOS 2017-01-01 .. 2023-12-31 (2016 = formation only). Holdout 2024-01-01 .. now: never loaded during search.

## Execution and costs
- Decision at close t. Headline fill: open t+1, held open-to-open. Robustness: fill at close t+1. Same-close fill only as a gross upper bound (gate G0).
- Per-side cost = max(3 bp, Abdi-Ranaldo 60-day half-spread, capped 25 bp) + 1 bp adverse selection + 0.15 bp fees (sell-side SEC/TAF averaged). Also run legacy flat 5 bp; finalist must pass the worse.
- Borrow 0.5%/yr general collateral. Hard-to-borrow proxy = not shortable: price < $5, > 50% below 52-week high, top decile 60-day vol in the universe, or < 252 trading days of history.
- No interest on idle cash in base case.
- Delisting mid-position: exit at last close; if trailing 20-day return < -40%, longs take an extra -100%, shorts get nothing extra and pay 1%. Non-terminal gaps are forward-filled.

## Walk-forward
- Every strategy's internal fits (peers, betas, vol) use rolling trailing data only; truncation look-ahead check must pass.
- Param selection per test year 2017..2023: best excess Sharpe on all prior OOS-eligible data; 2017 uses the first grid point (pre-registered default).

## Pre-registered configs (19 grid points; each grid point logged as a trial)
| # | Config | Grid | Kill |
|---|---|---|---|
| G0 | Family A residual reversal, zero cost, same-close fill, L=5, H=5 | 1 | gross Sharpe < 1.0 → stop A and B |
| 1 | A base, open fill | L{3,5} x H{3,5} | net < 0.3 or < 5/7 years positive |
| 2 | A + inferred-news filter | 1 | < +0.15 vs #1 → drop filter |
| 3 | A, open-to-close component only | 1 | same |
| 4 | A scaled by lagged dispersion (cap 2x) | 1 | no gain or fatter left tail |
| 5 | Control: Gatev distance pairs 12m/6m, top 20, 2 sigma | 1 | > 0.8 net → suspect bug |
| 6 | B fast no-news divergence pairs, no coint gate | entry{2,2.5} | net < 0.3 |
| 7 | B + Engle-Granger p<0.05, half-life 3-20d | 1 | used to retire/keep the gate |
| 8 | C share-class pairs | lookback{20,60} | net < 0.3 or one pair > 50% of P&L |
| 9 | D overnight-gap residual fade, daily open proxy | gap{1.5,2.5} sigma | gross < 1.0 → no 5-min fetch |
| 10 | D with 5-min fills | 1 | net < 0.5 |
| 11 | Best A on top-1000 universe | 1 | only if A alive and data allow |
| 12 | Equal-risk blend of survivors | 1 | reported, not searched |

## Multiple testing
- N_family counts prior pairs-family pipelines (Kalman 2, sector/PCA 3, engine honest re-run 1, intraday pairs 3 = 9) plus this program's grid points. N_global adds the ~400 other-family trials. DSR at N_family >= 0.95 is the gate; PSR vs 0.5 reported.

## Finalist gates (search period, net)
- Sharpe >= 0.5 and >= 5/7 years positive to be a finalist at all; "legit 1.4" additionally needs DSR(N_family) >= 0.95, Sharpe >= 1.0 at 2x costs, >= 0.8 with t+1 close fills, |beta_SPY| < 0.05, top 5 pairs < 25% of P&L, parameter neighbours >= 70% of finalist Sharpe.
- At most 3 finalists go to the holdout, once. Holdout verdict bands: >= 0.8 consistent; 0.3-0.8 "real but not 1.4"; < 0.3 scrap.
- If no finalist, the holdout stays unspent for this family.

## Addendum (same session, still before any backtest)
- Share-class list for #8, fixed now: GOOG/GOOGL, FOX/FOXA, NWS/NWSA, UA/UAA, DISCA/DISCK, LEN/LEN.B, BF.A/BF.B, HEI/HEI.A, Z/ZG, LBTYA/LBTYK, LSXMA/LSXMK, CWEN/CWEN.A, BRK.A/BRK.B, LBRDA/LBRDK, FWONA/FWONK. Each pair needs both legs >= $5M 60-day median dollar volume. Cost floor 10 bp per side, borrow 3%/yr.
- Family A: decile long/short of the residual-reversal score, inverse-vol weights, each side 0.5 gross, short side rescaled for SPY-beta neutrality (ratio clipped 0.7-1.4). Peers: top-10 residual-correlation names after removing PC1 on 252 trailing days, refit at month-end.
- Family D: names with |gap z| > threshold faded open-to-close, longs and shorts each normalised to 0.5 gross, any net dollar hedged with SPY.
- Sharpe is reported at the strategy's native gross (<= 1.0). Leverage does not change Sharpe; a 10%-vol scaled CAGR is shown for comparison only.

## Addendum 2 (17:55 UTC, after #9 proxy result, before any #10 run)
- Measured NBBO on 400 random gap-event (name, day) samples from Alpaca SIP quotes: half-spread at 09:36 ET median 7.5 bp, mean 11.3 bp; at 15:59 ET median 1.2 bp, mean 1.7 bp. The AR estimator charges ~13.7 bp on both sides for these names, so it overstates the close side ~5x.
- #10 cost model therefore uses time-of-day costs: entry (09:35-09:40 VWAP) 11.3 + 1 adverse = 12.3 bp; exit at close 1.7 + 1 + 0.3 fees = 3.0 bp; SPY hedge 1 bp per side. Stress: 2x and flat 10 bp per side; finalist must keep Sharpe >= 1.0 at 2x.
- #10 grid = thr {1.5, 2.5} (2 trials, walk-forward selection), entry at the 09:35 5-min bar VWAP, exit at the official close.
