# Relative-value round 2 (rv2): pre-registration

Written 2026-12-18 before any strategy return in this round was computed. Requested by derek: "fix stat arb, make it
better, branch out using your own ideas and test."

## Why these four families

The project has logged ~690 variants. Daily S&P 500 pairs and residual reversal are dead (gross Sharpe ceiling ~0.95
before costs, `research/pairs_rebuild`). The only family that survived a holdout is the closed-end-fund (CEF) discount
z-score: a relative-value edge kept alive by retail ownership, thin trading and no arbitrage mechanism. This round tests
whether that kind of friction-protected relative value exists elsewhere, plus one documented supply-driven pattern in
Treasuries. None of the four families has been tested in this project before.

| ID | Family | Mechanism (why the edge could survive) |
|---|---|---|
| F1 | Treasury auction cycle | Dealers must absorb predictable supply; prices sag before coupon auctions and recover after (Lou, Yan & Zhang 2013, RFS). |
| F2 | Preferred-stock relative value | Retail-held, thin, unshortable on retail brokers; same-issuer series are near-twins in credit. |
| F3 | BDC discount to NAV | Same as CEFs: retail-held listed funds with a reported NAV and no creation/redemption. |
| F4 | Earnings-announcement premium | Stocks earn a premium around scheduled announcements (Frazzini & Lamont 2007; Savor & Wilson 2016). |

## Data and windows

- **Locked holdout: 2024-01-02 onward.** No price, return or signal dated 2024+ is read during dev. Finalists are run
  once on it. Auction dates and SEC filing metadata for 2024+ are calendar facts, but they are only loaded by the
  holdout script.
- F1: Yahoo adjusted closes for IEF, TLT, SPY, ^IRX (T-bill cash). Dev 2004-01-01 .. 2023-12-29. Auction calendar:
  TreasuryDirect / FiscalData `auctions_query` (notes and bonds, TIPS and FRNs excluded), 1,575 auctions 2003-2026.
- F2, F3: Alpaca daily SIP bars, active **and inactive** assets (delisted names queried with `asof`), dev 2016-01-04 ..
  2023-12-29. `adjustment=all` for returns, `adjustment=raw` for price-to-NAV.
- F4: PIT S&P 500 panel (`fresh-edges/round2/shared/data/daily.parquet`, includes delisted names) and 8-K Item 2.02
  events (`fresh-edges/round2/pead/data/events_raw.parquet`, 22,101 events 2015-10..2023-12).
- Survivorship: F2 universe is every Alpaca asset (active or inactive) whose symbol contains `.PR`. Alpaca's inactive
  list is incomplete for older delistings; I also probe the 2023 failed-bank series (FRC, SIVB, SBNY, PACW) by symbol
  and include any that return bars. The remaining bias (missing older calls/defaults) is reported, not fixed.

## Costs (per side, on traded notional)

- F1 ETFs: 2 bp. F4 S&P 500 stocks: 5 bp. F2 preferreds: 15 bp headline, 25 bp sensitivity. F3 BDCs: 10 bp headline,
  25 bp sensitivity. Shorts of liquid ETFs (PFF, SPY): 0.5%/yr borrow. Idle cash earns ^IRX; leverage pays ^IRX + 1%.
- I will measure real half-spreads from Alpaca quotes on a sample of F2/F3 picks before the holdout and report them.

## Trials (13 total, no tuning, no grid search)

### F1 Treasury auction cycle (sleeve trades IEF or TLT vs T-bills, 1x notional)
Day-level positions are set at the prior close; auction dates are announced in advance, so the schedule is known.
`A` = auction day. "Pre" days = the 5 trading days A-5..A-1, "post" days = A+1..A+5 (auction day itself flat).
- **T1**: 10-year note auctions (new and reopened), IEF: short on pre days, long on post days.
- **T2**: same as T1 with tight windows: short A-2..A (auction day included), long A+1..A+3.
- **T3**: 30-year bond auctions, TLT, windows as T1.
- **T4**: all coupon auctions (2, 3, 5, 7, 10, 20, 30y), IEF. Daily signal = sum over auctions of
  (+1 on post days, -1 on pre days) x term-duration weight (2y 1.9, 3y 2.8, 5y 4.6, 7y 6.3, 10y 8.5, 20y 14, 30y 19),
  divided by its trailing-252-day max absolute value (no look-ahead), clipped to [-1, 1].
  Where a pre window of one auction overlaps a post window of another the signals net.

### F2 Preferred relative value (long only, weekly, Monday signal at prior close, trade at Monday close)
Eligible: `.PR` symbol, >= 126 days of history, 20-day median dollar volume >= $250k, close >= $5.
Issuer = ticker root before `.PR`.
- **P1 sibling discount**: for issuers with >= 2 eligible series, x = log(total-return index) minus the issuer mean of
  the same; z = (x - 63-day mean of x) / 63-day sd. Long the 15 lowest z.
- **P2 21-day reversal**: 21-day total return minus the eligible universe equal-weight 21-day return. Long the 15 lowest.
- **P3 combo**: average of P1 and P2 cross-sectional ranks (P2 rank only where P1 undefined), long the 15 best.
- Books: sleeve = 50% picks long - 50% PFF short; book = 100% SPY + sleeve (financing on the long leg at ^IRX + 1%,
  short proceeds earn nothing extra). Also reported: long-only alpha vs the eligible-universe equal-weight index.

### F3 BDC discount to NAV (long only, weekly, same timing)
Universe: SEC registrants with 10-K/10-Q file numbers starting `814-` (BDCs) that report
`us-gaap:NetAssetValuePerShare`, mapped to Alpaca symbols (active or inactive). NAV known from the XBRL `filed` date
(next session after filing). Discount = raw close / latest known NAV - 1. Eligible: 20-day median dollar volume >= $1M,
>= 252 days of discount history.
- **B1**: z of discount over 252 days, long the 8 lowest z.
- **B2**: z over 126 days, long the 8 lowest.
- **B3**: B1 with liquidity floor $250k and 12 names.
- Book = 50% SPY + 50% picks (BIZD is not shortable on Alpaca). Also reported: alpha vs equal-weight BDC universe.

### F4 Earnings-announcement premium (stocks, PIT S&P 500 members)
Predicted date for each stock = date of its 2.02 8-K 357-371 calendar days earlier, + 364 days (only past events used).
- **E1**: hold from close of predicted day -6 to close of predicted day +1 (window -5..+1).
- **E2**: window -10..+1.
- **E3**: window -2..+2.
- Sleeve = equal-weight basket of all stocks inside their window minus SPY (1x), book = 100% SPY + 50% sleeve.

## Gates (same as round 2 of fresh-edges, dev window)

A trial is a finalist only if its book passes ALL of: Sharpe >= SPY Sharpe + 0.15; CAPM alpha t >= 2; max drawdown
within 10 points of SPY's. Deflated Sharpe is reported at N = 705 (project total incl. this round) and at the family
N, with assumed cross-trial Sharpe sd 0.40; it is reported, not gated, because at N = 705 on 8 years it requires a
Sharpe near 3 and no daily strategy in this project could ever pass it.

Holdout (finalists only, run once): pass if the book Sharpe beats SPY's over 2024-01-02..latest AND the sleeve's
net return is positive. A pass means "shadow-log it forward", not "trade it".

Every trial is appended to `research/rv2/trials.jsonl`.

## Amendment 1 (2026-12-18, before any F2-F4 return was computed; F1 had been run)
- F2 survivorship: Alpaca's bars endpoint serves delisted symbols that are missing from its asset lists (checked:
  FRC.PRH, FRC.PRK, SIVBP return bars to their last day). So the F2 universe is widened to every `ROOT.PR[A-Z]`
  symbol that returns bars, for every ROOT seen in the active or inactive `.PR` lists, plus SIVBP / SBNYP / PACWP.
- A symbol whose bars have a gap of more than 20 calendar days is split into separate securities at the gap
  (letter series are sometimes reused after a call).

## Amendment 2 (2026-12-18): F3 dropped as untestable
The first F3 run had a median of 0 eligible BDCs. Cause: BDCs were not required to file XBRL financials until 2022,
so SEC's XBRL API holds only annual NAVs for 2016-2020, first filed in 2022-2023 as comparatives (e.g. ARCC's
2016-2019 NAVs are all `filed` 2023-02-07). Point-in-time quarterly NAVs for the dev window would need parsing each
10-Q's HTML, which this round does not do. F3's three logged runs are marked invalid in trials.jsonl (they test
nothing) and F3 gets no holdout. Trial count for this round: 10 valid (F1 4, F2 3, F4 3).

## Amendment 3 (2026-12-22, after the F4 results were seen): F4 bug fixes
Found in review before the branch was pushed. No parameter changed; the original F4 records stay in trials.jsonl marked
`superseded`, and the re-runs are reproductions of E1-E3, not new trials.
- Look-ahead: S&P 500 membership was read 2-10 sessions after the position day. It is now read at the entry close.
- Timestamps: SEC `acceptanceDateTime` is true UTC, not Eastern wall time. It is now converted before the 16:00 cutoff.
