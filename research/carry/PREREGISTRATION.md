# Carry candidates: pre-registration (2026-12-04)

Written before any strategy return was computed. Two things were looked at beforehand, both data checks, not returns:
(1) which hosts are reachable, (2) on the 2021-2023 development window only, which clock time on the spot series best
matches the Yahoo CME close (correlation of daily returns), plus a one-off print of per-cycle entry basis on that same
window (this print is development-window data and is allowed under the rules below; it showed a small, noisy basis).

## Why carry
Directional edges were exhausted in ~440 logged trials (ledger.jsonl) and nothing beat SPY after costs except the
SPY + BTC/ETH trend allocation (reported, not fresh). A carry premium has an economic reason that does not depend on a
chart pattern: someone pays for leverage or for a constraint, and frictions (margin, borrow, capital lock-up) keep
others from arbitraging it away. We test whether that premium is large enough to survive costs at retail scale.

## Data limits (stated up front)
- Exchange funding-rate and perpetual-basis data (Binance, OKX, Bybit, Deribit, Hyperliquid) are **not reachable** from
  this environment (proxy refuses the hosts). The most promising crypto carry, perp funding, is therefore **not tested**.
  It needs those hosts allow-listed.
- Reachable: Yahoo daily CME futures (`BTC=F` from 2017-12, `ETH=F` from 2021-02), Alpaca spot hourly crypto (from
  2021-01), Yahoo ETFs, `^IRX` for the cash rate.
- Yahoo gives a continuous front-month series with no contract label. Contracts are assumed to expire on the last Friday
  of each month (CME monthly rule) and Yahoo is assumed to roll at expiry; spot is sampled at 15:00 Central, the hour that
  maximised return correlation with the futures close on 2021-2023.
- Holding both legs on the same clock is imperfect: residual daily noise of the futures-minus-spot return was 0.7% in
  development. This inflates measured variance, not the mean. Reported Sharpes are therefore conservative for carry A.

## Splits (fixed now, by dataset)
| candidate | development (free to look) | holdout (look once, after code is frozen) |
|-----------|-----------------------------|-------------------------------------------|
| A: CME basis carry | 2021-01-01 to 2023-12-31 | 2024-01-01 to 2026-12-04 |
| B: leveraged-ETF pair short | 2010-01-01 to 2023-12-31 | 2024-01-01 to 2026-12-04 |

Both datasets are new to this project. The project-wide equity/crypto price holdouts were spent on 2026-11-30, so the
2024+ window here is **fresh for these specific series and rules but not fresh for market regime knowledge**: we already
know SPY and BTC rose in 2024-2026. A hedged carry is nearly direction-neutral, which limits that contamination, but not to
zero. The only fully clean test is forward paper trading.

## Candidate A: CME bitcoin/ether futures basis carry (cash-and-carry)
Economic reason: leveraged longs pay a premium to hold futures instead of spot; the arbitrage needs spot inventory,
futures margin and a monthly roll, so spreads can persist above cash.
Rule (no fitted parameter): long spot, short the front-month CME future, entered on the first CME trading day after each
expiry and held to expiry (cash-settled), then rolled. Realised carry per cycle = F0 / S0 - 1 (convergence at expiry
assumed; a mark-to-market check with the actual expiry-day marks is reported as robustness).
Variants, 6 trials in total:
- Coins: BTC, ETH, 50/50 BTC+ETH.
- Entry rule: always-on, or only when the annualised basis minus the T-bill rate is at least 3% (one fixed threshold, not
  searched). Otherwise cash at the T-bill rate.
Frictions: futures 3.5 bp per side applied once per roll (entry; expiry is cash-settled), spot 10 bp per side applied once
at the start and end of each continuous holding spell, capital base 1.35 (spot 1.0 plus 0.35 futures margin buffer held
in T-bills; margin buffer is not scaled when it would be insufficient, flagged as a risk), no borrow.
Reported per cycle: net excess return over T-bills on capital, annualised; hit rate; per-cycle Sharpe; yearly table.
Pass rule on the holdout: net excess over T-bills >= 2%/yr on capital **and** hit rate >= 65% of cycles **and** 2024-2026
subperiod positive in at least 2 of 3 calendar years. Pass means "a small real premium", **not** "beats SPY": at a basis
of a few percent this sleeve cannot reach the 12% goal alone, and we say so regardless of outcome.

## Candidate B: leveraged-ETF volatility-decay harvest (short both legs of a bull/bear pair)
Economic reason: daily-reset leveraged funds lose roughly L(L-1)/2 times variance per year to compounding, in both
directions, and charge fees and financing; the short seller who holds both legs collects that and pays borrow. Hard-to-
borrow fees and the tail of a gap move are the frictions that keep it from being free.
Rule (fixed, no fitted parameter): at the first trading day of each month set short weight 0.5 in the bull fund and 0.5 in
the bear fund (gross 1.0, net about 0); weights then drift until the next rebalance. Short proceeds earn the T-bill rate
minus a borrow fee b applied to short notional. Slippage 5 bp per side on each rebalance trade. Three pairs, 3 trials:
SPXL/SPXS, UPRO/SPXU, TQQQ/SQQQ (each pair uses its own history from launch; pairs are reported separately and as an
equal-weight average).
b is **not** observable here (no borrow-fee feed). Results are reported on the fixed grid b in {1%, 3%, 6%, 10%} per
year, which is a sensitivity table, not a tuning grid; the headline uses b = 3%, chosen now. The break-even b at which net
excess return over cash hits zero is also reported.
Pass rule on the holdout at b = 3%: net excess over cash >= 3%/yr **and** max drawdown no worse than SPY's over the same
window **and** no single month worse than -15%. Left-tail checks (worst month, worst day, drawdown) are reported
regardless, because a short position in leveraged funds can lose far more than it can win in a gap.

## Trial accounting
Candidate A: 6 trials. Candidate B: 3 trials. Prior ledger: 440. Deflated Sharpe is reported for N = 9 (this study) and
N = 449 (whole project). A carry premium that has a stated economic reason is judged mainly on the first, but if it only
clears the first the verdict is "plausible, not proven".

## Decision rule
Each candidate is "advanced to forward paper testing" only if it passes its holdout rule; otherwise it is scrapped and the
reason is stated. Nothing is pushed or opened as a PR without derek's approval.

## Amendments (dated; each made on development data before the corresponding holdout was run)
1. 2026-12-04, candidate A: first implementation read the entry signal and executed on the same day's marks. On
   development data the gated variants showed a 100% hit rate, which is circular: the futures and spot marks are about an
   hour apart, so the measured basis has independent daily timing noise, and gating on it then crediting it as profit selects
   noise. Fix: the signal is read on the first trading day after expiry and the trade executes on the next trading day.
   The circular first run is kept in `dev_notes/results_basis_dev_circular_lag0.json` and its 6 variants are counted as
   trials (A is therefore 12 trials, not 6). Total trials for this study: 15.
2. Mark-to-market carry (using actual expiry-day marks) is reported but is noisier than the ex-ante carry because the
   futures settle at 4 pm London and the spot sample is at 3 pm Central; it is a robustness line, not the pass metric.

## Candidate B2: replication of B on other leveraged pairs (added 2026-12-04, before any B2 return was computed)
B showed excess return only at low borrow fees and only on three S&P/Nasdaq pairs, which share one underlying driver.
To tell a generic decay premium from an S&P/Nasdaq accident, the identical rule (monthly reset to 0.5/0.5 short, 5 bp
slippage, borrow grid {1,3,6,10}%, headline b = 3%) is applied to eight pairs chosen now, by a liquidity and variety
criterion, not by looking at results: TNA/TZA (Russell 2000), UDOW/SDOW (Dow), SOXL/SOXS (semis), FAS/FAZ (financials),
TMF/TMV (20y Treasuries), ERX/ERY (energy), YINN/YANG (China large caps), LABU/LABD (biotech). Same development and
holdout windows as B (each pair uses its own history from launch). 8 more trials: total trials for the study, including
the 12 for A (6 circular + 6 amended) and 3 for B, is 23.
Interpretation rule: B2 counts as supporting a generic decay premium only if the median pair has positive excess at
b = 3% in BOTH windows. These funds are usually harder to borrow than SPXS/SQQQ, so the break-even b is reported
alongside and is the number to compare with actual borrow quotes. Survivorship: only pairs that still trade are in the
data, so closed funds are missing (direction of bias unknown; stated, not corrected).
3. 2026-12-04, candidate B2 (made on development-window output, before any B2 holdout was run): ERX/ERY lost 99.7% of
   equity in a single day (2020-03-18) after a month of one-way oil moves, and the first simulation then "recovered" from
   near-zero equity, which no broker would allow. Rule added for every pair: the book is closed when equity falls below
   30% of its running peak, and the remaining equity then sits in T-bills. A pair that triggers this is a FAIL
   regardless of its CAGR. Core pairs (SPXL/SPXS, UPRO/SPXU, TQQQ/SQQQ) never came near the trigger; their results are unchanged
   (their holdout was already run once and is not re-run, only re-derived on dev for a code check).

## Candidate C: perpetual-futures funding carry (added 2026-12-05, before any funding return was computed)
Added after derek approved allow-listing the exchange hosts. Reachable: Deribit (hourly funding and index price since 2018,
plus hourly perpetual closes) and Hyperliquid (hourly funding since 2023-05). Bybit and Binance refuse US requests; OKX keeps
only about 3 months of funding history, so none of the three is used.
Only data-sanity checks (row counts, gaps, units) are allowed on the holdout window before the code is frozen.

Economic reason: leveraged speculators pay a periodic fee to hold long perpetual exposure; the arbitrage needs spot inventory,
margin and venue risk, so the fee can stay above bills. Perpetual funding is the largest crypto carry observed historically.

Rule (no fitted parameter): per coin (BTC, ETH), hold 1.0 notional long spot (index) and 1.0 short the perpetual,
rebalanced daily to equal notionals, collecting hourly funding paid by longs to shorts.
Daily P&L on notional 1 = (S1/S0 - 1) - (F1/F0 - 1) + sum of hourly funding over the day, with S the venue index price
and F the perpetual's hourly close at the same hour. Decisions at 00:00 UTC use only earlier data.
Variants, 6 trials per venue:
- Coins: BTC, ETH, 50/50.
- Entry rule: always-on, or on only while the trailing 7-day mean funding rate, annualised, exceeds the T-bill rate by at
  least 2% (one fixed threshold); otherwise flat in bills.
Frictions: perpetual taker 5 bp per side (Deribit; 4.5 bp Hyperliquid), spot 25 bp per side, charged when a spell opens and
when it closes (60 bp per round trip), plus 5 bp times the absolute daily spot move for the daily re-hedge. Capital base 1.25
(spot 1.0 plus 0.25 margin buffer). Conservative interest convention: neither the spot nor the buffer earns anything at the
exchange, so excess return over bills = net carry / 1.25 - T-bill rate while on, and 0 while flat.
Splits: development from the first common data date to 2022-12-31 (includes 2021 high funding and the 2022 bear market);
holdout 2023-01-01 to the latest data, run once after the code is frozen. Hyperliquid, whose history starts 2023-05, is run
once on its own full window as a second-venue replication of the same six variants (it lies inside the Deribit holdout, so
it is a venue check, not a new window). Trials: 6 (Deribit dev) + 6 (Hyperliquid) = 12; study total 35; project total 475.
Pass rule on the Deribit holdout: net excess over bills >= 3%/yr, daily-excess Sharpe >= 1, worst peak-to-trough in the
strategy's own equity no worse than -10%, and positive excess in at least 3 of the 4 calendar years 2023-2026.
Reported regardless: worst day, tracking error of the hedge, share of funding paid by the longs, and the share of total carry
earned in the best calendar year.
Unpriced risks stated now: venue failure (FTX 2022), liquidation of the short when the buffer is too small after a sharp rally,
and legal access: Deribit and Hyperliquid do not serve US persons, so this measures the premium, not an executable plan for
derek. A US-legal route (for example CME futures, which candidate A already measured) has much lower carry.
4. 2026-12-05, candidate C, made before any funding return was computed: Hyperliquid returns only its latest 5000 hourly
   candles, so its perpetual price series covers about seven months, not 2023-05 onward. For the Hyperliquid replication the
   perpetual-minus-spot price component is therefore set to zero and only funding, trading costs and the re-hedge fee are
   modelled (spot from Alpaca hourly). It replicates the funding premium, not the full hedged P&L. Deribit uses the full
   price component. Two further timing conventions fixed in code before running: an hourly row covers the interval ending
   at its stamp, and the day-D gate signal is the trailing 7-day mean at the 00:00 stamp of D.
