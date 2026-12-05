# Carry candidates: results (2026-12-04)

Pre-registration: `PREREGISTRATION.md` (committed before any return was computed; three dated amendments, each made on
development data before the matching holdout was run). Code: `basis_carry.py`, `levetf_pair.py`, `blend_check.py`. Raw results:
`results_*.json`. Each holdout was run once; the files were regenerated afterwards only to change the trial count used in the
deflated Sharpe (returns identical, checked).

**Bottom line.** Three carry premia were measured and none beats SPY. The CME basis (A) and the leveraged-ETF pair short (B)
are small and fragile. Perpetual funding carry (C), the lead that had been blocked, is larger on Hyperliquid in 2023-25 but
fell to about T-bills in 2026 and is not executable by a US person; on Deribit it fails outright. Nothing advances to paper
trading. The 12% goal is not reachable from carry at these sizes.

## C. Perpetual funding carry (added 2026-12-05 after the exchange hosts were allow-listed)
Long spot, short the perpetual, collect funding, 1.25 capital base, no interest on exchange balances, costs 60 bp per round
trip plus re-hedge fee. Excess over T-bills, per year, holdout 2023-01 to 2026-12-05 (dev 2019-2022 for reference).
Bybit and Binance refuse US requests and OKX keeps only about 3 months of funding history, so only Deribit and Hyperliquid were used.

| variant | Deribit dev 2019-22 | Deribit holdout | Hyperliquid 2023-26 (funding only) | HL by year 2023 / 24 / 25 / 26 YTD |
|---|---|---|---|---|
| BTC always-on | +3.7% | -0.8% | +5.6% | +3.8 / +13.1 / +3.4 / -0.5 |
| ETH always-on | +1.0% | -2.4% | +5.3% | +6.9 / +11.1 / +1.0 / -0.7 |
| BTC+ETH always-on | +2.4% | -1.6% | +5.4% | +5.3 / +12.1 / +2.2 / -0.6 |
| BTC+ETH gated (7d funding - bills >= 2%) | +4.6% | -2.5% | +2.6% | +4.6 / +9.9 / -1.1 / -4.4 |

- Deribit holdout fails the pre-registered rule on every variant (net excess between -0.8% and -3.3%, 0 or 1 of 4 positive
  years). Gross funding on Deribit was only 6.2% (BTC) and 4.7% (ETH) a year against bills of 4-5%, so after the 1.25 capital
  base and costs nothing is left. The 7-day funding gate lost money on both venues in the holdout; in development it had looked
  best (Sharpe 2.7 to 3.3), which is exactly the kind of in-sample result the holdout is for.
- Hyperliquid pays about 14% a year gross (it sits at its 0.01%-per-8h floor about half the time), so the same rule would pass
  there (+5.4% excess, 3 of 4 years, tiny drawdown). Caveats that matter: the perpetual-minus-spot price component could not
  be measured there and is set to zero; the deflated Sharpe (about 1.0) is meaningless for that reason; the premium was front-
  loaded (12% in 2024) and in 2026 gross funding fell to 5.6-5.8% against 3.7% bills, which is -0.6% after the 1.25 base and costs.
- Neither venue serves US persons, and venue failure (FTX in 2022) and smart-contract risk are not in the numbers. This
  measured whether the premium exists, not a plan derek can execute.
- Development on Deribit showed 2022 as the one losing year (-5.8% BTC): the hedge component (perp-index dislocation) cost
  more than funding paid, and the worst single day was -5.2% in always-on BTC.

Trial accounting for C: 12 (6 variants on Deribit, 6 on Hyperliquid); study total 35, project total 475.

## A. CME BTC/ETH futures basis carry (long spot, short front-month future, roll monthly)
Excess return over T-bills, net of costs, on capital = spot 1.0 + 0.35 margin buffer. Contract expiry assumed last Friday of month.

| variant | dev 2021-23 | holdout 2024-26 | holdout by year (2024 / 2025 / 2026 YTD) | holdout hit rate |
|---|---|---|---|---|
| BTC always-on | +1.05%/yr | +1.91%/yr | +3.5% / +1.6% / +0.4% | 86% |
| ETH always-on | +1.51% | +2.09% | +3.7% / +2.1% / +0.2% | 83% |
| BTC+ETH always-on | +0.84% | +2.00% | +3.6% / +1.9% / +0.3% | 89% |
| BTC gated (basis-rf >= 3%) | +1.48% | +1.29% | +3.2% / +0.7% / -0.1% | 89% |
| ETH gated | +2.48% | +1.49% | +3.4% / +1.0% / -0.1% | 83% |
| BTC+ETH gated | +1.56% | +1.39% | +3.3% / +0.8% / -0.1% | 85% |

- Average annualised basis was 4-5% in development and 7.8-8.0% in the holdout, against T-bills at 2.3% and 4.3%. After the
  bill rate, the 1.35 capital base, futures and spot costs, the premium is 1-2% a year.
- Pre-registered pass rule (>= 2%/yr, hit rate >= 65%, positive in 2 of 3 years): BTC+ETH always-on (2.00%) and ETH always-on
  (2.09%) pass at the margin; BTC alone (1.91%) and every gated variant fail. The gate did not help out of sample.
- The premium is decaying: roughly 3.6% in 2024, 1.9% in 2025, 0.3% in the 2026 year to date. A pass on the 3-year average
  hides a trend toward zero. At a basis near T-bills there is nothing left to harvest.
- Return on capital is about T-bills plus 2%, roughly 6%, with low volatility. That is not a way to beat SPY.
- Deflated Sharpe on the per-cycle excess is high for always-on (0.78 to 0.99 against 475 trials) because the cycle series is
  very smooth, but the economic size is what matters here, not the statistical significance.
- Data caveat: futures (Yahoo, settle) and spot (Alpaca hourly, 15:00 Central) are not perfectly synchronous. Daily noise of
  0.7% in the futures-minus-spot return adds variance but no mean. The mark-to-market-at-expiry check (robustness only) is
  noisier and ranges from -1.4% to +0.4%/yr on the always-on holdout variants: it does not contradict a 0 to 2% premium.
- Process note: the first implementation gated and credited the same noisy entry-day basis, giving a spurious 100% hit rate;
  it was caught on development data and fixed with a one-day signal lag (amendment 1). Both runs count as trials.

## B. Short both legs of a daily-reset leveraged ETF pair, monthly reset to 0.5/0.5 short
Excess CAGR over cash at a borrow fee of 3% (headline), with the break-even fee. Proceeds are assumed to earn T-bills minus the
borrow fee; a retail account usually gets much less rebate, so read the 6% and 10% columns as the zero-rebate cases in 2024-26.

| pair | dev @1% / @3% / @6% | break-even fee (dev) | holdout @1% / @3% / @6% | break-even (hold) | holdout maxDD vs SPY -19% | worst month (hold) |
|---|---|---|---|---|---|---|
| SPXL/SPXS | +4.2 / +2.1 / -0.9 | 5.1% | +4.9 / +2.8 / -0.4 | 5.7% | -4% | -3% |
| UPRO/SPXU | +3.7 / +1.7 / -1.4 | 4.6% | +5.3 / +3.1 / 0.0 | 6.0% | -4% | -3% |
| TQQQ/SQQQ | +4.8 / +2.7 / -0.3 | 5.7% | +9.0 / +6.8 / +3.5 | 9.3% | -11% | -8% |

Pre-registered pass rule on the holdout at b = 3% (>= 3% excess, drawdown no worse than SPY, no month below -15%): UPRO/SPXU
(3.1%) and TQQQ/SQQQ (6.8%) pass, SPXL/SPXS (2.8%) fails by 0.2 points. The equal-weight average of the three passes at +4.3%.
Development Sharpe is 0.2 to 0.3, holdout 0.4 to 0.6 (SPY about 0.76 to 0.79). The pair is positively correlated with SPY
(0.37 dev, 0.49 holdout, beta about 0.2) because it earns more in calm and in violent chop than in a one-way trend; it
made +26% in March 2020. A fixed 80/20 SPY plus decay blend (`blend_check.py`) does **not** improve Sharpe or CAGR over SPY
(dev 0.75 vs 0.76; holdout 0.80 vs 0.79 with CAGR 15.5% vs 17.0%).

### B2: same rule on eight other pairs (pre-registered before any B2 return)
| pair | dev excess @3% | holdout excess @3% | break-even fee (hold) | holdout max drawdown | holdout worst month |
|---|---|---|---|---|---|
| TNA/TZA | +4.9% | +4.6% | 7.3% | -9% | -4% |
| UDOW/SDOW | +1.0% | +2.0% | 4.9% | -4% | -1% |
| SOXL/SOXS | +8.3% | +11.2% | 13.2% | **-64%** | **-49%** |
| FAS/FAZ | +4.8% | +1.3% | 4.2% | -6% | -2% |
| TMF/TMV | +0.9% | -0.8% | 2.2% | -2% | -1% |
| ERX/ERY | **-37% (wiped out Mar 2020)** | -2.3% | 0.7% | -8% | -2% |
| YINN/YANG | +6.5% | +11.6% | 13.6% | -15% | -7% |
| LABU/LABD | +12.5% | +12.8% | 14.7% | -13% | -5% |

Median pair is positive at b = 3% in both windows (dev +4.8%, holdout +3.3%), so the decay premium is not an S&P accident. But
the pairs with the largest numbers (SOXS, LABD, YANG, TZA) are the hard-to-borrow and highest-tail-risk ones, so the break-even
fee is the number to hold against a real borrow quote; ERX/ERY lost 100% in one month, and SOXL/SOXS fell 64% peak to trough
in the holdout. Survivorship: only funds that still trade are in the data. The mean excess is real; the left tail is what a
6-year back-test of one window cannot size.

**Verdict B.** A real, generic volatility-decay premium, but its net size is set by borrow and rebate terms I cannot observe,
it adds no Sharpe to SPY, and the pairs that look best carry blow-up risk. Not advanced.

## Trial accounting
A: 12 (6 circular + 6 amended). B: 3. B2: 8. C: 12. Study total 35; project total 475 including the 440 trials in `ledger.jsonl`.
Ledger Sharpe variance used for the project-wide deflation. No variant was dropped from the tables.

## What this says about the goal
No carry premium tested gets near SPY's ~14-17%/yr; they sit at T-bills plus 0 to 7% and the larger ones are decaying (CME basis
3.6% to 0.3%, Hyperliquid funding 12% to about 0 excess, 2024 to 2026). Combined with earlier work (pairs scrapped, prediction
markets empty, SPY + BTC/ETH trend as the only survivor, with a weak last twelve months), no tested strategy has shown an edge that
beats SPY out of sample on a risk-adjusted basis with high confidence. The only reasonable follow-up on funding is a forward
monitor: if gross funding on a venue derek can legally use rises well above bills again, the carry would be worth re-testing.
