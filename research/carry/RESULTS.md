# Carry candidates: results (2026-12-04)

Pre-registration: `PREREGISTRATION.md` (committed before any return was computed; three dated amendments, each made on
development data before the matching holdout was run). Code: `basis_carry.py`, `levetf_pair.py`, `blend_check.py`. Raw results:
`results_*.json`. Each holdout was run once; the files were regenerated afterwards only to change the trial count used in the
deflated Sharpe (returns identical, checked).

**Bottom line.** Both carry premia exist in the data and both are too small, too fragile, or too hidden-cost-dependent to
beat SPY. Nothing here advances to paper trading. The 12% goal is not reachable from carry at these sizes.

## What could not be tested
Perpetual-futures funding and exchange basis (Binance, OKX, Bybit, Deribit, Hyperliquid) are blocked by the environment proxy,
as are CoinGecko, DefiLlama, FRED and Stooq. This was the most promising lead and it is **untested**, not refuted.
It needs those hosts allow-listed (suggested: `fapi.binance.com`, `www.okx.com`, `api.bybit.com`, `www.deribit.com`,
`api.hyperliquid.xyz`). Funding on perps was historically larger than the CME basis found here.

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
- Deflated Sharpe on the per-cycle excess is high for always-on (0.78 to 0.99 against 463 trials) because the cycle series is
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
A: 12 (6 circular + 6 amended). B: 3. B2: 8. Study total 23; project total 463 including the 440 trials in `ledger.jsonl`.
Ledger Sharpe variance used for the project-wide deflation. No variant was dropped from the tables.

## What this says about the goal
Neither premium gets near SPY's ~14-17%/yr; both sit at T-bills plus 2 to 7%. Combined with earlier work (pairs scrapped, prediction
markets empty, SPY + BTC/ETH trend as the only survivor, with a weak last twelve months), the straight answer is that no
tested strategy has shown an edge that beats SPY out of sample on a risk-adjusted basis with high confidence. The one lead with
a plausible larger premium, perp funding, is blocked by network policy and is the sensible next step if derek allows the hosts.
