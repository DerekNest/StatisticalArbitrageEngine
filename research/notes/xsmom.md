# xsmom: cross-sectional and dual momentum rotation (ETFs, monthly)

Agent: xsmom. Code: `strategies/xsmom.py`. Evaluate calls used: 5 of 8. Trials logged: 20 (4 + 4 + 8 + 4).

## Setup
- Signal at the close of each month-end t: `mom = close[t-21] / close[t-L] - 1`, L = 126 (6m) or 252 (12m). The most recent month is skipped.
- Top-k by `mom`, equal weight 1/k each. Weights are set only on month-end dates and held until the next month-end (cc mode, roughly 12 rebalances a year).
- Dual momentum adds an absolute filter: a selected asset with `mom <= 0` sends its slot to a fallback (cash at T-bill, or AGG).
- Universes: sector = XLB..XLY (9 ETFs); country = 16 EW* ETFs; global = SPY, QQQ, IWM, EFA, EEM, EWJ, VGK, TLT, IEF, LQD, HYG, TIP, EMB, GLD, DBC, VNQ.
- All ETFs, no single stocks, so survivorship bias is not a concern here. Stock momentum was not tested.

## Hypotheses
- Industry momentum (Moskowitz & Grinblatt 1999): sectors that won over the last 6-12 months keep winning next month.
- Country momentum (Asness, Moskowitz & Pedersen 2013): the same effect across countries.
- Dual momentum (Antonacci): relative winners are held only when their own trend is positive, which cuts crash exposure.

Literature check: one web search confirmed the Moskowitz & Grinblatt industry result and an independent replication of Antonacci's dual momentum (a South African dissertation, reporting lower drawdowns). The published Sharpe figures above are from memory, not verified. Faber's 10-month SMA paper was not found by the search and is not used here.

## Tests

| # | name | grid | OOS Sharpe | CAGR | maxDD | corr_spy | beta | alpha_ann | folds+ (/14) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | xsmom_sector_top | lb {126,252} x k {2,3} | 0.657 | 12.4% | -35.9% | 0.86 | 0.95 | +0.4% | 14 | beta, no alpha |
| 2 | xsmom_country_top | lb {126,252} x k {2,4} | 0.286 | 4.8% | -38.3% | 0.83 | 0.96 | -6.6% | 8 | fails |
| 3 | xsmom_dual_global | lb 252 x k {1,2,3} x fb {cash,AGG}, plus lb 126 x k {1,2} x AGG | 0.338 | 4.9% | -29.7% | 0.59 | 0.51 | -1.5% | 10 | fails |
| 4 | xsmom_sector_dual | lb 252 x k {2,3} x fb {cash,AGG} | 0.683 | 12.2% | -30.2% | 0.92 | 0.94 | +0.1% | 13 | beta, no alpha |

Test 4 is the best Sharpe, but it is a relabelled equity exposure: corr 0.92, beta 0.94, alpha about zero. The absolute filter reduced maxDD from -36% to -30%, and it did not add return or alpha.

Test 3 shows the correlation falls (0.59) when the set includes bonds and commodities, but the return is too low and the alpha is negative.

Yearly OOS returns for test 1 were positive in 14 of 14 years. Test 3 lost money in 2015, 2016, and 2018.

## Verdict
**None (no edge found).** The sector rotation produces a Sharpe of about 0.66 to 0.68, but it does this through equity beta (beta 0.94 to 0.95, alpha about 0). The brief's threshold is |corr| < 0.4, and no variant meets it with positive alpha. The country and global variants are weaker. The momentum effect as implemented on liquid ETFs appears absorbed in the market return over 2010-2023.

## Best candidate
`xsmom_sector_dual` (Sharpe 0.683, corr_spy 0.92). Not recommended as an independent strategy. It is useful only as a lower-drawdown equity overlay if the lead wants one.

## Not done
- Stock-level momentum (optional in the brief). Would carry survivorship bias. Skipped because the ETF tests already show no alpha.
- Vol-targeting to 12% (the leverage question). Skipped: leveraging a beta-0.95 strategy adds market risk, not alpha.
