# pca family: factor / sector residual s-score stat-arb (agent: pca)

Code: `strategies/pca.py`. Ledger rows: agent `pca`, names below. Survivorship bias: all single stocks are today's large caps, so stock-level results are optimistic. Sector map is hand-built from GICS-style knowledge (T, VZ, CMCSA have no communication ETF in the universe and are excluded in sector mode).

Common design (all tests): W=252 daily close-to-close returns, refit at each month-end using only data up to that date, OU fit on the cumulative residual (AR(1)), s = (X - m)/sigma_eq, enter |s| > s_open, exit when |s| < s_close, positions equal-weight, dollar-neutral. kappa_min = 8.4 (Avellaneda-Lee threshold) unless stated. Mode cc.

## Test 1: sector_ou_sscore (evaluate 1 of 8)
- Hypothesis: stock residuals vs own sector ETF (beta-hedged in the ETF) over-revert after liquidity-driven shocks.
- Grid (6): s_open {1.0, 1.25, 1.5} x s_close {0.25, 0.5}.
- OOS: Sharpe -0.63, CAGR -2.0%, vol 4.6%, maxDD -26%, corr_spy 0.16, beta 0.04, alpha -3.4%/yr.
- Folds positive: 4 of 14.
- Verdict: no edge. Negative after costs.

## Test 2: pca_resid_sscore (evaluate 2 of 8)
- Hypothesis: residuals after top-k PCA eigenportfolios (market + industry factors) over-revert; factor- and dollar-neutral projection hedges the book.
- Grid (6): k {3, 5} x s_open {1.0, 1.25, 1.5}.
- OOS: Sharpe -0.28, CAGR -0.6%, vol 5.0%, maxDD -25%, corr_spy 0.17, beta 0.05.
- Folds positive: 5 of 14.
- Verdict: no edge. Negative after costs. The cross-sectional projection does not fix the sector model's problem.

## Test 3: sector_kappa_filter (evaluate 3 of 8)
- Hypothesis: residuals with slow mean reversion (kappa below about 17, half-life above about 10 days) cost more in turnover than they earn at daily frequency. A stricter OU speed filter should help.
- Grid (6): kappa_min {8.4, 17.3, 35} x s_open {1.25, 1.5}, sector model, s_close 0.5.
- Full-period grid Sharpes (2010-2023, in grid order): -0.66, -0.44, -0.49, -0.26, 0.31, 0.20.
- Walk-forward chose kappa_min 35, s_open 1.5 in every year 2010-2023.
- OOS: Sharpe 0.20, CAGR 1.4%, vol 2.2%, maxDD -7.2%, corr_spy 0.01, beta 0.00, alpha 0.4%/yr.
- Folds positive: 13 of 14. Skew 3.7, kurtosis 144.
- 2020 alone is +14.2%; 2021 is -6.6%. Other years are between about -0.7% and +5%, mostly small.
- Verdict: weak. The positive Sharpe is real in the sense that it is not beta, but it is thin: 2.2% vol, one year carries much of the mean, and the kurtosis means the Sharpe is fragile. It is far below the 0.8 bar. The 2020 concentration is a warning sign. I did not tune to 2020.
- Best candidate name: `sector_kappa_filter`.

## Not done (budget / judgement)
- Vol-targeting or leverage on the kappa-filtered book (lever only after the edge is confirmed).
- Weekly refit, intraday, or a time-based (not kappa-based) exit.
- A 2010-2023 cost sensitivity sweep. Costs in the harness are fixed; the strategy's turnover was not measured separately.

## Verdict
No edge from the factor-residual family as specified on daily data. Sector-residual and PCA-residual trading are both negative after costs. Only the strict-kappa sector variant is slightly positive OOS (Sharpe 0.20, 13/14 folds positive), with too little vol to matter and a result that depends on 2020. Treat as none to weak.
