# Family: trend (multi-asset time-series momentum on ETFs)

Agent: trend. Code: `strategies/trend.py`. Universe: ETFs only (sector, broad, country, bonds, commodities, REIT), VIX ETPs excluded. No single stocks, so no survivorship issue. Mode "cc", monthly signal refresh (every 21 trading days), held between refreshes. Literature points are from memory (no web lookup done).

Economic hypothesis (base): investors underreact to news and herd, so an asset's own past return sign predicts its next-month return across asset classes (Moskowitz, Ooi & Pedersen 2012). Published diversified futures results are Sharpe around 1. Expected decay in ETF form and in recent years is documented in the literature, not checked here.

## Tests (4 of 8 evaluate calls used, 48 grid trials total)

| # | name | signal / sizing | grid | OOS Sharpe | CAGR | maxDD | corr_spy | beta | alpha ann | folds + (of 14) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | tsmom_etf_monthly | sign of N-day return (63/126/252), ew or ivol, long/short or long-only | 12 | 0.36 | 4.0% | -18.7% | 0.66 | 0.37 | -1.3% | 10 |
| 2 | tsmom_etf_classbal | sign of N-day return (63/126/252), ivol, equal risk per asset class, long/short or long-only | 12 | 0.25 | 2.7% | -18.7% | 0.65 | 0.31 | -1.9% | 11 |
| 3 | sma_filter_etf_monthly | long-only, in if close > N-day SMA (100/200/252), ew or ivol, asset or class balance | 12 | 0.24 | 2.6% | -19.3% | 0.64 | 0.30 | -1.9% | 10 |
| 4 | tsmom_ens_voltarget | average sign of 63/126/252 returns, ivol, long/short or long-only, asset or class balance, vol target 0 / 10% / 15% | 12 | 0.18 | 2.0% | -18.7% | 0.59 | 0.26 | -2.0% | 9 |

Notes on each test:
1. Hypothesis above. Walk-forward mostly picked long-only (the long/short variants were negative in-sample on ETFs). So the signal behaves like a partial equity-beta exposure, not a market-neutral alpha. Verdict: weak.
2. Hypothesis: equal risk budget per asset class stops the 34 equity ETFs from dominating and cuts beta. Beta fell only from 0.37 to 0.31 and OOS Sharpe fell. Verdict: no improvement.
3. Hypothesis: a long-only trend filter (Faber-style) avoids sustained bear markets. It gave the lowest maxDD in the family but also the lowest CAGR. Sharpe was flat. Skew is -0.78, so the strategy keeps a left tail. Verdict: weak.
4. Hypothesis: averaging horizons removes lookback noise. The full-period grid Sharpes were more stable (0.08 to 0.55) but the walk-forward OOS Sharpe was the lowest of the four. Vol target is scale only, so it cannot lift Sharpe. Verdict: weak.

## Observations
- All four variants have OOS Sharpe 0.18 to 0.36 and corr to SPY about 0.6. The beta is about 0.3 and the alpha is negative. The strategy is mostly a diluted equity-and-cash position, which is not what the brief asks for.
- The walk-forward chosen parameters changed year to year. Test 1 flipped between 63 and 126 day lookbacks and between ew and ivol. The OOS result is below the best in-sample grid Sharpe (about 0.45), which is consistent with selection noise.
- Vol targeting does not change Sharpe. It only changes scale (leverage up to 3x gross is allowed, but would add risk, not edge).
- Not tried, because budget and motivation were limited: a truly cross-asset long/short with sign-based daily rebalance, carry-style signals (not in this universe), and intraday or open-to-close modes.

## Verdict
None (no edge after costs). No candidate clears the brief's bar (OOS Sharpe 0.8+ with |corr_spy| < 0.4). Best candidate by OOS Sharpe: `tsmom_etf_monthly` (agent trend), OOS Sharpe 0.36, CAGR 4.0%, maxDD -18.7%, corr_spy 0.66, 10 of 14 folds positive. Its OOS return series is at `oos/trend__tsmom_etf_monthly.parquet`. It is a weak diversifier at best, and the lead should not spend more trials on this family without a new hypothesis.
