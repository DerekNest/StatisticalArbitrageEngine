# kalman: Kalman-filter dynamic-hedge pairs trading

Agent: kalman. Code: `strategies/kalman.py`. evaluate calls used: 2 of 8 (grid 12 each, 24 trials total).

## Hypothesis
Economically linked pairs (substitute or same-industry ETFs/stocks, sector ETF vs SPY) carry a
relative mispricing that a slowly-moving hedge ratio can isolate. Trading the standardised
Kalman innovation z-score should earn short-horizon mean reversion from liquidity-driven
dislocations, net of 2-5 bp per side.

## Design (causal)
- Pairs fixed a priori (16 pairs: EWA/EWC, XLE/USO, GLD/SLV, IEF/TLT, EWG/VGK, XLU/TLT,
  XLK/XLF/XLE/XLU vs SPY, XOM/CVX, COP/OXY, JPM/BAC, KO/PEP, GS/MS, DUK/SO).
- Kalman filter per pair on log prices, state [beta, alpha], random-walk transition with
  variance `delta*I`. Gain uses an EWMA of squared innovations (lambda 0.97).
- Signal z_t = e_t / sqrt(V_{t-1}), V = EWMA of e^2 (lambda 0.99). Standardising by the
  predictive variance was tried first and rejected in a smoke check: parameter uncertainty
  dominated it, so the z-scale depended on `delta` and entry thresholds were not comparable.
- Entry at |z| > entry, exit when z crosses back through +/- 0.5.
- Pair eligibility: trailing 252-day return correlation >= 0.5, read at month-end and applied
  from the next month. Ineligible pairs are closed. Threshold fixed, not tuned.
- Equal slots (1/16). Vol-targeted to 10% with `harness.vol_target`.
- Mode `cc`. Look-ahead check passed in both tests.

## Tests

### Test 1: `kalman_pairs_dynhedge` (dollar-matched legs)
- Legs +/-0.5 of slot (dollar-neutral per pair). Grid: delta in {1e-5, 1e-4, 1e-3} x entry in {1.0, 1.5, 2.0, 2.5}.
- OOS: Sharpe **-0.53**, CAGR -0.7%, vol 2.9%, maxDD -19.4%, corr_spy 0.08, beta_spy 0.01, alpha -1.7%/yr.
- Folds positive: **5 of 14**. Yearly range -5.5% (2013) to +5.1% (2023).
- Verdict: no edge. Dollar-matched legs leave the spread's drift unhedged relative to the
  beta used to define the spread.

### Test 2: `kalman_pairs_betahedge` (evolved: beta-sized legs)
- Motivation (economic, not fitted): the traded spread is log A - beta log B, so legs should
  be sized +1/(1+beta) in A and -beta/(1+beta) in B. Beta clipped to [0.2, 3]. Same grid and rules.
- OOS: Sharpe **-0.86**, CAGR -1.4%, vol 2.7%, maxDD -25.1%, corr_spy 0.18, beta_spy 0.03, alpha -2.7%/yr.
- Folds positive: **4 of 14**.
- Verdict: no edge, and worse than test 1. The per-pair dollar net is slot*(1-beta)/(1+beta),
  so this version is not dollar-neutral. It was not pursued further.

Stopped after two tests. A third variant would need changing the pair list, the eligibility
rule or the cost-sensitive trading rule, and each change would be a fit to these results.

## Best candidate
`kalman_pairs_dynhedge` (test 1, ledger entry). Reproduce with `hedge="dollar"` in `kalman_pairs`.
OOS Sharpe -0.53, 5/14 folds positive. Not a candidate.

## Caveats
- Stock pairs (XOM/CVX, COP/OXY, JPM/BAC, KO/PEP, GS/MS, DUK/SO) use today's survivors, so
  they are optimistic, not pessimistic. That does not rescue these results.
- Costs are small per trade (2 bp ETF, 5 bp stock per side), but the strategy trades often
  (in-position about 5% of days per pair, with many flips), so cost drag may still be a
  significant part of the loss. I did not decompose it, to avoid peeking.
- Kalman parameters: Q = delta*I, R and V are EWMA heuristics with fixed lambdas, not tuned.
- Before this run I looked only at z-score scale and in-position rates, and ran a smoke test
  that printed weight shape and gross. I did not compute any backtest metrics outside
  `evaluate`.

## Verdict
**None.** Neither the economically motivated pairs design nor its beta-hedged evolution shows
out-of-sample edge after costs in the walk-forward. Pairs/cointegration of this simple daily
form does not look like a source of alpha in this universe for 2010-2023.
