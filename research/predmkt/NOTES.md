# Prediction markets (Polymarket): favourite-longshot bias and simple rules

Status: research years only (markets with endDate and closedTime before 2025-01-01). The locked holdout (2025+) was NOT fetched or inspected. Kalshi was NOT tested (see "Limits").

## Hypotheses (stated before looking at results)
- H1 (favourite-longshot bias): contracts priced 5-15c win less often than their price; contracts priced 85-95c win more often. Economic reason: bettors overpay for longshots and lottery-like outcomes.
- H2: buying the favourite N days before resolution earns a premium (same mechanism, horizon-based).
- H3: fading large (>=10c) 3-day price moves close to resolution (overreaction to news).

## Dataset (`fetch.py`, `data/pm_markets.pkl`)
- Source: Polymarket gamma API (resolved markets, one page of 100 per month, sorted by volume, top 60 per month kept) and CLOB `prices-history` (daily, `interval=max`, `fidelity=1440`).
- Filters: binary; outcomePrices settled (>0.99 / <0.01); volume >= $10k; endDate before 2025-01-01 (guard in code refuses later `--end`).
- **Final: 1,052 resolved markets with daily price history.** By resolution year: 2022: 11, 2023: 336, 2024: 705. Median volume: ~$60k-$140k by fold.
- **Coverage gap (important):** the CLOB `prices-history` endpoint returns an empty history for nearly all markets resolving before ~Sep 2022 (checked: 2020-2021 and most of 2022 empty). So the usable window is effectively Sep 2022 to Dec 2024. The sample is also volume-biased (top 60 by volume per month), so it does not represent the long tail of thin markets.

## Calibration (YES price 7 days before resolution vs realised YES frequency, 2023-2024)
SE = sqrt(p(1-p)/n) on the realised frequency; ignores clustering by event, which makes it optimistic.

| YES price bin | n | implied (mean price) | realised | SE | realised - implied |
|---|---|---|---|---|---|
| 0-5c | 437 | 0.013 | 0.009 | 0.005 | -0.004 |
| 5-10c | 57 | 0.071 | 0.035 | 0.024 | -0.036 |
| 10-15c | 28 | 0.122 | 0.071 | 0.049 | -0.050 |
| 15-20c | 24 | 0.171 | 0.125 | 0.068 | -0.046 |
| 20-30c | 33 | 0.253 | 0.182 | 0.067 | -0.072 |
| 30-40c | 22 | 0.344 | 0.136 | 0.073 | -0.207 |
| 40-50c | 22 | 0.447 | 0.500 | 0.107 | +0.054 |
| 50-60c | 29 | 0.520 | 0.483 | 0.093 | -0.037 |
| 60-70c | 25 | 0.637 | 0.680 | 0.093 | +0.043 |
| 70-80c | 25 | 0.741 | 0.800 | 0.080 | +0.059 |
| 80-85c | 10 | 0.815 | 0.800 | 0.127 | -0.015 |
| 85-90c | 14 | 0.873 | 0.857 | 0.094 | -0.016 |
| 90-95c | 10 | 0.920 | 0.800 | 0.127 | -0.120 |
| 95-100c | 71 | 0.981 | 1.000 | 0.000 | +0.019 |

Reading: below 30c, realised is below implied in almost every bin (longshots overpriced, consistent with H1). The 85-95c favourite bins are too thin to say anything (n=24). The 30-40c bin is noisy. Over all research years at 1 day before end, the 0-5c bin (n=447) shows realised 0.7% vs implied 1.1%, the same direction; the 5-10c and 10-15c bins at 1 day are n=48 and n=16 and show realised 0%. The 5-30c pattern is the only one with a consistent sign; its size (2-7c) is about the size of a realistic round-trip cost.

Full tables: `calibration.json` (1d and 7d, all research years and 2023-2024).

## Rules tested (walk-forward, 2024 is the only fold with a training choice)
Costs: 2c round trip per contract (primary), 1c (sensitivity). Entry uses the last *completed* daily bar (no look-ahead). Hold to resolution. Kalshi fee code is in the harness but unused. ROI = pnl / price paid.

Walk-forward design: test year Y is chosen using markets resolved before Y. Fold 2023 has only 11 training markets (2022), so no grid point reaches the minimum of 30 trades, and fold 2023 has no walk-forward result for V1, V2 or V4. The fixed rules (V3) need no fit, so they are reported directly for both years.

| Variant | Fold | n | ROI/trade (2c) | SE | win | mean price | PnL/contract (2c) | note |
|---|---|---|---|---|---|---|---|---|
| V1 longshot NO, 5-15c, T-7d (walk-forward band from 4-band grid) | 2024 (chosen) | 49 | +2.9% | 3.2% | 96% | 0.914 | +2.5c | 1c cost: +3.9% |
| V1 same rule, fixed | 2023 | 36 | +1.5% | 4.3% | 94% | 0.911 | +1.4c | 1c cost: +2.6% |
| V2 favourite 85-95c, T-7d (band grid) | - | 24 total | -8.8% | 8.7% | 83% | 0.893 | -7.9c | no walk-forward choice in either fold (too few trades) |
| V3.1 favourite >50c, T-1d (fixed) | 2024 / 2023 | 92 / 94 | +5.7% / -11.5% | 4.4% / 6.0% | 91% / 76% | 0.86 / 0.81 | +2.9c / -7.5c | sign flips by year |
| V3.7 favourite >50c, T-7d (fixed) | 2024 / 2023 | 107 / 76 | +7.7% / -10.3% | 4.9% / 6.8% | 88% / 75% | 0.81 / 0.80 | +4.5c / -6.8c | sign flips by year |
| V3.30 favourite >50c, T-30d (fixed) | 2024 / 2023 | 96 / 52 | -3.4% / +11.9% | 6.0% / 7.3% | 78% / 88% | 0.78 / 0.79 | -2.1c / +7.1c | sign flips by year |
| V4 fade 3-day move >=10c, T-1d (walk-forward threshold from 5/10/20c grid) | 2024 (chosen 5c) | 68 | ROI not meaningful | - | 43% | 0.30 | +10.7c | selection used ROI; flawed for cheap contracts, see below |
| V4 same, fixed 10c | 2024 / 2023 | 42 / 42 | n/m | - | 40% / 19% | 0.28 / 0.24 | +10.3c / -7.2c | sign flips by year |

Notes on the V3 and V4 rows: favourite ROI flips sign between 2023 and 2024 at every horizon, which is the signature of noise or regime, not an edge. For V4 the per-trade ROI is dominated by contracts priced at 2-5c (one loss there is -100% ROI), so ROI is a bad selection criterion; PnL per contract is more meaningful, and it also flips sign by year.

Variant count: 6 named rule variants, 14 grid points (V1 4, V2 4, V3 three single points, V4 3). Plus one descriptive report (`report.py`, same rules, cost sensitivity, no new rules). A first run on 565 markets used `min_train_n=100`; no fold then had any training choice, so the sample was expanded to 1,052 and the threshold lowered to 30. Disclosed here because it is a procedural change made after seeing a result. Full log: `ledger.jsonl`.

## Verdict
- **Best rule (walk-forward):** V1, buy NO on YES prices of 5-15c, 7 days before resolution. Out-of-sample 2024 ROI +2.9% per trade after 2c costs (+3.9% at 1c), n=49, SE 3.2%, about 1 SE from zero. The same rule with no fitting gives +1.5% in 2023 (n=36, SE 4.3%). Per trade, that is about +2.5c per contract; per year, about 20-25 trades.
- **Statistically, this is not an established edge.** The strongest single fold (favourite T-7d, 2024) is only about 1.6 SE from zero, V1 is about 1 SE, the sample is about 85 trades for V1 alone, and trades cluster by event. The sign is positive in both years for V1, the only rule to show that, and it is the rule closest to the classic favourite-longshot bias.
- **H2 and H3 fail:** favourite holding rules flip sign between years, and the late-move fade has no stable sign.
- **Capacity (rough):** at 1% of each market's volume per order (a crude liquidity proxy, not an order book), V1's 85 trades could absorb about $0.5M of notional over 2023-24, which implies profit on the order of $5k per year at a 2c round-trip cost. Treat as an order-of-magnitude ceiling.
- **Overall:** weak / none. The one consistent sign (longshots overpriced) is in the right direction for the literature, but its size is comparable to the assumed spread, the sample is small, and the walk-forward has one selectable fold. Do not treat V1 as a tradable edge without (a) a real order-book spread and fee check, (b) a larger, all-venue sample, and (c) the holdout.

## Limits
- **Kalshi: not tested.** Kalshi historical settled markets from 2021-2024 sit deep in the `/historical/markets` pagination (the endpoint ignores time and series filters on the first pages and returns 2026 markets first). The deep pagination I attempted was refused by the auto-mode permission check, and I did not work around that. The Kalshi fee formula is in the harness (`_kalshi_fee`) but no Kalshi data was used.
- **Cross-venue price gaps: not testable.** Requires simultaneous historical quotes on both venues. Not done.
- **Pre-2022 Polymarket:** no price history from the CLOB endpoint, so the 2020-2022 markets (about 60 in the raw list) cannot be used. The GoldSky subgraph route in the reference code (`historical_ingest.py`) was not attempted.
- **Costs:** the 1c/2c round trip is an assumption. Holding to resolution crosses the spread once (entry only), so 1c may be more realistic. Polymarket trading fees were assumed 0 (true for most 2022-2024 markets; not verified).
- **Price data:** daily bars only. Entry prices are the last completed daily bar, which is up to 1 day stale at entry.
- **Holdout:** 2025+ markets were not fetched. `fetch.py` refuses `--end` after 2025-01-01. `pm_harness.evaluate(markets_df, rule_params)` is frozen for the lead's run.

## Reproduce
```
python3 -I fetch.py --start 2020-01-01 --end 2025-01-01 --per-month 60   # cached under cache/
python3 -I run_analysis.py      # calibration + walk-forward variants (logs ledger.jsonl)
python3 -I report.py            # fixed-rule per-year results, cost sensitivity -> results.json
```
