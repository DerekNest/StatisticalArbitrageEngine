# Brief for research agents

Working dir: /home/user/StatisticalArbitrageEngine/research  (always `cd` there; run code as `python3 -m strategies.<file>` or `python3 strategies/<file>.py` with `sys.path.insert(0, ".")`).

Goal: find a daily-data trading strategy with REAL out-of-sample edge, after costs.
Target is roughly 12%/yr, but leverage (vol targeting up to 3x gross) is allowed, so what
really matters is out-of-sample Sharpe and alpha that is NOT just holding the stock market.
Benchmark to beat: SPY buy & hold walk-forward 2010-2023 = Sharpe 0.74, CAGR 13.0%, maxDD -34%.
A strategy with Sharpe 0.5 and beta 1 is worthless. A strategy with Sharpe 0.8+ and low
correlation to SPY (|corr| < 0.4) is interesting. Sharpe > 1.0 out of sample is rare; be suspicious.

## Hard rules (breaking these invalidates the whole project)
1. Read `harness.py` and `strategies/example_baseline.py` first. Use ONLY `harness.load()` for data.
   Do NOT download data, do NOT import yfinance, do NOT read anything in data/ directly.
   There is no data after 2023 on disk on purpose (it is the locked holdout).
2. Every backtest you look at must go through `harness.evaluate(...)`. It does walk-forward,
   costs, a look-ahead check, and logs the trial to ledger.jsonl. Do not compute your own
   in-sample backtests to "peek" and then pick parameters — that is cheating the trial count.
3. Do NOT edit harness.py, universe.py, ledger.jsonl or other agents' files.
4. Strategy weights at date t may only use data up to and including the close of t
   (mode "cc"/"co"/"oc"), or the open of t for mode "oc_gap". Use .shift()/.rolling() correctly.
   If evaluate raises LOOK-AHEAD, fix your code; never work around the check.
5. Budget: at most 8 `evaluate` calls total, and grids of at most 12 parameter combos each.
   Fewer, better-motivated tests beat many random ones. Each grid point is counted as a trial
   and penalised later (deflated Sharpe), so big grids hurt you.
6. Single stocks in the universe are today's survivors (survivorship bias). Results on stocks
   are optimistic; prefer ETFs where the idea allows. Say so in notes if you use stocks.
7. Do not tune to specific crisis years. Parameters must be chosen by the harness's walk-forward.

## Workflow
1. Research: think about (and, if a web search tool is available, look up) the published evidence
   for your strategy family: known effects, typical Sharpe, why it might still work or has decayed.
2. Write a hypothesis in one sentence (economic reason the edge exists).
3. Implement in `strategies/<your_family>.py`, evaluate, read the OOS result.
4. Scrap it or evolve it (a change must be motivated by an economic reason, not by fitting).
5. Write `notes/<your_family>.md`: each test, hypothesis, OOS Sharpe / CAGR / maxDD / corr_spy,
   folds positive (out of 14), verdict, and your best candidate's `name`.

Final answer to the lead: 5-10 lines: best candidate name, its OOS metrics, number of evaluate
calls used, and an honest verdict (edge / weak / none). Do not exaggerate.

Data object `d` (harness.Data): d.open/high/low/close/volume (DataFrames, dates x tickers,
split/dividend-adjusted), d.vix, d.vix3m (^VIX, ^VIX3M index levels; signal only, not tradable;
VIX3M starts 2007-12), d.rf (daily T-bill return). Tickers: see universe.py
(ETFs: sector, broad, country, bonds, commodities, REIT, SVXY/VIXY; ~120 large-cap stocks).
Many tickers start late (NaN before listing) — handle NaNs.
Helpers: harness.vol_target(w, d, target, lookback, mode) scales weights to a vol target causally.
