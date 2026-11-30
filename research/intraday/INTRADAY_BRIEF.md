# Brief for intraday research agents

Working dir: /home/user/StatisticalArbitrageEngine/research/intraday. Run code as
`cd /home/user/StatisticalArbitrageEngine/research/intraday && python3 -m strat_<yourname>` (file strat_<yourname>.py here;
never name a file after a stdlib module).

Data: 5-minute regular-session bars (09:30-16:00 ET), Alpaca SIP, split/dividend-adjusted, 2016-01-04..2023-12-29,
for SPY QQQ IWM DIA TLT GLD XLF XLE XLK XLU EEM HYG. Load ONLY via `from iharness import load, evaluate`.
`D = load()` gives D.open/high/low/close/volume/vwap (DataFrames: bar timestamps x symbols, tz America/New_York),
D.date (session date per bar), D.bar_of_day (0 = 09:30 bar ... 77 = 15:55 bar), D.last_bar (bool).
There is no 2024+ data on disk on purpose (locked holdout). Do NOT call any API or download anything.

The bar to beat: SPY buy & hold. Holding SPY only intraday (open to close) 2018-2023 lost money (Sharpe -0.15),
so a working intraday strategy must find a real effect. Interesting = OOS Sharpe > 0.8 after costs, ideally low correlation
to SPY. Be suspicious of Sharpe > 2: usually a bug or look-ahead.

## Hard rules
1. Read iharness.py first. Every result you look at must come from `evaluate(fn, grid, name=..., agent=..., hypothesis=...)`.
   It runs walk-forward (test years 2018-2023), costs (1 bp/side on SPY/QQQ/IWM/DIA, 2 bp on others), forces flat at the close,
   checks look-ahead by truncation, and logs every grid point as a trial. No private backtests to pick parameters.
2. Position at bar i may only use data up to and including bar i's close (use .shift() / rolling / groupby(D.date) carefully;
   a groupby-transform over a whole day such as day high/low or day mean LEAKS the future — use cumulative versions, e.g. cummax).
3. Budget: at most 6 evaluate calls, grids of at most 8 combos. Do not edit iharness.py, ledger, or other files.
4. Turnover kills intraday strategies: 1 bp/side means 100 round trips a year cost 2%. Prefer few trades per day.
5. Large grids are penalised (deflated Sharpe) later.

Workflow: research the published evidence (web search if available), write a one-sentence economic hypothesis, implement,
evaluate, scrap or evolve with an economic reason. Write notes_<yourname>.md (each test, hypothesis, OOS Sharpe/CAGR/maxDD/
corr_spy, folds positive out of 6, trades per day, verdict). Final answer to the lead: 5-10 lines: best candidate name,
OOS metrics, evaluate calls used, honest verdict.
