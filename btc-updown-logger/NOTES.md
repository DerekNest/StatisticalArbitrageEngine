# Resume notes (written 2026-12-04, Mac awake until about 17:50 UTC)

Everything is local on branch `feat/collector` (no remote). Nothing is pushed. The locked holdout
has NOT been run (`results/holdout.lock.json` does not exist). PR #8 on
`DerekNest/StatisticalArbitrageEngine` (branch `claude/btc-updown-logger`) is behind these commits;
pushing needs Derek's OK.

## State
- Collector: launchd agent `local.btcud.collector` (login agent installed). It survives terminal
  close and restarts after wake/login. Check with `service/ctl.sh status`. Data holes happen when
  the Mac sleeps on battery; the fix is `sudo pmset -a disablesleep 1` (Derek must run it).
- Rule: `spec/signal_v1.json` (frozen, hash-pinned by a test). Pessimistic fill trials:
  `spec/signal_v1_fills.json` (frozen the same way). Never edit either; create `signal_v2`.
- Logged trials (family `signal`, `results/variants_dev.jsonl`): 3 latency trials plus 9 fill-model
  trials, all on DEV windows (first 80% of windows). Nothing non-dev has been run.
- Forward paper log: `btcud paper-log [--hours N]` appends outcome-free rows (the displayed ask at
  several order arrival times and under each fill model) to `results/signal_forward.jsonl`. It
  is idempotent per window. Scheduled by `service/ctl.sh paperlog-start` (started 2026-12-04 at Derek's request): a
  15-minute launchd job (Derek has not approved a new standing job yet).
- Clock check: `btcud clock-check --dev` (about 12 min; scans raw files), output
  `results/clockcheck_dev.json` and `results/logs/clockcheck_dev*.out`.

## Dev results so far (386 five-minute windows, about 3 days, NOT valid for inference)
Net cents per share after the taker fee, 95% bootstrap CI, entries (fill rate of attempted orders):

| trial | net c/share | entries | fill rate |
|---|---|---|---|
| displayed ask, 0.25 s (primary) | +10.5 [+5.7, +15.3] | 382 | 1.00 |
| displayed, 0.20 s / 0.35 s (RTT + PM feed delay) | +10.7 / +10.3 | 382 | 1.00 |
| displayed, 0.5 s / 1.0 s | +9.9 / +8.2 | 381 / 378 | 1.00 |
| queue (trades since signal eat the level), 0.25 s / 0.35 s | +10.4 / +10.4 | 379 / 376 | 0.99 / 0.98 |
| competitor window 250 ms (level untouched), 0.25 s / 0.35 s | +6.5 [-3.7, +15.5] / +7.4 | 85 / 83 | 0.22 |
| competitor 500 ms, 0.25 s / 0.35 s | +0.9 [-12.5, +14.3] / -0.0 | 45 / 42 | 0.12 / 0.11 |
| competitor 1000 ms, 0.25 s | +7.9 [-12.8, +26.2] | 19 | 0.05 |

Clock check (382 signals): in Polymarket SERVER time the favored token mid moves +1.9c at the
Coinbase event time, +2.5c at +0.25 s, +5.0c at +1 s and +9.0c by +5 s; half the move takes a
median 1.0 s. So the lag is real, not only in our feed. PM websocket delay (rx - ets): median
54 ms around signals, p75 315 ms, p95 3.1 s (bursty). Coinbase delay about 0 +/- 100 ms. NTP offset
unknown within -6..+78 ms.
Baseline for the competitor model: at RANDOM times an ask level stays untouched for 250 / 500 /
1000 ms only 42% / 32% / 21% of the time (after signals: 22% / 12% / 5%), so that model is very
strict even without competitors; it is a lower bound on fills, not an estimate.

## Rules to keep
- Do not read outcomes of windows after the freeze into any decision; the forward log is
  outcome-free on purpose, because those windows will fall into the holdout.
- Holdout runs once, for one pre-named finalist: `btcud holdout --family signal --ids <id>`.
- Ask Derek before pushing, before the holdout, and before installing standing jobs.

## Next steps
1. Read the fill-model results in the project thread / `btcud report --family signal --dev`.
2. If the edge survives the pessimistic models, let data accrue, then ask Derek for the holdout.
3. Optional: a live order-latency probe (read-only GET timings to the CLOB, median 126 ms measured
   on 2026-12-04) and a live forward ask log inside the collector.

## Commands
```bash
.venv/bin/btcud status
.venv/bin/btcud signal --dev --fills        # about 12 min, loads Coinbase mids
.venv/bin/btcud report --family signal --dev
.venv/bin/btcud paper-log --hours 6
.venv/bin/ruff check src tests && .venv/bin/mypy --strict src tests && .venv/bin/pytest -q
```
