# btc-updown-logger

Read-only data logger and paper-analysis tools for Polymarket's `btc-updown-5m-<ts>` and
`btc-updown-15m-<ts>` markets plus public BTC exchange feeds. **It never places an order and
needs no keys or wallet.** Only public market-data endpoints are touched:

| Source | Endpoint | Records |
|---|---|---|
| Polymarket CLOB | `wss://ws-subscriptions-clob.polymarket.com/ws/market` (REST `/book` 1 Hz fallback) | book snapshots, price changes, trades |
| Polymarket Gamma | `gamma-api.polymarket.com/events?slug=` | token ids, fee schedule, tick size, resolution |
| Coinbase | `wss://ws-feed.exchange.coinbase.com` (`level2_batch`, `matches`) | best bid/ask + sizes, trades |
| Binance.US | `wss://stream.binance.us:9443` (`btcusdt`, `btcusd`) | best bid/ask, trades |
| OKX | `wss://ws.okx.com/ws/v5/public` (`BTC-USDT-SWAP` bbo + trades) | best bid/ask, trades |

`binance.com` answers HTTP 451 from a US IP, hence Binance.US (thin: 5-10 s silences are normal);
OKX's perpetual is included as the venue most likely to lead spot.

## Running it

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e '.[dev]'
service/ctl.sh start      # launchd agent, wrapped in caffeinate -ims, restarts on failure
service/ctl.sh status     # same as: .venv/bin/python -m btcud status
service/ctl.sh stop       # stop it for good (until the next `start`)
.venv/bin/python -m btcud verify --minutes 30   # sanity checks on recent data
```

The agent is bootstrapped from this folder, so it survives closing the terminal and restarts if it
crashes, but it does not return after a logout or reboot. `service/ctl.sh install-login` copies the
plist into `~/Library/LaunchAgents` for that (undo with `uninstall-login`). `caffeinate -s` only
blocks system sleep on AC power, and closing a MacBook lid still sleeps it unless an external
display is attached: keep it plugged in and open.

## Data layout (`data/`, git-ignored)

`data/<stream>/<UTC day>.jsonl`, gzipped to `.jsonl.gz` once the day is over. `rx` is local
receive time in ns (`time.time_ns()`); the NTP offset measured at start and daily is in `health`.

* `pm`: one record per Polymarket message. Order-book changes are re-encoded compactly
  (`{"rx","src","ets","c":[[asset_suffix,"B"|"S",price,new_size,best_bid,best_ask],...]}`),
  trades and tick changes are verbatim (`"m": <raw message>`), book snapshots are verbatim
  every 30 s per token and truncated to the 5 best levels in between (`"trunc":5`).
  `src:"rest"` rows are the fallback poller and mark a window as degraded.
* `px`: exchange quotes `{"rx","x","t":"q","sym","bid","bsz","ask","asz","ets"}` and trades
  `{"rx","x","t":"tr","sym","p","q","sd"(taker side),"id","ets"}`. Sizes in BTC.
* `meta`: `market` records (slug, tokens, `feeSchedule`, tick size) and `resolution` records
  (`winner` is `up`/`down`, attached once Gamma reports final prices, typically 2-5 min after the end).
* `health`: connects, reconnects, errors, stalls, `gap` records (> 5 s without a message from a
  source) and `clock` offsets.

Expect roughly 10 GB/day uncompressed (the order-book churn is ~1,000 messages/s), about 1 GB/day gzipped.

## Analysis (offline, paper only)

```bash
btcud build-cache                    # one streaming pass: raw pm -> per-window arrays in results/cache
btcud leadlag --dev                  # exchange mid vs Polymarket Up mid at 0.1-10 s, by time and price level
btcud maker --dev                    # paper passive maker ladder grid, corrected significance table
btcud report                         # table of every variant ever logged with Holm p and deflated Sharpe
btcud holdout --ids <id1>,<id2>      # ONE-TIME evaluation of finalists on the locked holdout days
```

* Day-level chronological split: the last 20% of days (at least one, needs >= 5 days) are the holdout;
  no command except `holdout` reads them. `--dev` instead uses the first 80% of windows (any
  number of days), logs to `variants_dev.jsonl`, and is for plumbing checks only.
* Every evaluated variant (`results/variants.jsonl`) counts as a trial: Holm-adjusted p-values over the
  whole logged family, and a deflated Sharpe ratio using the Sharpe variance across all trials.
* `holdout` writes `results/holdout.lock.json` first and refuses to run again.
* Maker fills are conservative: full queue ahead at placement, only executed trades advance it,
  trades strictly through the price or a crossed book fill us, post-only rejection if marketable,
  maker fee 0, taker fee from the market's `feeSchedule` (`rate * (p (1-p))^exponent`).
* Lead-lag uses local receive times, so measured leads include each feed's own network latency.
