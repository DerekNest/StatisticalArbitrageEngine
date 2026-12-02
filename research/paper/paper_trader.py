"""Daily rebalancer for the 75% SPY + BTC/ETH trend sleeve on an Alpaca PAPER account.

Rule (frozen, from research/holdout_crypto.py): SPY 75% of equity; BTC and ETH each 12.5% of equity
when its daily close is above its 21-day simple moving average, else 0 (cash).
The sleeve signal refreshes weekly (every 5 NYSE trading days), as in the backtest.

Safety: refuses to run against anything but paper-api.alpaca.markets; default is --dry-run
(prints target orders only). Pass --execute to place paper orders. Keys from ALPACA_API_KEY /
ALPACA_API_SECRET env vars only. Appends one JSON line per run to paper_log.jsonl.
Run once per trading day after 15:50 ET (e.g. cron) so SPY trades near the close.
"""
from __future__ import annotations
import argparse, json, os, time, urllib.parse, urllib.request
from datetime import datetime, timezone

TRADE_API = "https://paper-api.alpaca.markets"
DATA_API = "https://data.alpaca.markets"
CORE, SLEEVE_EACH, SMA_N, REBAL_EVERY = 0.75, 0.125, 21, 5
COINS = {"BTC": "BTC/USD", "ETH": "ETH/USD"}
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_log.jsonl")


def _req(method, url, body=None):
    assert url.startswith((TRADE_API, DATA_API)), "paper/data endpoints only"
    h = {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_API_SECRET"],
         "Content-Type": "application/json"}
    data = json.dumps(body).encode() if body is not None else None
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=h, method=method), timeout=30) as r:
        return json.load(r)


def crypto_daily_closes(symbol, days=60):
    """Daily closes (UTC bars) on weekdays only."""
    # limit is well above the number of days requested: the API returns the OLDEST bars first, so a
    # tight limit would silently drop the most recent days.
    q = urllib.parse.urlencode({"symbols": symbol, "timeframe": "1Day", "limit": 10000,
                                "start": datetime.fromtimestamp(time.time() - days * 86400, timezone.utc).isoformat()})
    bars = _req("GET", f"{DATA_API}/v1beta3/crypto/us/bars?{q}")["bars"][symbol]
    assert not bars or datetime.fromisoformat(bars[-1]["t"].replace("Z", "+00:00")).timestamp() > time.time() - 3 * 86400, \
        "stale crypto data"
    # the backtest sampled crypto on NYSE trading days, so the 21-bar SMA spans ~21 weekdays: match it
    # (exchange holidays are ignored here, a small difference)
    # Use COMPLETED daily bars only: drop today's UTC bar, which is still forming. So at ~15:50 ET the
    # newest bar used closed at 00:00 UTC today, i.e. the live sleeve lags the backtest by about one
    # NYSE day. Holdout with that 1-day lag: 19.1% CAGR, Sharpe 0.90 (vs 20.7% / 0.98 with no lag).
    today = datetime.now(timezone.utc).date()
    done = [b for b in bars if datetime.fromisoformat(b["t"].replace("Z", "+00:00")).date() < today]
    return [b["c"] for b in done if datetime.fromisoformat(b["t"].replace("Z", "+00:00")).weekday() < 5]


def trading_day_count():
    """Number of NYSE trading days since a fixed anchor; used for the weekly refresh."""
    cal = _req("GET", f"{TRADE_API}/v2/calendar?start=2024-01-02&end={datetime.now(timezone.utc).date()}")
    return len(cal)


def target_weights(pos, equity, core=CORE):
    """Stateless: the sleeve refreshes on every 5th NYSE trading day (counted from 2024-01-02);
    on other days current crypto holdings are kept as they are."""
    w = {"SPY": core}
    n = trading_day_count()
    refresh = n % REBAL_EVERY == 0
    for coin, sym in COINS.items():
        if refresh:
            c = crypto_daily_closes(sym)
            in_trend = len(c) >= SMA_N and c[-1] > sum(c[-SMA_N:]) / SMA_N
            w[sym] = SLEEVE_EACH if in_trend else 0.0
        else:
            w[sym] = pos.get(sym.replace("/", ""), 0.0) / equity  # hold: no trade
    return w, refresh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true", help="place PAPER orders (default: dry run)")
    ap.add_argument("--core", type=float, default=CORE,
                    help="SPY weight (default 0.75, the frozen live rule). 1.0 = SPY core plus a margin-funded sleeve "
                         "(research/beat_spy). Must be in [0.75, 1.0].")
    a = ap.parse_args()
    if not 0.75 <= a.core <= 1.0:
        ap.error("--core must be between 0.75 and 1.0")
    acct = _req("GET", f"{TRADE_API}/v2/account")
    equity = float(acct["equity"])
    pos = {p["symbol"]: float(p["market_value"]) for p in _req("GET", f"{TRADE_API}/v2/positions")}
    w, refreshed = target_weights(pos, equity, a.core)
    orders = []
    for sym, wt in w.items():
        key = sym.replace("/", "")
        delta = wt * equity - pos.get(key, 0.0)
        if abs(delta) < max(25.0, 0.005 * equity):  # skip tiny trades
            continue
        side = "buy" if delta > 0 else "sell"
        o = {"symbol": sym, "notional": f"{abs(delta):.2f}", "side": side, "type": "market",
             "time_in_force": "gtc" if "/" in sym else "day"}
        orders.append(o)
        if a.execute:
            _req("POST", f"{TRADE_API}/v2/orders", o)
    rec = {"ts": datetime.now(timezone.utc).isoformat(), "equity": equity, "targets": w, "positions": pos,
           "orders": orders, "executed": a.execute, "sleeve_refreshed": refreshed}
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
