"""
End-of-day live execution via Alpaca Markets.

The live trader runs the SAME pair model as the backtester and walk-forward
(statarb.strategy) and the SAME sizing and circuit-breaker functions
(statarb.sizing). What it trades is therefore what was tested:

  - β is the screener's cointegrating coefficient at the last rescreen,
    held fixed until the next one; legs are dollar-hedged.
  - The z-score and regimes over the trading window are seeded with the last
    ``signal.zscore_seed_bars`` lookback bars, as in walk-forward folds.
  - With ``live.tune_thresholds`` the entry/exit/stop thresholds are tuned
    at each rescreen by the same nested procedure as a walk-forward fold.
  - Kelly sizing uses each pair's lookback signal statistics.
  - The drawdown monitor and the per-pair loss cap (realised + unrealised)
    match the backtester.
  - Open positions keep the model (β, thresholds) from the rescreen they
    were entered under, so a pair that drops out of the ranking still gets its exit signal.

SETUP (5 minutes):
  1. Sign up at alpaca.markets — free, no deposit needed for paper trading
  2. Switch to Paper Trading mode in the dashboard
  3. Go to API Keys → Generate New Key
  4. Set environment variables before running:

     $env:ALPACA_API_KEY    = "PKxxxxxxxxxxxxxxxxxxxxxxxx"      (PowerShell)
     export ALPACA_API_KEY=PKxxxxxxxxxxxxxxxxxxxxxxxx           (bash)

SCHEDULING (Windows):
  Task Scheduler → Create Basic Task → Daily → 3:50pm → statarb live

PAPER vs LIVE:
  cfg.live.paper_trading = True  → paper endpoint, fake money (default, always start here)
  cfg.live.paper_trading = False → live endpoint, real money (do NOT touch for weeks)
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from ..config import CFG, Config, SignalConfig
from ..sizing import (
    DrawdownMonitor,
    kelly_from_stats,
    pair_loss_breached,
    size_pair_legs,
    target_notional,
)
from ..strategy import (
    PairModel,
    fit_pair_model,
    forward_signals,
    lookback_signal_stats,
    screen_lookback,
)
from ..walk_forward import tune_thresholds
from .alpaca import LIVE_URL, PAPER_URL, AlpacaClient

log = logging.getLogger(__name__)

State = dict[str, Any]


# ---------------------------------------------------------------------------
# State persistence
# ---------------------------------------------------------------------------

def empty_state() -> State:
    return {
        "positions":     {},
        "last_rescreen": None,
        "equity":        None,
        "peak_equity":   None,
        "dd_halted":     False,
        "blacklisted":   [],
        "trade_log":     [],
    }


def load_state(path: str | Path) -> State:
    path = Path(path)
    state = empty_state()
    if path.exists():
        with open(path) as f:
            state.update(json.load(f))
    return state


def save_state(state: State, path: str | Path) -> None:
    with open(path, "w") as f:
        json.dump(state, f, indent=2, default=str)


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------

def fetch_prices(tickers: list[str], lookback_days: int) -> pd.DataFrame:
    import yfinance as yf  # network-only dependency

    end   = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    log.info(f"Fetching prices for {len(tickers)} tickers...")
    raw = yf.download(tickers, start=start, end=end,
                      auto_adjust=True, progress=False, threads=True)
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else \
             raw[["Close"]].rename(columns={"Close": tickers[0]})
    prices.index = pd.to_datetime(prices.index)
    return prices.ffill(limit=3).dropna(how="all")


# ---------------------------------------------------------------------------
# Rescreen + pair models (shared with the backtester)
# ---------------------------------------------------------------------------

def rescreen(prices: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.Timestamp]:
    """
    Screen pairs on the trailing ``backtest.screen_lookback_bars`` bars.

    Returns (ranked_pairs, rescreen_date) where rescreen_date is the last
    price bar used. Like the backtester, the trading window starts after it.
    The ``hedge_ratio`` column is the cointegrating β each pair trades with.
    """
    from ..data import validate_and_clean

    clean, _ = validate_and_clean(prices, cfg.data.min_history)
    lookback = clean.iloc[-cfg.backtest.screen_lookback_bars:]
    return screen_lookback(lookback, cfg), clean.index[-1]


def rescreen_thresholds(prices: pd.DataFrame, rescreen_date: pd.Timestamp,
                        cfg: Config) -> list[float]:
    """
    (entry_z, exit_z, stop_z) for the trading window starting at ``rescreen_date``.

    With ``live.tune_thresholds`` they are picked by the same nested tuning a
    walk-forward fold uses, on the screening lookback only; otherwise they are
    the configured thresholds.
    """
    if cfg.live.tune_thresholds:
        lookback = _lookback_window(prices, rescreen_date, cfg)
        sc, _ = tune_thresholds(lookback, cfg)
    else:
        sc = cfg.signal
    return [sc.entry_z, sc.exit_z, sc.stop_z]


def signal_config_for(thresholds: Sequence[float] | None, cfg: Config) -> SignalConfig:
    """The configured SignalConfig with stored (entry, exit, stop) applied, if any."""
    if not thresholds:
        return cfg.signal
    e, x, s = (float(v) for v in thresholds)
    return dataclasses.replace(cfg.signal, entry_z=e, exit_z=x, stop_z=s)


@dataclass
class LivePair:
    """A pair model plus its signals on the live trading window and its Kelly stats."""
    model:      PairModel
    signal_cfg: SignalConfig
    signals:    pd.DataFrame = field(repr=False)
    stats:      dict[str, Any]

    @property
    def pair(self) -> str:
        return self.model.pair

    @property
    def ticker_y(self) -> str:
        return self.model.ticker_y

    @property
    def ticker_x(self) -> str:
        return self.model.ticker_x

    @property
    def hedge_ratio(self) -> float:
        return self.model.hedge_ratio


def _lookback_window(prices: pd.DataFrame, rescreen_date: pd.Timestamp,
                     cfg: Config) -> pd.DataFrame:
    return prices.loc[:rescreen_date].iloc[-cfg.backtest.screen_lookback_bars:]


def build_live_model(
    prices: pd.DataFrame,
    ticker_y: str,
    ticker_x: str,
    hedge_ratio: float,
    rescreen_date: pd.Timestamp,
    cfg: Config,
    signal_cfg: SignalConfig | None = None,
) -> LivePair | None:
    """
    Pair model fitted on the lookback ending at ``rescreen_date`` and applied
    to every bar after it, through the shared strategy functions.
    """
    signal_cfg = signal_cfg or cfg.signal
    lookback = _lookback_window(prices, rescreen_date, cfg)
    # The trading window starts AT the rescreen bar so the rescreen day can
    # trade (that bar is today's near-close quote); seeded_forward_spread
    # drops it from the seed, so it is never both seed and signal.
    forward  = prices.loc[rescreen_date:]
    if lookback.empty or forward.empty:
        return None
    model = fit_pair_model(ticker_y, ticker_x, hedge_ratio, lookback, cfg)
    if model is None:
        return None
    seed = min(len(lookback), cfg.signal.zscore_seed_bars)
    sig = forward_signals(model, lookback, forward, signal_cfg, seed, min_forward_bars=1)
    if sig is None:
        return None
    stats = lookback_signal_stats(model, lookback, signal_cfg)
    return LivePair(model=model, signal_cfg=signal_cfg, signals=sig, stats=stats)


def build_live_models(
    prices: pd.DataFrame,
    ranked_pairs: pd.DataFrame,
    state: State,
    cfg: Config,
) -> dict[str, LivePair]:
    """
    One model per tradeable pair, plus one per open position.

    Open positions are modelled from the rescreen they were entered under
    (its date, β and thresholds are stored on the position), exactly like the
    backtester keeps an open trade's original signal frame across rescreens.
    """
    models: dict[str, LivePair] = {}
    blacklisted = set(state.get("blacklisted", [])) | set(cfg.risk.pair_blacklist)
    last_rs = state.get("last_rescreen")
    current_sc = signal_config_for(state.get("thresholds"), cfg)

    if last_rs:
        rs_date = pd.Timestamp(last_rs)
        for _, row in ranked_pairs.iterrows():
            ty, tx = row["ticker_y"], row["ticker_x"]
            pair_name = f"{ty}/{tx}"
            if pair_name in blacklisted:
                continue
            if ty not in prices.columns or tx not in prices.columns:
                continue
            m = build_live_model(prices, ty, tx, float(row["hedge_ratio"]), rs_date, cfg, current_sc)
            if m is not None:
                models[pair_name] = m

    for pair_name, pos in state.get("positions", {}).items():
        pos_rs = pos.get("rescreen_date") or last_rs
        if not pos_rs:
            continue
        if pair_name in models and pos_rs == last_rs:
            continue
        ty, tx = pair_name.split("/")
        if ty not in prices.columns or tx not in prices.columns:
            continue
        pos_sc = signal_config_for(pos.get("thresholds"), cfg)
        m = build_live_model(prices, ty, tx, float(pos["hedge_ratio"]),
                             pd.Timestamp(pos_rs), cfg, pos_sc)
        if m is not None:
            models[pair_name] = m

    return models


# ---------------------------------------------------------------------------
# Today's actions
# ---------------------------------------------------------------------------

def today_actions(
    models: dict[str, LivePair],
    state: State,
    cfg: Config,
) -> dict[str, dict[str, Any]]:
    """Translate the last bar of each pair model into enter / exit / hold."""
    signals: dict[str, dict[str, Any]] = {}
    open_pos = state.get("positions", {})

    for pair_name, model in models.items():
        sig_df = model.signals
        if sig_df.empty:
            continue

        today       = sig_df.iloc[-1]
        zscore      = float(today["zscore_smoothed"])
        position    = int(today["position"])
        in_position = pair_name in open_pos

        if bool(today["trade_open"]) and not in_position and position != 0:
            action = "enter_long" if position > 0 else "enter_short"
        elif bool(today["trade_close"]) and in_position:
            action = "stop" if abs(zscore) >= model.signal_cfg.stop_z else "exit"
        elif in_position:
            action = "hold"
        else:
            continue

        signals[pair_name] = {
            "action":      action,
            "zscore":      round(zscore, 3),
            "hedge_ratio": round(model.hedge_ratio, 4),
            "direction":   position,
            "ticker_y":    model.ticker_y,
            "ticker_x":    model.ticker_x,
        }

    return signals


# ---------------------------------------------------------------------------
# Position sizing
# ---------------------------------------------------------------------------

def compute_position_size(
    equity:      float,
    price_y:     float,
    price_x:     float,
    hedge_ratio: float,
    stats:       dict[str, Any],
    scale:       float,
    cfg:         Config,
) -> tuple[float, float]:
    """Unsigned (shares_y, shares_x) via the shared sizing path, or (0, 0)."""
    f = kelly_from_stats(stats, cfg.risk.kelly_fraction)
    notional_y = target_notional(
        equity, f, scale, cfg.risk,
        max_pair_notional_frac=cfg.live.max_pair_notional_frac,
    )
    if notional_y <= 0:
        return 0.0, 0.0
    shares_y, shares_x = size_pair_legs(notional_y, price_y, price_x, hedge_ratio)
    return round(shares_y, 2), round(shares_x, 2)


# ---------------------------------------------------------------------------
# Trade execution
# ---------------------------------------------------------------------------

def execute_entry(
    client:    AlpacaClient,
    pair_name: str,
    signal:    dict[str, Any],
    model:     LivePair,
    prices:    pd.DataFrame,
    state:     State,
    equity:    float,
    scale:     float,
    cfg:       Config,
) -> bool:
    ty, tx    = signal["ticker_y"], signal["ticker_x"]
    direction = signal["direction"]
    hedge     = model.hedge_ratio

    price_y = float(prices[ty].iloc[-1])
    price_x = float(prices[tx].iloc[-1])

    shares_y, shares_x = compute_position_size(
        equity, price_y, price_x, hedge, model.stats, scale, cfg,
    )
    if shares_y == 0:
        log.warning(f"  {pair_name}: position too small")
        return False

    short_leg = tx if direction > 0 else ty
    if not client.is_shortable(short_leg):
        log.warning(f"  {pair_name}: {short_leg} not shortable — skipping")
        return False

    side_y = "buy"  if direction > 0 else "sell"
    side_x = "sell" if direction > 0 else "buy"

    log.info(
        f"  ENTER {pair_name} | "
        f"{side_y.upper()} {shares_y:.0f} {ty} @ ~${price_y:.2f} | "
        f"{side_x.upper()} {shares_x:.0f} {tx} @ ~${price_x:.2f}"
    )

    try:
        oy = client.submit_moc_order(ty, shares_y, side_y)
        ox = client.submit_moc_order(tx, shares_x, side_x)
    except Exception as e:
        log.error(f"  {pair_name}: entry failed — {e}")
        return False

    state["positions"][pair_name] = {
        "pair":          pair_name,
        "direction":     direction,
        "entry_date":    date.today().isoformat(),
        "entry_price_y": price_y,
        "entry_price_x": price_x,
        "shares_y":       direction * shares_y,
        "shares_x":      -direction * shares_x,
        "hedge_ratio":   hedge,
        "entry_zscore":  signal["zscore"],
        "rescreen_date": state.get("last_rescreen"),
        "thresholds":    [model.signal_cfg.entry_z, model.signal_cfg.exit_z,
                          model.signal_cfg.stop_z],
        "order_id_y":    oy.get("id"),
        "order_id_x":    ox.get("id"),
    }
    return True


def execute_exit(
    client:    AlpacaClient,
    pair_name: str,
    prices:    pd.DataFrame,
    state:     State,
    forced:    bool = False,
    blacklist: bool = False,
) -> bool:
    pos = state["positions"].get(pair_name)
    if not pos:
        return False

    ty, tx   = pair_name.split("/")
    shares_y = pos["shares_y"]
    shares_x = pos["shares_x"]

    side_y = "sell" if shares_y > 0 else "buy"
    side_x = "sell" if shares_x > 0 else "buy"

    log.info(
        f"  {'STOP' if forced else 'EXIT'} {pair_name} | "
        f"{side_y.upper()} {abs(shares_y):.0f} {ty} | "
        f"{side_x.upper()} {abs(shares_x):.0f} {tx}"
    )

    try:
        client.submit_moc_order(ty, abs(shares_y), side_y)
        client.submit_moc_order(tx, abs(shares_x), side_x)
    except Exception as e:
        log.error(f"  {pair_name}: exit failed — {e}")
        return False

    pnl = position_mtm(pos, prices)

    state["trade_log"].append({
        "pair":       pair_name,
        "entry_date": pos["entry_date"],
        "exit_date":  date.today().isoformat(),
        "net_pnl":    round(pnl, 2),
        "forced":     forced,
    })
    del state["positions"][pair_name]
    log.info(f"  {pair_name} closed | approx P&L ${pnl:+,.2f}")

    if blacklist and pair_name not in state["blacklisted"]:
        state["blacklisted"].append(pair_name)
    return True


# ---------------------------------------------------------------------------
# Risk: per-pair loss cap + drawdown monitor (same rules as the backtester)
# ---------------------------------------------------------------------------

def position_mtm(pos: dict[str, Any], prices: pd.DataFrame) -> float:
    ty, tx = pos["pair"].split("/")
    return float(
        pos["shares_y"] * (float(prices[ty].iloc[-1]) - pos["entry_price_y"])
        + pos["shares_x"] * (float(prices[tx].iloc[-1]) - pos["entry_price_x"])
    )


def realised_pnl_by_pair(trade_log: Iterable[dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for t in trade_log:
        out[t["pair"]] = out.get(t["pair"], 0.0) + float(t.get("net_pnl", 0.0))
    return out


def check_circuit_breakers(
    prices: pd.DataFrame,
    state:  State,
    cfg:    Config,
) -> list[str]:
    realised = realised_pnl_by_pair(state.get("trade_log", []))
    to_close = []

    for pair_name, pos in state["positions"].items():
        ty, tx = pair_name.split("/")
        if ty not in prices.columns or tx not in prices.columns:
            continue
        mtm = position_mtm(pos, prices)
        if pair_loss_breached(realised.get(pair_name, 0.0), mtm,
                              cfg.risk.capital, cfg.risk.max_loss_per_pair):
            log.warning(f"  CIRCUIT BREAKER: {pair_name} MTM=${mtm:+,.0f}")
            to_close.append(pair_name)

    return to_close


def drawdown_scale(state: State, equity: float, cfg: Config) -> float:
    """Restore the drawdown monitor from state, update it, persist it back."""
    mon = DrawdownMonitor.from_risk_config(cfg.risk)
    mon.peak_equity = state.get("peak_equity")
    mon.halted = bool(state.get("dd_halted", False))
    scale = mon.update(equity)
    state["peak_equity"] = mon.peak_equity
    state["dd_halted"] = mon.halted
    return scale


# ---------------------------------------------------------------------------
# Discord
# ---------------------------------------------------------------------------

def send_discord_alert(message: str, webhook: str | None) -> None:
    if not webhook:
        return
    try:
        requests.post(webhook, json={"content": message}, timeout=5)
    except Exception as e:
        log.warning(f"Discord failed: {e}")


def format_alert(signals: dict[str, dict[str, Any]], state: State, equity: float) -> str:
    lines = [
        f"**StatArb EOD — {date.today().isoformat()}**",
        f"Equity: ${equity:,.0f} | Open positions: {len(state['positions'])}",
        "",
    ]
    entries = {k: v for k, v in signals.items() if "enter" in v["action"]}
    exits   = {k: v for k, v in signals.items() if v["action"] in ("exit", "stop")}

    if entries:
        lines.append("**Entries:**")
        for p, s in entries.items():
            lines.append(f"  {s['action'].upper()} {p} | z={s['zscore']:+.2f}")
    if exits:
        lines.append("**Exits:**")
        for p, s in exits.items():
            lines.append(f"  {s['action'].upper()} {p} | z={s['zscore']:+.2f}")
    if not entries and not exits:
        lines.append("No trades today.")

    holding = list(state["positions"].keys())
    if holding:
        lines.append(f"\nHolding: {', '.join(holding)}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_daily(cfg: Config | None = None) -> None:
    cfg = cfg or CFG
    live = cfg.live
    log_dir = Path(live.log_dir)
    log_dir.mkdir(exist_ok=True)

    log.info("=" * 60)
    log.info(f"  StatArb Live Trader — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    log.info(f"  Mode: {'PAPER' if live.paper_trading else '*** LIVE MONEY ***'}")
    log.info("=" * 60)

    api_key    = os.environ.get("ALPACA_API_KEY")
    api_secret = os.environ.get("ALPACA_API_SECRET")
    if not api_key or not api_secret:
        log.error("Set ALPACA_API_KEY and ALPACA_API_SECRET first")
        return

    # Connect
    client = AlpacaClient(api_key, api_secret, PAPER_URL if live.paper_trading else LIVE_URL)
    try:
        account = client.get_account()
        equity  = float(account["equity"])
        log.info(f"Connected | Equity: ${equity:,.2f}")
    except Exception as e:
        log.error(f"Alpaca connection failed: {e}")
        return

    state = load_state(live.state_file)
    state["equity"] = equity

    # Prices
    all_tickers = [t for tickers in cfg.sectors.values() for t in tickers]
    prices = fetch_prices(all_tickers, live.price_lookback_days)
    if prices.empty:
        log.error("No price data")
        return

    # Rescreen if due
    last_rs    = state.get("last_rescreen")
    days_since = 10**6 if not last_rs else \
                 (date.today() - date.fromisoformat(last_rs)).days

    ranked_path = Path(live.ranked_pairs_file)
    if days_since >= live.rescreen_every_days or not ranked_path.exists():
        log.info("Rescreening pairs...")
        new_pairs, rs_date = rescreen(prices, cfg)
        if not new_pairs.empty:
            new_pairs.to_csv(ranked_path, index=False)
            state["last_rescreen"] = rs_date.date().isoformat()
            state["thresholds"] = rescreen_thresholds(prices, rs_date, cfg)
            log.info(f"Thresholds (entry, exit, stop): {state['thresholds']}")
            log.info(f"Rescreen done: {len(new_pairs)} pairs (window starts {rs_date.date()})")

    if not ranked_path.exists():
        log.error(f"No {ranked_path} — rescreen found no pairs")
        save_state(state, live.state_file)
        return

    ranked_pairs = pd.read_csv(ranked_path)

    # Signals — same pair model as the backtester
    log.info("Generating signals...")
    models  = build_live_models(prices, ranked_pairs, state, cfg)
    signals = today_actions(models, state, cfg)
    for pair, sig in signals.items():
        log.info(f"  {pair}: {sig['action']} | z={sig['zscore']:+.2f}")
    if not signals:
        log.info("No actionable signals today")

    # Risk
    scale          = drawdown_scale(state, equity, cfg)
    to_force_close = check_circuit_breakers(prices, state, cfg)
    if scale == 0.0:
        log.warning("  DRAWDOWN HALT: closing all positions, no new entries")

    clock = client.get_clock()
    log.info(f"Market: {'OPEN' if clock['is_open'] else 'CLOSED'}")

    # Exits first, then entries
    for p in to_force_close:
        execute_exit(client, p, prices, state, forced=True, blacklist=True)

    for p in list(state["positions"]):
        if scale == 0.0:
            execute_exit(client, p, prices, state, forced=True)

    for p, sig in signals.items():
        if sig["action"] in ("exit", "stop") and p in state["positions"]:
            execute_exit(client, p, prices, state, forced=(sig["action"] == "stop"))

    n_open = len(state["positions"])
    for p, sig in signals.items():
        if sig["action"] not in ("enter_long", "enter_short"):
            continue
        if scale == 0.0 or n_open >= cfg.risk.max_pairs:
            break
        if execute_entry(client, p, sig, models[p], prices, state, equity, scale, cfg):
            n_open += 1

    # Alert + save
    alert = format_alert(signals, state, equity)
    send_discord_alert(alert, os.environ.get("DISCORD_WEBHOOK_URL"))
    log.info(f"\n{alert}")

    save_state(state, live.state_file)

    log_file = log_dir / f"{date.today().isoformat()}.json"
    with open(log_file, "w") as f:
        json.dump({
            "date":     date.today().isoformat(),
            "equity":   equity,
            "signals":  signals,
            "n_open":   len(state["positions"]),
            "holdings": list(state["positions"].keys()),
        }, f, indent=2)

    log.info(f"Done | Open: {len(state['positions'])} positions")
    log.info("=" * 60)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run_daily()
