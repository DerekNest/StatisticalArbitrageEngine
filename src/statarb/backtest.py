"""
Event-driven backtesting engine with quarterly re-screening.

CONCEPT: Event-driven vs vectorised backtesting
  Vectorised backtesting (numpy operations over the whole array) is fast
  but makes it easy to accidentally introduce look-ahead bias because you
  operate on the full matrix at once.

  Event-driven backtesting simulates trading day by day, in chronological
  order, as if you were live. Each "event" is a market open or close.
  State (positions, cash, equity) is carried forward explicitly.

CONCEPT: Dollar-neutral pairs book
  Each pair trade consists of two simultaneous positions:
    - Long leg:  +$N in the cheaper stock (relative to spread)
    - Short leg: -$N in the more expensive stock

  The portfolio is MARKET-NEUTRAL: long and short dollars cancel.

CONCEPT: Quarterly re-screening — the right pattern
  Each walk-forward fold does the following:

    1. Screen pairs on TRAIN window  →  cointegrating hedge ratio β
    2. Hold β fixed
    3. Build spread + z-score on the TEST window using that fixed β, seeded
       with the last train bars
    4. Generate signals over TEST window
    5. Run backtester on TEST window

  The _rescreen() method follows the same pattern through the shared
  strategy functions (fit_pair_model, forward_signals):

    1. Screen pairs on prices[:rescreen_date]  →  screen_lookback_bars window
    2. Fix β = the screener's cointegrating OLS coefficient on that window
    3. Build spread + z-score on prices[rescreen_date:] using fixed β, seeded
       with the last zscore_seed_bars lookback bars
    4. Generate signals over prices[rescreen_date:]
    5. Register those signals — the main loop can now trade them

  NO look-ahead bias:
  - Hedge ratio comes only from prices[:rescreen_date]
  - Z-score on prices[rescreen_date:] is computed rolling (no future mean/std)
  - Signal generation reads z_prev (previous day) before acting today

CONCEPT: Realistic cost modelling
  Commission + slippage on EVERY leg. 0.05% slippage is conservative for
  S&P 500 stocks at retail sizes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import CFG, Config, RiskConfig
from .metrics import portfolio_risk_report
from .sizing import (
    DrawdownMonitor,
    compute_trade_cost,
    hedge_leg_shares,  # noqa: F401  (re-exported for callers of the look-ahead fix)
    kelly_from_stats,
    pair_loss_breached,
    passes_quality_gate,
    size_pair_legs,
    target_notional,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Trade record
# ---------------------------------------------------------------------------

@dataclass
class OpenTrade:
    pair:          str
    direction:     int          # +1 = long spread, -1 = short spread
    entry_date:    pd.Timestamp
    entry_price_y: float
    entry_price_x: float
    shares_y:      float        # positive = long, negative = short
    shares_x:      float
    entry_cost:    float        # costs paid at entry (other half at exit)
    hedge_ratio:   float


# ---------------------------------------------------------------------------
# Backtester
# ---------------------------------------------------------------------------

class PairsBacktester:
    """
    Event-driven backtester for a portfolio of pairs trades.

    Usage:
        bt = PairsBacktester(prices, signal_data, ranked_pairs, cfg)
        results = bt.run()
    """

    def __init__(
        self,
        prices:         pd.DataFrame,
        signal_data:    dict[str, pd.DataFrame],
        ranked_pairs:   pd.DataFrame,
        signal_stats:   pd.DataFrame,
        spread_quality: pd.DataFrame,
        cfg:            RiskConfig | None = None,
        engine_cfg:     Config | None = None,
    ):
        """
        cfg        : risk settings used for sizing and circuit breakers
        engine_cfg : full engine config (screening, signal, backtest settings)
                     used by rescreens and the approval gate. Defaults to CFG.
        """
        self.prices         = prices
        self.signal_data    = signal_data          # updated at each rescreen
        self.ranked_pairs   = ranked_pairs         # updated at each rescreen
        self.signal_stats   = signal_stats         # updated at each rescreen
        self.spread_quality = spread_quality       # updated at each rescreen
        self.engine_cfg     = engine_cfg or CFG
        self.cfg            = cfg or self.engine_cfg.risk
        self.bt_cfg         = self.engine_cfg.backtest

        self.cash           = self.cfg.capital
        self.equity         = self.cfg.capital
        self.open_trades:   dict[str, OpenTrade] = {}
        self.equity_curve:  list[dict[str, Any]] = []
        self.closed_trades: list[dict[str, Any]] = []
        self.rescreen_log:  list[dict[str, Any]] = []
        self.pair_realised_pnl: dict[str, float] = {}
        self.blacklisted:   set[str] = set()

        self.dd_monitor = DrawdownMonitor.from_risk_config(self.cfg)

    # ------------------------------------------------------------------
    # Pair approval gate
    # ------------------------------------------------------------------

    def _approved_pairs(self) -> list[str]:
        """Quality-gate + ticker-diversification filter on current ranked_pairs."""
        approved: list[str] = []
        ticker_counts: dict[str, int] = {}
        config_blacklist = set(self.cfg.pair_blacklist)
        per_ticker = self.bt_cfg.max_pairs_per_ticker

        for _, row in self.ranked_pairs.iterrows():
            ty, tx    = row["ticker_y"], row["ticker_x"]
            pair_name = f"{ty}/{tx}"

            if pair_name in self.blacklisted or pair_name in config_blacklist:
                continue
            if pair_name not in self.signal_data:
                continue

            stats_row = self.signal_stats[self.signal_stats["pair"] == pair_name]
            qual_row  = self.spread_quality[self.spread_quality["pair"] == pair_name]
            if stats_row.empty or qual_row.empty:
                continue

            ok, reason = passes_quality_gate(
                stats_row.iloc[0].to_dict(),
                min_trades=0,   # keep promising pairs that just haven't traded yet
                min_adf_pvalue_threshold=self.bt_cfg.gate_adf_pvalue,
                adf_pvalue=float(qual_row.iloc[0]["adf_pvalue"]),
            )

            if ok:
                # Hurst filter — reject trending spreads before allocating capital
                hurst = float(row.get("hurst_exp", 0.5))
                if hurst >= self.bt_cfg.gate_max_hurst:
                    log.debug(f"  Excluding {pair_name}: Hurst={hurst:.3f} (trending)")
                    continue

                if ticker_counts.get(ty, 0) < per_ticker and ticker_counts.get(tx, 0) < per_ticker:
                    approved.append(pair_name)
                ticker_counts[ty] = ticker_counts.get(ty, 0) + 1
                ticker_counts[tx] = ticker_counts.get(tx, 0) + 1
            else:
                log.debug(f"  Excluding {pair_name}: {reason}")

        log.info(f"Approved {len(approved)} pairs for trading.")
        return approved[: self.cfg.max_pairs]

    # ------------------------------------------------------------------
    # Quarterly re-screening  ← THE CORE FIX
    # ------------------------------------------------------------------

    def _rescreen(self, rescreen_date: pd.Timestamp) -> list[str]:
        """
        Re-screen pairs and rebuild forward-looking signal data.

          Step 1  Screen pairs on prices[:rescreen_date] (lookback window)
          Step 2  strategy.fit_pair_model() for each surviving pair: β is the
                  screener's cointegrating β; min-hold, quality and sizing
                  stats come from the lookback window only
          Step 3' strategy.forward_signals(): spread + signals on
                  prices[rescreen_date:] with β fixed, seeded with lookback
                  bars (all rolling statistics causal)
          Step 3  Register signals in self.signal_data — main loop can trade them

        Open positions are NOT disturbed. They keep their original signal_df
        and exit naturally when trade_close fires.
        """
        from .data import build_sector_universe
        from .screening import screen_all_sectors
        from .strategy import fit_pair_model, forward_signals, lookback_signal_stats

        ecfg = self.engine_cfg
        lookback_bars = self.bt_cfg.screen_lookback_bars
        log.info(f"  [RESCREEN] {rescreen_date.date()}")

        # ── Step 1: Screen on lookback window (strictly historical) ──────
        lookback_prices = self.prices.loc[:rescreen_date].iloc[-lookback_bars:]
        if len(lookback_prices) < lookback_bars // 2:
            log.warning("  [RESCREEN] Not enough history — skipping")
            return self._approved_pairs()

        universe   = build_sector_universe(lookback_prices, ecfg.sectors)
        new_ranked = screen_all_sectors(
            universe,
            ecfg.screen,
            top_n_per_sector=self.bt_cfg.top_n_per_sector,
            lookback_days=None,   # use full lookback_prices (already sliced)
        )

        if new_ranked.empty:
            log.warning(f"  [RESCREEN] {rescreen_date.date()} — no pairs found")
            self.rescreen_log.append({
                "date": rescreen_date.date(), "n_pairs": 0, "pairs": "",
            })
            return self._approved_pairs()

        new_ranked = new_ranked[
            new_ranked["coint_pvalue"] < ecfg.screen.coint_pvalue_threshold
        ].reset_index(drop=True)

        # ── Step 2: shared pair model on the forward window ───────────────
        # forward_prices = everything from rescreen_date onward. The main
        # loop only USES these signals day-by-day in chronological order,
        # and every rolling statistic is causal.
        forward_prices = self.prices.loc[rescreen_date:]

        new_stats:   list[dict[str, Any]] = []
        new_quality: list[dict[str, Any]] = []

        for _, row in new_ranked.iterrows():
            ty, tx    = row["ticker_y"], row["ticker_x"]
            pair_name = f"{ty}/{tx}"

            if ty not in self.prices.columns or tx not in self.prices.columns:
                continue

            model = fit_pair_model(ty, tx, float(row["hedge_ratio"]), lookback_prices, ecfg)
            if model is None:
                continue
            seed = min(len(lookback_prices), ecfg.signal.zscore_seed_bars)
            sig_df = forward_signals(model, lookback_prices, forward_prices, ecfg.signal, seed)
            if sig_df is None:
                continue

            new_stats.append(lookback_signal_stats(model, lookback_prices, ecfg.signal))
            new_quality.append(model.quality)

            # ── Step 3: Register forward-looking signal_df ────────────────
            # Existing open trades keep their OLD signal_df until they close
            # naturally. Only pairs not currently open get overwritten.
            if pair_name not in self.open_trades:
                self.signal_data[pair_name] = sig_df

        # Replace metadata tables
        if new_stats:
            self.signal_stats   = pd.DataFrame(new_stats)
        if new_quality:
            self.spread_quality = pd.DataFrame(new_quality)
        self.ranked_pairs = new_ranked

        self.rescreen_log.append({
            "date":    rescreen_date.date(),
            "n_pairs": len(new_ranked),
            "pairs":   "|".join(new_ranked["pair"].tolist()),
        })

        new_approved = self._approved_pairs()
        log.info(
            f"  [RESCREEN] {len(new_ranked)} pairs found → "
            f"{len(new_approved)} approved"
        )
        return new_approved

    # ------------------------------------------------------------------
    # Position sizing
    # ------------------------------------------------------------------

    def _compute_position_size(
        self,
        pair_name:  str,
        signal_row: pd.Series,
        price_y:    float,
        price_x:    float,
        scale:      float,
    ) -> tuple[float, float, float]:
        """Returns (shares_y, shares_x, notional_y) or (0, 0, 0)."""
        stats_row = self.signal_stats[self.signal_stats["pair"] == pair_name]
        if stats_row.empty:
            return 0.0, 0.0, 0.0

        f = kelly_from_stats(stats_row.iloc[0].to_dict(), self.cfg.kelly_fraction)
        notional_y = target_notional(self.equity, f, scale, self.cfg)
        if notional_y <= 0:
            return 0.0, 0.0, 0.0

        shares_y, shares_x = size_pair_legs(
            notional_y, price_y, price_x, float(signal_row["hedge_ratio"])
        )
        return shares_y, shares_x, notional_y

    # ------------------------------------------------------------------
    # Core simulation loop
    # ------------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        """
        Main event-driven loop. Re-screens every ``backtest.rescreen_days`` calendar days.
        """
        approved = self._approved_pairs()
        if not approved:
            log.error("No pairs approved at start — check ranked_pairs input")
            return {}

        all_dates         = self.prices.index
        last_screen_date  = all_dates[0]
        rescreen_days     = self.bt_cfg.rescreen_days
        lookback_bars     = self.bt_cfg.screen_lookback_bars

        log.info(
            f"Backtest {all_dates[0].date()} → {all_dates[-1].date()} | "
            f"rescreen every {rescreen_days} calendar days | "
            f"lookback {lookback_bars} bars"
        )
        log.info(f"Initial pairs: {approved}")

        for date in all_dates:

            # ── Quarterly re-screen trigger ───────────────────────────────
            calendar_days_elapsed = (date - last_screen_date).days
            bars_available        = len(self.prices.loc[:date])

            if (calendar_days_elapsed >= rescreen_days
                    and bars_available >= lookback_bars):
                approved         = self._rescreen(date)
                last_screen_date = date

            # ── Mark-to-market ────────────────────────────────────────────
            mtm_pnl     = self._mark_to_market(date)
            self.equity = self.cash + mtm_pnl
            scale       = self.dd_monitor.update(self.equity)

            # ── Equity curve ──────────────────────────────────────────────
            self.equity_curve.append({
                "date":       date,
                "equity":     round(self.equity, 2),
                "cash":       round(self.cash, 2),
                "mtm_pnl":    round(mtm_pnl, 2),
                "n_open":     len(self.open_trades),
                "drawdown":   round(self.dd_monitor.current_dd * 100, 3),
                "dd_scale":   round(scale, 3),
                "open_pairs": "|".join(self.open_trades.keys()),
            })

            # ── Exits ─────────────────────────────────────────────────────
            for pair_name in list(self.open_trades.keys()):
                sig_df = self.signal_data.get(pair_name)
                if sig_df is None or date not in sig_df.index:
                    continue

                row = sig_df.loc[date]

                if scale == 0.0:
                    self._close_trade(pair_name, date, row, forced=True)
                    continue

                if row["trade_close"]:
                    self._close_trade(pair_name, date, row, forced=False)
                    continue

                # Per-pair loss circuit breaker — checks TOTAL exposure:
                # realised losses from previous trades on this pair PLUS
                # today's unrealised mark-to-market loss.
                # Previously only realised P&L was checked, so a position
                # bleeding $7k unrealised would never trip the breaker until
                # it closed — by which point the damage was done.
                realised_loss = self.pair_realised_pnl.get(pair_name, 0.0)
                unrealised    = self._pair_mtm(pair_name, date)
                total_loss    = realised_loss + unrealised
                if pair_loss_breached(realised_loss, unrealised,
                                      self.cfg.capital, self.cfg.max_loss_per_pair):
                    log.info(
                        f"  PAIR LOSS CAP: {pair_name} "
                        f"realised=${realised_loss:+,.0f} unrealised=${unrealised:+,.0f} "
                        f"total=${total_loss:+,.0f} — closing & blacklisting"
                    )
                    self._close_trade(pair_name, date, row, forced=True)
                    self.blacklisted.add(pair_name)
                    approved = [p for p in approved if p != pair_name]

            # ── Entries ───────────────────────────────────────────────────
            n_open = len(self.open_trades)
            for pair_name in approved:
                if pair_name in self.open_trades:
                    continue
                if n_open >= self.cfg.max_pairs:
                    break
                if scale == 0.0:
                    break

                sig_df = self.signal_data.get(pair_name)
                if sig_df is None or date not in sig_df.index:
                    continue

                row = sig_df.loc[date]
                if row["trade_open"] and row["position"] != 0:
                    if self._open_trade(pair_name, date, row, scale):
                        n_open += 1

        # ── Close residual positions at end of history ────────────────────
        last_date = all_dates[-1]
        for pair_name in list(self.open_trades.keys()):
            sig_df = self.signal_data.get(pair_name)
            if sig_df is not None and last_date in sig_df.index:
                self._close_trade(
                    pair_name, last_date, sig_df.loc[last_date], forced=True
                )

        return self._compile_results()

    # ------------------------------------------------------------------
    # Trade execution
    # ------------------------------------------------------------------

    def _open_trade(
        self,
        pair_name: str,
        date:      pd.Timestamp,
        row:       pd.Series,
        scale:     float,
    ) -> bool:
        ty, tx = pair_name.split("/")
        if ty not in self.prices.columns or tx not in self.prices.columns:
            return False
        if date not in self.prices.index:
            return False

        price_y = float(self.prices.loc[date, ty])
        price_x = float(self.prices.loc[date, tx])
        if np.isnan(price_y) or np.isnan(price_x) or price_y <= 0 or price_x <= 0:
            return False

        direction              = int(row["position"])
        shares_y, shares_x, notional_y = self._compute_position_size(
            pair_name, row, price_y, price_x, scale
        )
        if shares_y == 0:
            return False

        notional_x = shares_x * price_x
        entry_cost = compute_trade_cost(
            notional_y, notional_x,
            self.cfg.commission_pct, self.cfg.slippage_pct,
        ) / 2
        self.cash -= entry_cost

        self.open_trades[pair_name] = OpenTrade(
            pair=pair_name,
            direction=direction,
            entry_date=date,
            entry_price_y=price_y,
            entry_price_x=price_x,
            shares_y= direction * shares_y,
            shares_x=-direction * shares_x,
            entry_cost=entry_cost,
            hedge_ratio=float(row["hedge_ratio"]),
        )

        log.debug(
            f"  OPEN {pair_name} dir={direction:+d} "
            f"@{price_y:.2f}/{price_x:.2f} "
            f"notional=${notional_y:,.0f} cost=${entry_cost:.2f}"
        )
        return True

    def _close_trade(
        self,
        pair_name: str,
        date:      pd.Timestamp,
        row:       pd.Series,
        forced:    bool = False,
    ) -> None:
        trade  = self.open_trades.pop(pair_name)
        ty, tx = pair_name.split("/")

        if date not in self.prices.index:
            return

        price_y = float(self.prices.loc[date, ty])
        price_x = float(self.prices.loc[date, tx])
        if np.isnan(price_y) or np.isnan(price_x):
            return

        pnl_y     = trade.shares_y * (price_y - trade.entry_price_y)
        pnl_x     = trade.shares_x * (price_x - trade.entry_price_x)
        gross_pnl = pnl_y + pnl_x

        notional_y = abs(trade.shares_y) * price_y
        notional_x = abs(trade.shares_x) * price_x
        exit_cost  = compute_trade_cost(
            notional_y, notional_x,
            self.cfg.commission_pct, self.cfg.slippage_pct,
        ) / 2

        net_pnl    = gross_pnl - exit_cost - trade.entry_cost
        self.cash += gross_pnl - exit_cost
        self.equity = self.cash + self._mark_to_market(date)

        self.pair_realised_pnl[pair_name] = (
            self.pair_realised_pnl.get(pair_name, 0.0) + net_pnl
        )

        self.closed_trades.append({
            "pair":         pair_name,
            "direction":    "LONG" if trade.direction > 0 else "SHORT",
            "entry_date":   trade.entry_date.date(),
            "exit_date":    date.date(),
            "entry_y":      round(trade.entry_price_y, 4),
            "exit_y":       round(price_y, 4),
            "entry_x":      round(trade.entry_price_x, 4),
            "exit_x":       round(price_x, 4),
            "shares_y":     round(trade.shares_y, 2),
            "shares_x":     round(trade.shares_x, 2),
            "gross_pnl":    round(gross_pnl, 2),
            "costs":        round(exit_cost + trade.entry_cost, 2),
            "net_pnl":      round(net_pnl, 2),
            "duration_d":   (date - trade.entry_date).days,
            "forced_close": forced,
            "zscore_exit":  round(float(row.get("zscore_smoothed", 0)), 3),
        })

        log.debug(f"  CLOSE {pair_name} net_pnl=${net_pnl:+.2f}")

    # ------------------------------------------------------------------
    # Mark-to-market
    # ------------------------------------------------------------------

    def _pair_mtm(self, pair_name: str, date: pd.Timestamp) -> float:
        """Unrealised P&L for one open position at today's prices."""
        if date not in self.prices.index:
            return 0.0
        trade = self.open_trades.get(pair_name)
        if trade is None:
            return 0.0
        ty, tx = pair_name.split("/")
        if ty not in self.prices.columns or tx not in self.prices.columns:
            return 0.0
        py = float(self.prices.loc[date, ty])
        px = float(self.prices.loc[date, tx])
        if np.isnan(py) or np.isnan(px):
            return 0.0
        return (trade.shares_y * (py - trade.entry_price_y)
              + trade.shares_x * (px - trade.entry_price_x))

    def _mark_to_market(self, date: pd.Timestamp) -> float:
        if not self.open_trades or date not in self.prices.index:
            return 0.0
        total = 0.0
        for pair_name, trade in self.open_trades.items():
            ty, tx = pair_name.split("/")
            if ty not in self.prices.columns or tx not in self.prices.columns:
                continue
            py = float(self.prices.loc[date, ty])
            px = float(self.prices.loc[date, tx])
            if np.isnan(py) or np.isnan(px):
                continue
            total += trade.shares_y * (py - trade.entry_price_y)
            total += trade.shares_x * (px - trade.entry_price_x)
        return total

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------

    def _compile_results(self) -> dict[str, Any]:
        equity_df = pd.DataFrame(self.equity_curve).set_index("date")
        trades_df = pd.DataFrame(self.closed_trades)
        metrics   = portfolio_risk_report(equity_df["equity"])

        pair_pnl = pd.DataFrame()
        if not trades_df.empty:
            pair_pnl = (
                trades_df.groupby("pair")["net_pnl"]
                .agg(["sum", "count", "mean"])
                .rename(columns={"sum": "total_pnl", "count": "n_trades", "mean": "avg_pnl"})
                .sort_values("total_pnl", ascending=False)
                .round(2)
            )

        return {
            "equity_curve": equity_df,
            "trades":       trades_df,
            "pair_pnl":     pair_pnl,
            "metrics":      metrics,
            "rescreens":    pd.DataFrame(self.rescreen_log),
        }


# ---------------------------------------------------------------------------
# CLI stage
# ---------------------------------------------------------------------------

def main(cfg: Config | None = None) -> None:
    from .data import load_clean_prices
    from .signals import run_all_signals

    cfg = cfg or CFG
    Path("results").mkdir(exist_ok=True)

    print("\n" + "="*60)
    print("  BACKTESTER — with quarterly re-screening")
    print("="*60)
    print(f"  Rescreen every : {cfg.backtest.rescreen_days} calendar days")
    print(f"  Lookback window: {cfg.backtest.screen_lookback_bars} trading days")

    prices = load_clean_prices(cfg)

    # Initial pair list — used for Day 0 only; overwritten at first rescreen
    ranked_pairs   = pd.read_csv("results/ranked_pairs.csv")
    spread_quality = pd.read_csv("results/spread_quality.csv")

    print("\nBuilding initial signals...")
    signal_data, _, signal_stats = run_all_signals(
        prices, ranked_pairs, cfg.signal, top_n=10,
        coint_pvalue_threshold=cfg.screen.coint_pvalue_threshold,
    )

    print("\nRunning backtest...\n")
    bt = PairsBacktester(
        prices=prices,
        signal_data=signal_data,
        ranked_pairs=ranked_pairs,
        signal_stats=signal_stats,
        spread_quality=spread_quality,
        cfg=cfg.risk,
        engine_cfg=cfg,
    )
    results = bt.run()

    if not results:
        print("No results — check pair approval filters")
    else:
        eq  = results["equity_curve"]
        trd = results["trades"]
        m   = results["metrics"]
        rsc = results["rescreens"]

        print(f"\n{'='*60}")
        print("  BACKTEST RESULTS")
        print(f"{'='*60}")
        print(f"  Period:         {eq.index[0].date()} → {eq.index[-1].date()}")
        print(f"  Starting cap:   ${cfg.risk.capital:>12,.2f}")
        print(f"  Ending equity:  ${eq['equity'].iloc[-1]:>12,.2f}")
        print()
        print(f"  Total return:   {m['total_return_pct']:>+8.2f}%")
        print(f"  Ann. return:    {m['ann_return_pct']:>+8.2f}%")
        print(f"  Ann. vol:       {m['ann_vol_pct']:>8.2f}%")
        print(f"  Sharpe ratio:   {m['sharpe_ratio']:>8.3f}")
        print(f"  Sortino ratio:  {m['sortino_ratio']:>8.3f}")
        print(f"  Calmar ratio:   {m['calmar_ratio']:>8.3f}")
        print(f"  Max drawdown:   {m['max_drawdown_pct']:>8.2f}%")
        print(f"  Win days:       {m['win_days_pct']:>8.1f}%")
        print(f"  N trades:       {len(trd):>8d}")
        print(f"  N rescreens:    {len(rsc):>8d}")
        print(f"{'='*60}")

        if not results["pair_pnl"].empty:
            print("\n--- P&L by Pair ---")
            print(results["pair_pnl"].to_string())

        if not rsc.empty:
            print("\n--- Re-screen Log ---")
            print(rsc.to_string(index=False))

        eq.to_csv("results/equity_curve.csv")
        trd.to_csv("results/backtest_trades.csv", index=False)
        results["pair_pnl"].to_csv("results/pair_pnl.csv")
        pd.DataFrame([m]).to_csv("results/metrics.csv", index=False)
        rsc.to_csv("results/rescreen_log.csv", index=False)

        print("\n✓ Results saved to results/")
        print("  Next step: statarb walk-forward")


if __name__ == "__main__":
    main()
