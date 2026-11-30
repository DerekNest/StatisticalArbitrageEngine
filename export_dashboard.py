"""
export_dashboard.py — Write the engine's state to a folder the dashboard reads.

The dashboard (github.com/DerekNest/StatisticalArbitrageDashboard) never computes
its own pairs, hedge ratios or z-scores. Everything it shows about the strategy
comes from the files written here, using the exact functions the live trader
uses (compute_spread -> detect_regime -> generate_signals). If the engine's math
changes, the dashboard changes with it.

Output folder (default: dashboard_export/), schema version 1:

    manifest.json   — when/what was exported, signal + risk config
    pairs.json      — active pairs with screening stats and today's signal
    zscores.json    — per-pair history: spread, z, smoothed z, beta, regime, position
    positions.json  — the engine's own book (live_state.json) marked to last close
    live.json       — closed live trades + daily equity from live_logs/
    backtest.json   — walk-forward folds (if present) and in-sample backtest

USAGE:
    python export_dashboard.py                 # fetch prices, export
    python export_dashboard.py --out some/dir  # different output folder
    python export_dashboard.py --bars 252      # history length per pair

Run it after live_trader.py in the same scheduled task.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

SCHEMA_VERSION = 1

# Same windows the live trader uses: 504 bars into compute_spread, then a
# 60-bar minimum of valid smoothed z-scores before a pair is tradable.
SPREAD_INPUT_BARS = 504
MIN_VALID_BARS = 60


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------

def _clean(value):
    """Make numpy/pandas scalars JSON-safe; NaN/inf become null."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        # 8 significant digits is far below price/z-score noise and halves file size.
        return None if (math.isnan(f) or math.isinf(f)) else float(f"{f:.8g}")
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    return value


def _write_json(path: Path, payload) -> None:
    # Write to a temp file then rename, so the dashboard never reads a half file.
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_clean(payload), f, indent=1, allow_nan=False)
    os.replace(tmp, path)


def _records(df: pd.DataFrame) -> list:
    return [_clean(r) for r in df.to_dict(orient="records")]


def _git_commit(repo_dir: Path) -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Pairs + z-scores (the engine's own math)
# ---------------------------------------------------------------------------

def _action_for_today(row: pd.Series, in_position: bool, stop_z: float) -> str:
    """Mirror of the decision in live_trader.generate_today_signals."""
    position = int(row["position"])
    if bool(row["trade_open"]) and not in_position and position != 0:
        return "enter_long" if position > 0 else "enter_short"
    if bool(row["trade_close"]) and in_position:
        return "stop" if abs(float(row["zscore_smoothed"])) >= stop_z else "exit"
    if in_position:
        return "hold"
    return "flat"


def build_pair_series(
    prices: pd.DataFrame,
    ranked_pairs: pd.DataFrame,
    open_pairs: Iterable[str],
    signal_cfg,
    history_bars: int = 252,
    blacklist: Iterable[str] = (),
) -> tuple[list, dict]:
    """
    Run the engine's spread + signal pipeline for every ranked pair.

    Returns (pairs, zscores): pairs is a list of dicts for pairs.json,
    zscores maps pair name -> list of per-bar records for zscores.json.
    """
    from spread_model import compute_spread, detect_regime
    from signal_generator import generate_signals

    open_pairs = set(open_pairs)
    blacklist = set(blacklist)
    pairs, zscores = [], {}

    for _, rp in ranked_pairs.iterrows():
        ty, tx = rp["ticker_y"], rp["ticker_x"]
        name = f"{ty}/{tx}"
        base = {
            "pair": name,
            "ticker_y": ty,
            "ticker_x": tx,
            "sector": rp.get("sector"),
            "score": rp.get("score"),
            "coint_pvalue": rp.get("coint_pvalue"),
            "half_life": rp.get("half_life"),
            "screen_hedge_ratio": rp.get("hedge_ratio"),
            "hurst_exp": rp.get("hurst_exp"),
            "correlation": rp.get("correlation"),
            "blacklisted": name in blacklist,
            "in_position": name in open_pairs,
        }

        if ty not in prices.columns or tx not in prices.columns:
            pairs.append({**base, "status": "no_price_data", "latest": None})
            continue

        window = prices.iloc[-SPREAD_INPUT_BARS:]
        spread_df = compute_spread(
            window[ty], window[tx],
            window=signal_cfg.zscore_window,
            hedge_method=signal_cfg.hedge_method,
        ).dropna(subset=["zscore_smoothed"])

        if len(spread_df) < MIN_VALID_BARS:
            pairs.append({**base, "status": "insufficient_history", "latest": None})
            continue

        regime = detect_regime(spread_df)
        sig_df = generate_signals(spread_df, signal_cfg, regime)
        sig_df["regime"] = regime.reindex(sig_df.index)

        today = sig_df.iloc[-1]
        latest = {
            "date": sig_df.index[-1].strftime("%Y-%m-%d"),
            "zscore": today["zscore"],
            "zscore_smoothed": today["zscore_smoothed"],
            "hedge_ratio": today["hedge_ratio"],
            "spread": today["spread"],
            "regime": today["regime"],
            "model_position": int(today["position"]),
            "action": _action_for_today(today, name in open_pairs, signal_cfg.stop_z),
        }
        pairs.append({**base, "status": "ok", "latest": latest})

        tail = sig_df.iloc[-history_bars:]
        zscores[name] = [
            {
                "date": idx.strftime("%Y-%m-%d"),
                "spread": r["spread"],
                "zscore": r["zscore"],
                "zscore_smoothed": r["zscore_smoothed"],
                "hedge_ratio": r["hedge_ratio"],
                "regime": r["regime"],
                "position": int(r["position"]),
            }
            for idx, r in tail.iterrows()
        ]
        zscores[name] = [_clean(r) for r in zscores[name]]

    return pairs, zscores


# ---------------------------------------------------------------------------
# Positions and live history
# ---------------------------------------------------------------------------

def build_positions(state: dict, prices: pd.DataFrame) -> list:
    """The engine's own book from live_state.json, marked to the last close."""
    out = []
    for name, pos in (state.get("positions") or {}).items():
        ty, tx = name.split("/")
        last_y = float(prices[ty].iloc[-1]) if ty in prices.columns else None
        last_x = float(prices[tx].iloc[-1]) if tx in prices.columns else None
        mtm = None
        if last_y is not None and last_x is not None:
            mtm = (pos["shares_y"] * (last_y - pos["entry_price_y"])
                   + pos["shares_x"] * (last_x - pos["entry_price_x"]))
        out.append({
            "pair": name,
            "ticker_y": ty,
            "ticker_x": tx,
            "direction": pos.get("direction"),
            "entry_date": pos.get("entry_date"),
            "entry_zscore": pos.get("entry_zscore"),
            "hedge_ratio": pos.get("hedge_ratio"),
            "shares_y": pos.get("shares_y"),
            "shares_x": pos.get("shares_x"),
            "entry_price_y": pos.get("entry_price_y"),
            "entry_price_x": pos.get("entry_price_x"),
            "last_price_y": last_y,
            "last_price_x": last_x,
            "mtm_pnl": mtm,
        })
    return out


def build_live_history(state: dict, log_dir: Path) -> dict:
    equity = []
    if log_dir.exists():
        for f in sorted(log_dir.glob("*.json")):
            try:
                with open(f) as fh:
                    rec = json.load(fh)
                if rec.get("equity") is not None:
                    equity.append({"date": rec.get("date", f.stem),
                                   "equity": rec["equity"],
                                   "n_open": rec.get("n_open")})
            except (json.JSONDecodeError, OSError):
                continue
    return {
        "last_rescreen": state.get("last_rescreen"),
        "blacklisted": state.get("blacklisted", []),
        "trades": state.get("trade_log", []),
        "equity": equity,
    }


# ---------------------------------------------------------------------------
# Backtest results
# ---------------------------------------------------------------------------

def _file_meta(path: Path) -> dict:
    return {
        "file": str(path),
        "modified": datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat(),
    }


def build_backtest(results_dir: Path) -> dict:
    """Collect whatever backtest outputs exist. Missing files -> null sections."""
    out = {"walk_forward": None, "in_sample": None}

    folds_f = results_dir / "wf_fold_summary.csv"
    if folds_f.exists():
        folds = pd.read_csv(folds_f)
        eq_f = results_dir / "wf_equity_curve.csv"
        curve = []
        if eq_f.exists():
            eq = pd.read_csv(eq_f, index_col=0, parse_dates=True).iloc[:, 0]
            curve = [{"date": d.strftime("%Y-%m-%d"), "equity": v} for d, v in eq.items()]
        valid = folds[folds["n_trades"] > 0]
        out["walk_forward"] = {
            "source": _file_meta(folds_f),
            "folds": _records(folds),
            "aggregate": {
                "n_folds": len(folds),
                "n_folds_profitable": int((valid["total_return_pct"] > 0).sum()),
                "mean_sharpe": valid["sharpe"].mean() if not valid.empty else None,
                "median_sharpe": valid["sharpe"].median() if not valid.empty else None,
                "mean_return_pct": valid["total_return_pct"].mean() if not valid.empty else None,
                "mean_max_dd_pct": valid["max_dd_pct"].mean() if not valid.empty else None,
                "total_trades": int(valid["n_trades"].sum()),
            },
            "equity_curve": [_clean(r) for r in curve],
        }

    metrics_f = results_dir / "metrics.csv"
    if metrics_f.exists():
        metrics = pd.read_csv(metrics_f).iloc[0].to_dict()
        curve, trades = [], []
        eq_f = results_dir / "equity_curve.csv"
        if eq_f.exists():
            eq = pd.read_csv(eq_f, index_col=0, parse_dates=True)
            col = "equity" if "equity" in eq.columns else eq.columns[0]
            curve = [{"date": d.strftime("%Y-%m-%d"), "equity": v} for d, v in eq[col].items()]
        tr_f = results_dir / "backtest_trades.csv"
        if tr_f.exists():
            trades = _records(pd.read_csv(tr_f))
        out["in_sample"] = {
            "source": _file_meta(metrics_f),
            "metrics": _clean(metrics),
            "equity_curve": [_clean(r) for r in curve],
            "trades": trades,
        }

    return out


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def export(
    prices: pd.DataFrame,
    out_dir: Path,
    engine_dir: Path = Path("."),
    ranked_pairs_file: str = "live_ranked_pairs.csv",
    state_file: str = "live_state.json",
    log_dir: str = "live_logs",
    results_dir: str = "results",
    history_bars: int = 252,
    cfg=None,
) -> dict:
    """Write every dashboard file. Returns the manifest."""
    if cfg is None:
        from config import CFG as cfg

    out_dir.mkdir(parents=True, exist_ok=True)
    engine_dir = Path(engine_dir)

    state_path = engine_dir / state_file
    state = json.loads(state_path.read_text()) if state_path.exists() else {}

    rp_path = engine_dir / ranked_pairs_file
    ranked = pd.read_csv(rp_path) if rp_path.exists() else pd.DataFrame(
        columns=["ticker_y", "ticker_x"])

    blacklist = list(cfg.risk.pair_blacklist) + list(state.get("blacklisted", []))
    pairs, zscores = build_pair_series(
        prices, ranked, (state.get("positions") or {}).keys(),
        cfg.signal, history_bars=history_bars, blacklist=blacklist,
    )

    _write_json(out_dir / "pairs.json", pairs)
    _write_json(out_dir / "zscores.json", zscores)
    _write_json(out_dir / "positions.json", build_positions(state, prices))
    _write_json(out_dir / "live.json", build_live_history(state, engine_dir / log_dir))
    _write_json(out_dir / "backtest.json", build_backtest(engine_dir / results_dir))

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "engine_commit": _git_commit(engine_dir),
        "prices_through": prices.index[-1].strftime("%Y-%m-%d") if len(prices) else None,
        "ranked_pairs_source": str(rp_path) if rp_path.exists() else None,
        "signal": {
            "entry_z": cfg.signal.entry_z,
            "exit_z": cfg.signal.exit_z,
            "stop_z": cfg.signal.stop_z,
            "zscore_window": cfg.signal.zscore_window,
            "hedge_method": cfg.signal.hedge_method,
            "zscore_smoothing": "ema_span_3",
        },
        "risk": {
            "capital": cfg.risk.capital,
            "max_pairs": cfg.risk.max_pairs,
            "max_loss_per_pair": cfg.risk.max_loss_per_pair,
        },
        "counts": {
            "pairs": len(pairs),
            "pairs_with_series": len(zscores),
            "open_positions": len(state.get("positions") or {}),
        },
    }
    # Manifest last: its timestamp means "everything above is complete".
    _write_json(out_dir / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--out", default="dashboard_export")
    parser.add_argument("--bars", type=int, default=252)
    args = parser.parse_args()

    from config import CFG
    from live_trader import fetch_prices

    tickers: set = set()
    ranked_path = Path("live_ranked_pairs.csv")
    if ranked_path.exists():
        tickers |= set(pd.read_csv(ranked_path)[["ticker_y", "ticker_x"]].values.ravel())
    state_path = Path("live_state.json")
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    for name in (state.get("positions") or {}):
        tickers |= set(name.split("/"))
    tickers = sorted(tickers)
    if not tickers:
        raise SystemExit("No pairs to export: run live_trader.py (rescreen) first.")

    prices = fetch_prices(tickers)
    manifest = export(prices, Path(args.out), history_bars=args.bars, cfg=CFG)
    print(f"Exported {manifest['counts']['pairs']} pairs "
          f"({manifest['counts']['open_positions']} open) to {args.out}/ "
          f"through {manifest['prices_through']}")


if __name__ == "__main__":
    main()
