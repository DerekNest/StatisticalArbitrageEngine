"""
Write the engine's state to a folder the dashboard reads (``statarb export``).

The dashboard (github.com/DerekNest/StatisticalArbitrageDashboard) never computes
its own pairs, hedge ratios or z-scores. Everything it shows about the strategy
comes from the files written here, built with the live trader's own pair models
(``statarb.live.trader.build_live_models``): β fixed at the last rescreen, the
seeded forward z-score, the rescreen's tuned thresholds. If the engine's math
changes, the dashboard changes with it.

Output folder (default: dashboard_export/), schema version 1:

    manifest.json   — when/what was exported, signal + risk config
    pairs.json      — ranked pairs with screening stats and today's signal
    zscores.json    — per-pair history: spread, z, smoothed z, beta, regime, position
    positions.json  — the engine's own book (live_state.json) marked to last close
    live.json       — closed live trades + daily equity from live_logs/
    backtest.json   — walk-forward folds (if present) and in-sample backtest

Run it after ``statarb live`` in the same scheduled task.
"""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import CFG, Config
from .live.trader import (
    LivePair,
    State,
    build_live_models,
    fetch_prices,
    load_state,
    position_mtm,
    signal_config_for,
)

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------

def _clean(value: Any) -> Any:
    """Make numpy/pandas scalars JSON-safe; NaN/inf become null."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        # 8 significant digits is far below price/z-score noise and halves file size.
        return None if (math.isnan(f) or math.isinf(f)) else float(f"{f:.8g}")
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if value is pd.NA or value is pd.NaT:
        return None
    return value


def _write_json(path: Path, payload: Any) -> None:
    # Write to a temp file then rename, so the dashboard never reads a half file.
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_clean(payload), f, indent=1, allow_nan=False)
    os.replace(tmp, path)


def _records(df: pd.DataFrame) -> list[Any]:
    return [_clean(r) for r in df.to_dict(orient="records")]


def _git_commit(repo_dir: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


# ---------------------------------------------------------------------------
# Pairs + z-scores (the live trader's own models)
# ---------------------------------------------------------------------------

def _action_for_today(row: pd.Series, in_position: bool, stop_z: float) -> str:
    """Same decision as ``statarb.live.trader.today_actions``, plus 'flat'."""
    position = int(row["position"])
    if bool(row["trade_open"]) and not in_position and position != 0:
        return "enter_long" if position > 0 else "enter_short"
    if bool(row["trade_close"]) and in_position:
        return "stop" if abs(float(row["zscore_smoothed"])) >= stop_z else "exit"
    if in_position:
        return "hold"
    return "flat"


def _pair_base(name: str, ty: str, tx: str, rp: dict[str, Any] | None,
               blacklist: set[str], open_pairs: set[str]) -> dict[str, Any]:
    rp = rp or {}
    return {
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


def _series_records(sig: pd.DataFrame) -> list[Any]:
    regime = sig["regime"] if "regime" in sig.columns else pd.Series(None, index=sig.index)
    return [
        _clean({
            "date": idx.strftime("%Y-%m-%d"),
            "spread": r["spread"],
            "zscore": r["zscore"],
            "zscore_smoothed": r["zscore_smoothed"],
            "hedge_ratio": r["hedge_ratio"],
            "regime": regime.loc[idx] if pd.notna(regime.loc[idx]) else None,
            "position": int(r["position"]),
        })
        for idx, r in sig.iterrows()
    ]


def build_pair_series(
    prices: pd.DataFrame,
    ranked_pairs: pd.DataFrame,
    state: State,
    cfg: Config,
    history_bars: int = 252,
) -> tuple[list[Any], dict[str, Any]]:
    """
    Run the live trader's pair models for every ranked pair and open position.

    Returns (pairs, zscores): pairs is a list of dicts for pairs.json,
    zscores maps pair name -> list of per-bar records for zscores.json.
    """
    open_pairs = set((state.get("positions") or {}).keys())
    blacklist = set(cfg.risk.pair_blacklist) | set(state.get("blacklisted", []))
    models: dict[str, LivePair] = build_live_models(prices, ranked_pairs, state, cfg)

    ranked = {f"{r['ticker_y']}/{r['ticker_x']}": r for r in ranked_pairs.to_dict(orient="records")}
    names = list(ranked) + [p for p in open_pairs if p not in ranked]

    pairs: list[Any] = []
    zscores: dict[str, Any] = {}
    for name in names:
        ty, tx = name.split("/")
        base = _pair_base(name, ty, tx, ranked.get(name), blacklist, open_pairs)

        if ty not in prices.columns or tx not in prices.columns:
            pairs.append({**base, "status": "no_price_data", "latest": None})
            continue
        if name in blacklist and name not in open_pairs:
            pairs.append({**base, "status": "blacklisted", "latest": None})
            continue
        model = models.get(name)
        if model is None or model.signals.empty:
            pairs.append({**base, "status": "insufficient_history", "latest": None})
            continue

        sig = model.signals
        today = sig.iloc[-1]
        regime = today.get("regime")
        latest = {
            "date": sig.index[-1].strftime("%Y-%m-%d"),
            "zscore": today["zscore"],
            "zscore_smoothed": today["zscore_smoothed"],
            "hedge_ratio": model.hedge_ratio,
            "spread": today["spread"],
            "regime": regime if isinstance(regime, str) else None,
            "model_position": int(today["position"]),
            "action": _action_for_today(today, name in open_pairs, model.signal_cfg.stop_z),
            "entry_z": model.signal_cfg.entry_z,
            "exit_z": model.signal_cfg.exit_z,
            "stop_z": model.signal_cfg.stop_z,
        }
        pairs.append({**base, "status": "ok", "latest": latest})
        zscores[name] = _series_records(sig.iloc[-history_bars:])

    return pairs, zscores


# ---------------------------------------------------------------------------
# Positions and live history
# ---------------------------------------------------------------------------

def build_positions(state: State, prices: pd.DataFrame) -> list[Any]:
    """The engine's own book from live_state.json, marked to the last close."""
    out = []
    for name, pos in (state.get("positions") or {}).items():
        ty, tx = name.split("/")
        have = ty in prices.columns and tx in prices.columns
        out.append({
            "pair": name,
            "ticker_y": ty,
            "ticker_x": tx,
            "direction": pos.get("direction"),
            "entry_date": pos.get("entry_date"),
            "entry_zscore": pos.get("entry_zscore"),
            "hedge_ratio": pos.get("hedge_ratio"),
            "rescreen_date": pos.get("rescreen_date"),
            "shares_y": pos.get("shares_y"),
            "shares_x": pos.get("shares_x"),
            "entry_price_y": pos.get("entry_price_y"),
            "entry_price_x": pos.get("entry_price_x"),
            "last_price_y": float(prices[ty].iloc[-1]) if ty in prices.columns else None,
            "last_price_x": float(prices[tx].iloc[-1]) if tx in prices.columns else None,
            "mtm_pnl": position_mtm({**pos, "pair": name}, prices) if have else None,
        })
    return out


def build_live_history(state: State, log_dir: Path) -> dict[str, Any]:
    equity = []
    if log_dir.exists():
        for f in sorted(log_dir.glob("*.json")):
            try:
                rec = json.loads(f.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            if rec.get("equity") is not None:
                equity.append({"date": rec.get("date", f.stem),
                               "equity": rec["equity"],
                               "n_open": rec.get("n_open")})
    return {
        "last_rescreen": state.get("last_rescreen"),
        "blacklisted": state.get("blacklisted", []),
        "trades": state.get("trade_log", []),
        "equity": equity,
    }


# ---------------------------------------------------------------------------
# Backtest results
# ---------------------------------------------------------------------------

def _file_meta(path: Path) -> dict[str, str]:
    return {
        "file": str(path),
        "modified": datetime.fromtimestamp(path.stat().st_mtime, tz=UTC).isoformat(),
    }


def _curve(path: Path) -> list[Any]:
    eq = pd.read_csv(path, index_col=0, parse_dates=True)
    col = "equity" if "equity" in eq.columns else eq.columns[0]
    return [_clean({"date": d.strftime("%Y-%m-%d"), "equity": v}) for d, v in eq[col].items()]


def build_backtest(results_dir: Path) -> dict[str, Any]:
    """Collect whatever backtest outputs exist. Missing files -> null sections."""
    out: dict[str, Any] = {"walk_forward": None, "in_sample": None}

    folds_f = results_dir / "wf_fold_summary.csv"
    if folds_f.exists():
        folds = pd.read_csv(folds_f)
        eq_f = results_dir / "wf_equity_curve.csv"
        valid = folds[folds["n_trades"] > 0]
        out["walk_forward"] = {
            "source": _file_meta(folds_f),
            "folds": _records(folds),
            "aggregate": _clean({
                "n_folds": len(folds),
                "n_folds_profitable": int((valid["total_return_pct"] > 0).sum()),
                "mean_sharpe": valid["sharpe"].mean() if not valid.empty else None,
                "median_sharpe": valid["sharpe"].median() if not valid.empty else None,
                "mean_return_pct": valid["total_return_pct"].mean() if not valid.empty else None,
                "mean_max_dd_pct": valid["max_dd_pct"].mean() if not valid.empty else None,
                "total_trades": int(valid["n_trades"].sum()),
            }),
            "equity_curve": _curve(eq_f) if eq_f.exists() else [],
        }

    metrics_f = results_dir / "metrics.csv"
    if metrics_f.exists():
        eq_f = results_dir / "equity_curve.csv"
        tr_f = results_dir / "backtest_trades.csv"
        out["in_sample"] = {
            "source": _file_meta(metrics_f),
            "metrics": _clean(pd.read_csv(metrics_f).iloc[0].to_dict()),
            "equity_curve": _curve(eq_f) if eq_f.exists() else [],
            "trades": _records(pd.read_csv(tr_f)) if tr_f.exists() else [],
        }

    return out


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def _read_ranked(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(columns=["ticker_y", "ticker_x", "hedge_ratio"])


def export(
    prices: pd.DataFrame,
    out_dir: Path,
    engine_dir: Path = Path("."),
    results_dir: str = "results",
    history_bars: int = 252,
    cfg: Config | None = None,
) -> dict[str, Any]:
    """Write every dashboard file. Returns the manifest."""
    cfg = cfg or CFG
    out_dir = Path(out_dir)
    engine_dir = Path(engine_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    state = load_state(engine_dir / cfg.live.state_file)
    rp_path = engine_dir / cfg.live.ranked_pairs_file
    ranked = _read_ranked(rp_path)

    pairs, zscores = build_pair_series(prices, ranked, state, cfg, history_bars=history_bars)

    _write_json(out_dir / "pairs.json", pairs)
    _write_json(out_dir / "zscores.json", zscores)
    _write_json(out_dir / "positions.json", build_positions(state, prices))
    _write_json(out_dir / "live.json", build_live_history(state, engine_dir / cfg.live.log_dir))
    _write_json(out_dir / "backtest.json", build_backtest(engine_dir / results_dir))

    sc = signal_config_for(state.get("thresholds"), cfg)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "engine_commit": _git_commit(engine_dir),
        "prices_through": prices.index[-1].strftime("%Y-%m-%d") if len(prices) else None,
        "ranked_pairs_source": str(rp_path) if rp_path.exists() else None,
        "last_rescreen": state.get("last_rescreen"),
        "signal": {
            "entry_z": sc.entry_z,
            "exit_z": sc.exit_z,
            "stop_z": sc.stop_z,
            "thresholds_tuned": bool(state.get("thresholds")),
            "zscore_window": sc.zscore_window,
            "zscore_seed_bars": sc.zscore_seed_bars,
            "hedge_method": "fixed",            # screener β, held fixed between rescreens
            "zscore_smoothing": f"ema_span_{sc.zscore_ema_span}",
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


def tickers_to_fetch(engine_dir: Path, cfg: Config) -> list[str]:
    """Every ticker in the ranked pairs and the open book."""
    tickers: set[str] = set()
    ranked = _read_ranked(engine_dir / cfg.live.ranked_pairs_file)
    if not ranked.empty:
        tickers |= set(ranked[["ticker_y", "ticker_x"]].to_numpy().ravel().tolist())
    state = load_state(engine_dir / cfg.live.state_file)
    for name in state.get("positions") or {}:
        tickers |= set(name.split("/"))
    return sorted(tickers)


def main(out: str = "dashboard_export", bars: int = 252, engine_dir: str = ".",
         cfg: Config | None = None, prices_fn: Any = None) -> dict[str, Any]:
    cfg = cfg or CFG
    root = Path(engine_dir)
    tickers = tickers_to_fetch(root, cfg)
    if not tickers:
        raise SystemExit("No pairs to export: run `statarb live` (rescreen) first.")
    prices = (prices_fn or fetch_prices)(tickers, cfg.live.price_lookback_days)
    manifest = export(prices, Path(out), engine_dir=root, history_bars=bars, cfg=cfg)
    print(f"Exported {manifest['counts']['pairs']} pairs "
          f"({manifest['counts']['open_positions']} open) to {out}/ "
          f"through {manifest['prices_through']}")
    return manifest

