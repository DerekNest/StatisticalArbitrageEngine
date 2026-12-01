"""
Out-of-sample validation via nested walk-forward analysis.

CONCEPT: Why walk-forward validation?
  In-sample backtesting is almost always optimistic. Walk-forward analysis
  mimics real deployment:

    |--- Train 1 ---|--- Test 1 ---|
                    |--- Train 2 ---|--- Test 2 ---|
                                   |--- Train 3 ---|--- Test 3 ---|

  We ONLY report performance on the TEST periods, and EVERYTHING the test
  period uses is decided from the TRAIN period alone.

WHAT IS FITTED ON THE TRAIN WINDOW (and nothing else):
  1. Pair selection          — cointegration screen on train prices
  2. Hedge ratio β           — cointegrating OLS of log Y on log X, train
  3. Entry/exit/stop z       — nested tuning, see below
  4. Kelly sizing statistics — win rate / avg win / avg loss of the trades
                               the chosen thresholds make on the train window
  5. Spread quality gate     — ADF p-value and OU half-life of train spread
  6. Minimum holding period  — from train z-score volatility

  Steps 1, 2, 4, 5 and 6 are statarb.strategy — the same code the
  backtester's rescreen and the live trader use.

NESTED THRESHOLD TUNING:
  The train window is itself split into inner-train (first 2/3) and
  inner-validation (last 1/3). Pairs, β and sizing stats are fitted on
  inner-train; every threshold combination is simulated on
  inner-validation; the best one (Sharpe, with a penalty for too few
  trades) is then applied to the real test window after re-fitting pairs,
  β and sizing stats on the FULL train window. The test window is never
  consulted while choosing thresholds.

  The previous version computed Kelly/quality stats from TEST-window trades
  and took thresholds from the optimizer, which picked them by OOS Sharpe
  over the same test folds. Both leak test data into the result.

HISTORICAL NOTE ON THE BLACKLIST:
  RiskConfig.pair_blacklist was written after looking at how those pairs
  did over 2020-2023, i.e. with hindsight. It is ignored here unless
  keep_blacklist=True (CLI: --keep-blacklist).
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .backtest import PairsBacktester
from .config import CFG, Config, RiskConfig, SignalConfig, TuningConfig
from .metrics import portfolio_risk_report
from .strategy import (
    PairModel,
    build_forward_signals,
    fit_pair_models,
    quality_table,
    signal_stats_table,
)

log = logging.getLogger(__name__)

PRIOR_THRESHOLDS = TuningConfig().prior_thresholds


def threshold_grid(tuning: TuningConfig | None = None) -> list[tuple[float, float, float]]:
    t = tuning or TuningConfig()
    return [
        (e, x, s)
        for e, x, s in product(t.entry_grid, t.exit_grid, t.stop_grid)
        if s > e + t.min_entry_stop_gap and x < e
    ]


# ---------------------------------------------------------------------------
# Walk-forward split generator
# ---------------------------------------------------------------------------

def generate_wf_splits(
    index: pd.DatetimeIndex,
    train_years: int = 2,
    test_years: int = 1,
) -> list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
    """
    Rolling (not expanding) train/test splits. The window slides forward by
    one test length each fold, so test windows never overlap and each test
    window starts the bar after its train window ends.
    """
    splits: list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]] = []
    train_days = int(train_years * 252)
    test_days  = int(test_years  * 252)

    start = 0
    while True:
        train_end = start + train_days
        test_end  = train_end + test_days
        if test_end > len(index):
            break
        splits.append((index[start:train_end], index[train_end:test_end]))
        start += test_days

    log.info(f"Generated {len(splits)} walk-forward folds")
    for i, (tr, te) in enumerate(splits):
        log.info(f"  Fold {i+1}: train {tr[0].date()}→{tr[-1].date()} | "
                 f"test {te[0].date()}→{te[-1].date()}")
    return splits


# ---------------------------------------------------------------------------
# Model fitted on one training window
# ---------------------------------------------------------------------------

@dataclass
class FoldModel:
    """Everything the test window is allowed to know. Built from train only."""
    train_end:      pd.Timestamp
    ranked_pairs:   pd.DataFrame
    pairs:          dict[str, PairModel]
    signal_cfg:     SignalConfig
    signal_stats:   pd.DataFrame
    spread_quality: pd.DataFrame
    tuning:         pd.DataFrame = field(default_factory=pd.DataFrame)


def _with_thresholds(base: SignalConfig, entry: float, exit_: float, stop: float) -> SignalConfig:
    return dataclasses.replace(base, entry_z=entry, exit_z=exit_, stop_z=stop)


def _simulate(
    models: dict[str, PairModel],
    ranked: pd.DataFrame,
    history_prices: pd.DataFrame,
    forward_prices: pd.DataFrame,
    signal_cfg: SignalConfig,
    risk_cfg: RiskConfig,
    cfg: Config,
) -> dict[str, Any] | None:
    """Backtest forward_prices with everything fitted on history_prices."""
    signals = build_forward_signals(models, history_prices, forward_prices,
                                    signal_cfg, cfg.signal.zscore_seed_bars)
    if not signals:
        return None
    stats = signal_stats_table(models, history_prices, signal_cfg)
    quality = quality_table(models)
    bt = PairsBacktester(
        prices=forward_prices, signal_data=signals, ranked_pairs=ranked,
        signal_stats=stats, spread_quality=quality, cfg=risk_cfg, engine_cfg=cfg,
    )
    res = bt.run()
    if not res or res["equity_curve"].empty:
        return None
    res["signal_data"] = signals
    res["signal_stats"] = stats
    res["spread_quality"] = quality
    return res


def tune_thresholds(
    train_prices: pd.DataFrame,
    cfg: Config | None = None,
    risk_cfg: RiskConfig | None = None,
) -> tuple[SignalConfig, pd.DataFrame]:
    """
    Pick (entry_z, exit_z, stop_z) using ONLY train_prices:
    fit on the first ``tuning.inner_train_fraction``, score on the remainder.
    """
    cfg = cfg or CFG
    risk_cfg = risk_cfg or cfg.risk
    t = cfg.tuning
    cut = int(len(train_prices) * t.inner_train_fraction)
    inner_train, inner_val = train_prices.iloc[:cut], train_prices.iloc[cut:]

    ranked, models = fit_pair_models(inner_train, cfg)
    rows = []
    if models:
        for e, x, s in threshold_grid(t):
            sc = _with_thresholds(cfg.signal, e, x, s)
            res = _simulate(models, ranked, inner_train, inner_val, sc, risk_cfg, cfg)
            n = 0 if res is None else len(res["trades"])
            sharpe = 0.0 if res is None or n == 0 else float(res["metrics"]["sharpe_ratio"])
            score = sharpe - (t.sparse_penalty if n < t.min_tune_trades else 0.0)
            rows.append({"entry_z": e, "exit_z": x, "stop_z": s,
                         "inner_val_sharpe": sharpe, "inner_val_trades": n,
                         "score": score})
    tuning = pd.DataFrame(rows)

    if tuning.empty or tuning["inner_val_trades"].sum() == 0:
        e, x, s = t.prior_thresholds
        log.info("  Tuning: no inner-validation trades — using prior thresholds")
    else:
        best = tuning.sort_values(["score", "inner_val_trades"], ascending=False).iloc[0]
        e, x, s = float(best["entry_z"]), float(best["exit_z"]), float(best["stop_z"])
    return _with_thresholds(cfg.signal, e, x, s), tuning


def fit_fold_model(
    train_prices: pd.DataFrame,
    cfg: Config | None = None,
    tune: bool = True,
    risk_cfg: RiskConfig | None = None,
) -> FoldModel:
    """
    Fit everything the test window will use. Takes ONLY train prices, so
    test data cannot influence the result by construction.
    """
    cfg = cfg or CFG
    if tune:
        signal_cfg, tuning = tune_thresholds(train_prices, cfg, risk_cfg)
    else:
        signal_cfg, tuning = cfg.signal, pd.DataFrame()

    ranked, models = fit_pair_models(train_prices, cfg)
    stats = signal_stats_table(models, train_prices, signal_cfg) if models else pd.DataFrame()
    return FoldModel(
        train_end=train_prices.index[-1], ranked_pairs=ranked, pairs=models,
        signal_cfg=signal_cfg, signal_stats=stats, spread_quality=quality_table(models),
        tuning=tuning,
    )


# ---------------------------------------------------------------------------
# Single fold runner
# ---------------------------------------------------------------------------

def _empty_fold(
    fold_idx: int,
    train_idx: pd.DatetimeIndex,
    test_idx: pd.DatetimeIndex,
    model: FoldModel | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "fold": fold_idx + 1,
        "train_start": str(train_idx[0].date()), "train_end": str(train_idx[-1].date()),
        "test_start": str(test_idx[0].date()), "test_end": str(test_idx[-1].date()),
        "n_pairs": 0, "n_trades": 0,
        "total_return_pct": 0.0, "ann_return_pct": 0.0, "ann_vol_pct": 0.0,
        "sharpe": np.nan, "sortino": np.nan, "calmar": np.nan,
        "max_dd_pct": 0.0, "win_days_pct": 0.0,
    }
    if model is not None:
        out.update(entry_z=model.signal_cfg.entry_z, exit_z=model.signal_cfg.exit_z,
                   stop_z=model.signal_cfg.stop_z)
    return out


def run_fold(
    fold_idx:  int,
    prices:    pd.DataFrame,
    train_idx: pd.DatetimeIndex,
    test_idx:  pd.DatetimeIndex,
    cfg:       Config | None = None,
    tune:      bool = True,
    keep_blacklist: bool = False,
) -> dict[str, Any]:
    """
    Run one walk-forward fold:
      1. fit_fold_model on TRAIN prices only (pairs, β, thresholds, stats)
      2. build seeded, causal signals on TEST prices with that model
      3. backtest the TEST window
    """
    cfg = cfg or CFG
    if train_idx[-1] >= test_idx[0]:
        raise ValueError("train window must end before the test window starts")

    risk_cfg = cfg.risk if keep_blacklist else dataclasses.replace(cfg.risk, pair_blacklist=())
    train_prices = prices.loc[train_idx]
    test_prices  = prices.loc[test_idx]

    print(f"\n  {'─'*54}")
    print(f"  Fold {fold_idx+1} | "
          f"Train: {train_idx[0].date()}→{train_idx[-1].date()} | "
          f"Test: {test_idx[0].date()}→{test_idx[-1].date()}")
    print(f"  {'─'*54}")

    model = fit_fold_model(train_prices, cfg, tune=tune, risk_cfg=risk_cfg)
    sc = model.signal_cfg
    print(f"  Thresholds (from train only): entry={sc.entry_z} exit={sc.exit_z} stop={sc.stop_z}")
    if not model.pairs:
        print(f"  Fold {fold_idx+1}: No pairs survived screening")
        return _empty_fold(fold_idx, train_idx, test_idx, model)
    print(f"  Screened {len(model.pairs)} pairs: {list(model.pairs)}")

    signals = build_forward_signals(model.pairs, train_prices, test_prices,
                                    sc, cfg.signal.zscore_seed_bars)
    if not signals:
        print(f"  Fold {fold_idx+1}: No signals generated")
        return _empty_fold(fold_idx, train_idx, test_idx, model)

    bt = PairsBacktester(
        prices=test_prices, signal_data=signals, ranked_pairs=model.ranked_pairs,
        signal_stats=model.signal_stats, spread_quality=model.spread_quality,
        cfg=risk_cfg, engine_cfg=cfg,
    )
    results = bt.run()
    if not results or results["equity_curve"].empty:
        return _empty_fold(fold_idx, train_idx, test_idx, model)

    m = results["metrics"]
    n_trades = len(results["trades"])
    print(f"  Result: return={m['total_return_pct']:+.2f}% | "
          f"Sharpe={m['sharpe_ratio']:.3f} | "
          f"MaxDD={m['max_drawdown_pct']:.2f}% | trades={n_trades}")

    out = _empty_fold(fold_idx, train_idx, test_idx, model)
    out.update({
        "n_pairs":          len(signals),
        "n_trades":         n_trades,
        "total_return_pct": m["total_return_pct"],
        "ann_return_pct":   m["ann_return_pct"],
        "ann_vol_pct":      m["ann_vol_pct"],
        "sharpe":           m["sharpe_ratio"],
        "sortino":          m["sortino_ratio"],
        "calmar":           m["calmar_ratio"],
        "max_dd_pct":       m["max_drawdown_pct"],
        "win_days_pct":     m["win_days_pct"],
        "equity_curve":     results["equity_curve"],
        "trades":           results["trades"],
    })
    return out


# ---------------------------------------------------------------------------
# Full walk-forward runner
# ---------------------------------------------------------------------------

def run_walk_forward(
    prices: pd.DataFrame,
    cfg: Config | None = None,
    tune: bool = True,
    keep_blacklist: bool = False,
) -> dict[str, Any]:
    cfg = cfg or CFG
    splits = generate_wf_splits(
        prices.index,
        train_years=cfg.backtest.train_years,
        test_years=cfg.backtest.test_years,
    )
    if not splits:
        print("Not enough data for walk-forward splits.")
        return {}

    fold_results: list[dict[str, Any]] = []
    equity_curves: list[pd.DataFrame] = []
    for i, (train_idx, test_idx) in enumerate(splits):
        result = run_fold(i, prices, train_idx, test_idx, cfg,
                          tune=tune, keep_blacklist=keep_blacklist)
        fold_results.append(result)
        if "equity_curve" in result:
            eq = result.pop("equity_curve")
            eq["fold"] = i + 1
            equity_curves.append(eq)

    summary_df = pd.DataFrame([
        {k: v for k, v in r.items() if k != "trades"} for r in fold_results
    ])
    combined_equity = (_stitch_equity_curves(equity_curves, cfg.risk.capital)
                       if equity_curves else None)

    # Every fold counts. A fold with no trades is a flat (Sharpe 0) year, not
    # a fold to drop: dropping it would flatter the mean.
    sharpes = summary_df["sharpe"].fillna(0.0)
    agg: dict[str, Any] = {
        "n_folds":                 len(summary_df),
        "n_folds_profitable":      int((summary_df["total_return_pct"] > 0).sum()),
        "n_folds_positive_sharpe": int((sharpes > 0).sum()),
        "mean_sharpe":             round(float(sharpes.mean()), 3),
        "median_sharpe":           round(float(sharpes.median()), 3),
        "mean_return_pct":         round(float(summary_df["total_return_pct"].mean()), 2),
        "mean_max_dd_pct":         round(float(summary_df["max_dd_pct"].mean()), 2),
        "total_oos_trades":        int(summary_df["n_trades"].sum()),
    }
    if combined_equity is not None and len(combined_equity) > 2:
        agg["stitched_sharpe"] = portfolio_risk_report(combined_equity)["sharpe_ratio"]

    return {
        "fold_summary":    summary_df,
        "aggregate":       agg,
        "combined_equity": combined_equity,
        "fold_trades":     [r.get("trades", pd.DataFrame()) for r in fold_results],
    }


def _stitch_equity_curves(equity_curves: list[pd.DataFrame], capital: float) -> pd.Series:
    """Chain-link per-fold equity curves into one continuous OOS curve."""
    pieces: list[pd.Series] = []
    running_equity = capital
    for eq_df in equity_curves:
        series = eq_df["equity"].copy()
        start_val = float(series.iloc[0])
        if start_val <= 0:
            continue
        scaled = (series / start_val) * running_equity
        running_equity = float(scaled.iloc[-1])
        pieces.append(scaled)
    if not pieces:
        return pd.Series(dtype=float)
    combined = pd.concat(pieces)
    return combined[~combined.index.duplicated(keep="last")]


# ---------------------------------------------------------------------------
# CLI stage
# ---------------------------------------------------------------------------

def main(cfg: Config | None = None, tune: bool = True, keep_blacklist: bool = False) -> None:
    from .data import load_clean_prices

    cfg = cfg or CFG
    Path("results").mkdir(exist_ok=True)

    print("\n" + "="*60)
    print("  NESTED WALK-FORWARD VALIDATION")
    print("="*60)

    prices = load_clean_prices(cfg)
    wf_results = run_walk_forward(prices, cfg, tune=tune, keep_blacklist=keep_blacklist)
    if not wf_results:
        print("\nNot enough data for walk-forward. Increase the date range in config.py.")
        return

    summary = wf_results["fold_summary"]
    agg     = wf_results["aggregate"]
    print(f"\n{'='*60}")
    print(f"  WALK-FORWARD SUMMARY ({agg['n_folds']} folds)")
    print(f"{'='*60}")
    for k, v in agg.items():
        print(f"  {k:24s} {v}")
    display_cols = ["fold", "test_start", "test_end", "entry_z", "exit_z",
                    "stop_z", "n_pairs", "n_trades", "total_return_pct",
                    "sharpe", "max_dd_pct"]
    print(summary[[c for c in display_cols if c in summary]].to_string(index=False))
    summary.to_csv("results/wf_fold_summary.csv", index=False)
    if wf_results["combined_equity"] is not None:
        wf_results["combined_equity"].to_csv("results/wf_equity_curve.csv")
    print("\n✓ Walk-forward results saved to results/")
    print("  Next step: statarb report")


if __name__ == "__main__":
    main()
