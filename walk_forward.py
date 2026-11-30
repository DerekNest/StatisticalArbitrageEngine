"""
walk_forward.py — Out-of-sample validation via nested walk-forward analysis.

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

NESTED THRESHOLD TUNING:
  The train window is itself split into inner-train (first 2/3) and
  inner-validation (last 1/3). Pairs, β and sizing stats are fitted on
  inner-train; every threshold combination is simulated on
  inner-validation; the best one (Sharpe, with a penalty for too few
  trades) is then applied to the real test window after re-fitting pairs,
  β and sizing stats on the FULL train window. The test window is never
  consulted while choosing thresholds.

  The previous version computed Kelly/quality stats from TEST-window trades
  and took thresholds from param_optimizer.py, which picked them by OOS
  Sharpe over the same test folds. Both leak test data into the result.

HISTORICAL NOTE ON THE BLACKLIST:
  config.RiskConfig.pair_blacklist was written after looking at how those
  pairs did over 2020-2023, i.e. with hindsight. It is ignored here unless
  --keep-blacklist is passed.
"""

import argparse
import dataclasses
import logging
import warnings
from dataclasses import dataclass, field
from itertools import product
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from config import CFG, RiskConfig, SignalConfig
from pair_screener import screen_all_sectors
from spread_model import (
    detect_regime, fit_ou_process, fixed_hedge_spread, seeded_forward_spread,
)
from signal_generator import (
    estimate_min_hold, extract_trades, generate_signals, signal_stats,
)
from backtester import PairsBacktester

warnings.filterwarnings("ignore")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tuning constants
# ---------------------------------------------------------------------------

ENTRY_Z_GRID = (2.0, 2.2, 2.4, 2.6)
EXIT_Z_GRID  = (0.0, 0.3, 0.5, 0.7)
STOP_Z_GRID  = (2.8, 3.2, 3.5, 4.0)
MIN_ENTRY_STOP_GAP = 0.5

# Fallback when no combination trades on inner-validation. Chosen as the
# textbook 2σ / 0.5σ / 3.5σ rule, NOT the config values (those came from the
# contaminated grid search).
PRIOR_THRESHOLDS = (2.0, 0.5, 3.5)

INNER_TRAIN_FRACTION = 2 / 3
MIN_TUNE_TRADES      = 3      # fewer inner-validation trades → penalised
SPARSE_PENALTY       = 0.20   # Sharpe units
SEED_BARS            = 126    # history used to warm up rolling stats/regimes
TOP_N_PER_SECTOR     = 8


def threshold_grid() -> List[Tuple[float, float, float]]:
    return [
        (e, x, s)
        for e, x, s in product(ENTRY_Z_GRID, EXIT_Z_GRID, STOP_Z_GRID)
        if s > e + MIN_ENTRY_STOP_GAP and x < e
    ]


# ---------------------------------------------------------------------------
# Walk-forward split generator
# ---------------------------------------------------------------------------

def generate_wf_splits(
    index: pd.DatetimeIndex,
    train_years: int = 2,
    test_years: int = 1,
) -> List[Tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
    """
    Rolling (not expanding) train/test splits. The window slides forward by
    one test length each fold, so test windows never overlap and each test
    window starts the bar after its train window ends.
    """
    splits = []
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
class PairModel:
    pair:          str
    ticker_y:      str
    ticker_x:      str
    hedge_ratio:   float
    min_hold:      int
    train_spread:  pd.DataFrame = field(repr=False)
    train_regimes: pd.Series    = field(repr=False)
    quality:       dict         = field(default_factory=dict)


@dataclass
class FoldModel:
    """Everything the test window is allowed to know. Built from train only."""
    train_end:      pd.Timestamp
    ranked_pairs:   pd.DataFrame
    pairs:          Dict[str, PairModel]
    signal_cfg:     SignalConfig
    signal_stats:   pd.DataFrame
    spread_quality: pd.DataFrame
    tuning:         pd.DataFrame = field(default_factory=pd.DataFrame)


def fit_pair_models(
    train_prices: pd.DataFrame,
    cfg=None,
) -> Tuple[pd.DataFrame, Dict[str, PairModel]]:
    """Screen pairs and fit β, min-hold and spread quality on train_prices."""
    from data_pipeline import build_sector_universe

    cfg = cfg or CFG
    universe = build_sector_universe(train_prices, cfg.sectors)
    ranked = screen_all_sectors(
        universe, cfg.screen, top_n_per_sector=TOP_N_PER_SECTOR, lookback_days=None,
    )
    if ranked.empty:
        return ranked, {}
    ranked = ranked[
        ranked["coint_pvalue"] < cfg.screen.coint_pvalue_threshold
    ].reset_index(drop=True)

    w = cfg.signal.zscore_window
    models: Dict[str, PairModel] = {}
    for _, row in ranked.iterrows():
        ty, tx = row["ticker_y"], row["ticker_x"]
        beta = float(row["hedge_ratio"])   # cointegrating β, train window
        spread_df = fixed_hedge_spread(
            np.log(train_prices[ty]), np.log(train_prices[tx]), beta, w,
        ).dropna(subset=["zscore_smoothed"])
        if len(spread_df) < 60:
            continue
        ou = fit_ou_process(spread_df["spread"])
        adf_p = adfuller(spread_df["spread"], maxlag=5, autolag="AIC")[1]
        models[row["pair"]] = PairModel(
            pair=row["pair"], ticker_y=ty, ticker_x=tx, hedge_ratio=beta,
            min_hold=estimate_min_hold(spread_df["zscore"]),
            train_spread=spread_df,
            train_regimes=detect_regime(spread_df),
            quality={"pair": row["pair"], "adf_pvalue": adf_p,
                     "half_life_days": ou["half_life"]},
        )
    ranked = ranked[ranked["pair"].isin(models)].reset_index(drop=True)
    return ranked, models


def train_signal_stats(
    models: Dict[str, PairModel],
    train_prices: pd.DataFrame,
    signal_cfg: SignalConfig,
) -> pd.DataFrame:
    """Kelly inputs from the trades signal_cfg would have made in training."""
    rows = []
    for name, m in models.items():
        sig = generate_signals(m.train_spread, signal_cfg, m.train_regimes,
                               min_hold=m.min_hold)
        trades = extract_trades(sig, name, train_prices[m.ticker_y],
                                train_prices[m.ticker_x])
        rows.append(signal_stats(sig, trades, name))
    return pd.DataFrame(rows)


def build_forward_signals(
    models: Dict[str, PairModel],
    history_prices: pd.DataFrame,
    forward_prices: pd.DataFrame,
    signal_cfg: SignalConfig,
    zscore_window: int,
) -> Dict[str, pd.DataFrame]:
    """Signals on forward_prices using β, min-hold and thresholds fixed beforehand."""
    out = {}
    for name, m in models.items():
        fwd, regimes = seeded_forward_spread(
            history_prices[m.ticker_y], history_prices[m.ticker_x],
            forward_prices[m.ticker_y], forward_prices[m.ticker_x],
            m.hedge_ratio, zscore_window, seed_bars=SEED_BARS,
        )
        if len(fwd) < 20:
            continue
        out[name] = generate_signals(fwd, signal_cfg, regimes, min_hold=m.min_hold)
    return out


def _with_thresholds(base: SignalConfig, entry: float, exit_: float, stop: float) -> SignalConfig:
    return dataclasses.replace(base, entry_z=entry, exit_z=exit_, stop_z=stop)


def _simulate(
    models: Dict[str, PairModel],
    ranked: pd.DataFrame,
    history_prices: pd.DataFrame,
    forward_prices: pd.DataFrame,
    signal_cfg: SignalConfig,
    risk_cfg: RiskConfig,
    zscore_window: int,
) -> Optional[dict]:
    """Backtest forward_prices with everything fitted on history_prices."""
    signals = build_forward_signals(models, history_prices, forward_prices,
                                    signal_cfg, zscore_window)
    if not signals:
        return None
    stats = train_signal_stats(models, history_prices, signal_cfg)
    quality = pd.DataFrame([m.quality for m in models.values()])
    bt = PairsBacktester(
        prices=forward_prices, signal_data=signals, ranked_pairs=ranked,
        signal_stats=stats, spread_quality=quality, cfg=risk_cfg,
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
    cfg=None,
    risk_cfg: Optional[RiskConfig] = None,
) -> Tuple[SignalConfig, pd.DataFrame]:
    """
    Pick (entry_z, exit_z, stop_z) using ONLY train_prices:
    fit on the first INNER_TRAIN_FRACTION, score on the remainder.
    """
    cfg = cfg or CFG
    risk_cfg = risk_cfg or cfg.risk
    cut = int(len(train_prices) * INNER_TRAIN_FRACTION)
    inner_train, inner_val = train_prices.iloc[:cut], train_prices.iloc[cut:]

    ranked, models = fit_pair_models(inner_train, cfg)
    rows = []
    if models:
        for e, x, s in threshold_grid():
            sc = _with_thresholds(cfg.signal, e, x, s)
            res = _simulate(models, ranked, inner_train, inner_val, sc,
                            risk_cfg, cfg.signal.zscore_window)
            n = 0 if res is None else len(res["trades"])
            sharpe = 0.0 if res is None or n == 0 else float(res["metrics"]["sharpe_ratio"])
            score = sharpe - (SPARSE_PENALTY if n < MIN_TUNE_TRADES else 0.0)
            rows.append({"entry_z": e, "exit_z": x, "stop_z": s,
                         "inner_val_sharpe": sharpe, "inner_val_trades": n,
                         "score": score})
    tuning = pd.DataFrame(rows)

    if tuning.empty or tuning["inner_val_trades"].sum() == 0:
        e, x, s = PRIOR_THRESHOLDS
        log.info("  Tuning: no inner-validation trades — using prior thresholds")
    else:
        best = tuning.sort_values(["score", "inner_val_trades"],
                                  ascending=False).iloc[0]
        e, x, s = float(best["entry_z"]), float(best["exit_z"]), float(best["stop_z"])
    return _with_thresholds(cfg.signal, e, x, s), tuning


def fit_fold_model(
    train_prices: pd.DataFrame,
    cfg=None,
    tune: bool = True,
    risk_cfg: Optional[RiskConfig] = None,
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
    stats = train_signal_stats(models, train_prices, signal_cfg) if models else pd.DataFrame()
    quality = pd.DataFrame([m.quality for m in models.values()])
    return FoldModel(
        train_end=train_prices.index[-1], ranked_pairs=ranked, pairs=models,
        signal_cfg=signal_cfg, signal_stats=stats, spread_quality=quality,
        tuning=tuning,
    )


# ---------------------------------------------------------------------------
# Single fold runner
# ---------------------------------------------------------------------------

def _empty_fold(fold_idx, train_idx, test_idx, model: Optional[FoldModel] = None) -> dict:
    out = {"fold": fold_idx + 1,
           "train_start": str(train_idx[0].date()), "train_end": str(train_idx[-1].date()),
           "test_start": str(test_idx[0].date()), "test_end": str(test_idx[-1].date()),
           "n_pairs": 0, "n_trades": 0,
           "total_return_pct": 0.0, "ann_return_pct": 0.0, "ann_vol_pct": 0.0,
           "sharpe": np.nan, "sortino": np.nan, "calmar": np.nan,
           "max_dd_pct": 0.0, "win_days_pct": 0.0}
    if model is not None:
        out.update(entry_z=model.signal_cfg.entry_z, exit_z=model.signal_cfg.exit_z,
                   stop_z=model.signal_cfg.stop_z)
    return out


def run_fold(
    fold_idx:  int,
    prices:    pd.DataFrame,
    train_idx: pd.DatetimeIndex,
    test_idx:  pd.DatetimeIndex,
    cfg=None,
    tune: bool = True,
    keep_blacklist: bool = False,
) -> dict:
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
                                    sc, cfg.signal.zscore_window)
    if not signals:
        print(f"  Fold {fold_idx+1}: No signals generated")
        return _empty_fold(fold_idx, train_idx, test_idx, model)

    bt = PairsBacktester(
        prices=test_prices, signal_data=signals, ranked_pairs=model.ranked_pairs,
        signal_stats=model.signal_stats, spread_quality=model.spread_quality,
        cfg=risk_cfg,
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
    cfg=None,
    tune: bool = True,
    keep_blacklist: bool = False,
) -> dict:
    cfg = cfg or CFG
    splits = generate_wf_splits(
        prices.index,
        train_years=cfg.backtest.train_years,
        test_years=cfg.backtest.test_years,
    )
    if not splits:
        print("Not enough data for walk-forward splits.")
        return {}

    fold_results, equity_curves = [], []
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
    combined_equity = _stitch_equity_curves(equity_curves) if equity_curves else None

    # Every fold counts. A fold with no trades is a flat (Sharpe 0) year, not
    # a fold to drop: dropping it would flatter the mean.
    sharpes = summary_df["sharpe"].fillna(0.0)
    agg = {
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
        from risk_manager import portfolio_risk_report
        agg["stitched_sharpe"] = portfolio_risk_report(combined_equity)["sharpe_ratio"]

    return {
        "fold_summary":    summary_df,
        "aggregate":       agg,
        "combined_equity": combined_equity,
        "fold_trades":     [r.get("trades", pd.DataFrame()) for r in fold_results],
    }


def _stitch_equity_curves(equity_curves: list) -> pd.Series:
    """Chain-link per-fold equity curves into one continuous OOS curve."""
    pieces = []
    running_equity = CFG.risk.capital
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
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os
    from data_pipeline import download_prices, validate_and_clean

    parser = argparse.ArgumentParser(description="Nested walk-forward validation")
    parser.add_argument("--no-tune", action="store_true",
                        help="skip nested tuning and use config.py thresholds "
                             "(those were chosen on test folds — not OOS)")
    parser.add_argument("--keep-blacklist", action="store_true",
                        help="apply config.py's hindsight pair blacklist")
    args = parser.parse_args()

    cfg = CFG
    os.makedirs("results", exist_ok=True)

    print("\n" + "="*60)
    print("  NESTED WALK-FORWARD VALIDATION")
    print("="*60)

    all_tickers = [t for tickers in cfg.sectors.values() for t in tickers]
    raw_prices  = download_prices(all_tickers, cfg.data.start_date, cfg.data.end_date)
    prices, _   = validate_and_clean(raw_prices, cfg.data.min_history)

    wf_results = run_walk_forward(prices, cfg, tune=not args.no_tune,
                                  keep_blacklist=args.keep_blacklist)
    if wf_results:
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
