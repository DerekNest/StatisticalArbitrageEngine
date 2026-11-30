import numpy as np
import pandas as pd

from statarb.signals import estimate_min_hold
from statarb.strategy import (
    MIN_LOOKBACK_BARS,
    fit_pair_model,
    fit_pair_models,
    forward_signals,
    lookback_signal_stats,
    quality_table,
    signal_stats_table,
)


def _windows(prices, cut=504):
    return prices.iloc[:cut], prices.iloc[cut:cut + 252]


def _fit(prices, cfg, beta=1.0):
    lb, fw = _windows(prices)
    return fit_pair_model("AAA", "BBB", beta, lb, cfg), lb, fw


def test_fit_pair_model_basic(synthetic_prices, cfg):
    m, lb, _ = _fit(synthetic_prices, cfg, beta=0.9)
    assert m is not None
    assert m.pair == "AAA/BBB" and m.hedge_ratio == 0.9
    assert m.lookback_spread.index.max() <= lb.index.max()
    assert m.lookback_regimes.index.equals(m.lookback_spread.index)
    assert m.min_hold == estimate_min_hold(m.lookback_spread["zscore"])
    assert {"adf_pvalue", "half_life_days"} <= set(m.quality)


def test_fit_pair_model_too_short(synthetic_prices, cfg):
    short = synthetic_prices.iloc[: cfg.signal.zscore_window + MIN_LOOKBACK_BARS // 2]
    assert fit_pair_model("AAA", "BBB", 1.0, short, cfg) is None


def test_fit_pair_models_uses_screener_beta(synthetic_prices, cfg):
    lb, _ = _windows(synthetic_prices)
    ranked, models = fit_pair_models(lb, cfg)
    assert not ranked.empty and set(ranked["pair"]) == set(models)
    for _, row in ranked.iterrows():
        assert models[row["pair"]].hedge_ratio == float(row["hedge_ratio"])
    assert len(signal_stats_table(models, lb, cfg.signal)) == len(models)
    assert len(quality_table(models)) == len(models)


def test_lookback_stats_ignore_forward_prices(synthetic_prices, cfg):
    """Kelly stats are a function of the lookback window only."""
    m, lb, _ = _fit(synthetic_prices, cfg)
    assert m is not None
    a = lookback_signal_stats(m, lb, cfg.signal)
    assert {"win_rate", "avg_win", "avg_loss", "n_trades"} <= set(a)
    bumped = synthetic_prices.copy()
    bumped.iloc[504:, bumped.columns.get_loc("AAA")] *= 1.2
    m2 = fit_pair_model("AAA", "BBB", 1.0, bumped.iloc[:504], cfg)
    assert m2 is not None
    pd.testing.assert_series_equal(pd.Series(a), pd.Series(lookback_signal_stats(m2, lb, cfg.signal)))
    assert m.quality == m2.quality and m.min_hold == m2.min_hold


def test_forward_signals_cover_window_with_fixed_beta(synthetic_prices, cfg):
    m, lb, fw = _fit(synthetic_prices, cfg, beta=0.95)
    assert m is not None
    sig = forward_signals(m, lb, fw, cfg.signal, seed_bars=cfg.signal.zscore_seed_bars)
    assert sig is not None
    assert sig.index.equals(fw.index)                # seeded → full forward coverage
    assert (sig["hedge_ratio"] == 0.95).all()
    expected = np.log(fw["AAA"]) - 0.95 * np.log(fw["BBB"])
    np.testing.assert_allclose(sig["spread"], expected)


def test_forward_signals_are_causal(synthetic_prices, cfg):
    m, lb, fw = _fit(synthetic_prices, cfg)
    assert m is not None
    a = forward_signals(m, lb, fw, cfg.signal, seed_bars=20)
    fw2 = fw.copy()
    fw2.iloc[150:, fw2.columns.get_loc("AAA")] *= 1.3
    b = forward_signals(m, lb, fw2, cfg.signal, seed_bars=20)
    assert a is not None and b is not None
    cols = ["spread", "zscore_smoothed", "position", "trade_open", "trade_close"]
    pd.testing.assert_frame_equal(a[cols].iloc[:150], b[cols].iloc[:150])


def test_min_forward_bars(synthetic_prices, cfg):
    m, lb, fw = _fit(synthetic_prices, cfg)
    assert m is not None
    assert forward_signals(m, lb, fw.iloc[:30], cfg.signal, 20, min_forward_bars=60) is None
    assert forward_signals(m, lb, fw.iloc[:1], cfg.signal, 20, min_forward_bars=1) is not None
