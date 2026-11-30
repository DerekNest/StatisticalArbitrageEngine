import pandas as pd
import pytest

from statarb.strategy import build_pair_model


def _windows(prices, cut=504):
    return prices.iloc[:cut], prices.iloc[cut:cut + 252]


def test_build_pair_model_basic(synthetic_prices, cfg):
    lb, fw = _windows(synthetic_prices)
    m = build_pair_model("AAA", "BBB", lb, fw, cfg, seed_bars=cfg.signal.zscore_window)
    assert m is not None
    assert m.pair == "AAA/BBB"
    assert m.signals.index.equals(fw.index)        # seeded → full forward coverage
    assert (m.signals["hedge_ratio"] == m.hedge_ratio).all()
    assert {"win_rate", "avg_win", "avg_loss", "n_trades"} <= set(m.stats)
    assert {"adf_pvalue", "half_life_days"} <= set(m.quality)


def test_lookback_stats_ignore_forward_prices(synthetic_prices, cfg):
    """stats_source='lookback' must not depend on the window being traded."""
    lb, fw = _windows(synthetic_prices)
    a = build_pair_model("AAA", "BBB", lb, fw, cfg, stats_source="lookback")
    fw2 = fw.copy()
    fw2["AAA"] *= 1.2
    b = build_pair_model("AAA", "BBB", lb, fw2, cfg, stats_source="lookback")
    pd.testing.assert_series_equal(pd.Series(a.stats), pd.Series(b.stats))
    assert a.quality == b.quality and a.hedge_ratio == b.hedge_ratio


def test_forward_stats_do_depend_on_forward_prices(synthetic_prices, cfg):
    lb, fw = _windows(synthetic_prices)
    a = build_pair_model("AAA", "BBB", lb, fw, cfg, stats_source="forward")
    # forward stats count the round trips completed inside the forward window
    assert a.stats["n_trades"] <= int(a.signals["trade_close"].sum())
    fw2 = fw.copy()
    fw2.iloc[100:, fw2.columns.get_loc("AAA")] *= 1.2
    b = build_pair_model("AAA", "BBB", lb, fw2, cfg, stats_source="forward")
    assert a.quality != b.quality


def test_signals_are_causal(synthetic_prices, cfg):
    lb, fw = _windows(synthetic_prices)
    a = build_pair_model("AAA", "BBB", lb, fw, cfg, seed_bars=20)
    fw2 = fw.copy()
    fw2.iloc[150:, fw2.columns.get_loc("AAA")] *= 1.3
    b = build_pair_model("AAA", "BBB", lb, fw2, cfg, seed_bars=20)
    cols = ["spread", "zscore_smoothed", "position", "trade_open", "trade_close"]
    pd.testing.assert_frame_equal(a.signals[cols].iloc[:150], b.signals[cols].iloc[:150])


def test_min_forward_bars(synthetic_prices, cfg):
    lb, fw = _windows(synthetic_prices)
    assert build_pair_model("AAA", "BBB", lb, fw.iloc[:30], cfg, min_forward_bars=60) is None


def test_bad_stats_source(synthetic_prices, cfg):
    lb, fw = _windows(synthetic_prices)
    with pytest.raises(ValueError):
        build_pair_model("AAA", "BBB", lb, fw, cfg, stats_source="test")  # type: ignore[arg-type]
