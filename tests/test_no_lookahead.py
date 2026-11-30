"""
Regression tests: nothing from the test window may reach anything fitted
for that test window, and test-window signals must be causal.
"""

import numpy as np
import pandas as pd
import pytest

import statarb.strategy as strategy
import statarb.walk_forward as wf
from statarb.backtest import PairsBacktester, hedge_leg_shares
from statarb.signals import generate_signals
from statarb.spread import fixed_hedge_spread, seeded_forward_spread


def _split(prices, cfg):
    splits = wf.generate_wf_splits(prices.index, cfg.backtest.train_years,
                                   cfg.backtest.test_years)
    assert splits, "synthetic data too short for one fold"
    return splits[0]


def _corrupt_after(prices: pd.DataFrame, start: pd.Timestamp, seed: int = 1) -> pd.DataFrame:
    """Replace every price on/after `start` with an unrelated random walk."""
    rng = np.random.default_rng(seed)
    out = prices.copy()
    mask = out.index >= start
    n = int(mask.sum())
    for c in out.columns:
        last = out.loc[~mask, c].iloc[-1]
        out.loc[mask, c] = last * np.exp(np.cumsum(rng.normal(0, 0.05, n)))
    return out


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def test_splits_are_ordered_and_test_windows_do_not_overlap(synth_prices):
    idx = pd.bdate_range("2010-01-01", periods=252 * 6)
    splits = wf.generate_wf_splits(idx, 2, 1)
    assert len(splits) == 4
    for tr, te in splits:
        assert tr[-1] < te[0]
        assert len(tr) == 504 and len(te) == 252
    for (_, a), (_, b) in zip(splits, splits[1:]):
        assert a[-1] < b[0]


# ---------------------------------------------------------------------------
# The fold model is a function of training data only
# ---------------------------------------------------------------------------

def test_screening_and_tuning_only_ever_see_training_dates(synth_prices, synth_cfg, monkeypatch):
    train_idx, test_idx = _split(synth_prices, synth_cfg)
    seen_max_dates = []
    real_screen = strategy.screen_all_sectors

    def spy(universe, *a, **k):
        seen_max_dates.extend(df.index.max() for df in universe.values())
        return real_screen(universe, *a, **k)

    monkeypatch.setattr(strategy, "screen_all_sectors", spy)

    real_fit = wf.fit_fold_model
    fit_inputs = []

    def fit_spy(train_prices, *a, **k):
        fit_inputs.append(train_prices.index.max())
        return real_fit(train_prices, *a, **k)

    monkeypatch.setattr(wf, "fit_fold_model", fit_spy)
    wf.run_fold(0, synth_prices, train_idx, test_idx, synth_cfg, tune=True)

    assert fit_inputs and max(fit_inputs) < test_idx[0]
    # one screen for the inner (tuning) split and one for the full train window
    assert len(seen_max_dates) >= 2
    assert max(seen_max_dates) < test_idx[0]


def test_fold_model_unchanged_when_test_data_is_replaced(synth_prices, synth_cfg, monkeypatch):
    train_idx, test_idx = _split(synth_prices, synth_cfg)
    corrupted = _corrupt_after(synth_prices, test_idx[0])

    captured = []
    real_fit = wf.fit_fold_model
    monkeypatch.setattr(wf, "fit_fold_model",
                        lambda *a, **k: captured.append(real_fit(*a, **k)) or captured[-1])

    wf.run_fold(0, synth_prices, train_idx, test_idx, synth_cfg, tune=True)
    wf.run_fold(0, corrupted, train_idx, test_idx, synth_cfg, tune=True)
    clean, dirty = captured

    assert clean.pairs, "expected the synthetic universe to yield pairs"
    assert (clean.signal_cfg.entry_z, clean.signal_cfg.exit_z, clean.signal_cfg.stop_z) == \
           (dirty.signal_cfg.entry_z, dirty.signal_cfg.exit_z, dirty.signal_cfg.stop_z)
    assert list(clean.pairs) == list(dirty.pairs)
    for name in clean.pairs:
        assert clean.pairs[name].hedge_ratio == dirty.pairs[name].hedge_ratio
        assert clean.pairs[name].min_hold == dirty.pairs[name].min_hold
    pd.testing.assert_frame_equal(clean.signal_stats, dirty.signal_stats)
    pd.testing.assert_frame_equal(clean.spread_quality, dirty.spread_quality)
    pd.testing.assert_frame_equal(clean.tuning, dirty.tuning)


def test_tuning_picks_a_grid_combo_or_the_prior(synth_prices, synth_cfg):
    """Tuning on train data alone returns a valid, pre-declared threshold set."""
    train = synth_prices.iloc[:504]
    sc, tuning = wf.tune_thresholds(train, synth_cfg)
    assert not tuning.empty
    allowed = set(wf.threshold_grid(synth_cfg.tuning)) | {wf.PRIOR_THRESHOLDS}
    assert (sc.entry_z, sc.exit_z, sc.stop_z) in allowed


def test_sizing_stats_come_from_training_trades(synth_prices, synth_cfg):
    train = synth_prices.iloc[:504]
    model = wf.fit_fold_model(train, synth_cfg, tune=False)
    recomputed = strategy.signal_stats_table(model.pairs, train, model.signal_cfg)
    pd.testing.assert_frame_equal(model.signal_stats, recomputed)


# ---------------------------------------------------------------------------
# Test-window signals are causal
# ---------------------------------------------------------------------------

def test_forward_signals_do_not_depend_on_future_prices(synth_prices, synth_cfg):
    train_idx, test_idx = _split(synth_prices, synth_cfg)
    train = synth_prices.loc[train_idx]
    test = synth_prices.loc[test_idx]
    model = wf.fit_fold_model(train, synth_cfg, tune=False)

    cut = test.index[120]
    test_corrupt = _corrupt_after(test, cut)
    a = wf.build_forward_signals(model.pairs, train, test, model.signal_cfg,
                                 synth_cfg.signal.zscore_window)
    b = wf.build_forward_signals(model.pairs, train, test_corrupt, model.signal_cfg,
                                 synth_cfg.signal.zscore_window)
    cols = ["spread", "zscore", "zscore_smoothed", "position", "trade_open", "trade_close"]
    for name in a:
        before = a[name].index < cut
        pd.testing.assert_frame_equal(a[name].loc[before, cols], b[name].loc[before, cols])


def test_seeded_spread_drops_overlapping_history_bar(synth_prices):
    hist = synth_prices.iloc[:300]
    fwd = synth_prices.iloc[299:400]       # overlaps by one bar
    df, regimes = seeded_forward_spread(hist["AAA"], hist["AAB"], fwd["AAA"], fwd["AAB"],
                                        1.0, 20, seed_bars=126)
    assert df.index.is_unique
    assert df.index.min() >= fwd.index[0]
    assert regimes.index.equals(df.index)


def test_explicit_min_hold_is_respected(synth_prices):
    s = fixed_hedge_spread(np.log(synth_prices["AAA"]), np.log(synth_prices["AAB"]),
                           1.0, 20).dropna(subset=["zscore_smoothed"])
    sig = generate_signals(s, min_hold=40)
    # every normal exit (not stop/time/regime) must come after >= 40 bars
    held = sig["bars_held"].shift(1)[sig["trade_close"]]
    z_prev = sig["zscore_smoothed"].shift(1)[sig["trade_close"]].abs()
    normal = z_prev < 3.0
    assert (held[normal] >= 39).all()


# ---------------------------------------------------------------------------
# Hedge ratio is a dollar ratio
# ---------------------------------------------------------------------------

def test_hedge_leg_shares_is_dollar_ratio():
    sy, sx = hedge_leg_shares(10_000, price_y=200.0, price_x=25.0, hedge_ratio=0.8)
    assert sy == pytest.approx(50.0)
    assert sx * 25.0 == pytest.approx(0.8 * 10_000)


def test_dollar_hedge_neutralises_common_factor_move():
    """
    If log Y = beta * log X exactly, a move in X moves Y by beta in log terms.
    The dollar-hedged book should have ~zero P&L; the old share-ratio hedge
    should not when prices differ.
    """
    beta, px0 = 0.8, 25.0
    py0 = px0 ** beta * 30           # log Y = log 30 + beta log X
    sy, sx = hedge_leg_shares(10_000, py0, px0, beta)
    px1 = px0 * 1.01
    py1 = py0 * (px1 / px0) ** beta
    pnl_new = sy * (py1 - py0) - sx * (px1 - px0)
    pnl_old = sy * (py1 - py0) - (beta * sy) * (px1 - px0)
    assert abs(pnl_new) < 0.5                      # second-order residue only
    assert abs(pnl_old) > 20 * abs(pnl_new)


def test_backtester_sizes_x_leg_in_dollars(synth_prices):
    idx = synth_prices.index[:5]
    sig = pd.DataFrame({"hedge_ratio": 0.8, "position": 1, "trade_open": True,
                        "trade_close": False, "zscore_smoothed": -2.5}, index=idx)
    stats = pd.DataFrame([{"pair": "AAA/AAB", "n_trades": 10, "win_rate": 60.0,
                           "avg_win": 0.02, "avg_loss": -0.01, "profit_factor": 2.0}])
    bt = PairsBacktester(prices=synth_prices.loc[idx], signal_data={"AAA/AAB": sig},
                         ranked_pairs=pd.DataFrame(), signal_stats=stats,
                         spread_quality=pd.DataFrame())
    sy, sx, ny = bt._compute_position_size("AAA/AAB", sig.iloc[0], 120.0, 30.0, 1.0)
    assert ny > 0
    assert sx * 30.0 == pytest.approx(0.8 * sy * 120.0)
