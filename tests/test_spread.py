import numpy as np
import pandas as pd
import pytest

from statarb.spread import (
    SPREAD_COLUMNS,
    compute_spread,
    detect_regime,
    fit_ou_process,
    fixed_hedge_spread,
    seeded_forward_spread,
)

from .conftest import make_cointegrated_pair


def test_rolling_ols_recovers_hedge_ratio():
    y, x = make_cointegrated_pair(n_bars=800, beta=1.3)
    df = compute_spread(y, x, window=250)
    assert float(df["hedge_ratio"].dropna().iloc[-1]) == pytest.approx(1.3, abs=0.15)


def test_compute_spread_definition():
    y, x = make_cointegrated_pair()
    df = compute_spread(y, x, window=40)
    expected = df["log_y"] - df["hedge_ratio"] * df["log_x"]
    pd.testing.assert_series_equal(df["spread"], expected, check_names=False)
    z = (df["spread"] - df["spread_mean"]) / df["spread_std"]
    pd.testing.assert_series_equal(df["zscore"], z, check_names=False)


def test_compute_spread_is_causal():
    """Changing future prices must not change past z-scores."""
    y, x = make_cointegrated_pair(n_bars=400)
    base = compute_spread(y, x, window=40)
    y2 = y.copy()
    y2.iloc[300:] *= 1.5
    bumped = compute_spread(y2, x, window=40)
    pd.testing.assert_frame_equal(base.iloc[:300], bumped.iloc[:300])


def _split(y, x, cut):
    return y.iloc[:cut], x.iloc[:cut], y.iloc[cut:], x.iloc[cut:]


def build_forward_spread(ly, lx, fy, fx, hedge_ratio, window, seed_bars=0):
    df, _ = seeded_forward_spread(ly, lx, fy, fx, hedge_ratio, window, seed_bars=seed_bars)
    return df


def test_fixed_hedge_spread_definition():
    y, x = make_cointegrated_pair()
    ly, lx = np.log(y), np.log(x)
    df = fixed_hedge_spread(ly, lx, 1.3, 40)
    assert list(df.columns) == SPREAD_COLUMNS
    pd.testing.assert_series_equal(df["spread"], ly - 1.3 * lx, check_names=False)
    assert (df["hedge_ratio"] == 1.3).all()


def test_forward_spread_uses_fixed_hedge_and_forward_index():
    y, x = make_cointegrated_pair(n_bars=500)
    ly, lx, fy, fx = _split(y, x, 300)
    df = build_forward_spread(ly, lx, fy, fx, hedge_ratio=1.25, window=20)
    assert list(df.columns) == SPREAD_COLUMNS
    assert (df["hedge_ratio"] == 1.25).all()
    assert df.index.isin(fy.index).all()
    # Unseeded: first window//2 - 1 bars are warm-up and dropped
    assert df.index[0] == fy.index[20 // 2 - 1]


def test_forward_spread_seeding_matches_manual_concat():
    y, x = make_cointegrated_pair(n_bars=500)
    ly, lx, fy, fx = _split(y, x, 300)
    w, beta = 20, 1.2
    df = build_forward_spread(ly, lx, fy, fx, hedge_ratio=beta, window=w, seed_bars=w)

    comb = np.log(pd.concat([y.iloc[300 - w:300], fy])) - beta * np.log(pd.concat([x.iloc[300 - w:300], fx]))
    z = (comb - comb.rolling(w, min_periods=w // 2).mean()) / comb.rolling(w, min_periods=w // 2).std()
    z_sm = z.ewm(span=3, adjust=False).mean().loc[fy.index]
    assert df.index.equals(fy.index)          # calibrated from forward day 1
    np.testing.assert_allclose(df["zscore_smoothed"].to_numpy(), z_sm.to_numpy())


def test_forward_spread_seed_ignores_overlapping_lookback_bar():
    """Backtester lookback includes the rescreen date; the seed must not duplicate it."""
    y, x = make_cointegrated_pair(n_bars=500)
    ly, lx = y.iloc[:301], x.iloc[:301]   # overlaps forward's first bar
    fy, fx = y.iloc[300:], x.iloc[300:]
    df = build_forward_spread(ly, lx, fy, fx, hedge_ratio=1.0, window=20, seed_bars=20)
    assert not df.index.duplicated().any()
    assert df.index.equals(fy.index)


def test_forward_spread_is_causal():
    y, x = make_cointegrated_pair(n_bars=500)
    ly, lx, fy, fx = _split(y, x, 300)
    base = build_forward_spread(ly, lx, fy, fx, 1.3, 20, seed_bars=20)
    fy2 = fy.copy()
    fy2.iloc[100:] *= 0.7
    bumped = build_forward_spread(ly, lx, fy2, fx, 1.3, 20, seed_bars=20)
    pd.testing.assert_frame_equal(base.iloc[:100], bumped.iloc[:100])


def test_seeded_regimes_align_with_forward_rows():
    y, x = make_cointegrated_pair(n_bars=500)
    ly, lx, fy, fx = _split(y, x, 300)
    df, regimes = seeded_forward_spread(ly, lx, fy, fx, 1.3, 20, seed_bars=126)
    assert regimes.index.equals(df.index)
    assert regimes.notna().all()


def test_forward_spread_empty_forward():
    y, x = make_cointegrated_pair(n_bars=100)
    df = build_forward_spread(y, x, y.iloc[:0], x.iloc[:0], 1.0, 20)
    assert df.empty


def test_ou_half_life_matches_ar1():
    rng = np.random.default_rng(3)
    phi, n = 0.9, 5000
    s = np.zeros(n)
    for i in range(1, n):
        s[i] = phi * s[i - 1] + rng.normal(0, 0.01)
    ou = fit_ou_process(pd.Series(s))
    expected_hl = np.log(2) / -np.log(phi)   # ≈ 6.6 bars
    assert ou["half_life"] == pytest.approx(expected_hl, rel=0.2)
    assert ou["kappa"] > 0


def test_ou_not_mean_reverting():
    rng = np.random.default_rng(4)
    trend = pd.Series(np.arange(500) * 0.01 + rng.normal(0, 1e-4, 500))
    ou = fit_ou_process(np.exp(trend))   # explosive growth → no mean reversion
    assert ou["half_life"] == float("inf")


def test_detect_regime_labels():
    y, x = make_cointegrated_pair(n_bars=400)
    df = compute_spread(y, x, window=20)
    regimes = detect_regime(df)
    assert regimes.index.equals(df.index)
    assert set(regimes.unique()) <= {"normal", "volatile", "trending", "breakdown"}
