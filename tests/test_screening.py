import numpy as np
import pandas as pd
import pytest

from statarb.config import ScreenConfig
from statarb.data import build_sector_universe
from statarb.screening import (
    chow_structural_break_test,
    estimate_half_life,
    hurst_exponent,
    screen_all_sectors,
    screen_pairs,
)

from .conftest import SYNTH_SECTORS, make_cointegrated_pair


def test_cointegrated_pair_passes():
    y, x = make_cointegrated_pair(n_bars=504, beta=1.0, phi=0.93)   # half-life ≈ 10 bars
    prices = pd.DataFrame({"Y": y, "X": x})
    res = screen_pairs(prices, "test", ScreenConfig(min_correlation=0.5))
    assert len(res) == 1
    assert res[0].hedge_ratio == pytest.approx(1.0, abs=0.15)
    assert res[0].coint_pvalue < 0.05


def test_independent_random_walks_rejected():
    rng = np.random.default_rng(11)
    idx = pd.bdate_range("2020-01-01", periods=504)
    prices = pd.DataFrame({
        "A": 50 * np.exp(np.cumsum(rng.normal(0, 0.01, 504))),
        "B": 50 * np.exp(np.cumsum(rng.normal(0, 0.01, 504))),
    }, idx)
    assert screen_pairs(prices, "test", ScreenConfig(min_correlation=0.0)) == []


def test_half_life_and_hurst_on_ar1():
    rng = np.random.default_rng(5)
    s = np.zeros(3000)
    for i in range(1, 3000):
        s[i] = 0.9 * s[i - 1] + rng.normal()
    s = pd.Series(s)
    assert estimate_half_life(s) == pytest.approx(np.log(2) / -np.log(0.9), rel=0.25)
    assert hurst_exponent(s) < 0.45
    walk = pd.Series(np.cumsum(rng.normal(size=3000)))
    assert hurst_exponent(walk) == pytest.approx(0.5, abs=0.1)


def test_chow_detects_change_in_dynamics():
    rng = np.random.default_rng(9)
    n = 800
    s = np.zeros(n)
    for i in range(1, n):
        phi = 0.5 if i < n // 2 else 0.99
        s[i] = phi * s[i - 1] + rng.normal(0, 0.01)
    broken, p = chow_structural_break_test(pd.Series(s), split_ratio=0.5, significance=0.001)
    assert broken and p < 0.001

    stable = np.zeros(n)
    for i in range(1, n):
        stable[i] = 0.8 * stable[i - 1] + rng.normal(0, 0.01)
    broken, _ = chow_structural_break_test(pd.Series(stable), 0.5, 0.001)
    assert not broken


def test_screen_all_sectors_shape(synthetic_prices):
    universe = build_sector_universe(synthetic_prices.iloc[:504], SYNTH_SECTORS)
    ranked = screen_all_sectors(universe, ScreenConfig(), top_n_per_sector=8)
    assert {"pair", "ticker_y", "ticker_x", "coint_pvalue", "hurst_exp", "score"} <= set(ranked.columns)
    assert ranked["score"].is_monotonic_decreasing
    # only same-sector pairs
    sector_of = {t: s for s, ts in SYNTH_SECTORS.items() for t in ts}
    assert all(sector_of[a] == sector_of[b] for a, b in zip(ranked["ticker_y"], ranked["ticker_x"]))
