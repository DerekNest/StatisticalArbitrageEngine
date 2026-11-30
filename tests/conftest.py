"""Shared fixtures: deterministic synthetic price universes (no network)."""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
import pytest

from statarb.config import Config, make_config

SYNTH_SECTORS: dict[str, list[str]] = {
    "alpha": ["AAA", "BBB", "CCC", "DDD"],
    "beta":  ["EEE", "FFF", "GGG"],
}


def make_synthetic_prices(n_bars: int = 1300, seed: int = 7) -> pd.DataFrame:
    """
    Two sectors whose stocks load on a shared random-walk factor plus an
    AR(1) residual (half-life ≈ 10 bars), so same-sector pairs are
    cointegrated. The last ticker in each sector also carries a slow random
    walk so not every pair is equally clean.
    """
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-02", periods=n_bars)
    cols: dict[str, np.ndarray] = {}
    for s_i, tickers in enumerate(SYNTH_SECTORS.values()):
        factor = np.cumsum(rng.normal(0.0003, 0.015, n_bars))
        for k, t in enumerate(tickers):
            load = 0.8 + 0.15 * k
            phi = 0.93
            e = np.zeros(n_bars)
            for i in range(1, n_bars):
                e[i] = phi * e[i - 1] + rng.normal(0, 0.005)
            noise = np.cumsum(rng.normal(0, 0.0015, n_bars)) if k == len(tickers) - 1 else 0
            cols[t] = np.exp(np.log(40 + 15 * k + 10 * s_i) + load * factor + e + noise)
    return pd.DataFrame(cols, index=idx)


def make_cointegrated_pair(
    n_bars: int = 600, beta: float = 1.3, phi: float = 0.9, seed: int = 0,
) -> tuple[pd.Series, pd.Series]:
    """log(Y) = beta * log(X) + c + AR(1) noise."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n_bars)
    log_x = np.log(50) + np.cumsum(rng.normal(0, 0.015, n_bars))
    e = np.zeros(n_bars)
    for i in range(1, n_bars):
        e[i] = phi * e[i - 1] + rng.normal(0, 0.01)
    log_y = 0.2 + beta * log_x + e
    return pd.Series(np.exp(log_y), idx, name="Y"), pd.Series(np.exp(log_x), idx, name="X")


@pytest.fixture(autouse=True)
def _quiet() -> None:
    logging.getLogger("statarb").setLevel(logging.WARNING)
    warnings.filterwarnings("ignore")


@pytest.fixture(scope="session")
def synthetic_prices() -> pd.DataFrame:
    return make_synthetic_prices()


@pytest.fixture
def cfg() -> Config:
    c = make_config("1d")
    c.sectors = {k: list(v) for k, v in SYNTH_SECTORS.items()}
    return c


# ---------------------------------------------------------------------------
# Look-ahead regression universe (tests/test_no_lookahead.py)
# ---------------------------------------------------------------------------

LOOKAHEAD_SECTORS: dict[str, list[str]] = {
    "alpha": ["AAA", "AAB", "AAC"],
    "beta":  ["BBA", "BBB", "BBC"],
}


def make_lookahead_prices(n_bars: int = 820, seed: int = 7) -> pd.DataFrame:
    """
    Each sector shares one random-walk factor. Every ticker is
    log P = a + b * factor + AR(1) noise, so every same-sector pair is
    cointegrated with a mean-reverting spread (half-life ≈ 10 bars).
    """
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n_bars)
    cols: dict[str, np.ndarray] = {}
    for tickers in LOOKAHEAD_SECTORS.values():
        factor = np.cumsum(rng.normal(0, 0.012, n_bars)) + np.log(50)
        for k, t in enumerate(tickers):
            ou = np.zeros(n_bars)
            for i in range(1, n_bars):
                ou[i] = 0.93 * ou[i - 1] + rng.normal(0, 0.006)
            loadings = 0.8 + 0.2 * k
            cols[t] = np.exp(0.3 * k + loadings * factor + ou)
    return pd.DataFrame(cols, index=idx)


@pytest.fixture(scope="session")
def synth_prices() -> pd.DataFrame:
    return make_lookahead_prices()


@pytest.fixture
def synth_cfg() -> Config:
    c = make_config("1d")
    c.sectors = {k: list(v) for k, v in LOOKAHEAD_SECTORS.items()}
    return c
