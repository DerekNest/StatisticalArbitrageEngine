"""Shared fixtures: a small synthetic universe with known cointegrated pairs."""

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import CFG  # noqa: E402

SYNTH_SECTORS = {
    "alpha": ["AAA", "AAB", "AAC"],
    "beta":  ["BBA", "BBB", "BBC"],
}


def make_synthetic_prices(n_bars: int = 820, seed: int = 7) -> pd.DataFrame:
    """
    Each sector shares one random-walk factor. Every ticker is
    log P = a + b * factor + OU noise, so every same-sector pair is
    cointegrated with a mean-reverting spread (half-life ~10 bars).
    """
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n_bars)
    cols = {}
    for tickers in SYNTH_SECTORS.values():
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
    return make_synthetic_prices()


@pytest.fixture(scope="session")
def synth_cfg():
    cfg = dataclasses.replace(CFG, sectors=SYNTH_SECTORS)
    # Chow test at p<0.001 is fine on synthetic data; keep defaults otherwise.
    return cfg
