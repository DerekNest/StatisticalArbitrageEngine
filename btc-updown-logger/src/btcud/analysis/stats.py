"""Significance tools: Holm and Benjamini-Hochberg corrections and the deflated Sharpe ratio."""

from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import NormalDist

import numpy as np
from numpy.typing import NDArray

_N = NormalDist()
EULER_GAMMA = 0.5772156649015329


def t_pvalue_one_sided(mean: float, std: float, n: int) -> float:
    """P(mean this large | true mean 0), normal approximation to the t statistic (n is large)."""
    if n < 2 or std <= 0:
        return 1.0
    return 1.0 - _N.cdf(mean / (std / math.sqrt(n)))


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values (controls family-wise error)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def benjamini_hochberg(pvalues: Sequence[float]) -> list[float]:
    """BH adjusted p-values (controls the false discovery rate)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i], reverse=True)
    adjusted = [0.0] * m
    running = 1.0
    for pos, i in enumerate(order):
        rank = m - pos
        running = min(running, pvalues[i] * m / rank)
        adjusted[i] = min(1.0, running)
    return adjusted


def moments(x: NDArray[np.float64]) -> tuple[float, float, float, float]:
    """Mean, standard deviation (ddof=1), skewness and (non-excess) kurtosis."""
    n = len(x)
    if n < 4:
        return float(x.mean()) if n else 0.0, 0.0, 0.0, 3.0
    mean = float(x.mean())
    std = float(x.std(ddof=1))
    if std == 0:
        return mean, 0.0, 0.0, 3.0
    z = (x - mean) / x.std()
    return mean, std, float((z**3).mean()), float((z**4).mean())


def expected_max_sharpe(sr_variance: float, n_trials: int) -> float:
    """Expected maximum Sharpe among `n_trials` independent trials with zero true edge.

    SR0 = sqrt(V[SR]) * ((1 - g) * Phi^-1(1 - 1/N) + g * Phi^-1(1 - 1/(N e))), g = Euler-Mascheroni.
    """
    if n_trials <= 1 or sr_variance <= 0:
        return 0.0
    return math.sqrt(sr_variance) * (
        (1 - EULER_GAMMA) * _N.inv_cdf(1 - 1 / n_trials)
        + EULER_GAMMA * _N.inv_cdf(1 - 1 / (n_trials * math.e))
    )


def deflated_sharpe(
    sr: float, n_obs: int, skew: float, kurt: float, sr_variance: float, n_trials: int
) -> float:
    """Probability the true Sharpe exceeds the best-of-N null (Bailey and Lopez de Prado, 2014).

    `sr` is the per-observation (not annualised) Sharpe of the selected variant; `kurt` is
    non-excess kurtosis. With one trial this reduces to the probabilistic Sharpe ratio vs 0.
    """
    if n_obs < 3:
        return 0.0
    sr0 = expected_max_sharpe(sr_variance, n_trials)
    denom = 1 - skew * sr + (kurt - 1) / 4 * sr**2
    if denom <= 0:
        return 0.0
    return _N.cdf((sr - sr0) * math.sqrt(n_obs - 1) / math.sqrt(denom))
