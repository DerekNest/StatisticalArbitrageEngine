"""Small statistics helpers shared by the carry studies."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

EULER_GAMMA = 0.5772156649

# Trial accounting for this study (see PREREGISTRATION.md): A 12 (6 circular + 6 amended), B 3, B2 8, C 12.
STUDY_TRIALS = 35
LEDGER_TRIALS = 440
PROJECT_TRIALS = STUDY_TRIALS + LEDGER_TRIALS


def ann_sharpe(excess: pd.Series, periods_per_year: float) -> float:
    sd = float(excess.std())
    return float(excess.mean() / sd * math.sqrt(periods_per_year)) if sd > 0 else float("nan")


def deflated_sharpe(sr_ann: float, n_obs: int, n_trials: int, sr_var_ann: float, skew: float, kurt: float,
                    periods_per_year: float) -> float:
    """Bailey and Lopez de Prado deflated Sharpe (probability the true SR > 0 after the best-of-N selection).

    Works on any observation frequency: sr_ann and sr_var_ann are annualised; they are converted to
    per-observation units with periods_per_year. kurt is raw (not excess) kurtosis.
    """
    sr = sr_ann / math.sqrt(periods_per_year)
    var = sr_var_ann / periods_per_year
    n = max(n_trials, 2)
    sr0 = math.sqrt(var) * ((1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / n) + EULER_GAMMA * stats.norm.ppf(1 - 1 / (n * math.e)))
    den = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr * sr, 1e-12))
    return float(stats.norm.cdf((sr - sr0) * math.sqrt(n_obs - 1) / den))


def max_drawdown(returns: pd.Series) -> float:
    wealth = (1 + returns.fillna(0)).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def mean_t_stat(x: pd.Series) -> float:
    return float(x.mean() / x.std() * math.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else float("nan")


def ledger_sharpe_variance(ledger_path) -> float:
    """Variance of annualised OOS Sharpes across all trials logged by the earlier project harness."""
    import json

    vals = [json.loads(line)["oos"]["sharpe"] for line in open(ledger_path) if '"oos"' in line]
    return float(np.var(vals))
