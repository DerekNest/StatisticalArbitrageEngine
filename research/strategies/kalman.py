"""kalman: cointegration-style pairs trading with causal Kalman-filter hedge ratios.

Hypothesis: for economically linked pairs (same-industry stocks, sector ETF vs
SPY, substitute ETFs), the relative mispricing implied by a slowly-moving
hedge ratio mean-reverts over days to weeks, because arbitrageurs trade the
gap between the two legs (liquidity-driven, not information-driven).

Construction (all causal, data up to and including close t only):
  * State theta_t = [beta_t, alpha_t] of  log A_t = beta_t * log B_t + alpha_t,
    random-walk transition with variance delta*I, observation noise R_t
    estimated by an EWMA of squared innovations. One Kalman filter per pair,
    run over the whole history.
  * Trading signal: standardised innovation z_t = e_t / sqrt(S_t), where e_t is
    the one-step prediction error and S_t its variance (predicted from t-1).
  * Position per pair: long spread (+1: long A, short B) when z < -entry,
    short spread when z > entry; flat when z crosses back through -/+ exit.
  * Pair selection (rule-based, monthly): a pair is eligible at a month-end if
    the trailing 252-day correlation of daily log returns is >= 0.5 (fixed,
    not tuned). The eligibility decided at month-end m applies from the
    next month. Ineligible pairs are closed.
  * Hedge sizing (evolved in test 2): legs are sized by the Kalman beta, i.e.
    +slot/(1+beta) in A and -slot*beta/(1+beta) in B (test 1 used dollar-matched
    legs +/-slot/2, which left the traded spread's drift unhedged).
    Slots are equal-weight (1/N_pairs), so gross <= 1 before scaling.
  * Final gross is vol-targeted to 10% with harness.vol_target (causal).

Caveats: beta-sized legs are not dollar-neutral per pair (net = slot*(1-beta)/(1+beta)
times s), so portfolio net exposure is only approximately zero; corr_spy reports
the residual. Stock pairs use today's survivors (survivorship bias).
"""
import sys; sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from harness import evaluate, load, vol_target

# Economically linked pairs, chosen a priori (not from data).
PAIRS = [
    ("EWA", "EWC"),   # Australia vs Canada (commodity-linked developed markets)
    ("XLE", "USO"),   # energy equities vs crude oil
    ("GLD", "SLV"),   # gold vs silver
    ("IEF", "TLT"),   # intermediate vs long Treasuries
    ("EWG", "VGK"),   # Germany vs Eurozone/Europe
    ("XLU", "TLT"),   # utilities vs long bonds (rate-sensitive)
    ("XLK", "SPY"),   # tech sector vs market
    ("XLF", "SPY"),   # financials vs market
    ("XLE", "SPY"),   # energy vs market
    ("XLU", "SPY"),   # utilities vs market
    ("XOM", "CVX"),   # integrated oil majors (stocks, survivorship caveat)
    ("COP", "OXY"),   # E&P producers (stocks)
    ("JPM", "BAC"),   # money-centre banks (stocks)
    ("KO", "PEP"),    # beverages (stocks)
    ("GS", "MS"),     # investment banks (stocks)
    ("DUK", "SO"),    # utilities (stocks)
]
CORR_MIN = 0.5
CORR_WIN = 252
R_LAMBDA = 0.97       # EWMA for observation-noise estimate (Kalman gain)
V_LAMBDA = 0.99       # EWMA for innovation scale used to standardise z (~100 days)
VOL_TARGET = 0.10


def kalman_pair(y: np.ndarray, x: np.ndarray, delta: float):
    """Causal Kalman filter for y_t = beta_t x_t + alpha_t. Returns z-scores.

    NaN prices: the filter is not updated on that day (z = NaN)."""
    n = len(y)
    z = np.full(n, np.nan)
    beta_out = np.full(n, np.nan)
    Q = delta * np.eye(2)
    theta = np.array([1.0, 0.0])
    P = np.eye(2)
    R = 1e-4      # observation-noise variance used in the gain (EWMA of e^2)
    V = 1e-4      # scale of innovations, used to standardise z (EWMA of e^2)
    for t in range(n):
        if np.isnan(y[t]) or np.isnan(x[t]):
            continue
        F = np.array([x[t], 1.0])
        P = P + Q                              # predict
        e = y[t] - F @ theta                   # one-step innovation
        z[t] = e / np.sqrt(V)                  # standardised by past innovation scale (causal)
        S = F @ P @ F + R
        K = P @ F / S                          # update
        theta = theta + K * e
        P = P - np.outer(K, F) @ P
        R = max(R_LAMBDA * R + (1 - R_LAMBDA) * e * e, 1e-10)
        V = max(V_LAMBDA * V + (1 - V_LAMBDA) * e * e, 1e-12)
        beta_out[t] = theta[0]
    return z, beta_out


def spread_state(z: np.ndarray, entry: float, exit_: float, allowed: np.ndarray):
    """+1 long spread, -1 short spread, 0 flat. Pure function of z (causal)."""
    s = np.zeros(len(z))
    pos = 0
    for t in range(len(z)):
        if not allowed[t] or np.isnan(z[t]):
            pos = 0
        elif pos == 0:
            if z[t] < -entry:
                pos = 1
            elif z[t] > entry:
                pos = -1
        elif pos == 1 and z[t] >= -exit_:
            pos = 0
        elif pos == -1 and z[t] <= exit_:
            pos = 0
        s[t] = pos
    return s


def eligibility(logr: pd.DataFrame, a: str, b: str) -> pd.Series:
    """Daily boolean: pair eligible per the month-end rule (causal)."""
    c = logr[a].rolling(CORR_WIN, min_periods=CORR_WIN).corr(logr[b])
    monthly = c.resample("ME").last()            # value known at each month-end
    # reindex with ffill: a date uses the latest month-end <= that date
    daily = monthly.reindex(logr.index, method="ffill")
    return (daily >= CORR_MIN).fillna(False)


def kalman_pairs(d, delta: float = 1e-4, entry: float = 2.0, exit_: float = 0.5, hedge: str = "beta"):
    """Beta-hedged legs: $1 long A per $beta short B, where beta is the causal
    Kalman hedge ratio (elasticity of log A to log B). Pair slot is 1/N."""
    logp = np.log(d.close)
    logr = logp.diff()
    idx, cols = d.close.index, d.close.columns
    w = pd.DataFrame(0.0, index=idx, columns=cols)
    slot = 1.0 / len(PAIRS)
    for a, b in PAIRS:
        if a not in cols or b not in cols:
            continue
        valid = logp[a].notna() & logp[b].notna()
        elig = eligibility(logr, a, b) & valid
        y = logp[a].to_numpy()
        x = logp[b].to_numpy()
        z, beta = kalman_pair(y, x, delta)
        beta = np.clip(beta, 0.2, 3.0)           # causal; keeps hedge sensible
        allowed = elig.to_numpy() & ~np.isnan(beta)
        s = spread_state(z, entry, exit_, allowed)
        bh = np.nan_to_num(beta, nan=1.0)
        if hedge == "dollar":                    # test 1: dollar-matched legs
            w[a] += 0.5 * slot * s
            w[b] -= 0.5 * slot * s
        else:                                    # test 2: beta-sized legs
            w[a] += slot * s / (1 + bh)
            w[b] -= slot * s * bh / (1 + bh)
    return vol_target(w, d, target=VOL_TARGET, lookback=63, mode="cc")


if __name__ == "__main__":
    grid = [{"delta": dl, "entry": en, "exit_": 0.5, "hedge": "beta"}
            for dl in [1e-5, 1e-4, 1e-3]
            for en in [1.0, 1.5, 2.0, 2.5]]
    evaluate(kalman_pairs, grid, name="kalman_pairs_betahedge",
             family="kalman", agent="kalman",
             hypothesis=("Causal Kalman-filter hedge ratios on economically linked ETF/stock pairs; "
                         "trading the innovation z-score earns short-horizon relative-mispricing "
                         "mean reversion, equal-weight slots, Kalman-beta-sized legs, vol-targeted 10%."),
             mode="cc",
             note=("Test 2 (evolved from kalman_pairs_dynhedge, dollar-matched legs, OOS Sharpe -0.53, "
                   "ledger entry 'kalman_pairs_dynhedge'). Pairs fixed a priori; monthly rule keeps pairs with trailing 252d corr>=0.5. "
                   "Grid = delta x entry z (12 combos). Stock pairs have survivorship bias."))
