"""Lead, round 3: SPY core + crypto trend sleeve. Pre-registered before any 2024+ crypto data is fetched.
Run: python3 -m strategies.lead_round3"""
import sys; sys.path.insert(0, ".")
from harness import evaluate
from strategies.crypto_strats import btc_eth_trend

GRID = [dict(lookback=lb, kind=k) for lb in [21, 63, 126, 252] for k in ["mom", "sma"]]

def spy_plus_crypto(d, core=1.0, **p):
    w = btc_eth_trend(d, **p)
    w["SPY"] = core
    return w

def crypto_ensemble(d, **_):
    """Average of all 8 grid members: no parameter choice at all."""
    return sum(btc_eth_trend(d, **g) for g in GRID) / len(GRID)

if __name__ == "__main__":
    evaluate(spy_plus_crypto, [dict(core=1.0, **g) for g in GRID], name="spy100_plus_crypto_trend",
             family="combo", agent="lead", hypothesis="crypto trend sleeve (<=25% gross) overlaid on 100% SPY: low corr adds return", crypto=True)
    evaluate(spy_plus_crypto, [dict(core=0.75, **g) for g in GRID], name="spy75_plus_crypto_trend",
             family="combo", agent="lead", hypothesis="75% SPY + crypto trend sleeve (<=25%)", crypto=True)
    evaluate(crypto_ensemble, [{}], name="crypto_trend_ensemble", family="crypto", agent="lead",
             hypothesis="parameter-free ensemble of the 8 BTC/ETH trend rules", crypto=True)
