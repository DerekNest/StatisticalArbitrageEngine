import numpy as np
import pandas as pd

from statarb.config import SignalConfig
from statarb.signals import extract_trades, generate_signals, signal_stats


def _frame(z, spread=None):
    idx = pd.bdate_range("2021-01-01", periods=len(z))
    z = pd.Series(z, idx, dtype=float)
    spread = z * 0.01 if spread is None else pd.Series(spread, idx, dtype=float)
    return pd.DataFrame({"zscore": z, "zscore_smoothed": z, "spread": spread,
                         "hedge_ratio": 1.0})


CFG = SignalConfig(entry_z=2.0, exit_z=0.5, stop_z=3.5, max_hold_bars=45)


def test_entry_uses_previous_bar_zscore():
    z = [0, 0, -2.5, -1.0, -0.2, 0, 0]
    sig = generate_signals(_frame(z), CFG)
    # z crosses -2 on bar 2 → trade opens on bar 3 (T+1), long spread
    assert sig["trade_open"].tolist().index(True) == 3
    assert sig["position"].iloc[3] == 1


def test_short_entry_and_exit_after_min_hold():
    z = [0, 2.5, 1.5, 1.0, 0.8, 0.3, 0.1, 0, 0]
    sig = generate_signals(_frame(z), CFG)
    opens = np.flatnonzero(sig["trade_open"])
    closes = np.flatnonzero(sig["trade_close"])
    assert opens.tolist() == [2]
    assert sig["position"].iloc[2] == -1
    # |z_prev| <= 0.5 first on bar 6 (z[5]=0.3) and hold_count >= 3 by then
    assert closes.tolist() == [6]
    assert sig["position"].iloc[6] == 0


def test_stop_loss():
    z = [0, -2.5, -3.0, -3.8, -3.0, 0]
    sig = generate_signals(_frame(z), CFG)
    assert np.flatnonzero(sig["trade_close"]).tolist() == [4]   # z_prev=-3.8 ≥ stop
    # Current behaviour: there is no cooldown, so the very next bar re-enters
    # because |z_prev| = 3.0 is still beyond entry_z.
    assert np.flatnonzero(sig["trade_open"]).tolist() == [2, 5]


def test_time_stop():
    z = [0, -2.5] + [-1.5] * 60
    sig = generate_signals(_frame(z), CFG)
    open_i = np.flatnonzero(sig["trade_open"])[0]
    close_i = np.flatnonzero(sig["trade_close"])[0]
    assert close_i - open_i == CFG.max_hold_bars


def test_breakdown_regime_closes_and_blocks_entries():
    z = [0, -2.5, -1.5, -1.5, -2.6, -2.6, 0]
    idx = pd.bdate_range("2021-01-01", periods=len(z))
    regime = pd.Series(["normal", "normal", "normal", "breakdown", "breakdown", "breakdown", "normal"], idx)
    sig = generate_signals(_frame(z), CFG, regime)
    assert sig["trade_open"].iloc[2]
    assert sig["trade_close"].iloc[3]
    assert not sig["trade_open"].iloc[4:6].any()


def test_signal_column_is_shifted_position():
    z = [0, -2.5, -1.0, -0.2, 0, 0]
    sig = generate_signals(_frame(z), CFG)
    assert sig["signal"].tolist() == [0] + sig["position"].tolist()[:-1]


def test_extract_trades_pnl_sign_and_stats():
    # long spread entered at spread=-0.03, exits when spread back near 0
    z = [0, -2.5, -2.2, -1.0, -0.4, -0.2, 0]
    spread = [0, -0.03, -0.03, -0.01, -0.004, -0.002, 0]
    df = _frame(z, spread)
    sig = generate_signals(df, CFG)
    px = pd.Series(100.0, df.index)
    trades = extract_trades(sig, "Y/X", px, px, stop_z=CFG.stop_z)
    assert len(trades) == 1
    t = trades.iloc[0]
    assert t["direction"] == "LONG"
    assert t["spread_pnl"] > 0 and bool(t["win"])
    st = signal_stats(sig, trades, "Y/X")
    assert st["n_trades"] == 1 and st["win_rate"] == 100.0


def test_signal_stats_empty():
    st = signal_stats(_frame([0, 0]), pd.DataFrame(), "Y/X")
    assert st["n_trades"] == 0 and st["win_rate"] == 0.0
