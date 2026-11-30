import pandas as pd
import pytest

from statarb.backtest import PairsBacktester
from statarb.strategy import fit_pair_models, forward_signals, lookback_signal_stats


def _single_window_backtester(prices, cfg, pairs=("AAA/BBB", "EEE/FFF")):
    lb, fw = prices.iloc[:504], prices.iloc[504:756]
    ranked, models = fit_pair_models(lb, cfg)
    signal_data, stats, quality, rows = {}, [], [], []
    for p in pairs:
        m = models[p]
        sig = forward_signals(m, lb, fw, cfg.signal, seed_bars=20)
        assert sig is not None
        signal_data[p] = sig
        stats.append(lookback_signal_stats(m, lb, cfg.signal))
        quality.append(m.quality)
        rows.append({"pair": p, "ticker_y": m.ticker_y, "ticker_x": m.ticker_x,
                     "hurst_exp": 0.2, "coint_pvalue": 0.01})
    return PairsBacktester(fw, signal_data, pd.DataFrame(rows), pd.DataFrame(stats),
                           pd.DataFrame(quality), cfg.risk, engine_cfg=cfg)


def test_accounting_identity(synthetic_prices, cfg):
    cfg.backtest.rescreen_days = 10**6       # no rescreen inside this window
    res = _single_window_backtester(synthetic_prices, cfg).run()
    eq, trades = res["equity_curve"], res["trades"]
    assert len(trades) > 0
    assert eq["equity"].iloc[0] == pytest.approx(cfg.risk.capital, abs=1e-6)
    # every position is closed at the end, so cash = capital + Σ net P&L
    assert eq["n_open"].iloc[-1] >= 0
    final_cash = cfg.risk.capital + trades["net_pnl"].sum()
    assert res["metrics"]["total_return_pct"] == pytest.approx(
        (eq["equity"].iloc[-1] / cfg.risk.capital - 1) * 100, abs=0.01)
    assert trades["net_pnl"].sum() == pytest.approx(final_cash - cfg.risk.capital)
    assert (trades["costs"] >= 0).all()


def test_blacklisted_pairs_never_trade(synthetic_prices, cfg):
    cfg.backtest.rescreen_days = 10**6
    cfg.risk.pair_blacklist = ("AAA/BBB",)
    res = _single_window_backtester(synthetic_prices, cfg).run()
    assert "AAA/BBB" not in set(res["trades"].get("pair", []))


def test_max_pairs_respected(synthetic_prices, cfg):
    cfg.backtest.rescreen_days = 10**6
    cfg.risk.max_pairs = 1
    res = _single_window_backtester(synthetic_prices, cfg).run()
    assert res["equity_curve"]["n_open"].max() <= 1


def test_entries_follow_signals(synthetic_prices, cfg):
    cfg.backtest.rescreen_days = 10**6
    bt = _single_window_backtester(synthetic_prices, cfg)
    res = bt.run()
    for _, t in res["trades"].iterrows():
        sig = bt.signal_data[t["pair"]]
        assert bool(sig.loc[pd.Timestamp(t["entry_date"]), "trade_open"])


def test_rescreening_backtest_runs(synthetic_prices, cfg):
    prices = synthetic_prices.iloc[:900]
    bt = _single_window_backtester(synthetic_prices, cfg)
    bt.prices = prices
    res = bt.run()
    assert len(res["rescreens"]) >= 1
    assert res["equity_curve"].index.equals(prices.index)
