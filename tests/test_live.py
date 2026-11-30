"""Live trader logic, exercised with a fake broker (no network)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from statarb.live import trader
from statarb.strategy import build_pair_model


class FakeClient:
    def __init__(self, shortable: bool = True):
        self.orders: list[dict[str, Any]] = []
        self.shortable = shortable

    def is_shortable(self, symbol: str) -> bool:
        return self.shortable

    def submit_moc_order(self, symbol: str, qty: float, side: str) -> dict[str, Any]:
        self.orders.append({"symbol": symbol, "qty": int(abs(qty)), "side": side})
        return {"id": f"o{len(self.orders)}"}


@pytest.fixture
def live_setup(synthetic_prices, cfg):
    prices = synthetic_prices.iloc[:620]
    ranked, rs_date = trader.rescreen(prices.iloc[:504], cfg)
    state = trader.empty_state()
    state["last_rescreen"] = rs_date.date().isoformat()
    return prices, ranked, rs_date, state, cfg


def test_rescreen_returns_last_bar_date(synthetic_prices, cfg):
    ranked, rs_date = trader.rescreen(synthetic_prices.iloc[:504], cfg)
    assert not ranked.empty
    assert rs_date == synthetic_prices.index[503]


def test_live_model_matches_shared_pair_model(live_setup):
    """The live trader must trade exactly what the shared model produces."""
    prices, ranked, rs_date, state, cfg = live_setup
    models = trader.build_live_models(prices, ranked, state, cfg)
    assert models
    pair = next(iter(models))
    ty, tx = pair.split("/")
    ref = build_pair_model(ty, tx, prices.loc[:rs_date].iloc[-504:], prices.loc[rs_date:], cfg,
                           seed_bars=cfg.signal.zscore_window, stats_source="lookback")
    pd.testing.assert_frame_equal(models[pair].signals, ref.signals)
    assert models[pair].hedge_ratio == ref.hedge_ratio


def test_live_signals_match_backtest_signals_day_by_day(live_setup):
    """Running live every day reproduces the signal path computed in one pass."""
    prices, ranked, rs_date, state, cfg = live_setup
    full = trader.build_live_models(prices, ranked, state, cfg)
    pair = next(iter(full))
    for end in range(510, 620, 7):
        daily = trader.build_live_models(prices.iloc[:end], ranked, state, cfg)
        last = daily[pair].signals.iloc[-1]
        ref = full[pair].signals.loc[last.name]
        assert last["position"] == ref["position"]
        assert last["trade_open"] == ref["trade_open"]
        assert last["trade_close"] == ref["trade_close"]


def test_open_position_keeps_its_rescreen_model(live_setup):
    prices, ranked, rs_date, state, cfg = live_setup
    pair = ranked.iloc[0]["pair"]
    state["positions"][pair] = {"pair": pair, "rescreen_date": state["last_rescreen"],
                                "shares_y": 1, "shares_x": -1,
                                "entry_price_y": 1, "entry_price_x": 1}
    empty_ranking = ranked.iloc[0:0]
    models = trader.build_live_models(prices, empty_ranking, state, cfg)
    assert list(models) == [pair]     # still modelled so it can exit


def test_today_actions(live_setup):
    prices, ranked, rs_date, state, cfg = live_setup
    models = trader.build_live_models(prices, ranked, state, cfg)
    pair, model = next(iter(models.items()))
    model.signals.loc[model.signals.index[-1], ["trade_open", "position"]] = [True, 1]
    acts = trader.today_actions({pair: model}, state, cfg)
    assert acts[pair]["action"] == "enter_long"

    state["positions"][pair] = {}
    model.signals.loc[model.signals.index[-1], ["trade_open", "trade_close", "zscore_smoothed"]] = \
        [False, True, 0.1]
    assert trader.today_actions({pair: model}, state, cfg)[pair]["action"] == "exit"


def test_live_sizing_uses_shared_path_and_live_cap(cfg):
    stats = {"win_rate": 60.0, "avg_win": 0.002, "avg_loss": -0.001}
    sy, sx = trader.compute_position_size(100_000, 50.0, 100.0, 0.8, stats, 1.0, cfg)
    # half-Kelly 0.2 → 15k target, capped at live 12% = 12k → 240 shares Y
    assert sy == pytest.approx(240.0)
    assert sx == pytest.approx(192.0)


def test_entry_and_exit_round_trip(live_setup):
    prices, ranked, rs_date, state, cfg = live_setup
    models = trader.build_live_models(prices, ranked, state, cfg)
    pair, model = next(iter(models.items()))
    model.stats = {"win_rate": 60.0, "avg_win": 0.002, "avg_loss": -0.001}
    sig = {"action": "enter_long", "direction": 1, "zscore": -2.3,
           "ticker_y": model.ticker_y, "ticker_x": model.ticker_x}
    client = FakeClient()
    assert trader.execute_entry(client, pair, sig, model, prices, state, 100_000, 1.0, cfg)
    pos = state["positions"][pair]
    assert pos["shares_y"] > 0 and pos["shares_x"] < 0
    assert pos["rescreen_date"] == state["last_rescreen"]
    assert [o["side"] for o in client.orders] == ["buy", "sell"]

    assert trader.execute_exit(client, pair, prices, state, forced=True)
    assert pair not in state["positions"]
    assert state["trade_log"][-1]["pair"] == pair
    assert pair not in state["blacklisted"]     # a z-stop does not blacklist


def test_entry_skipped_when_short_leg_not_shortable(live_setup):
    prices, ranked, rs_date, state, cfg = live_setup
    models = trader.build_live_models(prices, ranked, state, cfg)
    pair, model = next(iter(models.items()))
    model.stats = {"win_rate": 60.0, "avg_win": 0.002, "avg_loss": -0.001}
    sig = {"action": "enter_long", "direction": 1, "zscore": -2.3,
           "ticker_y": model.ticker_y, "ticker_x": model.ticker_x}
    client = FakeClient(shortable=False)
    assert not trader.execute_entry(client, pair, sig, model, prices, state, 100_000, 1.0, cfg)
    assert client.orders == []


def test_circuit_breaker_counts_realised_losses(synthetic_prices, cfg):
    prices = synthetic_prices.iloc[:10]
    py, px = float(prices["AAA"].iloc[-1]), float(prices["BBB"].iloc[-1])
    state = trader.empty_state()
    state["positions"]["AAA/BBB"] = {"pair": "AAA/BBB", "shares_y": 100, "shares_x": -100,
                                     "entry_price_y": py + 10, "entry_price_x": px}
    # unrealised = -1,000; cap = 2,500
    assert trader.check_circuit_breakers(prices, state, cfg) == []
    state["trade_log"].append({"pair": "AAA/BBB", "net_pnl": -2_000})
    assert trader.check_circuit_breakers(prices, state, cfg) == ["AAA/BBB"]


def test_drawdown_state_persists(cfg):
    state = trader.empty_state()
    assert trader.drawdown_scale(state, 100_000, cfg) == 1.0
    assert trader.drawdown_scale(state, 87_000, cfg) == 0.0
    assert state["dd_halted"] and state["peak_equity"] == 100_000
    assert trader.drawdown_scale(state, 96_000, cfg) == 0.0     # still halted
    assert trader.drawdown_scale(state, 98_000, cfg) == 1.0


def test_state_round_trip(tmp_path):
    path = tmp_path / "state.json"
    s = trader.empty_state()
    s["blacklisted"].append("A/B")
    trader.save_state(s, path)
    loaded = trader.load_state(path)
    assert loaded["blacklisted"] == ["A/B"]
    # old state files without the new keys still load
    path.write_text('{"positions": {}, "last_rescreen": "2026-03-20"}')
    old = trader.load_state(path)
    assert old["peak_equity"] is None and old["trade_log"] == []


def test_run_daily_end_to_end_with_fake_broker(tmp_path, monkeypatch, synthetic_prices, cfg):
    """Full daily run: rescreen, signals, risk checks, orders, state + log files."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ALPACA_API_KEY", "test")
    monkeypatch.setenv("ALPACA_API_SECRET", "test")
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)

    class Broker(FakeClient):
        def __init__(self, *a, **k):
            super().__init__()

        def get_account(self):
            return {"equity": "100000"}

        def get_clock(self):
            return {"is_open": True}

    monkeypatch.setattr(trader, "AlpacaClient", Broker)
    monkeypatch.setattr(trader, "fetch_prices", lambda tickers, days: synthetic_prices.iloc[:600])

    trader.run_daily(cfg)

    state = trader.load_state(cfg.live.state_file)
    assert state["last_rescreen"] == str(synthetic_prices.index[599].date())
    assert state["peak_equity"] == 100_000
    assert (tmp_path / cfg.live.ranked_pairs_file).exists()
    assert list((tmp_path / cfg.live.log_dir).glob("*.json"))


def test_run_daily_without_keys_does_nothing(tmp_path, monkeypatch, cfg):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_API_SECRET", raising=False)
    trader.run_daily(cfg)
    assert not (tmp_path / cfg.live.state_file).exists()
