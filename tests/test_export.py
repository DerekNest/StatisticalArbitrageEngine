"""Dashboard exporter on synthetic prices: no network, no Alpaca."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from statarb import export as ex
from statarb.cli import main as cli_main
from statarb.live import trader


@pytest.fixture
def engine_dir(tmp_path, synthetic_prices, cfg):
    """An engine working directory as `statarb live` leaves it after a rescreen."""
    prices = synthetic_prices.iloc[:620]
    ranked, rs_date = trader.rescreen(prices.iloc[:504], cfg)
    ranked.to_csv(tmp_path / cfg.live.ranked_pairs_file, index=False)

    pair = ranked["pair"].iloc[0]
    ty, tx = pair.split("/")
    state = trader.empty_state()
    state["last_rescreen"] = rs_date.date().isoformat()
    state["thresholds"] = [2.0, 0.5, 3.5]
    state["positions"] = {pair: {
        "pair": pair, "direction": 1, "entry_date": "2017-06-01", "entry_zscore": -2.4,
        "rescreen_date": state["last_rescreen"], "thresholds": [2.0, 0.5, 3.5],
        "hedge_ratio": float(ranked["hedge_ratio"].iloc[0]),
        "entry_price_y": 40.0, "entry_price_x": 55.0, "shares_y": 100, "shares_x": -80,
    }}
    state["trade_log"] = [{"pair": "CCC/DDD", "entry_date": "2017-01-02",
                           "exit_date": "2017-01-20", "net_pnl": 123.4, "forced": False}]
    trader.save_state(state, tmp_path / cfg.live.state_file)

    logs = tmp_path / cfg.live.log_dir
    logs.mkdir()
    (logs / "2017-06-02.json").write_text(json.dumps({"date": "2017-06-02", "equity": 100500.0,
                                                      "n_open": 1}))
    res = tmp_path / "results"
    res.mkdir()
    pd.DataFrame([{"fold": 1, "test_start": "2020-01-02", "test_end": "2020-12-31",
                   "n_pairs": 5, "n_trades": 4, "total_return_pct": 1.2,
                   "sharpe": 0.7, "max_dd_pct": -1.0}]).to_csv(res / "wf_fold_summary.csv", index=False)
    return tmp_path, prices, ranked, state


def test_zscores_are_the_live_traders_signals(engine_dir, cfg, tmp_path):
    root, prices, ranked, state = engine_dir
    out = tmp_path / "out"
    ex.export(prices, out, engine_dir=root, history_bars=50, cfg=cfg)

    zs = json.loads((out / "zscores.json").read_text())
    models = trader.build_live_models(prices, ranked, state, cfg)
    assert set(zs) == set(models)
    for name, model in models.items():
        sig = model.signals.iloc[-50:]
        assert len(zs[name]) == len(sig)
        last = zs[name][-1]
        assert last["date"] == sig.index[-1].strftime("%Y-%m-%d")
        assert last["zscore_smoothed"] == pytest.approx(sig["zscore_smoothed"].iloc[-1])
        assert last["hedge_ratio"] == pytest.approx(model.hedge_ratio)   # screener β, fixed
        assert last["position"] == int(sig["position"].iloc[-1])
        assert last["regime"] in {"normal", "volatile", "trending", "breakdown", None}


def test_pairs_positions_live_and_manifest(engine_dir, cfg, tmp_path):
    root, prices, ranked, state = engine_dir
    out = tmp_path / "out"
    manifest = ex.export(prices, out, engine_dir=root, cfg=cfg)

    pairs = {p["pair"]: p for p in json.loads((out / "pairs.json").read_text())}
    assert set(pairs) == set(ranked["pair"])
    held = next(iter(state["positions"]))
    assert pairs[held]["in_position"] is True
    assert pairs[held]["latest"]["action"] in {"hold", "exit", "stop"}
    assert pairs[held]["latest"]["entry_z"] == 2.0          # the rescreen's stored thresholds

    pos = json.loads((out / "positions.json").read_text())[0]
    ty, tx = held.split("/")
    exp_mtm = 100 * (prices[ty].iloc[-1] - 40.0) - 80 * (prices[tx].iloc[-1] - 55.0)
    assert pos["mtm_pnl"] == pytest.approx(exp_mtm)

    live = json.loads((out / "live.json").read_text())
    assert live["equity"][0]["equity"] == 100500.0
    assert live["trades"][0]["net_pnl"] == 123.4

    bt = json.loads((out / "backtest.json").read_text())
    assert bt["walk_forward"]["aggregate"]["total_trades"] == 4
    assert bt["in_sample"] is None

    assert manifest["schema_version"] == 1
    assert manifest["signal"]["entry_z"] == 2.0 and manifest["signal"]["thresholds_tuned"] is True
    assert manifest["counts"]["open_positions"] == 1
    assert manifest["counts"]["pairs"] == len(ranked)


def test_unpriced_and_dropped_pairs(engine_dir, cfg, tmp_path):
    root, prices, ranked, state = engine_dir
    extra = pd.DataFrame([{"sector": "alpha", "pair": "AAA/ZZZ", "ticker_y": "AAA",
                           "ticker_x": "ZZZ", "hedge_ratio": 1.0}])
    pd.concat([ranked, extra]).to_csv(root / cfg.live.ranked_pairs_file, index=False)
    out = tmp_path / "out"
    ex.export(prices, out, engine_dir=root, cfg=cfg)
    pairs = {p["pair"]: p for p in json.loads((out / "pairs.json").read_text())}
    assert pairs["AAA/ZZZ"]["status"] == "no_price_data"


def test_output_is_strict_json(engine_dir, cfg, tmp_path):
    root, prices, _, _ = engine_dir
    out = tmp_path / "out"
    ex.export(prices, out, engine_dir=root, cfg=cfg)
    def reject(constant: str) -> None:
        pytest.fail(f"non-standard JSON constant {constant}")

    for f in out.glob("*.json"):
        json.loads(f.read_text(), parse_constant=reject)
    assert not list(out.glob("*.tmp"))


def test_main_fetches_ranked_and_held_tickers(engine_dir, cfg, tmp_path):
    root, prices, ranked, state = engine_dir
    asked: list[list[str]] = []

    def fake_fetch(tickers, lookback_days):
        asked.append(tickers)
        return prices[tickers]

    manifest = ex.main(out=str(tmp_path / "out"), engine_dir=str(root), cfg=cfg, prices_fn=fake_fetch)
    expected = set(ranked[["ticker_y", "ticker_x"]].to_numpy().ravel())
    assert set(asked[0]) == expected
    assert manifest["counts"]["pairs_with_series"] > 0


def test_main_without_pairs_exits(tmp_path, cfg):
    with pytest.raises(SystemExit):
        ex.main(out=str(tmp_path / "out"), engine_dir=str(tmp_path), cfg=cfg)


def test_cli_has_export_command(monkeypatch):
    called: dict[str, object] = {}
    monkeypatch.setattr(ex, "main", lambda **kw: called.update(kw))
    cli_main(["export", "--out", "x", "--bars", "10"])
    assert called == {"out": "x", "bars": 10}
