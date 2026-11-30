"""Exporter tests on synthetic prices: no network, no Alpaca."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import export_dashboard as ex  # noqa: E402
from config import CFG  # noqa: E402
from spread_model import compute_spread  # noqa: E402


@pytest.fixture
def prices():
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2024-01-01", periods=400)
    x = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))
    noise = np.zeros(len(idx))
    for i in range(1, len(idx)):          # mean-reverting residual (AR(1))
        noise[i] = 0.9 * noise[i - 1] + rng.normal(0, 0.01)
    y = np.exp(0.2 + 0.8 * np.log(x) + noise)
    return pd.DataFrame({"AAA": y, "BBB": x, "CCC": x * 1.1}, index=idx)


@pytest.fixture
def engine_dir(tmp_path):
    pd.DataFrame([
        {"sector": "test", "pair": "AAA/BBB", "ticker_y": "AAA", "ticker_x": "BBB",
         "score": 0.8, "coint_pvalue": 0.01, "half_life": 7.0, "hedge_ratio": 0.8,
         "hurst_exp": 0.2, "correlation": 0.9, "spread_std": 0.02},
        {"sector": "test", "pair": "AAA/ZZZ", "ticker_y": "AAA", "ticker_x": "ZZZ",
         "score": 0.5, "coint_pvalue": 0.05, "half_life": 9.0, "hedge_ratio": 1.0,
         "hurst_exp": 0.3, "correlation": 0.8, "spread_std": 0.02},
    ]).to_csv(tmp_path / "live_ranked_pairs.csv", index=False)
    state = {
        "positions": {"AAA/BBB": {
            "pair": "AAA/BBB", "direction": 1, "entry_date": "2025-06-01",
            "entry_price_y": 10.0, "entry_price_x": 50.0,
            "shares_y": 100, "shares_x": -80, "hedge_ratio": 0.8, "entry_zscore": -2.4}},
        "last_rescreen": "2025-05-01", "equity": 100500.0, "blacklisted": [],
        "trade_log": [{"pair": "CCC/BBB", "entry_date": "2025-01-02",
                       "exit_date": "2025-01-20", "net_pnl": 123.4, "forced": False}],
    }
    (tmp_path / "live_state.json").write_text(json.dumps(state))
    (tmp_path / "live_logs").mkdir()
    (tmp_path / "live_logs" / "2025-06-02.json").write_text(
        json.dumps({"date": "2025-06-02", "equity": 100500.0, "n_open": 1}))
    res = tmp_path / "results"
    res.mkdir()
    pd.DataFrame([{"fold": 1, "test_start": "2020-01-02", "test_end": "2020-12-31",
                   "n_pairs": 5, "n_trades": 4, "total_return_pct": 1.2,
                   "sharpe": 0.7, "max_dd_pct": -1.0}]).to_csv(
        res / "wf_fold_summary.csv", index=False)
    return tmp_path


def test_zscores_match_engine_math(prices, engine_dir, tmp_path):
    out = tmp_path / "out"
    ex.export(prices, out, engine_dir=engine_dir, history_bars=50, cfg=CFG)

    zs = json.loads((out / "zscores.json").read_text())
    assert list(zs) == ["AAA/BBB"]
    assert len(zs["AAA/BBB"]) == 50

    expected = compute_spread(prices["AAA"].iloc[-504:], prices["BBB"].iloc[-504:],
                              window=CFG.signal.zscore_window,
                              hedge_method=CFG.signal.hedge_method)
    last = zs["AAA/BBB"][-1]
    assert last["zscore_smoothed"] == pytest.approx(expected["zscore_smoothed"].iloc[-1])
    assert last["hedge_ratio"] == pytest.approx(expected["hedge_ratio"].iloc[-1])


def test_pairs_and_positions(prices, engine_dir, tmp_path):
    out = tmp_path / "out"
    manifest = ex.export(prices, out, engine_dir=engine_dir, cfg=CFG)

    pairs = {p["pair"]: p for p in json.loads((out / "pairs.json").read_text())}
    assert pairs["AAA/BBB"]["status"] == "ok"
    assert pairs["AAA/BBB"]["in_position"] is True
    assert pairs["AAA/BBB"]["latest"]["action"] in {"hold", "exit", "stop"}
    assert pairs["AAA/ZZZ"]["status"] == "no_price_data"

    pos = json.loads((out / "positions.json").read_text())[0]
    exp_mtm = 100 * (prices["AAA"].iloc[-1] - 10) - 80 * (prices["BBB"].iloc[-1] - 50)
    assert pos["mtm_pnl"] == pytest.approx(exp_mtm)

    live = json.loads((out / "live.json").read_text())
    assert live["equity"][0]["equity"] == 100500.0
    assert live["trades"][0]["net_pnl"] == 123.4

    bt = json.loads((out / "backtest.json").read_text())
    assert bt["walk_forward"]["aggregate"]["total_trades"] == 4
    assert bt["in_sample"] is None

    assert manifest["schema_version"] == 1
    assert manifest["signal"]["entry_z"] == CFG.signal.entry_z
    assert manifest["counts"] == {"pairs": 2, "pairs_with_series": 1, "open_positions": 1}


def test_output_is_strict_json(prices, engine_dir, tmp_path):
    out = tmp_path / "out"
    ex.export(prices, out, engine_dir=engine_dir, cfg=CFG)
    for f in out.glob("*.json"):
        json.loads(f.read_text(), parse_constant=lambda c: pytest.fail(f"{f.name}: {c}"))
    assert not list(out.glob("*.tmp"))
