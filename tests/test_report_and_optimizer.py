import pandas as pd

from statarb import optimizer
from statarb.report import build_dashboard, plot_spread
from statarb.spread import compute_spread
from statarb.walk_forward import run_walk_forward


def test_search_space_constraints():
    space = optimizer.build_search_space()
    assert len(space) == 56   # 64 combos minus 8 where stop_z <= entry_z + 0.5
    assert all(c.stop_z > c.entry_z + optimizer.MIN_ENTRY_STOP_GAP and c.exit_z < c.entry_z for c in space)


def test_evaluate_combo_on_synthetic(tmp_path, synthetic_prices, monkeypatch, cfg):
    path = tmp_path / "prices.parquet"
    synthetic_prices.to_parquet(path)
    monkeypatch.setattr("statarb.config.CFG.sectors", cfg.sectors)
    consts = {"min_trades_per_fold": 5, "dd_hard_limit": 15.0, "dd_penalty_weight": 0.1,
              "stability_weight": 0.5, "activity_penalty": 0.2}
    res = optimizer._evaluate_combo(({"entry_z": 2.2, "exit_z": 0.5, "stop_z": 3.2}, str(path), consts))
    assert res["status"] == "ok"
    assert res["n_folds_evaluated"] == 3
    assert res["adj_sharpe"] <= res["mean_oos_sharpe"]


def test_dashboard_renders(tmp_path, synthetic_prices, cfg):
    wf = run_walk_forward(synthetic_prices, cfg)
    trades = pd.concat([t for t in wf["fold_trades"] if not t.empty], ignore_index=True)
    pair_pnl = trades.groupby("pair")["net_pnl"].agg(total_pnl="sum", n_trades="count", avg_pnl="mean")
    eq = wf["combined_equity"].rename("equity").to_frame()
    spread = {"AAA/BBB": compute_spread(synthetic_prices["AAA"], synthetic_prices["BBB"], 20)}
    out = build_dashboard(eq, trades, pair_pnl, {"sharpe_ratio": 1.0}, spread, {},
                          fold_summary=wf["fold_summary"], wf_equity=wf["combined_equity"],
                          output_path=str(tmp_path / "dash.html"))
    html = (tmp_path / "dash.html").read_text()
    assert out.endswith("dash.html") and "PERFORMANCE SUMMARY" in html
    assert "{TEXT_MUT}" not in html
    fig = plot_spread(spread["AAA/BBB"], "AAA/BBB", show=False)
    assert len(fig.data) >= 3
