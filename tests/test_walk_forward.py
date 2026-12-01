import pandas as pd
import pytest

from statarb.walk_forward import _stitch_equity_curves, generate_wf_splits, run_walk_forward


def test_splits_are_contiguous_and_non_overlapping():
    idx = pd.bdate_range("2015-01-01", periods=1300)
    splits = generate_wf_splits(idx, train_years=2, test_years=1)
    assert len(splits) == 3
    for (tr, te), (_, te2) in zip(splits, splits[1:]):
        assert tr[-1] < te[0]
        assert te[-1] < te2[0]           # test windows never overlap
        assert te2[0] == idx[idx.get_loc(te[-1]) + 1]
    for tr, te in splits:
        assert len(tr) == 504 and len(te) == 252


def test_stitch_chains_folds():
    a = pd.DataFrame({"equity": [100.0, 110.0]}, pd.bdate_range("2020-01-01", periods=2))
    b = pd.DataFrame({"equity": [100.0, 90.0]}, pd.bdate_range("2020-01-03", periods=2))
    out = _stitch_equity_curves([a, b], capital=1000.0)
    assert out.tolist() == pytest.approx([1000.0, 1100.0, 1100.0, 990.0])


@pytest.mark.parametrize("tune", [False, True])
def test_walk_forward_runs(synthetic_prices, cfg, tune):
    res = run_walk_forward(synthetic_prices, cfg, tune=tune)
    summary = res["fold_summary"]
    assert len(summary) == 3
    assert (summary["n_pairs"] > 0).all()
    assert res["combined_equity"].index.is_monotonic_increasing
    assert {"median_sharpe", "stitched_sharpe"} <= set(res["aggregate"])
    if not tune:
        assert (summary["entry_z"] == cfg.signal.entry_z).all()


def test_hindsight_blacklist_ignored_unless_kept(synthetic_prices, cfg):
    first = run_walk_forward(synthetic_prices, cfg, tune=False)["fold_trades"]
    traded = {p for t in first if not t.empty for p in t["pair"]}
    assert traded
    cfg.risk.pair_blacklist = tuple(traded)
    ignored = run_walk_forward(synthetic_prices, cfg, tune=False)["fold_trades"]
    assert sum(len(t) for t in ignored) == sum(len(t) for t in first)
    kept = run_walk_forward(synthetic_prices, cfg, tune=False, keep_blacklist=True)["fold_trades"]
    # blacklisting frees slots for other pairs, but none of the listed ones trade
    assert not {p for t in kept if not t.empty for p in t["pair"]} & traded
