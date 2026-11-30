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


@pytest.mark.parametrize("stats_source", ["forward", "lookback"])
def test_walk_forward_runs(synthetic_prices, cfg, stats_source):
    res = run_walk_forward(synthetic_prices, cfg, stats_source=stats_source)
    summary = res["fold_summary"]
    assert len(summary) == 3
    assert (summary["n_pairs"] > 0).all()
    assert res["combined_equity"].index.is_monotonic_increasing
