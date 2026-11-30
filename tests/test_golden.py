import json

import pytest

from .golden_runner import GOLDEN_PATH, compute_snapshot

REL = 1e-6


def test_engine_output_matches_golden_snapshot():
    """
    Fails when backtest / walk-forward numbers change. If the change is
    intended, run `python -m tests.golden_runner --update` and commit the diff.
    """
    expected = json.loads(GOLDEN_PATH.read_text())
    actual = compute_snapshot()

    bt, ebt = actual["backtest"], expected["backtest"]
    assert bt["n_trades"] == ebt["n_trades"]
    assert bt["n_rescreens"] == ebt["n_rescreens"]
    assert bt["final_equity"] == pytest.approx(ebt["final_equity"], rel=REL)
    assert bt["sum_net_pnl"] == pytest.approx(ebt["sum_net_pnl"], rel=REL)

    wf, ewf = actual["walk_forward"], expected["walk_forward"]
    assert wf["final_equity"] == pytest.approx(ewf["final_equity"], rel=REL)
    for a, e in zip(wf["folds"], ewf["folds"], strict=True):
        assert (a["n_pairs"], a["n_trades"]) == (e["n_pairs"], e["n_trades"])
        assert a["sharpe"] == pytest.approx(e["sharpe"], rel=REL)
        assert a["total_return_pct"] == pytest.approx(e["total_return_pct"], rel=REL)
