"""
Golden snapshot of engine output on the synthetic universe.

The snapshot pins today's numbers so a refactor that silently changes the
backtest or walk-forward is caught. When a change is MEANT to move the
numbers (e.g. a methodology fix), regenerate it and commit the diff:

    python -m tests.golden_runner --update
"""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from pathlib import Path
from typing import Any

import pandas as pd

from statarb.backtest import PairsBacktester
from statarb.config import make_config
from statarb.data import build_sector_universe
from statarb.screening import screen_all_sectors
from statarb.signals import run_all_signals
from statarb.spread import spread_quality_report
from statarb.walk_forward import run_walk_forward

from .conftest import SYNTH_SECTORS, make_synthetic_prices

GOLDEN_PATH = Path(__file__).parent / "golden" / "synthetic.json"


def _r(x: Any) -> Any:
    return None if pd.isna(x) else round(float(x), 6)


def compute_snapshot() -> dict[str, Any]:
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    try:
        prices = make_synthetic_prices()
        cfg = make_config("1d")
        cfg.sectors = {k: list(v) for k, v in SYNTH_SECTORS.items()}

        wf = run_walk_forward(prices, cfg)
        folds = [
            {k: (_r(v) if isinstance(v, float) else v) for k, v in row.items()}
            for row in wf["fold_summary"].to_dict("records")
        ]

        ranked = screen_all_sectors(
            build_sector_universe(prices.iloc[:504], cfg.sectors), cfg.screen, top_n_per_sector=8,
        )
        sd, _, stats = run_all_signals(prices, ranked, cfg.signal, top_n=10)
        sq = pd.DataFrame([spread_quality_report(sd[p], p) for p in sd])
        bt = PairsBacktester(prices, sd, ranked, stats, sq, cfg.risk, engine_cfg=cfg).run()
        trades = bt["trades"]
        return {
            "walk_forward": {
                "folds": folds,
                "final_equity": _r(wf["combined_equity"].iloc[-1]),
            },
            "backtest": {
                "n_trades": len(trades),
                "final_equity": _r(bt["equity_curve"]["equity"].iloc[-1]),
                "sum_net_pnl": _r(trades["net_pnl"].sum()),
                "metrics": {k: _r(v) for k, v in bt["metrics"].items()},
                "n_rescreens": len(bt["rescreens"]),
            },
        }
    finally:
        logging.disable(logging.NOTSET)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--update", action="store_true", help="rewrite the golden file")
    args = parser.parse_args()
    snap = compute_snapshot()
    if args.update:
        GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN_PATH.write_text(json.dumps(snap, indent=2, sort_keys=True) + "\n")
        print(f"wrote {GOLDEN_PATH}")
    else:
        print(json.dumps(snap, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
