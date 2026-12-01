"""
Command-line entry point: ``statarb <command>``.

    statarb data            download / cache prices and print a summary
    statarb screen          find cointegrated pairs → results/ranked_pairs.csv
    statarb spread          spread quality report for the top pairs
    statarb signals         signal statistics for the top pairs
    statarb backtest        event-driven backtest with quarterly rescreens
    statarb walk-forward    out-of-sample walk-forward validation
    statarb optimize        grid search over entry/exit/stop thresholds
    statarb report          build results/dashboard.html
    statarb live            end-of-day live (paper) trading run
    statarb export          write dashboard_export/ for the dashboard
"""

from __future__ import annotations

import argparse
import logging
import warnings


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="statarb", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("data")
    sub.add_parser("screen")
    sp = sub.add_parser("spread")
    sp.add_argument("--no-plot", action="store_true", help="do not open the spread plot")
    sub.add_parser("signals")
    sub.add_parser("backtest")
    wf = sub.add_parser("walk-forward")
    wf.add_argument("--no-tune", action="store_true",
                    help="use the configured thresholds instead of nested tuning per fold")
    wf.add_argument("--keep-blacklist", action="store_true",
                    help="keep risk.pair_blacklist (chosen with hindsight, so not OOS)")
    opt = sub.add_parser("optimize")
    opt.add_argument("--resume", action="store_true")
    opt.add_argument("--workers", type=int, default=None)
    sub.add_parser("report")
    sub.add_parser("live")
    exp = sub.add_parser("export")
    exp.add_argument("--out", default="dashboard_export", help="output folder")
    exp.add_argument("--bars", type=int, default=252, help="z-score history bars per pair")

    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    # statsmodels / pandas emit many convergence and deprecation warnings
    # on short windows; keep the console readable for pipeline runs.
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    if args.command == "data":
        from .data import main as run
        run()
    elif args.command == "screen":
        from .screening import main as run
        run()
    elif args.command == "spread":
        from .spread import main as run_spread
        run_spread(show_plot=not args.no_plot)
    elif args.command == "signals":
        from .signals import main as run
        run()
    elif args.command == "backtest":
        from .backtest import main as run
        run()
    elif args.command == "walk-forward":
        from .walk_forward import main as run_wf
        run_wf(tune=not args.no_tune, keep_blacklist=args.keep_blacklist)
    elif args.command == "optimize":
        from .optimizer import main as run_opt
        run_opt(resume=args.resume, n_workers=args.workers)
    elif args.command == "report":
        from .report import main as run
        run()
    elif args.command == "live":
        from .live.trader import run_daily
        run_daily()
    elif args.command == "export":
        from .export import main as run_export
        run_export(out=args.out, bars=args.bars)


if __name__ == "__main__":
    main()
