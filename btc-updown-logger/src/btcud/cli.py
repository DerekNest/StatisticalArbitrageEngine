"""Command line: run the collector, show status, verify captured data, run analyses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from btcud.config import Config, default_data_dir


def _cfg(args: argparse.Namespace) -> Config:
    return Config(
        data_dir=Path(args.data) if args.data else default_data_dir(),
        lookahead=getattr(args, "lookahead", 1),
        enable_okx=not getattr(args, "no_okx", False),
        enable_binance=not getattr(args, "no_binance", False),
    )


def cmd_run(args: argparse.Namespace) -> None:
    from btcud.collector import run_collector

    run_collector(_cfg(args))


def cmd_status(args: argparse.Namespace) -> None:
    from btcud.status import print_status

    print_status(_cfg(args).data_dir)


def cmd_verify(args: argparse.Namespace) -> None:
    from btcud.verify import print_verify

    print_verify(_cfg(args).data_dir, minutes=args.minutes)


def cmd_ntp(args: argparse.Namespace) -> None:
    from btcud.clock import measure_clock
    from btcud.config import NTP_SERVERS

    print(json.dumps(measure_clock(NTP_SERVERS), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="btcud", description=__doc__)
    parser.add_argument("--data", help="data directory (default <repo>/data or $BTCUD_DATA)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run the read-only collector in the foreground")
    run.add_argument("--lookahead", type=int, default=1, help="windows ahead to subscribe to")
    run.add_argument("--no-okx", action="store_true")
    run.add_argument("--no-binance", action="store_true")
    run.set_defaults(fn=cmd_run)

    sub.add_parser("status", help="collector liveness and counters").set_defaults(fn=cmd_status)
    ver = sub.add_parser("verify", help="sanity-check recently captured data")
    ver.add_argument("--minutes", type=float, default=30.0)
    ver.set_defaults(fn=cmd_verify)
    sub.add_parser("ntp", help="measure the local clock offset now").set_defaults(fn=cmd_ntp)

    from btcud.analysis.cli import register

    register(sub)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
