"""Analysis subcommands: build-cache, leadlag, maker, report, holdout. Read-only, no orders."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from btcud.analysis.leadlag import load_mids, run_leadlag
from btcud.analysis.makersim import (
    LadderParams,
    corrected_table,
    default_grid,
    evaluate,
)
from btcud.analysis.stats import holm
from btcud.analysis.variants import HoldoutLock, VariantLog, split_days
from btcud.analysis.windows import WindowData, available_days, build_windows, load_cached
from btcud.config import default_data_dir

NS = 1_000_000_000


def _paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    data = Path(args.data) if args.data else default_data_dir()
    results = Path(args.results) if args.results else data.parent / "results"
    return data, results, results / "cache" / "windows"


def _search_windows(
    args: argparse.Namespace, kind: str | None
) -> tuple[list[WindowData], dict[str, Any]]:
    """Search-set windows only. The holdout days are never loaded by any command but `holdout`."""
    data, _, cache = _paths(args)
    if args.dev:
        # Exploratory mode: first 80% of windows in time order; the last 20% is never read.
        windows = load_cached(cache, None, kind)
        cut = int(len(windows) * 0.8)
        return windows[:cut], {"mode": "dev", "n_windows": cut}
    try:
        search, holdout = split_days(available_days(data))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    windows = load_cached(cache, search, kind)
    return windows, {"mode": "search", "days": search, "holdout_days_excluded": len(holdout)}


def cmd_build(args: argparse.Namespace) -> None:
    data, _, cache = _paths(args)
    n = build_windows(data, cache)
    print(f"wrote {n} new window files to {cache}")


def cmd_leadlag(args: argparse.Namespace) -> None:
    data, results, _ = _paths(args)
    log = VariantLog(results, dev=args.dev)
    for kind in args.kinds:
        windows, span = _search_windows(args, kind)
        windows = [w for w in windows if not w.degraded]
        if not windows:
            print(f"{kind}: no complete resolved windows yet")
            continue
        days = sorted({w.day for w in windows} | {w.day for w in windows})
        t_lo = min(w.start for w in windows) * NS - 60 * NS
        t_hi = max(w.end for w in windows) * NS + 60 * NS
        mids = load_mids(data, _day_span(days), t_lo, t_hi)
        rows = run_leadlag(windows, mids, kind)
        adj = holm([r["p_two_sided"] for r in rows])
        out = results / f"leadlag_{kind}{'_dev' if args.dev else ''}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        for r, a in zip(rows, adj, strict=True):
            r["p_holm"] = a
            params = {k: r[k] for k in ("kind", "venue", "h_s", "tbin", "pbin", "direction")}
            log.record("leadlag", params, {k: v for k, v in r.items() if k not in params}, span)
        with out.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(
            f"\n{kind}: {len(windows)} windows, {len(rows)} tests (Holm-adjusted over all), csv: {out}"
        )
        print(
            f"{'venue':22s} {'h_s':>5s}  {'x_leads r':>10s} {'t':>6s}   {'pm_leads r':>10s} {'t':>6s}  n"
        )
        by = {
            (r["venue"], r["h_s"], r["direction"]): r
            for r in rows
            if r["tbin"] == "all" and r["pbin"] == "all"
        }
        for (venue, h, direction), r in sorted(by.items()):
            if direction != "x_leads":
                continue
            q = by[(venue, h, "pm_leads")]
            print(
                f"{venue:22s} {h:5.2f}  {r['r']:10.3f} {r['t']:6.1f}   {q['r']:10.3f} {q['t']:6.1f}  {int(r['n'])}"
            )


def _day_span(days: list[str]) -> list[str]:
    """Windows can straddle midnight, so also read the following day's quote file."""
    from datetime import date, timedelta

    out = set(days)
    for d in days:
        out.add((date.fromisoformat(d) + timedelta(days=1)).isoformat())
    return sorted(out)


def cmd_maker(args: argparse.Namespace) -> None:
    _, results, _ = _paths(args)
    log = VariantLog(results, dev=args.dev)
    for kind in args.kinds:
        windows, span = _search_windows(args, kind)
        if not windows:
            print(f"{kind}: no complete resolved windows yet")
            continue
        for params in default_grid(kind):
            metrics = evaluate(windows, params)
            if metrics.get("n_windows", 0) == 0:
                continue  # nothing was simulated: not a trial
            log.record("maker", params, metrics, span)
        print(f"{kind}: evaluated {len(default_grid(kind))} variants on {len(windows)} windows")
    cmd_report(args)


def cmd_report(args: argparse.Namespace) -> None:
    _, results, _ = _paths(args)
    log = VariantLog(results, dev=args.dev)
    rows = {k: v for k, v in log.latest_by_id("maker").items() if v["metrics"].get("n_windows")}
    if not rows:
        print("no maker variants logged yet")
        return
    table = corrected_table(rows)
    print(f"\n{len(rows)} unique maker variants ever tried (multiple-testing family size)")
    print(
        f"{'id':12s} {'kind':4s} {'top':>5s} {'lv':>3s} {'tkr':>3s} {'n':>5s} {'fill':>5s} {'pair':>5s} "
        f"{'paircost':>8s} {'pnl/win':>8s} {'pnl/$':>7s} {'p':>6s} {'p_holm':>6s} {'DSR':>5s}"
    )
    for r in table[:25]:
        pc = r.get("pair_cost_mean")
        ppd = r.get("pnl_per_dollar")
        print(
            f"{r['id']:12s} {r['kind']:4s} {r['top']:5.2f} {r['levels']:3d} {int(r['taker_complete']):3d} "
            f"{r['n_windows']:5d} {r['n_filled']:5d} {r['n_paired']:5d} "
            f"{(f'{pc:.3f}' if pc else '-'):>8s} {r['pnl_per_window']:+8.3f} "
            f"{(f'{ppd:+.3f}' if ppd is not None else '-'):>7s} {r['p_one_sided']:6.3f} "
            f"{r['p_holm']:6.3f} {r['dsr']:5.2f}"
        )
    if args.dev:
        print("\nDEV mode: exploratory, first 80% of windows only; not valid for inference.")


def cmd_holdout(args: argparse.Namespace) -> None:
    """Evaluate pre-registered finalists on the locked holdout days, once."""
    data, results, cache = _paths(args)
    log = VariantLog(results)
    ids = [i for i in args.ids.split(",") if i]
    rows = log.latest_by_id("maker")
    missing = [i for i in ids if i not in rows]
    if missing:
        raise SystemExit(f"unknown variant ids (never evaluated on search data): {missing}")
    _, holdout = split_days(available_days(data))
    lock = HoldoutLock(results)
    lock.acquire(ids, holdout)
    windows = load_cached(cache, holdout)
    n_trials = log.n_trials("maker")
    print(
        f"HOLDOUT days {holdout[0]}..{holdout[-1]}: {len(windows)} windows; "
        f"{len(ids)} finalists chosen from {n_trials} logged trials"
    )
    pvals, outs = [], []
    for vid in ids:
        params = LadderParams(**rows[vid]["params"])
        m = evaluate(windows, params)
        outs.append((vid, params, m))
        pvals.append(m.get("p_one_sided", 1.0))
    for (vid, params, m), p_adj in zip(outs, holm(pvals), strict=True):
        print(
            json.dumps(
                {"id": vid, "params": asdict(params), "p_holm_over_finalists": p_adj, **m},
                default=float,
            )
        )
    (results / "holdout_result.json").write_text(
        json.dumps(
            [{"id": v, "params": asdict(p), "metrics": m} for v, p, m in outs], default=float
        )
    )


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--results", help="results dir (default <repo>/results)")
        p.add_argument(
            "--dev",
            action="store_true",
            help="exploratory run on the first 80%% of windows; logged separately",
        )
        p.add_argument("--kinds", nargs="+", default=["5m", "15m"], choices=["5m", "15m"])

    pb = sub.add_parser("build-cache", help="reduce raw pm files to per-window arrays (slow, once)")
    pb.add_argument("--results")
    pb.set_defaults(fn=cmd_build)
    pl = sub.add_parser("leadlag", help="lead-lag of exchange mid vs Polymarket Up mid")
    common(pl)
    pl.set_defaults(fn=cmd_leadlag)
    pm = sub.add_parser("maker", help="paper passive maker ladder grid on search data")
    common(pm)
    pm.set_defaults(fn=cmd_maker)
    pr = sub.add_parser("report", help="corrected significance table of every logged variant")
    common(pr)
    pr.set_defaults(fn=cmd_report)
    ph = sub.add_parser("holdout", help="ONE-TIME evaluation of finalists on the locked holdout")
    ph.add_argument("--results")
    ph.add_argument("--ids", required=True, help="comma-separated variant ids")
    ph.set_defaults(fn=cmd_holdout)
