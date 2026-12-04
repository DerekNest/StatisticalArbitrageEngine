"""Analysis subcommands: build-cache, leadlag, maker, signal, report, holdout. Read-only, no orders."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from btcud.analysis.latency import Target, analyse, extract
from btcud.analysis.leadlag import load_mids, run_leadlag
from btcud.analysis.makersim import (
    LadderParams,
    corrected_table,
    default_grid,
    evaluate,
)
from btcud.analysis.signal import (
    FillModel,
    GridCache,
    SignalParams,
    evaluate_signal,
    fill_variants,
    fills_spec_sha256,
    signal_variants,
    simulate_signal,
    spec_sha256,
)
from btcud.analysis.stats import holm
from btcud.analysis.variants import (
    HoldoutLock,
    InsufficientDataError,
    VariantLog,
    readiness,
    split_days,
    split_windows,
)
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
    """Search-set windows only. Holdout windows are never returned to any command but `holdout`.

    --dev: first 80% of all windows in time order (no purge, no minimum; logged separately).
    --split windows (default): last 20% of clean windows held out, with a purge gap before it.
    --split days: stricter, last ceil(20%) of whole UTC days held out (needs >= 5 days).
    """
    data, _, cache = _paths(args)
    if args.dev:
        windows = load_cached(cache, None, kind)
        cut = int(len(windows) * 0.8)
        return windows[:cut], {"mode": "dev", "n_windows": cut}
    try:
        if args.split == "days":
            search, holdout = split_days(available_days(data))
            windows = load_cached(cache, search, kind)
            return windows, {
                "mode": "search_days",
                "days": search,
                "holdout_days_excluded": len(holdout),
            }
        # The cut is defined over all kinds together, then the kind filter is applied.
        split = split_windows(load_cached(cache, None, None))
    except (ValueError, InsufficientDataError) as exc:
        raise SystemExit(str(exc)) from exc
    search_w = [w for w in split.search if kind is None or w.kind == kind]
    return search_w, {
        "mode": "search_windows",
        "cut_start": split.cut_start,
        "search_end_limit": split.search_end_limit,
        "n_search": len(split.search),
        "n_holdout_excluded": len(split.holdout),
    }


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


def _day_span(days: list[str], before: bool = False) -> list[str]:
    """Windows can straddle midnight, so also read the following day's quote file.

    `before` adds the preceding day too, for strategies that need history before the window.
    """
    from datetime import date, timedelta

    out = set(days)
    for d in days:
        out.add((date.fromisoformat(d) + timedelta(days=1)).isoformat())
        if before:
            out.add((date.fromisoformat(d) - timedelta(days=1)).isoformat())
    return sorted(out)


def _signal_grid(
    args: argparse.Namespace, windows: list[WindowData], params: list[SignalParams]
) -> GridCache:
    """Exchange mids covering every window plus its sigma history, for the venues in `params`."""
    data, _, _ = _paths(args)
    history = max(p.sigma_window_s for p in params)
    t_lo = int(min(w.start for w in windows) - history) * NS - 60 * NS
    t_hi = max(w.end for w in windows) * NS + 60 * NS
    days = _day_span(sorted({w.day for w in windows}), before=True)
    mids = load_mids(data, days, t_lo, t_hi)
    return GridCache({v: mids[v] for v in {p.venue for p in params} if v in mids})


def cmd_signal(args: argparse.Namespace) -> None:
    """Frozen signal rule and its latency sensitivities on SEARCH data; every one is a trial."""
    _, results, _ = _paths(args)
    log = VariantLog(results, dev=args.dev)
    named = fill_variants(include_base=False) if args.fills else fill_variants()[:3]
    windows, span = _search_windows(args, "5m")
    windows = [w for w in windows if not w.degraded]
    if not windows:
        print("5m: no complete resolved windows yet")
        return
    span = {**span, "spec_sha256": spec_sha256()}
    if args.fills:
        span["fills_spec_sha256"] = fills_spec_sha256()
    grid = _signal_grid(args, windows, [p for _, p, _ in named])
    for name, params, fill in named:
        metrics = evaluate_signal(windows, params, grid, fill)
        if metrics.get("n_windows", 0) == 0:
            print(f"{name}: no evaluable windows")
            continue
        # The plain-displayed trials keep their original ids (SignalParams only); extra fill
        # models add their own keys, so each is a distinct trial of the same family.
        logged: Any = (
            params
            if fill.mode == "displayed"
            else {**asdict(params), **{"fill_mode": fill.mode, "fill_window_s": fill.window_s}}
        )
        vid = log.record("signal", logged, metrics, span)
        print(f"{vid} {name}: {_fmt_signal(metrics)}")
    cmd_report(args)


def cmd_clockcheck(args: argparse.Namespace) -> None:
    """Put Polymarket and Coinbase on one clock around every dev signal; report real lags."""
    import numpy as np

    from btcud.analysis.windows import load_market_meta
    from btcud.pmevents import asset_key

    data, results, _ = _paths(args)
    windows, _span = _search_windows(args, "5m")
    windows = [w for w in windows if not w.degraded and w.winner]
    primary = signal_variants()[:1]
    grid = _signal_grid(args, windows, primary)
    markets, _winners = load_market_meta(data)
    targets: list[Target] = []
    for w in windows:
        r = simulate_signal(w, primary[0], grid)
        if r is None or not r.entered:
            continue
        m = markets[w.slug]
        targets.append(
            Target(
                w.slug, r.t_signal_ns, r.up_favored, asset_key(m.up_token), asset_key(m.down_token)
            )
        )
    print(f"{len(targets)} signals; scanning raw pm/px files around them")
    ex = extract(data, targets)
    offset_ns = round(args.offset_ms * 1e6)
    offs = (-1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0)
    lags, summary = analyse(ex, targets, offset_ns, offs)
    print(json.dumps(summary, indent=1))
    print("favored-token mid change vs Coinbase server time e_cb (cents, from e_cb - 1 s):")
    for o in offs:
        v = np.array([lag.path[o] for lag in lags])
        print(
            f"  {o:+5.2f}s mean {np.nanmean(v):+.2f} median {np.nanmedian(v):+.2f} n={int(np.isfinite(v).sum())}"
        )
    th = np.array([lag.t_half_s for lag in lags])
    print(
        f"time to half the 5 s move (server time): median {np.nanmedian(th):.2f}s, n={int(np.isfinite(th).sum())}"
    )
    out = results / "clockcheck_dev.json"
    out.write_text(
        json.dumps(
            {
                "summary": summary,
                "offset_ms": args.offset_ms,
                "lags": [
                    {"cb_delay_ms": x.cb_delay_ms, "path": x.path, "t_half_s": x.t_half_s}
                    for x in lags
                ],
            },
            default=float,
        )
    )


def cmd_paper_log(args: argparse.Namespace) -> None:
    from btcud.analysis.forward import run_paper_log

    data, results, _ = _paths(args)
    n = run_paper_log(data, results, args.hours)
    print(f"paper log: {n} new window rows -> {results / 'signal_forward.jsonl'}")


def _fmt_signal(m: dict[str, Any]) -> str:
    if not m.get("n_obs"):
        return f"windows {m['n_windows']}, entries 0"
    lo, hi = m["net_cents_per_share_ci"]
    plo, phi = m["pnl_per_dollar_ci"]
    return (
        f"windows {m['n_windows']}, entries {m['n_obs']}, hit {m['hit_rate']:.3f} "
        f"[{m['hit_ci'][0]:.3f},{m['hit_ci'][1]:.3f}], avg price {m['avg_price']:.3f}, "
        f"fee {100 * m['avg_fee_per_share']:.2f}c, gross {m['gross_cents_per_share']:+.2f}c, "
        f"net {m['net_cents_per_share']:+.2f}c/share [{lo:+.2f},{hi:+.2f}], "
        f"{m['pnl_per_dollar']:+.3f}/$ [{plo:+.3f},{phi:+.3f}], "
        f"fill rate {m.get('fill_rate', 1.0):.2f} of {m.get('attempts', m['n_windows'])}, "
        f"p={m['p_one_sided']:.3f}"
    )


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


def _print_readiness(args: argparse.Namespace) -> None:
    """Say plainly whether the holdout can run yet, and what is missing."""
    _, results, cache = _paths(args)
    info = readiness(load_cached(cache, None, None))
    state = "RUNNABLE" if info["ready"] else "NOT YET RUNNABLE"
    print(
        f"Holdout (window-level, last 20% of clean windows, 1 h purge): {state}. "
        f"{info['n_clean']}/{info['needed']} clean windows, holdout would hold "
        f"{info['n_holdout_now']} (needs >= {info['min_holdout']}); "
        f"about {info['est_hours_to_ready']} more clean hours needed."
    )
    print(f"Holdout lock: {'ALREADY USED' if HoldoutLock(results).used else 'unused'}.")


def cmd_report(args: argparse.Namespace) -> None:
    _, results, _ = _paths(args)
    log = VariantLog(results, dev=args.dev)
    _print_readiness(args)
    family = getattr(args, "family", "maker")
    rows = {k: v for k, v in log.latest_by_id(family).items() if v["metrics"].get("n_windows")}
    if not rows:
        print(f"no {family} variants logged yet")
        return
    table = corrected_table(rows)
    if family == "signal":
        print(f"\n{len(rows)} unique signal variants ever tried (multiple-testing family size)")
        for r in table:
            print(
                f"{r['id']:12s} lat {r['latency_s']:4.2f}s {r.get('fill_mode', 'displayed'):9s} "
                f"w={r.get('fill_window_s', 0.0):4.2f} entries {r.get('n_obs', 0):4d} "
                f"net {r.get('net_cents_per_share', 0.0):+6.2f}c/sh p={r.get('p_one_sided', 1.0):.3f} "
                f"p_holm={r['p_holm']:.3f} DSR={r['dsr']:.2f}"
            )
        if args.dev:
            print("\nDEV mode: exploratory, first 80% of windows only; not valid for inference.")
        return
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
    family = getattr(args, "family", "maker")
    rows = log.latest_by_id(family)
    missing = [i for i in ids if i not in rows]
    if missing:
        raise SystemExit(f"unknown variant ids (never evaluated on search data): {missing}")
    lock = HoldoutLock(results)
    if lock.used:
        raise SystemExit("holdout already evaluated; it can only be touched once")
    try:
        if args.split == "days":
            _, hold_days = split_days(available_days(data))
            windows = load_cached(cache, hold_days)
            scope: dict[str, Any] = {"split": "days", "days": hold_days}
        else:
            split = split_windows(load_cached(cache, None, None))
            windows = split.holdout
            scope = {
                "split": "windows",
                "cut_start": split.cut_start,
                "search_end_limit": split.search_end_limit,
                "slugs": [w.slug for w in windows],
            }
    except (ValueError, InsufficientDataError) as exc:
        raise SystemExit(str(exc)) from exc
    # The lock is written before anything is evaluated: a crash cannot buy a second look.
    lock.acquire(ids, scope)
    n_trials = log.n_trials(family)
    print(
        f"HOLDOUT ({scope['split']}): {len(windows)} windows; "
        f"{len(ids)} finalists chosen from {n_trials} logged trials"
    )
    pvals, outs = [], []
    fields = set(SignalParams.__dataclass_fields__)
    sig_params = (
        [SignalParams(**{k: v for k, v in rows[i]["params"].items() if k in fields}) for i in ids]
        if family == "signal"
        else []
    )
    fills = (
        [
            FillModel(
                rows[i]["params"].get("fill_mode", "displayed"),
                rows[i]["params"].get("fill_window_s", 0.0),
            )
            for i in ids
        ]
        if family == "signal"
        else []
    )
    grid = _signal_grid(args, windows, sig_params) if sig_params else None
    for n, vid in enumerate(ids):
        params: Any
        if grid is not None:
            params = sig_params[n]
            m = evaluate_signal(windows, params, grid, fills[n])
        else:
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
        p.add_argument(
            "--split",
            choices=["windows", "days"],
            default="windows",
            help="holdout rule: window-level (default) or the stricter whole-day split",
        )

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
    pr.add_argument("--family", choices=["maker", "signal"], default="maker")
    pr.set_defaults(fn=cmd_report)
    pc = sub.add_parser(
        "clock-check", help="Polymarket vs Coinbase server-time lags around signals"
    )
    common(pc)
    pc.add_argument(
        "--offset-ms",
        type=float,
        default=0.0,
        help="true minus local clock in ms (measured -6 to +78 over the span; unknown)",
    )
    pc.set_defaults(fn=cmd_clockcheck)
    pg = sub.add_parser("signal", help="frozen exchange-lead taker rule on search data (paper)")
    common(pg)
    pg.add_argument("--fills", action="store_true", help="run the frozen pessimistic-fill trials")
    pg.set_defaults(fn=cmd_signal, family="signal")
    pp = sub.add_parser("paper-log", help="append outcome-free arrival-ask rows for new windows")
    pp.add_argument("--results")
    pp.add_argument("--hours", type=float, default=2.0)
    pp.set_defaults(fn=cmd_paper_log)
    ph = sub.add_parser("holdout", help="ONE-TIME evaluation of finalists on the locked holdout")
    ph.add_argument("--results")
    ph.add_argument("--ids", required=True, help="comma-separated variant ids")
    ph.add_argument("--split", choices=["windows", "days"], default="windows")
    ph.add_argument("--family", choices=["maker", "signal"], default="maker")
    ph.set_defaults(fn=cmd_holdout)
