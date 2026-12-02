"""Run calibration, the pre-registered rule families, and walk-forward. Logs every variant to ledger.jsonl.
Usage: python3 -I run_analysis.py   (research years only: 2020-2024)"""
import json, os, sys, datetime as dt
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pm_harness as H

HERE = os.path.dirname(os.path.abspath(__file__))
LEDGER = os.path.join(HERE, "ledger.jsonl")
df = pd.read_pickle(os.path.join(HERE, "data", "pm_markets.pkl"))
df = df[df.end_ts < dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc).timestamp()]
TEST_YEARS = [2023, 2024]  # 2022 has no price history before training data exists (see NOTES)


def log(name, family, grid, note):
    with open(LEDGER, "a") as f:
        f.write(json.dumps(dict(ts=dt.datetime.now(dt.timezone.utc).isoformat(), variant=name, family=family,
                                grid_points=len(grid), note=note)) + "\n")


def show(tag, res):
    out = {}
    for Y, m in res.items():
        if m.get("chosen") is None:
            out[Y] = m.get("note")
            continue
        out[Y] = dict(chosen=m["chosen"], n=m["n"], roi=round(m["roi_per_trade"], 4),
                      se=round(m["roi_se"], 4), win=round(m["win_rate"], 4),
                      mean_q=round(m["mean_price"], 4), pnl_c=round(m["pnl_per_contract"], 4))
    print(tag, json.dumps(out, default=str))
    return out


if __name__ == "__main__":
    print("markets:", len(df), df.groupby("year").size().to_dict())
    print("with history nonempty:", (df["hist"].apply(len) > 1).sum())
    cal = {}
    for N in (1, 7):
        c = H.calibration(df, entry_days=N)
        cal[N] = c
        print(f"\nCALIBRATION entry={N}d (all research years)\n", c.to_string())
    c7 = H.calibration(df, entry_days=7, years=[2023, 2024])
    print("\nCALIBRATION entry=7d, 2023-2024 only\n", c7.to_string())
    cal_out = dict(all_1d=cal[1].reset_index().astype(str).to_dict("records"),
                   all_7d=cal[7].reset_index().astype(str).to_dict("records"),
                   y2324_7d=c7.reset_index().astype(str).to_dict("records"))
    json.dump(cal_out, open(os.path.join(HERE, "calibration.json"), "w"), indent=1)

    # Variant 1: longshot fade -- buy NO when YES price in a band (grid of 4 bands, a priori cheap longshots)
    bands = [(0.05, 0.15), (0.05, 0.10), (0.10, 0.20), (0.15, 0.30)]
    grid = [dict(entry_days=7, lo=lo, hi=hi, side="no") for lo, hi in bands]
    log("V1 longshot fade (buy NO, YES band chosen in train, entry T-7d)", "longshot", grid, "walk-forward band choice")
    show("V1", H.walk_forward(df, "longshot", grid, TEST_YEARS))

    # Variant 2: favourite buy -- buy the favourite in a band (entry T-7d)
    fbands = [(0.85, 0.95), (0.80, 0.90), (0.90, 0.98), (0.70, 0.85)]
    grid = [dict(entry_days=7, lo=lo, hi=hi, side="fav") for lo, hi in fbands]
    log("V2 favourite buy band (buy favourite, band chosen in train, T-7d)", "favorite", grid, "walk-forward band choice")
    show("V2", H.walk_forward(df, "favorite", grid, TEST_YEARS))

    # Variant 3: favourite at fixed horizons (no band), N in {1,7,30} days before end
    for N in (1, 7, 30):
        grid = [dict(entry_days=N, lo=0.5, hi=1.0, side="fav")]
        log(f"V3.{N} favourite fixed, buy favourite at T-{N}d (no fit)", "favorite", grid, "pre-specified horizon")
        show(f"V3.{N}", H.walk_forward(df, "favorite", grid, TEST_YEARS, min_train_n=1))

    # Variant 4: fade a large 3-day move (T-1d entry), move threshold grid of 3 in train
    grid = [dict(entry_days=1, lookback=3, move=m) for m in (0.05, 0.10, 0.20)]
    log("V4 fade late move (3d lookback, threshold chosen in train)", "late_move", grid, "walk-forward threshold")
    show("V4", H.walk_forward(df, "late_move", grid, TEST_YEARS))
