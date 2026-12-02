"""Calendar / day-trading-style effects on liquid ETFs. Family: "calendar".

Run: python3 -m strategies.calendar   (do NOT run as a script from inside strategies/:
the file name shadows the stdlib `calendar` module that pandas imports).

Every weight function uses only information available at the decision point:
  * always_on / gap_fade: uses only prices through the decision bar (open[t] for
    mode "oc_gap", closes through t-1 for the gap).
  * turn_of_month / pre_holiday: use the trading calendar (which days exist in the
    index), which is known in advance, not future prices.
"""
import sys; sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from harness import evaluate, load, vol_target


def _blank(d):
    return pd.DataFrame(0.0, index=d.close.index, columns=d.close.columns)


def overnight_long(d, ticker="SPY"):
    """Hold ticker close -> next open every day (use with mode="co")."""
    w = _blank(d)
    w[ticker] = 1.0
    return w


def intraday_long(d, ticker="SPY"):
    """Hold ticker open -> close every day (use with mode="oc")."""
    w = _blank(d)
    w[ticker] = 1.0
    return w


def gap_fade(d, ticker="SPY", thr=0.005):
    """Buy at today's open if it gapped down by more than thr vs yesterday's close,
    sell at today's close (use with mode="oc_gap")."""
    gap = d.open[ticker] / d.close[ticker].shift(1) - 1
    w = _blank(d)
    w[ticker] = (gap <= -thr).astype(float)
    return w


def turn_of_month(d, ticker="SPY", n_before=1, n_after=3):
    """Long at the close of the last n_before trading days of each month and the
    first n_after trading days (mode="cc")."""
    idx = d.close.index
    s = pd.Series(np.arange(len(idx)), index=idx)
    g = s.groupby([idx.year, idx.month])
    from_start = g.cumcount().values
    from_end = g.cumcount(ascending=False).values
    inside = (from_end < n_before) | (from_start < n_after)
    w = _blank(d)
    w[ticker] = inside.astype(float)
    return w


def gap_fade_up(d, ticker="SPY", thr=0.01):
    """Short at today's open if it gapped up by more than thr, cover at the close
    (mode="oc_gap"). Mirror of gap_fade."""
    gap = d.open[ticker] / d.close[ticker].shift(1) - 1
    w = _blank(d)
    w[ticker] = -(gap >= thr).astype(float)
    return w


def tom_vol_target(d, ticker="SPY", n_before=1, n_after=3, target=0.10):
    """Turn-of-month window, scaled causally to a trailing realised-vol target (mode="cc")."""
    w = turn_of_month(d, ticker, n_before, n_after)
    return vol_target(w, d, target=target, lookback=63, mode="cc")


def pre_holiday(d, ticker="SPY"):
    """Long at the close of a trading day when the next trading day is more than
    one weekday away (an NYSE holiday falls in between). Mode="cc"."""
    idx = d.close.index.values.astype("datetime64[D]")
    flag = np.zeros(len(idx))
    flag[:-1] = np.busday_count(idx[:-1], idx[1:]) > 1
    w = _blank(d)
    w[ticker] = flag
    return w


if __name__ == "__main__":
    import sys as _s
    which = _s.argv[1] if len(_s.argv) > 1 else ""
    if which == "overnight":
        evaluate(overnight_long, [{"ticker": t} for t in ["SPY", "QQQ", "IWM"]],
                 name="cal_overnight_etf", family="calendar", agent="calendar", mode="co",
                 hypothesis="Overnight premium: risk/news-driven demand is earned between close and open "
                            "(Cliff-Cooke-Hendricks 2008; Lou-Polk-Skouras 2019). Expected to be eaten by "
                            "4bp/day round-trip slippage on the mode 'co' schedule.")
    elif which == "intraday":
        evaluate(intraday_long, [{"ticker": t} for t in ["SPY", "QQQ", "IWM"]],
                 name="cal_intraday_etf", family="calendar", agent="calendar", mode="oc",
                 hypothesis="Complement of overnight premium: open-to-close returns of index ETFs are near zero "
                            "on average; expected negative net of daily 4bp round-trip cost.")
    elif which == "gap":
        grid = [{"ticker": t, "thr": x} for t in ["SPY", "QQQ", "IWM"]
                for x in [0.0025, 0.005, 0.0075, 0.01]]
        evaluate(gap_fade, grid, name="cal_gap_fade_down", family="calendar", agent="calendar",
                 mode="oc_gap",
                 hypothesis="Overnight gap-downs in broad index ETFs are partly liquidity/overreaction to "
                            "overnight news and partially revert intraday, so buying the open and selling "
                            "the close earns a positive net return (costs only paid on gap days).")
    elif which == "tom":
        grid = [{"ticker": "SPY", "n_before": b, "n_after": a} for b in [1, 2] for a in [2, 3, 4]]
        evaluate(turn_of_month, grid, name="cal_turn_of_month", family="calendar", agent="calendar",
                 mode="cc",
                 hypothesis="Turn-of-the-month: month-end/start pension and salary inflows create a "
                            "predictable abnormal return in the window (Ariel 1987; Lakonishok-Smidt 1988); "
                            "weaker post-2000 but cheap to trade (about 2 round trips a month).")
    elif which == "tom_robust":
        grid = [{"ticker": t, "n_before": 1, "n_after": 3} for t in ["SPY", "QQQ", "IWM", "DIA"]]
        evaluate(turn_of_month, grid, name="cal_tom_robust_etfs", family="calendar", agent="calendar",
                 mode="cc",
                 hypothesis="Robustness of the turn-of-month window (fixed window 1 before / 3 after) across "
                            "broad US ETFs; a real calendar flow effect should show up in all of them.")
    elif which == "tom_vt":
        evaluate(tom_vol_target, [{"ticker": "SPY", "n_before": 1, "n_after": 3, "target": 0.10}],
                 name="cal_tom_voltarget10", family="calendar", agent="calendar", mode="cc",
                 hypothesis="Same turn-of-month exposure levered to a 10% vol target, so the calendar edge "
                            "can be compared at a usable return level (leverage does not change Sharpe much).")
    elif which == "gap_up":
        grid = [{"ticker": t, "thr": 0.01} for t in ["SPY", "QQQ", "IWM"]]
        evaluate(gap_fade_up, grid, name="cal_gap_fade_up_short", family="calendar", agent="calendar",
                 mode="oc_gap",
                 hypothesis="Mirror of gap-fade: overnight gap-ups above 1% in index ETFs partly reverse intraday, "
                            "so shorting the open and covering at the close should earn a positive net return "
                            "(short borrow 0.5%/yr and 2bp/side costs).")
    elif which == "preholiday":
        evaluate(pre_holiday, [{"ticker": "SPY"}], name="cal_pre_holiday", family="calendar",
                 agent="calendar", mode="cc",
                 hypothesis="Pre-holiday effect: abnormal returns on the trading day before exchange holidays "
                            "(Lakonishok-Smidt 1988); reported to have decayed, 1 trial, low exposure.")
