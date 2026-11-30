"""evolve (round 2): evolve the two round-1 ETF effects with economically motivated changes only.

Starting points (round 1):
  * etf_mr.ibs_wide_trend200  - IBS closing-weakness dip buying in uptrends (close > SMA200),
                                equal share per ticker, strategy-level vol targeting (failed).
  * calendar.cal_turn_of_month - long SPY 1 day before / 3 days after month boundary.

Changes in this round:
  1. Per-position sizing instead of strategy-level vol targeting. Each IBS position is sized AT ENTRY
     to tgt / sigma_i, where sigma_i is the ETF's own trailing 40d realised vol (annualised), capped at
     1.0 per name. Total gross is capped by G (harness cap is 3x). Rationale: exposure is intermittent,
     so the trailing vol of the strategy is meaningless; the vol of each held ETF is the relevant risk.
  2. Broader universe for the same liquidity-provision reversal: wide ETFs (index + international +
     sector) plus country ETFs and bond ETFs. Same IBS rule, same trend filter.
  3. Combined book: IBS sleeve is sized first; the turn-of-month SPY sleeve fills only the gross
     room the IBS sleeve does not use, up to total gross G. One strategy function.

All signals use data up to and including the close of date t; weights indexed at t are held t -> t+1
(mode "cc"). Positions are decided at the close and sized with the close-t trailing vol.

Run: python3 -m strategies.evolve
"""
import sys; sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from harness import evaluate, MAX_GROSS, TRADING_DAYS
from universe import SECTOR_ETFS, COUNTRY, BONDS

WIDE = ["SPY", "QQQ", "IWM", "DIA", "MDY", "EFA", "EEM", "VGK", "EWJ"] + SECTOR_ETFS
BROAD = WIDE + COUNTRY + BONDS
UNIVERSES = {"wide": WIDE, "broad": BROAD}


def _blank(d):
    return pd.DataFrame(0.0, index=d.close.index, columns=d.close.columns)


def _tom_mask(d, n_before=1, n_after=3):
    """1.0 on the last n_before and first n_after trading days of each month (known from calendar)."""
    idx = d.close.index
    s = pd.Series(np.arange(len(idx)), index=idx)
    g = s.groupby([idx.year, idx.month])
    from_start = g.cumcount().values
    from_end = g.cumcount(ascending=False).values
    inside = (from_end < n_before) | (from_start < n_after)
    return pd.Series(inside.astype(float), index=idx)


def _ibs_sized(d, tick, entry_thr=0.2, exit_thr=0.5, tgt=0.15, G=MAX_GROSS,
               sig_lb=40, max_pos=1.0):
    """IBS dip buying in uptrends with per-position inverse-vol sizing fixed at entry.

    entry: close > SMA200 and IBS < entry_thr (and a valid trailing vol).
    exit : IBS > exit_thr or close <= SMA200.
    size : min(tgt / sigma_i, max_pos), sigma_i = trailing sig_lb-day annualised vol at entry.
    Gross is scaled to at most G (causal: uses only the close-t weights).
    """
    c, h, l = d.close[tick], d.high[tick], d.low[tick]
    rng = (h - l).replace(0, np.nan)
    ibs = ((c - l) / rng).fillna(0.5)
    sma = c.rolling(200, min_periods=200).mean()
    trend = (c > sma).fillna(False)
    sig = c.pct_change().rolling(sig_lb, min_periods=20).std() * np.sqrt(TRADING_DAYS)
    entry = (trend & (ibs < entry_thr) & sig.notna()).values
    exit_ = ((ibs > exit_thr) | ~trend).values
    size_entry = (tgt / sig).clip(upper=max_pos).fillna(0.0).values

    n, k = entry.shape
    state = np.zeros(k, dtype=bool)
    size = np.zeros(k)
    pos = np.zeros((n, k))
    for i in range(n):
        start = (~state) & entry[i]
        size = np.where(start, size_entry[i], size)
        state = np.where(state, ~exit_[i], entry[i])
        pos[i] = np.where(state, size, 0.0)
    W = pd.DataFrame(pos, index=c.index, columns=tick)
    gross = W.abs().sum(axis=1)
    W = W.mul((G / gross).clip(upper=1.0).fillna(1.0), axis=0)
    out = _blank(d)
    out[tick] = W
    return out


def ibs_sized(d, universe="wide", entry_thr=0.2, exit_thr=0.5, tgt=0.15, G=MAX_GROSS):
    """IBS sleeve alone, per-position vol-sized (change 1 + 2)."""
    return _ibs_sized(d, UNIVERSES[universe], entry_thr, exit_thr, tgt, G)


def evolve_book(d, universe="broad", entry_thr=0.2, exit_thr=0.5, tgt=0.15, G=1.0,
                n_before=1, n_after=3):
    """Combined book (change 3): IBS sleeve first, then TOM SPY sleeve fills unused gross, total <= G."""
    tick = UNIVERSES[universe]
    w = _ibs_sized(d, tick, entry_thr, exit_thr, tgt, G)
    gross_ibs = w.abs().sum(axis=1)
    room = (G - gross_ibs).clip(lower=0.0, upper=1.0)
    tom = _tom_mask(d, n_before, n_after)
    w["SPY"] = w["SPY"] + (tom * room).reindex(w.index).fillna(0.0)
    return w


if __name__ == "__main__":
    import sys as _s
    which = _s.argv[1] if len(_s.argv) > 1 else ""
    if which == "sized_wide":
        grid = [{"universe": "wide", "entry_thr": e, "exit_thr": 0.5, "tgt": t}
                for e in [0.1, 0.2] for t in [0.10, 0.15, 0.20, 0.25]]
        evaluate(ibs_sized, grid, name="evolve_ibs_sized_wide", family="evolve", agent="evolve", mode="cc",
                 hypothesis="The IBS closing-weakness reversal is a liquidity-provision premium whose per-trade "
                            "risk should be set by each ETF's own vol, not by a strategy-level vol target that is "
                            "meaningless under intermittent exposure. Sizing each position at tgt/sigma_i at entry "
                            "lets capital use rise without leverage on a noisy strategy-vol estimate.",
                 note="Change 1 only: same wide universe and IBS rule as etf_mr.ibs_wide_trend200, but "
                      "per-position inverse-vol sizing (40d vol, cap 1.0 per name, total gross 3x). "
                      "Exit IBS fixed at 0.5 (round-1 chosen params sat at the 0.5 edge). 8 combos.")
    elif which == "sized_broad":
        grid = [{"universe": "broad", "entry_thr": e, "exit_thr": 0.5, "tgt": t}
                for e in [0.1, 0.2] for t in [0.10, 0.15, 0.20, 0.25]]
        evaluate(ibs_sized, grid, name="evolve_ibs_sized_broad", family="evolve", agent="evolve", mode="cc",
                 hypothesis="The same liquidity-provision reversal should also hold in country and bond ETFs "
                            "(a trend-filtered dip in a liquid ETF is a flow-driven overshoot). Adding them with "
                            "per-position sizing gives more independent bets and more capital use at similar beta.",
                 note="Changes 1 and 2: universe = wide + COUNTRY(16) + BONDS(9). Same IBS rule and sizing grid as "
                      "evolve_ibs_sized_wide, so the only difference between the two is the universe. ETFs only. 8 combos.")
    elif which == "book":
        grid = [{"universe": "broad", "entry_thr": e, "exit_thr": 0.5, "tgt": t, "G": g}
                for e in [0.1, 0.2] for t in [0.15, 0.25] for g in [1.0, 2.0]]
        evaluate(evolve_book, grid, name="evolve_book_broad_tom", family="evolve", agent="evolve", mode="cc",
                 hypothesis="IBS dip buying and the turn-of-month SPY flow effect are different triggers, so a "
                            "book that gives IBS first claim on gross and lets TOM use only the leftover capital "
                            "should raise average exposure and diversify the sleeves without adding leverage beyond G.",
                 note="Changes 1-3: broad IBS sleeve (per-position sizing) + TOM SPY (1 before, 3 after) filling "
                      "gross room up to total gross G in {1,2}. 8 combos. ETFs only.")
