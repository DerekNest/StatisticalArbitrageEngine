import argparse
import pickle
from pathlib import Path

import numpy as np
import pytest

from btcud.analysis.cli import _search_windows, cmd_holdout, cmd_report
from btcud.analysis.makersim import LadderParams
from btcud.analysis.variants import (
    MIN_CLEAN_WINDOWS,
    PURGE_SECONDS,
    HoldoutLock,
    InsufficientDataError,
    VariantLog,
    readiness,
    split_windows,
)
from btcud.analysis.windows import TokenData, WindowData

START = 1_800_000_000


def empty_token() -> TokenData:
    z = np.array([], dtype=np.int64)
    f = np.array([], dtype=np.float64)
    return TokenData(z, f, f, {}, z, f, f)


def make_window(i: int, degraded: bool = False, kind: str = "5m") -> WindowData:
    start = START + i * 300
    return WindowData(
        f"btc-updown-{kind}-{start}",
        kind,
        start,
        start + (300 if kind == "5m" else 900),
        "up",
        None,
        0.01,
        empty_token(),
        empty_token(),
        0,
        0,
        degraded,
        1,
        day="2027-01-15",
    )


def write_cache(root: Path, windows: list[WindowData]) -> None:
    cache = root / "results" / "cache" / "windows"
    cache.mkdir(parents=True)
    for w in windows:
        (cache / f"{w.slug}.pkl").write_bytes(pickle.dumps(w))


def args(root: Path, **kw: object) -> argparse.Namespace:
    base = {
        "data": str(root / "data"),
        "results": str(root / "results"),
        "dev": False,
        "split": "windows",
        "kinds": ["5m"],
        "ids": "",
    }
    return argparse.Namespace(**{**base, **kw})


def test_split_is_chronological_purged_and_disjoint() -> None:
    windows = [make_window(i) for i in range(500)]
    split = split_windows(windows)
    assert len(split.holdout) == 100  # last 20% of 500 clean windows
    assert max(w.end for w in split.search) <= split.cut_start - PURGE_SECONDS
    assert min(w.start for w in split.holdout) >= split.cut_start
    assert not {w.slug for w in split.search} & {w.slug for w in split.holdout}
    # The purge gap drops windows from both sets, none from the ends.
    assert len(split.search) + len(split.holdout) < 500


def test_degraded_windows_are_neither_searched_nor_held_out() -> None:
    windows = [make_window(i, degraded=(i % 5 == 0)) for i in range(600)]
    split = split_windows(windows)
    assert all(not w.degraded for w in split.search + split.holdout)
    assert split.n_clean == 480


def test_too_little_data_refuses_and_says_how_long() -> None:
    windows = [make_window(i) for i in range(100)]
    info = readiness(windows)
    assert not info["ready"] and info["n_clean"] == 100 and info["est_hours_to_ready"] > 0
    with pytest.raises(InsufficientDataError, match="more hours"):
        split_windows(windows)
    assert info["needed"] == MIN_CLEAN_WINDOWS


def test_search_commands_never_return_holdout_windows(tmp_path: Path) -> None:
    windows = [make_window(i) for i in range(500)]
    write_cache(tmp_path, windows)
    split = split_windows(windows)
    held = {w.slug for w in split.holdout}
    for dev in (False, True):
        got, span = _search_windows(args(tmp_path, dev=dev), "5m")
        assert not {w.slug for w in got} & held, f"dev={dev}"
        assert span["mode"] == ("dev" if dev else "search_windows")
    # Dev mode additionally never reads the last 20% of windows at all.
    dev_got, _ = _search_windows(args(tmp_path, dev=True), "5m")
    assert max(w.start for w in dev_got) < windows[400].start


def test_search_refuses_when_holdout_not_runnable(tmp_path: Path) -> None:
    write_cache(tmp_path, [make_window(i) for i in range(50)])
    with pytest.raises(SystemExit, match="clean windows"):
        _search_windows(args(tmp_path), "5m")


def test_holdout_runs_once_and_locks_before_evaluating(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    windows = [make_window(i) for i in range(500)]
    write_cache(tmp_path, windows)
    log = VariantLog(tmp_path / "results")
    vid = log.record(
        "maker",
        LadderParams(),
        {
            "n_windows": 10,
            "n_filled": 5,
            "n_paired": 2,
            "pair_cost_mean": 0.9,
            "pnl_per_window": -0.1,
            "pnl_per_dollar": -0.05,
            "pnl_std": 1.0,
            "p_one_sided": 0.5,
            "sr": -0.1,
            "skew": 0.0,
            "kurt": 3.0,
        },
        {},
    )
    cmd_holdout(args(tmp_path, ids=vid))
    lock = HoldoutLock(tmp_path / "results")
    assert lock.used
    out = capsys.readouterr().out
    assert "HOLDOUT (windows): 100 windows" in out
    with pytest.raises(SystemExit, match="only be touched once"):
        cmd_holdout(args(tmp_path, ids=vid))
    cmd_report(args(tmp_path))
    assert "ALREADY USED" in capsys.readouterr().out
