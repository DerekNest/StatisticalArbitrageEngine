import numpy as np
import pandas as pd

from statarb.data import build_sector_universe, compute_returns, download_prices, validate_and_clean


def test_validate_drops_short_and_gappy_tickers():
    idx = pd.bdate_range("2020-01-01", periods=300)
    prices = pd.DataFrame({
        "OK":    np.linspace(10, 20, 300),
        "SHORT": [np.nan] * 200 + list(np.linspace(10, 20, 100)),
        "GAPPY": np.where(np.arange(300) % 10 == 0, np.nan, 15.0),
    }, idx)
    clean, report = validate_and_clean(prices, min_history=252)
    assert list(clean.columns) == ["OK"]
    assert set(report.loc[report["status"] != "ok", "ticker"]) == {"SHORT", "GAPPY"}


def test_validate_forward_fills_small_gaps():
    idx = pd.bdate_range("2020-01-01", periods=300)
    s = pd.Series(np.linspace(10, 20, 300), idx)
    s.iloc[50:52] = np.nan
    clean, _ = validate_and_clean(pd.DataFrame({"A": s}), min_history=252)
    assert clean["A"].iloc[51] == s.iloc[49]


def test_build_sector_universe_skips_sparse_sectors():
    prices = pd.DataFrame(np.ones((5, 3)), columns=["A", "B", "C"])
    uni = build_sector_universe(prices, {"s1": ["A", "B"], "s2": ["C", "MISSING"]})
    assert list(uni) == ["s1"]
    assert list(uni["s1"].columns) == ["A", "B"]


def test_compute_returns_log():
    idx = pd.bdate_range("2020-01-01", periods=3)
    r = compute_returns(pd.DataFrame({"A": [100.0, 110.0, 99.0]}, idx))
    np.testing.assert_allclose(r["A"].to_numpy(), np.log([1.1, 0.9]))


def test_download_prices_reads_cache_without_network(tmp_path):
    idx = pd.bdate_range("2020-01-01", periods=3)
    cached = pd.DataFrame({"A": [1.0, 2.0, 3.0]}, idx)
    cached.to_parquet(tmp_path / "prices_1d_20200101_20200110.parquet")
    out = download_prices(["A"], "2020-01-01", "2020-01-10", cache_dir=str(tmp_path))
    pd.testing.assert_frame_equal(out, cached, check_freq=False)
