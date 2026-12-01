from statarb.config import CFG, make_config


def test_make_config_returns_independent_copies():
    a, b = make_config(), make_config()
    a.signal.entry_z = 9.9
    a.sectors["financials"].append("ZZZ")
    assert b.signal.entry_z != 9.9
    assert "ZZZ" not in b.sectors["financials"]
    assert "ZZZ" not in CFG.sectors["financials"]


def test_daily_overrides():
    c = make_config("1d")
    assert c.data.interval == "1d"
    assert c.signal.zscore_window == 20
    assert (c.screen.min_half_life, c.screen.max_half_life) == (5, 126)


def test_hourly_overrides():
    c = make_config("1h")
    assert c.data.interval == "1h"
    assert c.signal.zscore_window == 120
    assert c.screen.max_half_life == 16


def test_documented_signal_defaults():
    # README documents these; changing them should be a deliberate decision.
    s = make_config().signal
    assert (s.entry_z, s.exit_z, s.stop_z, s.max_hold_bars) == (2.2, 0.5, 3.2, 45)
