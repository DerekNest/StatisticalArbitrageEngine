import pytest

from statarb.cli import main


def test_help_lists_commands(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for cmd in ("screen", "backtest", "walk-forward", "optimize", "report", "live"):
        assert cmd in out


def test_unknown_command_fails():
    with pytest.raises(SystemExit) as e:
        main(["nope"])
    assert e.value.code != 0
