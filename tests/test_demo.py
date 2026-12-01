"""The terminal demo: the printed hour and which days it replays."""
import pytest

import demo
from agent_helpers import CLEAR, OVERCAST, make_day, read


def test_hour_line_shows_time_label_decision_and_cost():
    row = dict(hour=9, label=OVERCAST, photo=True, mode="charge 1.0", runs=["pump"], level=110, pv=20,
               plan=("charge 1.0", 20), cost=0.27)
    line = demo.hour_line(row)
    for text in ("09:00", "overcast", "charge 1.0", "pump", "5.50 kWh", "$0.27"):
        assert text in line


def test_hour_line_marks_a_label_that_comes_from_an_earlier_photo():
    row = dict(hour=22, label=CLEAR, photo=False, mode="auto", runs=[], level=100, pv=0, plan=("auto", -5), cost=0.0)
    assert "no photo" in demo.hour_line(row)


@pytest.fixture
def three_days(monkeypatch):
    """The CNN and the test days replaced: one dull, one 2019-10-19 and one clearest day."""
    dull = make_day(lambda h: 0.2, lambda h: OVERCAST)._replace(date="2001-01-01")
    mixed = make_day(lambda h: 0.5, lambda h: CLEAR)._replace(date="2019-10-19")
    clear = make_day(lambda h: 0.9, lambda h: CLEAR)._replace(date="2002-02-02")
    monkeypatch.setattr(demo, "load_days", lambda: [dull, mixed, clear])
    monkeypatch.setattr(demo, "cnn_reader", lambda: read)


def run(monkeypatch, args):
    """The order in which demo.main(args) replays the days and plays the game."""
    calls = []
    monkeypatch.setattr(demo, "replay_day", lambda title, day, read_sky: calls.append(day.date))
    monkeypatch.setattr(demo, "play", lambda: calls.append("game"))
    demo.main(args)
    return calls


def test_default_is_the_clearest_day_then_2019_10_19_then_the_game(three_days, monkeypatch):
    assert run(monkeypatch, []) == ["2002-02-02", "2019-10-19", "game"]


def test_no_game_stops_after_the_replays(three_days, monkeypatch):
    assert run(monkeypatch, ["--no-game"]) == ["2002-02-02", "2019-10-19"]


def test_day_option_replays_that_day_only(three_days, monkeypatch):
    assert run(monkeypatch, ["--day", "2001-01-01", "--no-game"]) == ["2001-01-01"]
    assert run(monkeypatch, ["--day", "2001-01-01"]) == ["2001-01-01", "game"]


def test_a_day_that_is_not_a_test_day_is_refused_with_the_list(three_days, capsys):
    with pytest.raises(SystemExit):
        demo.main(["--day", "1999-01-01"])
    assert "2019-10-19" in capsys.readouterr().err


def test_replay_prints_every_hour(three_days, capsys):
    demo.main(["--day", "2019-10-19", "--no-game"])
    out = capsys.readouterr().out
    assert "2019-10-19" in out and out.count(":00 ") == 24
