"""The terminal demo: the printed hour and which days it replays."""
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


def test_demo_replays_the_clearest_then_the_most_changing_day_without_the_game(monkeypatch, capsys):
    flat = make_day(lambda h: 0.9, lambda h: CLEAR)._replace(date="2001-01-01")
    mixed = make_day(lambda h: 0.9 if h % 2 else 0.1, lambda h: CLEAR)._replace(date="2002-02-02")
    monkeypatch.setattr(demo, "load_days", lambda: [mixed, flat])
    monkeypatch.setattr(demo, "cnn_reader", lambda: read)
    monkeypatch.setattr(demo, "play", lambda: (_ for _ in ()).throw(AssertionError("game played")))
    demo.main(["--no-game"])
    out = capsys.readouterr().out
    assert out.index("2001-01-01") < out.index("2002-02-02")
    assert out.count(":00 ") == 48


def test_demo_plays_the_game_after_the_replay(monkeypatch):
    calls = []
    day = make_day(lambda h: 0.9, lambda h: CLEAR)
    monkeypatch.setattr(demo, "load_days", lambda: [day])
    monkeypatch.setattr(demo, "cnn_reader", lambda: read)
    monkeypatch.setattr(demo, "replay_day", lambda title, day, read_sky: calls.append("replay"))
    monkeypatch.setattr(demo, "play", lambda: calls.append("game"))
    demo.main([])
    assert calls == ["replay", "replay", "game"]
