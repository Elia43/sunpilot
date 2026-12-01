"""The agent's test days: the photo and the real solar of every hour, and the two demo days."""
import numpy as np
import pandas as pd
import pytest

from agent_helpers import CLEAR, OVERCAST, make_day
from src.agent import days, results
from src.data.dataset import Part

needs_table = pytest.mark.skipif(not results.OUT.exists(), reason="run_all.py has not been run yet")


def one_day():
    """Two photos an hour from 7:00 to 10:30; 7:00, 7:30 and 8:00 are below the low-sun cut."""
    times = np.array([f"2018-06-01T{h:02d}:{m}" for h in range(7, 11) for m in ("00", "30")], "datetime64[s]")
    k = np.array([9.0, 9.0, 9.0, 0.5, 0.6, 0.8, 0.2, 0.4])
    clear = np.array([1.0, 2.0, 4.9, 5.0, 10, 10, 10, 10])
    return Part(np.arange(8), np.zeros(8, int), k, k * clear, times, clear)


def test_photo_of_an_hour_is_its_first_one_and_low_sun_has_none():
    day = days.build_day(one_day())
    assert day.photos[7] is None and day.photos[8] is None           # 8:00 is below the cut
    assert day.photos[9] == 4 and day.photos[10] == 6 and day.photos[11] is None


def test_real_k_is_the_hours_mean_above_the_cut_or_the_nearest_measured_hour():
    k = days.build_day(one_day()).k
    assert k[8] == 0.5 and k[9] == pytest.approx(0.7) and k[10] == pytest.approx(0.3)
    assert k[7] == k[0] == 0.5 and k[16] == pytest.approx(0.3)


def test_clearest_day_and_most_changing_day():
    flat = make_day(lambda h: 0.9, lambda h: CLEAR)
    mixed = make_day(lambda h: 0.9 if h % 2 else 0.1, lambda h: CLEAR)
    dull = make_day(lambda h: 0.2, lambda h: OVERCAST)
    assert days.clearest([mixed, dull, flat]) is flat
    assert days.most_changing([flat, dull, mixed]) is mixed


def test_the_total_row_adds_the_days_and_leaves_the_mean_k_empty():
    table = results.add_total([dict(day="a", mean_k=0.9, sunpilot=1.0, perfect_forecast=0.5),
                               dict(day="b", mean_k=0.3, sunpilot=2.0, perfect_forecast=1.5)])
    total = table.iloc[-1]
    assert total["day"] == "total" and np.isnan(total["mean_k"])
    assert total["sunpilot"] == 3.0 and total["perfect_forecast"] == 2.0


def test_day_row_puts_each_strategy_in_its_column_with_the_days_real_solar(monkeypatch):
    """Each strategy is replaced by a fake with its own cost; all must receive the same day."""
    day, seen = make_day(lambda h: 0.5, lambda h: CLEAR), []
    fake = lambda cost: lambda given, *rest: (seen.append(given), ({"cost": cost}, []))[1]
    for name, cost in (("sunpilot", 1.0), ("midnight_plan", 2.0), ("perfect_forecast", 3.0)):
        monkeypatch.setattr(results.agent, name, fake(cost))
    monkeypatch.setattr(results, "inverter_rule", fake(4.0))
    row = results.day_row(day, None)
    assert [row[name] for name in results.STRATEGIES] == [1.0, 2.0, 3.0, 4.0]
    assert seen[:3] == [day] * 3 and seen[3] == day.solar and row["mean_k"] == 0.5


@needs_table
def test_saved_table_has_20_days_and_the_perfect_forecast_is_never_beaten_by_a_plan():
    table = pd.read_csv(results.OUT).set_index("day")
    assert len(table) == 21 and table.index[-1] == "total"
    for other in ("sunpilot", "midnight_plan"):
        assert (table["perfect_forecast"] <= table[other] + 1e-3).all()
    costs = table[results.STRATEGIES]
    assert costs.iloc[:-1].sum().to_numpy() == pytest.approx(costs.loc["total"].to_numpy(), abs=0.01)
