"""Section C: the four searches, the heuristic and the battery limits."""
import random

import pytest

from planner_helpers import DAY_NAMES, SEARCHES, check_levels, sample_states
from src import config as c
from src.planner.comparison import DAYS, compare
from src.planner.energy import START_STATE, is_goal, pv_forecast, successors
from src.planner.rule import inverter_rule, replay
from src.planner.search import astar, make_heuristic, ucs


# ---- what is optimal ---------------------------------------------------------
@pytest.mark.parametrize("day", DAY_NAMES)
def test_astar_finds_the_same_cost_as_ucs(solved, day):
    assert solved[day, "A*"].cost == pytest.approx(solved[day, "UCS"].cost, abs=1e-9)


@pytest.mark.parametrize("day", DAY_NAMES)
def test_astar_expands_fewer_states_than_ucs(solved, day):
    assert solved[day, "A*"].expanded < solved[day, "UCS"].expanded


@pytest.mark.parametrize("day", DAY_NAMES)
@pytest.mark.parametrize("name", ["BFS", "DFS"])
def test_blind_searches_are_never_cheaper_than_ucs(solved, day, name):
    assert solved[day, name].cost >= solved[day, "UCS"].cost - 1e-9


def test_ucs_matches_brute_force_from_late_states():
    """UCS is the yardstick for A*, so check it against plain recursion on small problems."""
    pv = pv_forecast(DAYS["overcast"])

    def cheapest(state):
        if is_goal(state):
            return 0.0
        return min((cost + cheapest(nxt) for nxt, cost, _ in successors(state, pv)),
                   default=float("inf"))

    late = [s for s in sample_states(pv) if s[0] >= c.HOURS - 3]
    assert len(late) > 5
    for state in late:
        assert ucs(pv, state).cost == pytest.approx(cheapest(state), abs=1e-9)


# ---- heuristic ---------------------------------------------------------------
@pytest.mark.parametrize("day", DAY_NAMES)
def test_heuristic_never_exceeds_the_true_remaining_cost(day):
    pv = pv_forecast(DAYS[day])
    h = make_heuristic(pv)
    sample = random.Random(1).sample(sample_states(pv), 40)
    for state in [START_STATE] + sample:
        assert h(state) <= ucs(pv, state).cost + 1e-9, state


@pytest.mark.parametrize("day", DAY_NAMES)
def test_heuristic_is_consistent(day):
    pv = pv_forecast(DAYS[day])
    h = make_heuristic(pv)
    for state in sample_states(pv):
        for nxt, cost, _ in successors(state, pv):
            assert h(state) <= cost + h(nxt) + 1e-9


# ---- battery and plans -------------------------------------------------------
@pytest.mark.parametrize("day", DAY_NAMES)
def test_battery_stays_within_limits_in_every_plan(solved, day):
    pv = pv_forecast(DAYS[day])
    logs = [replay(solved[day, name].plan, pv)[1] for name in SEARCHES]
    logs.append(inverter_rule(pv)[1])
    for log in logs:
        check_levels([c.BATTERY_START] + [row["level"] for row in log])


@pytest.mark.parametrize("day", DAY_NAMES)
def test_every_successor_respects_the_battery_limits(day):
    pv = pv_forecast(DAYS[day])
    for state in sample_states(pv):
        for nxt, cost, _ in successors(state, pv):
            check_levels([state[1], nxt[1]])
            assert cost >= 0


# ---- re-planning from the middle of the day (needed on Day 6) ----------------
def test_searches_can_start_from_any_hour_and_level():
    pv = pv_forecast(DAYS["clear"])
    noon = (12, c.BATTERY_START, True, False, c.HEATER_HOURS)
    assert len(astar(pv, noon).plan) == 12
    assert astar(pv, noon).cost == pytest.approx(ucs(pv, noon).cost, abs=1e-9)


# ---- results table -----------------------------------------------------------
def test_comparison_table_has_every_method_on_every_day():
    table = compare()
    assert list(table["day"].unique()) == DAY_NAMES
    for _, rows in table.groupby("day"):
        assert list(rows["method"]) == ["BFS", "DFS", "UCS", "A*", "inverter rule"]
    for column in ["cost_usd", "run_time_s"]:
        assert table[column].notna().all()
    searched = table[table["method"] != "inverter rule"]
    assert (searched["states_expanded"] > 0).all()
