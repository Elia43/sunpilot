"""Section C: energy flows, the inverter rule and the solar profile."""
import pytest

from planner_helpers import DAY_NAMES, SEARCHES, check_levels
from src import config as c
from src.planner import pvgis
from src.planner.comparison import DAYS
from src.planner.energy import flows, pv_forecast, step_cost
from src.planner.rule import inverter_rule, replay, settle


@pytest.mark.parametrize("day", DAY_NAMES)
def test_plans_reach_the_goal_and_cost_what_they_claim(solved, day):
    pv = pv_forecast(DAYS[day])
    for name in SEARCHES:
        totals, log = replay(solved[day, name].plan, pv)
        assert len(log) == c.HOURS
        assert totals["cost"] == pytest.approx(solved[day, name].cost, abs=1e-9)
        assert log[-1]["level"] >= c.BATTERY_START
        for load, window, hours in [("pump", c.PUMP_WIN, 1), ("washer", c.WASH_WIN, 1),
                                    ("heater", c.HEATER_WIN, c.HEATER_HOURS)]:
            ran = [row["hour"] for row in log if load in row["runs"]]
            assert len(ran) == hours and all(h in window for h in ran)


@pytest.mark.parametrize("day", DAY_NAMES)
def test_energy_is_conserved_every_hour(solved, day):
    """solar + bought + unserved = demand + change in battery level + wasted."""
    pv = pv_forecast(DAYS[day])
    logs = [replay(solved[day, name].plan, pv)[1] for name in SEARCHES]
    logs.append(inverter_rule(pv)[1])
    for log in logs:
        level = c.BATTERY_START
        for row in log:
            assert (row["pv"] + row["edl"] + row["gen"] + row["unserved"]
                    == row["demand"] + (row["level"] - level) + row["wasted"])
            assert row["edl"] <= (c.EDL_CAP if c.EDL_ON[row["hour"]] else 0)
            assert row["gen"] <= c.GEN_CAP
            level = row["level"]


def test_inverter_rule_by_hand():
    """No sun: the battery covers hours 0 and 1, then EDL carries the load and charges 3 kWh."""
    _, log = inverter_rule([0] * c.HOURS)
    levels = [round(row["level"] * c.KWH_PER_UNIT, 2) for row in log[:3]]
    assert levels == [4.65, 4.30, 7.30]
    assert log[2]["edl"] * c.KWH_PER_UNIT == pytest.approx(3.35)


# ---- solar profile -----------------------------------------------------------
def test_pvgis_profile_is_a_plausible_beirut_day():
    profile = pvgis.clear_profile()
    assert len(profile) == c.HOURS
    assert all(profile[h] == 0 for h in list(range(0, 5)) + list(range(18, 24)))
    assert max(profile) < c.PV_KWP
    assert max(range(c.HOURS), key=lambda h: profile[h]) in (10, 11, 12)   # local solar noon
    assert 15 < sum(profile) < 35


def test_cloudier_skies_give_less_sun():
    totals = [sum(pv_forecast(DAYS[day])) for day in DAY_NAMES]
    assert totals[0] > totals[1] > totals[2]


def test_beirut_local_time_is_utc_plus_2():
    """The 09 UTC reading belongs to local hour 11, the brightest of the day."""
    profile = pvgis.clear_profile()
    assert profile.index(max(profile)) == 11


# ---- worked by hand ----------------------------------------------------------
def test_step_cost_by_hand():
    """2 kWh EDL + 1 kWh generator + 0.5 unserved + 3 discharged."""
    cost = step_cost(c.units(2), c.units(1), c.units(0.5), c.units(3))
    assert cost == pytest.approx(2 * 0.27 + 52840 / 89700 + 0.5 * 2.00 + 3 * 0.05)


def test_flows_by_hand():
    """Hour 2 (EDL on), 5 kWh needed: 3.5 from EDL, 1.5 from the generator, then hour 0."""
    assert flows(2, c.units(5), 0)[1:] == (c.units(3.5), c.units(1.5), 0, 0)
    assert flows(0, c.units(5), 0)[1:] == (0, c.units(2.2), c.units(2.8), 0)


def test_settle_by_hand():
    """1 kWh short is bought from the generator; 1 kWh extra is credited at EDL's price."""
    short, extra = {"cost": 0.0}, {"cost": 0.0}
    assert settle(short, c.units(4))["cost"] == pytest.approx(52840 / 89700)
    assert settle(extra, c.units(6))["cost"] == pytest.approx(-0.27)


def test_inverter_rule_never_drains_below_the_minimum(monkeypatch):
    """Start almost empty with no sun: the two hours before EDL would need 0.7 kWh."""
    monkeypatch.setattr(c, "BATTERY_START", c.units(2.2))
    _, log = inverter_rule([0] * c.HOURS)
    check_levels([c.BATTERY_START] + [row["level"] for row in log])
    assert log[1]["level"] == c.BATTERY_MIN


def test_inverter_rule_never_charges_faster_than_its_limit():
    """Far more sun than the 3 kW limit, from hour 0."""
    _, log = inverter_rule([c.units(9)] * c.HOURS)
    check_levels([c.BATTERY_START] + [row["level"] for row in log])
    assert log[0]["level"] - c.BATTERY_START == c.BATTERY_RATE
