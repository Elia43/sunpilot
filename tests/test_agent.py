"""The agent: hourly re-planning from photos, and the four strategies."""
import pytest

from agent_helpers import CLEAR, OVERCAST, PARTLY, PROFILE, make_day, read
from planner_helpers import check_levels
from src import config as c
from src.agent import agent
from src.planner.energy import battery_moves


@pytest.fixture(scope="module")
def changing():
    """Clear until 11:00, then overcast, and the photos are right every hour."""
    return make_day(lambda h: 0.95 if h < 11 else 0.2, lambda h: CLEAR if h < 11 else OVERCAST)


@pytest.fixture(scope="module")
def replayed(changing):
    return agent.sunpilot(changing, read)


def decisions(log, hours):
    return [(row["plan"], row["runs"]) for row in log[:hours]]


# ---- forecasts and real solar ---------------------------------------------------
def test_forecast_scales_the_profile_by_the_sky_factor_for_the_whole_day():
    for label, name in ((CLEAR, "clear"), (PARTLY, "partly cloudy"), (OVERCAST, "overcast")):
        assert agent.forecast(label) == [c.units(p * c.SKY_FACTOR[name]) for p in PROFILE]


def test_real_solar_is_the_profile_times_the_hours_k():
    k = [0.1 * h for h in range(24)]
    assert agent.real_solar(k) == [c.units(p * x) for p, x in zip(PROFILE, k)]


# ---- no future photo ---------------------------------------------------------------
@pytest.mark.parametrize("hour", [9, 12])
def test_a_decision_does_not_change_when_a_later_photo_changes(changing, replayed, hour):
    photos = [p if p is None or h <= hour else PARTLY for h, p in enumerate(changing.photos)]
    log = agent.sunpilot(changing._replace(photos=photos), read)[1]
    assert decisions(log, hour + 1) == decisions(replayed[1], hour + 1)
    assert log[hour + 1]["label"] != replayed[1][hour + 1]["label"]


def test_a_decision_does_not_use_the_real_solar_of_its_own_hour_or_later(changing, replayed):
    k = changing.k[:9] + [0.0] * 15
    log = agent.sunpilot(changing._replace(k=k, solar=agent.real_solar(k)), read)[1]
    assert decisions(log, 10) == decisions(replayed[1], 10)


def test_every_photo_is_read_in_its_own_hour_and_forecasts_the_rest_of_the_day(changing, monkeypatch):
    """Order of events: read photo h, then plan hour h with that sky for every remaining hour."""
    seen, original = [], agent.astar
    monkeypatch.setattr(agent, "astar",
                        lambda pv, state: (seen.append((state[0], pv)), original(pv, state))[1])
    agent.sunpilot(changing, lambda photo: (seen.append(("read", photo)), photo)[1])
    label, hours = CLEAR, []
    for who, what in seen:
        if who == "read":
            label = what
        else:
            hours.append(who)
            assert what == agent.forecast(label)
    assert hours == list(range(24))                          # it plans again every hour
    assert [what for who, what in seen if who == "read"] == changing.photos[8:17]


def test_without_a_photo_the_last_forecast_stays_and_the_day_starts_clear(replayed):
    log = replayed[1]
    assert [row["label"] for row in log[:8]] == [CLEAR] * 8
    assert [row["label"] for row in log[17:]] == [OVERCAST] * 7
    assert not log[7]["photo"] and log[8]["photo"] and not log[17]["photo"]


# ---- carrying a decision out ---------------------------------------------------------
@pytest.mark.parametrize("mode, move, level, residual, real", [
    ("auto", -20, 100, 30, -30),          # less sun than forecast: auto covers the bigger shortfall
    ("auto", 30, 100, -10, 10),           # it stores only the surplus that is really there
    ("auto", -60, 50, 60, -10),           # never below the minimum
    ("part 1.0", -20, 100, 8, -8),        # never discharge more than the real shortfall
    ("part 1.0", -20, 100, -12, 12),      # no shortfall at all: store the surplus
    ("part 1.0", -20, 100, 40, -20),
    ("charge 1.0", 20, 190, 10, 10),      # never past a full battery
    ("fill", 40, 180, 10, 20),
    ("hold", 0, 100, 30, 0),
])
def test_carry_out_by_hand(mode, move, level, residual, real):
    got = agent.carry_out(mode, move, level, residual)
    assert got == real and got in battery_moves(level, residual).values()


# ---- the four strategies ---------------------------------------------------------------
def test_battery_stays_within_its_limits(changing, replayed):
    gloomy = make_day(lambda h: 0.05, lambda h: CLEAR)               # the camera is always wrong
    for _, log in (replayed, agent.sunpilot(gloomy, read), agent.midnight_plan(changing),
                   agent.midnight_plan(gloomy), agent.perfect_forecast(changing)):
        check_levels([c.BATTERY_START] + [row["level"] for row in log])


def test_every_appliance_runs_its_hours(replayed):
    runs = [name for row in replayed[1] for name in row["runs"]]
    assert sorted(runs) == ["heater"] * c.HEATER_HOURS + ["pump", "washer"]


@pytest.mark.parametrize("k, label", [
    (lambda h: 0.95 if h < 11 else 0.2, lambda h: CLEAR if h < 11 else OVERCAST),
    (lambda h: 1.05, lambda h: OVERCAST)])
def test_perfect_forecast_never_costs_more(k, label):
    day = make_day(k, label)
    perfect = agent.perfect_forecast(day)[0]["cost"]
    assert perfect <= agent.sunpilot(day, read)[0]["cost"] + 1e-9
    assert perfect <= agent.midnight_plan(day)[0]["cost"] + 1e-9


def test_replanning_beats_the_midnight_plan_when_clouds_arrive(changing, replayed):
    assert replayed[0]["cost"] < agent.midnight_plan(changing)[0]["cost"]


def test_midnight_plan_decides_from_the_clear_forecast_only(changing):
    plan = agent.astar(agent.forecast(CLEAR)).plan
    for day in (changing, changing._replace(photos=[None] * 24)):
        log = agent.midnight_plan(day)[1]
        assert [row["plan"] for row in log] == [(mode, move) for _, mode, move in plan]


def test_energy_balances_every_hour_with_the_real_solar(changing, replayed):
    """bought + unserved = demand - solar + battery move + wasted."""
    for log in (replayed[1], agent.midnight_plan(changing)[1], agent.perfect_forecast(changing)[1]):
        before = c.BATTERY_START
        for h, row in enumerate(log):
            assert row["pv"] == changing.solar[h]
            bought = row["edl"] + row["gen"] + row["unserved"]
            assert bought == row["demand"] - row["pv"] + row["level"] - before + row["wasted"]
            before = row["level"]


def test_missing_energy_is_paid_and_extra_energy_is_not_credited():
    missing = agent.pay_missing({"cost": 1.0}, c.BATTERY_START - 20)
    assert missing["cost"] == pytest.approx(1 + 1.0 * c.P_GEN)
    assert agent.pay_missing({"cost": 1.0}, c.BATTERY_START + 20)["cost"] == 1.0
