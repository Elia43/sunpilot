"""SunPilot's hourly loop, and the strategies it is compared with.

Every hour: read this hour's photo -> forecast the rest of the day with that sky -> plan with A*
from the current hour and battery level -> carry out only this hour's decision in the real solar.
See it: python demo.py
"""
from src import config as c
from src.data.labels import CLASSES
from src.planner import pvgis
from src.planner.energy import START_STATE, battery_moves, demand, flows, pv_forecast
from src.planner.rule import log_row, replay, totals
from src.planner.search import astar

CLEAR = CLASSES.index("clear")


def forecast(label):
    """solar[h] = Beirut clear-day profile[h] x SKY_FACTOR[label], the same sky all day. 24 units."""
    # KEY: the camera sees only now, so assume this sky lasts for the rest of the day
    return pv_forecast([CLASSES[label]] * c.HOURS)


def real_solar(k):
    """solar[h] = Beirut clear-day profile[h] x k[h], the hour's real clear-sky index. 24 units."""
    return [c.units(p * x) for p, x in zip(pvgis.clear_profile(), k)]


def carry_out(mode, move, level, residual):
    """The battery move that really happens when the solar is not the forecast one.

    residual = demand - real solar. auto follows the real residual, a discharge never exceeds the
    real shortfall, a charge stops when the battery is full. Returns a legal move in units.
    """
    real = battery_moves(level, residual)
    # KEY: the plan decides the battery MODE; the inverter adapts the size to the real sun
    auto = real.get("auto", 0)
    if mode == "auto":
        return auto
    if mode == "fill":
        return max(real.values())
    if move < 0:
        return max(move, auto)
    return min(move, max(real.values()))


def act(state, action, solar):
    """One real hour: carry out the planned action. Returns (next state, log row)."""
    hour, level, pump, wash, heat = state
    run, mode, move = action
    residual = demand(hour, run) - solar[hour]
    move = carry_out(mode, move, level, residual)
    row = log_row(hour, run, solar, flows(hour, residual, move), mode, level + move)
    row["plan"] = action[1:]
    return (hour + 1, level + move, pump or bool(run[0]), wash or bool(run[1]), heat + run[2]), row


def pay_missing(tot, level):
    """A battery that ends below its start level pays the gap at the generator's price.

    An extra kWh earns nothing, because the A* goal does not reward it either.
    """
    tot["cost"] += max(0, c.BATTERY_START - level) * c.KWH_PER_UNIT * c.P_GEN
    return tot


def sunpilot(day, read_sky, show=lambda row: None):
    """The agent. read_sky(photo) -> label; show(row) is called after each hour. Returns (totals, log)."""
    state, label, log = START_STATE, CLEAR, []           # before the day's first label: assume clear
    for hour in range(c.HOURS):
        photo = day.photos[hour]
        # KEY: look at this hour's photo only; in the dark or at low sun, keep the last label
        if photo is not None:
            label = read_sky(photo)
        # KEY: re-plan the rest of the day from the hour and battery level we are really at
        plan = astar(forecast(label), state).plan
        # KEY: carry out the first decision only; next hour it plans again
        state, row = act(state, plan[0], day.solar)
        row.update(label=label, photo=photo is not None)
        show(row)
        log.append(row)
    return pay_missing(totals(log), state[1]), log


def midnight_plan(day):
    """No camera: one A* plan made at midnight for a clear day, never changed. Returns (totals, log)."""
    state, log = START_STATE, []
    for action in astar(forecast(CLEAR), state).plan:
        state, row = act(state, action, day.solar)
        log.append(row)
    return pay_missing(totals(log), state[1]), log


def perfect_forecast(day):
    """One A* plan that knows the day's real solar. Returns (totals, log)."""
    # KEY: nobody has this forecast; it shows what knowing the future would be worth
    return replay(astar(day.solar).plan, day.solar)
