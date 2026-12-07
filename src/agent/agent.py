"""SunPilot's hourly loop, and the strategies it is compared with.

Every hour: read this hour's photo -> forecast the rest of the day with that sky -> plan with A*
from the current hour and battery level -> carry out only this hour's decision in the real solar.
See it: python demo.py
"""
from src import config as c  # c holds the prices, tariffs and system sizes
from src.data.labels import CLASSES  # CLASSES: the label names overcast, partly cloudy, clear
from src.planner import pvgis  # pvgis: the clear-day solar profile of Beirut
from src.planner.energy import START_STATE, battery_moves, demand, flows, pv_forecast  # the planner's start state, battery moves, demand, energy flows and solar forecast
from src.planner.rule import log_row, replay, totals  # helpers to log, replay and total a day
from src.planner.search import astar  # A*: the search that makes the plan

CLEAR = CLASSES.index("clear")  # index of the label clear in CLASSES


def forecast(label):  # forecast the rest of the day from one sky label
    """solar[h] = Beirut clear-day profile[h] x SKY_FACTOR[label], the same sky all day. 24 units."""
    # KEY: the camera sees only now, so assume this sky lasts for the rest of the day
    return pv_forecast([CLASSES[label]] * c.HOURS)


def real_solar(k):  # the day's real solar, from its real k for each hour
    """solar[h] = Beirut clear-day profile[h] x k[h], the hour's real clear-sky index. 24 units."""
    return [c.units(p * x) for p, x in zip(pvgis.clear_profile(), k)]  # profile x k for each hour, as whole units


def carry_out(mode, move, level, residual):  # the battery move that really happens in the real sun
    """The battery move that really happens when the solar is not the forecast one.

    residual = demand - real solar. auto follows the real residual, a discharge never exceeds the
    real shortfall, a charge stops when the battery is full. Returns a legal move in units.
    """
    real = battery_moves(level, residual)  # battery moves that are possible with the real residual
    # KEY: the plan decides the battery MODE; the inverter adapts the size to the real sun
    auto = real.get("auto", 0)
    if mode == "auto":  # mode auto: follow the real residual
        return auto  # return the auto move
    if mode == "fill":  # mode fill: charge as much as possible
        return max(real.values())  # the largest real move, which is the biggest charge
    if move < 0:  # a planned discharge (negative move)...
        return max(move, auto)  # ...is the smaller one: the planned one or the one auto needs
    return min(move, max(real.values()))  # a planned charge cannot be bigger than the largest possible charge


def act(state, action, solar):  # carry out one planned action in the real sun
    """One real hour: carry out the planned action. Returns (next state, log row)."""
    hour, level, pump, wash, heat = state  # unpack the state
    run, mode, move = action  # unpack the action: loads that run, battery mode, planned move
    residual = demand(hour, run) - solar[hour]  # demand minus real solar; negative means spare solar
    move = carry_out(mode, move, level, residual)  # the battery move that really happens
    row = log_row(hour, run, solar, flows(hour, residual, move), mode, level + move)  # log row: energy flows of this hour and the new battery level
    row["plan"] = action[1:]  # keep the planned mode and move in the log row
    return (hour + 1, level + move, pump or bool(run[0]), wash or bool(run[1]), heat + run[2]), row  # return the next state (hour + 1, new level, loads done), and the row


def pay_missing(tot, level):  # bill the energy that is missing at the end of the day
    """A battery that ends below its start level pays the gap at the generator's price.

    An extra kWh earns nothing, because the A* goal does not reward it either.
    """
    tot["cost"] += max(0, c.BATTERY_START - level) * c.KWH_PER_UNIT * c.P_GEN  # battery below its start level: pay the gap at the generator price
    return tot  # return the totals with the gap added


def sunpilot(day, read_sky, show=lambda row: None):  # the agent: one loop over the 24 hours of the day
    """The agent. read_sky(photo) -> label; show(row) is called after each hour. Returns (totals, log)."""
    state, label, log = START_STATE, CLEAR, []           # before the day's first label: assume clear
    for hour in range(c.HOURS):  # one decision for each hour of the day
        photo = day.photos[hour]  # this hour's photo, or None when there is none
        # KEY: look at this hour's photo only; in the dark or at low sun, keep the last label
        if photo is not None:
            label = read_sky(photo)  # read the sky label from the photo
        # KEY: re-plan the rest of the day from the hour and battery level we are really at
        plan = astar(forecast(label), state).plan
        # KEY: carry out the first decision only; next hour it plans again
        state, row = act(state, plan[0], day.solar)
        row.update(label=label, photo=photo is not None)  # add the label and whether this hour had a photo to the row
        show(row)  # call show with this hour's row, for example to print it
        log.append(row)  # add the row to the log
    return pay_missing(totals(log), state[1]), log  # return the totals, with the end-of-day gap paid, and the log


def midnight_plan(day):  # plan once at midnight for a clear day, with no camera
    """No camera: one A* plan made at midnight for a clear day, never changed. Returns (totals, log)."""
    state, log = START_STATE, []  # start state and an empty log
    for action in astar(forecast(CLEAR), state).plan:  # one A* plan for a clear day, action by action
        state, row = act(state, action, day.solar)  # carry out the action in the real sun
        log.append(row)  # add the row to the log
    return pay_missing(totals(log), state[1]), log  # return the totals, with the end-of-day gap paid, and the log


def perfect_forecast(day):  # plan with a perfect forecast: the real solar of the day
    """One A* plan that knows the day's real solar. Returns (totals, log)."""
    # KEY: nobody has this forecast; it shows what knowing the future would be worth
    return replay(astar(day.solar).plan, day.solar)
