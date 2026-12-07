"""Section C: the home energy model, written as a search problem.

state   = (hour, battery level, pump done?, washer done?, heater hours done)
action  = (which flexible loads run this hour, battery mode, battery move)
cost    = EDL kWh x EDL price + generator kWh x generator price
          + battery wear + a large penalty for unserved energy
goal    = hour 24, every load done, battery back to at least its start level

All energies and levels are whole units of 0.05 kWh (see src/config.py).
Simplifications: hourly steps, no battery losses, a known EDL schedule.
"""
import itertools  # itertools.product gives every combination of choices

from src import config as c  # c holds the prices, tariffs and system sizes
from src.planner import pvgis  # pvgis: the clear-day solar profile

START_STATE = (0, c.BATTERY_START, False, False, 0)  # start: hour 0, start battery level, no load done, 0 heater hours
RUNS = list(itertools.product((0, 1), repeat=3))    # every (pump, washer, heater) choice


def pv_forecast(sky):  # the solar forecast from 24 sky labels
    """solar[h] = clear-day profile[h] x factor of the sky label at hour h.

    sky: 24 labels. Returns 24 whole-unit values.
    """
    profile = pvgis.clear_profile()  # the clear-day solar profile of Beirut, 24 values
    # KEY: the CNN's sky label scales the clear-day solar of that hour
    return [c.units(profile[h] * c.SKY_FACTOR[sky[h]]) for h in range(c.HOURS)]


def battery_moves(level, residual):  # the battery moves that are possible this hour
    """Battery options for one hour: {mode name: change in level}.

    residual = demand - solar (negative means spare solar).
    auto: cover the shortfall or absorb the surplus; part: cover some of it;
    charge / fill: charge on purpose (surplus first, then bought power); hold: idle.
    """
    # KEY: a move can never take the battery above full, below its minimum or past 3 kW
    room = min(c.BATTERY_RATE, c.BATTERY_CAP - level)
    available = min(c.BATTERY_RATE, level - c.BATTERY_MIN)  # the most the battery can give out this hour
    # cover the shortfall or absorb the surplus, as far as the battery allows
    auto = max(-available, min(-residual, room))  # auto move: cover the shortfall or absorb the surplus, within the limits
    moves = {"hold": 0}  # hold: the level does not change
    if auto:  # if the auto move is not zero...
        moves["auto"] = auto  # ...add it to the moves
    for k in range(c.BATTERY_STEP, -auto, c.BATTERY_STEP):  # part moves: discharge less than auto needs, in steps
        moves[f"part {k * c.KWH_PER_UNIT:.1f}"] = -k  # a part move discharges k units
    for k in range(c.BATTERY_STEP, room + 1, c.BATTERY_STEP):  # charge moves: in steps, up to the room in the battery
        if k not in moves.values():  # skip a charge that is already another move
            moves[f"charge {k * c.KWH_PER_UNIT:.1f}"] = k  # a charge move adds k units
    if room > 0 and room not in moves.values():  # fill: charge up to the room...
        moves["fill"] = room  # ...unless that is already a move
    return moves  # return the moves as a dictionary


def demand(hour, run):  # the demand of one hour, in units
    """Base load plus the flexible loads that run this hour, in units."""
    pump, washer, heater = run  # which of pump, washer and heater run this hour
    return c.BASE[hour] + pump * c.PUMP + washer * c.WASH + heater * c.HEATER  # base load plus the loads that run


def flows(hour, residual, move):  # where the energy of one hour comes from
    """Where this hour's energy comes from. Returns (cost in $, edl, gen, unserved, wasted).

    need = residual + battery move; buy from EDL first, then the generator.
    """
    need = residual + move  # need = demand minus solar, plus the battery move
    wasted = max(-need, 0)  # wasted: spare solar that nobody takes
    need = max(need, 0)  # need cannot go below 0
    # KEY: EDL is cheaper, so use it first; the generator covers what is left
    edl = min(need, c.EDL_CAP) if c.EDL_ON[hour] else 0
    gen = min(need - edl, c.GEN_CAP)  # the generator covers the rest, up to its limit
    unserved = need - edl - gen  # unserved: what neither EDL nor the generator can give
    return step_cost(edl, gen, unserved, max(-move, 0)), edl, gen, unserved, wasted  # return cost, EDL, generator, unserved and wasted energy


def step_cost(edl, gen, unserved, discharge):  # the cost of one hour in dollars
    """cost = 0.05 x (edl x P_EDL + gen x P_GEN + unserved x penalty + discharge x wear)."""
    # KEY: the path cost of one hour, in dollars
    return c.KWH_PER_UNIT * (edl * c.P_EDL + gen * c.P_GEN
                             + unserved * c.P_UNSERVED + discharge * c.WEAR)


def hours_left(window, hour):  # the hours of a load's window that are still open
    """Hours of a load's window still open after this hour."""
    return max(0, window.stop - max(hour + 1, window.start))  # the window's end minus the next possible hour, never below 0


def allowed(state, run):  # may these loads run in this state?
    """May these loads run now, and can the ones still undone finish in time later?"""
    hour, _, pump_done, wash_done, heat_done = state  # unpack the state; the battery level is not needed
    pump, washer, heater = run  # which loads run now
    if pump and (pump_done or hour not in c.PUMP_WIN):  # the pump cannot run if it is done or outside its window
        return False  # not allowed
    if washer and (wash_done or hour not in c.WASH_WIN):  # the washer cannot run if it is done or outside its window
        return False  # not allowed
    if heater and (heat_done >= c.HEATER_HOURS or hour not in c.HEATER_WIN):  # the heater cannot run if its hours are done or outside its window
        return False  # not allowed
    # KEY: drop choices that leave a load with no time to finish inside its window
    return ((pump_done or pump or hours_left(c.PUMP_WIN, hour) >= 1)
            and (wash_done or washer or hours_left(c.WASH_WIN, hour) >= 1)
            and c.HEATER_HOURS - heat_done - heater <= hours_left(c.HEATER_WIN, hour))


def successors(state, pv):  # transition model: the next states of a state
    """Transition model: yield (next state, step cost, action) for every action."""
    hour, level, pump_done, wash_done, heat_done = state  # unpack the state
    if hour == c.HOURS:  # at hour 24 the day is over...
        return  # ...so there is no next state
    for run in RUNS:  # for each choice of loads (pump, washer, heater)
        if not allowed(state, run):  # if this choice is not allowed...
            continue  # ...skip it
        residual = demand(hour, run) - pv[hour]  # demand of this hour minus the forecast solar
        for mode, move in battery_moves(level, residual).items():  # for each battery mode and its move
            new_level = level + move  # the battery level after the move
            # KEY: drop levels from which the battery can't get back to its start by midnight
            if new_level + c.BATTERY_RATE * (c.HOURS - hour - 1) < c.BATTERY_START:
                continue  # skip this move
            # KEY: one hour passes, the level changes, and loads that ran are marked done
            nxt = (hour + 1, new_level, pump_done or bool(run[0]),
                   wash_done or bool(run[1]), heat_done + run[2])
            yield nxt, flows(hour, residual, move)[0], (run, mode, move)  # give the next state, the cost of the hour and the action


def is_goal(state):  # is this state a goal?
    """Goal test: end of day, every load done, battery at least at its start level."""
    hour, level, pump_done, wash_done, heat_done = state  # unpack the state
    # KEY: the battery must be back at its start level, so it can't be emptied for free
    return (hour == c.HOURS and pump_done and wash_done
            and heat_done == c.HEATER_HOURS and level >= c.BATTERY_START)
