"""Section C: the home energy model, written as a search problem.

state   = (hour, battery level, pump done?, washer done?, heater hours done)
action  = (which flexible loads run this hour, battery mode, battery move)
cost    = EDL kWh x EDL price + generator kWh x generator price
          + battery wear + a large penalty for unserved energy
goal    = hour 24, every load done, battery back to at least its start level

All energies and levels are whole units of 0.05 kWh (see src/config.py).
Simplifications: hourly steps, no battery losses, a known EDL schedule.
"""
import itertools

from src import config as c
from src.planner import pvgis

START_STATE = (0, c.BATTERY_START, False, False, 0)
RUNS = list(itertools.product((0, 1), repeat=3))    # every (pump, washer, heater) choice


def pv_forecast(sky):
    """solar[h] = clear-day profile[h] x factor of the sky label at hour h.

    sky: 24 labels. Returns 24 whole-unit values.
    """
    profile = pvgis.clear_profile()
    # KEY: the CNN's sky label scales the clear-day solar of that hour
    return [c.units(profile[h] * c.SKY_FACTOR[sky[h]]) for h in range(c.HOURS)]


def battery_moves(level, residual):
    """Battery options for one hour: {mode name: change in level}.

    residual = demand - solar (negative means spare solar).
    auto: cover the shortfall or absorb the surplus; part: cover some of it;
    charge / fill: charge on purpose (surplus first, then bought power); hold: idle.
    """
    # KEY: a move can never take the battery above full, below its minimum or past 3 kW
    room = min(c.BATTERY_RATE, c.BATTERY_CAP - level)
    available = min(c.BATTERY_RATE, level - c.BATTERY_MIN)
    # cover the shortfall or absorb the surplus, as far as the battery allows
    auto = max(-available, min(-residual, room))
    moves = {"hold": 0}
    if auto:
        moves["auto"] = auto
    for k in range(c.BATTERY_STEP, -auto, c.BATTERY_STEP):
        moves[f"part {k * c.KWH_PER_UNIT:.1f}"] = -k
    for k in range(c.BATTERY_STEP, room + 1, c.BATTERY_STEP):
        if k not in moves.values():
            moves[f"charge {k * c.KWH_PER_UNIT:.1f}"] = k
    if room > 0 and room not in moves.values():
        moves["fill"] = room
    return moves


def demand(hour, run):
    """Base load plus the flexible loads that run this hour, in units."""
    pump, washer, heater = run
    return c.BASE[hour] + pump * c.PUMP + washer * c.WASH + heater * c.HEATER


def flows(hour, residual, move):
    """Where this hour's energy comes from. Returns (cost in $, edl, gen, unserved, wasted).

    need = residual + battery move; buy from EDL first, then the generator.
    """
    need = residual + move
    wasted = max(-need, 0)
    need = max(need, 0)
    # KEY: EDL is cheaper, so use it first; the generator covers what is left
    edl = min(need, c.EDL_CAP) if c.EDL_ON[hour] else 0
    gen = min(need - edl, c.GEN_CAP)
    unserved = need - edl - gen
    return step_cost(edl, gen, unserved, max(-move, 0)), edl, gen, unserved, wasted


def step_cost(edl, gen, unserved, discharge):
    """cost = 0.05 x (edl x P_EDL + gen x P_GEN + unserved x penalty + discharge x wear)."""
    # KEY: the path cost of one hour, in dollars
    return c.KWH_PER_UNIT * (edl * c.P_EDL + gen * c.P_GEN
                             + unserved * c.P_UNSERVED + discharge * c.WEAR)


def hours_left(window, hour):
    """Hours of a load's window still open after this hour."""
    return max(0, window.stop - max(hour + 1, window.start))


def allowed(state, run):
    """May these loads run now, and can the ones still undone finish in time later?"""
    hour, _, pump_done, wash_done, heat_done = state
    pump, washer, heater = run
    if pump and (pump_done or hour not in c.PUMP_WIN):
        return False
    if washer and (wash_done or hour not in c.WASH_WIN):
        return False
    if heater and (heat_done >= c.HEATER_HOURS or hour not in c.HEATER_WIN):
        return False
    # KEY: drop choices that leave a load with no time to finish inside its window
    return ((pump_done or pump or hours_left(c.PUMP_WIN, hour) >= 1)
            and (wash_done or washer or hours_left(c.WASH_WIN, hour) >= 1)
            and c.HEATER_HOURS - heat_done - heater <= hours_left(c.HEATER_WIN, hour))


def successors(state, pv):
    """Transition model: yield (next state, step cost, action) for every action."""
    hour, level, pump_done, wash_done, heat_done = state
    if hour == c.HOURS:
        return
    for run in RUNS:
        if not allowed(state, run):
            continue
        residual = demand(hour, run) - pv[hour]
        for mode, move in battery_moves(level, residual).items():
            new_level = level + move
            # KEY: drop levels from which the battery can't get back to its start by midnight
            if new_level + c.BATTERY_RATE * (c.HOURS - hour - 1) < c.BATTERY_START:
                continue
            # KEY: one hour passes, the level changes, and loads that ran are marked done
            nxt = (hour + 1, new_level, pump_done or bool(run[0]),
                   wash_done or bool(run[1]), heat_done + run[2])
            yield nxt, flows(hour, residual, move)[0], (run, mode, move)


def is_goal(state):
    """Goal test: end of day, every load done, battery at least at its start level."""
    hour, level, pump_done, wash_done, heat_done = state
    # KEY: the battery must be back at its start level, so it can't be emptied for free
    return (hour == c.HOURS and pump_done and wash_done
            and heat_done == c.HEATER_HOURS and level >= c.BATTERY_START)
