"""Section C: replay a plan hour by hour, and the inverter rule it is compared with."""
from src import config as c
from src.planner.energy import demand, flows, step_cost

LOAD_NAMES = ("pump", "washer", "heater")
FLOW_NAMES = ("edl", "gen", "unserved", "wasted")


def log_row(hour, run, pv, flow, mode, level):
    """One hour of a plan as a dictionary; energies and level in units."""
    cost, edl, gen, unserved, wasted = flow
    return dict(hour=hour, pv=pv[hour], demand=demand(hour, run), mode=mode, level=level,
                edl=edl, gen=gen, unserved=unserved, wasted=wasted, cost=cost,
                runs=[name for name, on in zip(LOAD_NAMES, run) if on])


def totals(log):
    """Sum an hourly log: cost in dollars, energies in kWh."""
    out = {name: sum(row[name] for row in log) * c.KWH_PER_UNIT for name in FLOW_NAMES}
    out["cost"] = sum(row["cost"] for row in log)
    return out


def replay(plan, pv):
    """Carry out a full-day plan found by a search. Returns (totals, hourly log)."""
    level, log = c.BATTERY_START, []
    for hour, (run, mode, move) in enumerate(plan):
        flow = flows(hour, demand(hour, run) - pv[hour], move)
        level += move
        log.append(log_row(hour, run, pv, flow, mode, level))
    return totals(log), log


def inverter_rule(pv):
    """A typical inverter with no planning. Returns (totals, hourly log).

    Habits: heater 6 to 8 am, pump 7 am, washer 7 pm. Solar first, surplus charges the
    battery. With EDL on, EDL serves the load and charges the battery. Otherwise the
    battery covers the load, then the generator, then load goes unserved.
    """
    level, log = c.BATTERY_START, []
    for hour in range(c.HOURS):
        # KEY: fixed habits: the appliances run at the same hours whatever the sky
        run = (hour == 7, hour == 19, hour in (6, 7))
        residual = demand(hour, run) - pv[hour]
        shortfall, surplus = max(residual, 0), max(-residual, 0)
        # KEY: surplus solar charges the battery; what does not fit is wasted
        charge = min(surplus, c.BATTERY_RATE, c.BATTERY_CAP - level)
        wasted, edl = surplus - charge, 0
        if c.EDL_ON[hour]:
            edl = min(shortfall, c.EDL_CAP)
            shortfall -= edl
            # KEY: the rule charges from EDL whenever it is on, even before a sunny day
            grid = min(c.BATTERY_RATE - charge, c.BATTERY_CAP - level - charge,
                       c.EDL_CAP - edl)
            edl, charge = edl + grid, charge + grid
        # KEY: then the battery, then the generator; the rest goes unserved
        discharge = min(shortfall, c.BATTERY_RATE, level - c.BATTERY_MIN)
        gen = min(shortfall - discharge, c.GEN_CAP)
        unserved = shortfall - discharge - gen
        level += charge - discharge
        flow = (step_cost(edl, gen, unserved, discharge), edl, gen, unserved, wasted)
        log.append(log_row(hour, run, pv, flow, "rule", level))
    return settle(totals(log), level), log


def settle(tot, level):
    """Make the rule comparable with a plan that ends at the start level.

    A missing kWh is bought from the generator; an extra kWh is credited at EDL's price.
    """
    # KEY: a lower final battery level must be paid for, or the rule would look too cheap
    gap = (c.BATTERY_START - level) * c.KWH_PER_UNIT
    tot["cost"] += gap * (c.P_GEN if gap > 0 else c.P_EDL)
    tot["end_level"] = level * c.KWH_PER_UNIT
    return tot
