"""Section C: replay a plan hour by hour, and the inverter rule it is compared with."""
from src import config as c  # c holds the prices, tariffs and system sizes
from src.planner.energy import demand, flows, step_cost  # the demand, the energy flows and the cost of an hour

LOAD_NAMES = ("pump", "washer", "heater")  # the names of the three flexible loads
FLOW_NAMES = ("edl", "gen", "unserved", "wasted")  # the four energy flows that are summed


def log_row(hour, run, pv, flow, mode, level):  # one hour of a plan, as a dictionary
    """One hour of a plan as a dictionary; energies and level in units."""
    cost, edl, gen, unserved, wasted = flow  # unpack the flow tuple
    return dict(hour=hour, pv=pv[hour], demand=demand(hour, run), mode=mode, level=level,  # return a dict: hour, solar, demand, mode, level,
                edl=edl, gen=gen, unserved=unserved, wasted=wasted, cost=cost,  # the energy flows and the cost,
                runs=[name for name, on in zip(LOAD_NAMES, run) if on])  # and the names of the loads that run


def totals(log):  # add up a whole day's log
    """Sum an hourly log: cost in dollars, energies in kWh."""
    out = {name: sum(row[name] for row in log) * c.KWH_PER_UNIT for name in FLOW_NAMES}  # the sum of each energy flow over the day, in kWh
    out["cost"] = sum(row["cost"] for row in log)  # the sum of the hourly costs, in dollars
    return out  # return the totals


def replay(plan, pv):  # carry out a full-day plan
    """Carry out a full-day plan found by a search. Returns (totals, hourly log)."""
    level, log = c.BATTERY_START, []  # start at the battery start level, with an empty log
    for hour, (run, mode, move) in enumerate(plan):  # for each hour: its loads, battery mode and battery move
        flow = flows(hour, demand(hour, run) - pv[hour], move)  # the energy flows of this hour with the given solar
        level += move  # the new battery level
        log.append(log_row(hour, run, pv, flow, mode, level))  # add the row of this hour to the log
    return totals(log), log  # return the totals and the log


def inverter_rule(pv):  # the inverter rule: no planning, only fixed habits
    """A typical inverter with no planning. Returns (totals, hourly log).

    Habits: heater 6 to 8 am, pump 7 am, washer 7 pm. Solar first, surplus charges the
    battery. With EDL on, EDL serves the load and charges the battery. Otherwise the
    battery covers the load, then the generator, then load goes unserved.
    """
    level, log = c.BATTERY_START, []  # start at the battery start level, with an empty log
    for hour in range(c.HOURS):  # for each hour of the day
        # KEY: fixed habits: the appliances run at the same hours whatever the sky
        run = (hour == 7, hour == 19, hour in (6, 7))
        residual = demand(hour, run) - pv[hour]  # demand minus solar of this hour
        shortfall, surplus = max(residual, 0), max(-residual, 0)  # shortfall: energy missing; surplus: spare solar
        # KEY: surplus solar charges the battery; what does not fit is wasted
        charge = min(surplus, c.BATTERY_RATE, c.BATTERY_CAP - level)
        wasted, edl = surplus - charge, 0  # the surplus that does not fit is wasted; no EDL yet
        if c.EDL_ON[hour]:  # if EDL is on this hour...
            edl = min(shortfall, c.EDL_CAP)  # EDL serves the load, up to its limit
            shortfall -= edl  # what is left of the shortfall
            # KEY: the rule charges from EDL whenever it is on, even before a sunny day
            grid = min(c.BATTERY_RATE - charge, c.BATTERY_CAP - level - charge,
                       c.EDL_CAP - edl)
            edl, charge = edl + grid, charge + grid  # EDL energy and charge both include the charging from the grid
        # KEY: then the battery, then the generator; the rest goes unserved
        discharge = min(shortfall, c.BATTERY_RATE, level - c.BATTERY_MIN)
        gen = min(shortfall - discharge, c.GEN_CAP)  # the generator covers the rest, up to its limit
        unserved = shortfall - discharge - gen  # unserved: what is still missing
        level += charge - discharge  # the new battery level
        flow = (step_cost(edl, gen, unserved, discharge), edl, gen, unserved, wasted)  # the flow tuple: cost, EDL, generator, unserved, wasted
        log.append(log_row(hour, run, pv, flow, "rule", level))  # add the row of this hour to the log
    return settle(totals(log), level), log  # return the settled totals and the log


def settle(tot, level):  # make the totals comparable: the battery must end at its start level
    """Make the rule comparable with a plan that ends at the start level.

    A missing kWh is bought from the generator; an extra kWh is credited at EDL's price.
    """
    # KEY: a lower final battery level must be paid for, or the rule would look too cheap
    gap = (c.BATTERY_START - level) * c.KWH_PER_UNIT
    tot["cost"] += gap * (c.P_GEN if gap > 0 else c.P_EDL)  # pay a missing gap at the generator price, credit extra at the EDL price
    tot["end_level"] = level * c.KWH_PER_UNIT  # save the end level in kWh
    return tot  # return the totals
