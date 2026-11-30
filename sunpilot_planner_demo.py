"""
SunPilot planner prototype - a teaching demo that runs with plain Python 3.

One day in a Lebanese home with rooftop solar, a battery, a few hours of EDL
and a generator subscription. Each hour the planner decides what the battery
does and when to run three flexible loads (water pump, washing machine,
electric water heater), so the day's bill is as low as possible. The
sky-camera CNN enters through pv_forecast(): it labels the sky (clear /
partly cloudy / overcast) and that label scales the solar forecast.

Search problem (brief, section C)
  state   = (hour, battery level, pump done?, washing done?, heater hours done)
  actions = which flexible loads to run this hour x one battery mode:
            auto   - battery absorbs the solar surplus or covers the shortfall
            hold   - battery idle
            charge - add 0.5 to 3 kWh (from surplus first, then bought power)
            fill   - top the battery up to full
            part   - cover only part of the shortfall (0.5 kWh steps)
  cost    = EDL kWh x EDL price + generator kWh x generator price
            + battery wear + a large penalty for unserved energy
  goal    = hour 24, every flexible load done, battery back to its start level

A* heuristic
  h(s) = (cheapest price still available today) x max(0, energy the home must
         still buy even if no solar is wasted and timing is perfect)
  It never overestimates, and it is consistent: for any step,
  h(s) <= step cost + h(s'). So A* returns the same optimal cost as UCS
  while expanding fewer states. The script checks this.

Energy is counted in whole units of 0.05 kWh, so the arithmetic is exact.
Simplifications to state in the report: hourly steps, no battery round-trip
losses, a known EDL schedule (re-plan when it changes). Every price and
profile below is an assumption for one November day. Replace them with real
data: PVGIS for Beirut solar, a real load log, the ministry's monthly
generator tariff and your EDL schedule.
"""
import heapq
import itertools
import time
from collections import deque

HOURS = 24
E = 0.05                       # one energy unit, in kWh


def units(kwh):
    return round(kwh / E)


# ---- prices, USD per kWh --------------------------------------------------
P_GEN = 0.54       # private generator: ministry tariff, Aug 2026 (LBP 48,241)
P_EDL = 0.27       # EDL tariff above the first 100 kWh a month
WEAR = 0.05        # battery wear per kWh discharged (LFP estimate)
P_UNSERVED = 2.00  # penalty per kWh of demand left unserved

# ---- supply limits, per hour ----------------------------------------------
GEN_CAP = units(2.2)   # a 10 A generator subscription
EDL_CAP = units(3.5)
EDL_HOURS = {2, 3, 17, 18}          # four hours of state power today
EDL_ON = [h in EDL_HOURS for h in range(HOURS)]

# ---- battery: 10 kWh, never below 2 kWh, starts at 5 kWh, 3 kW max --------
CAP, MIN, START, RATE = units(10), units(2), units(5), units(3)
STEP = units(0.5)                   # size of the charge / part moves

# ---- demand, kWh per hour (about 16 kWh base + 5 kWh flexible) -----------
BASE_KWH = [0.35] * 6 + [0.6, 1.0, 0.8] + [0.5] * 8 + [0.9, 1.3, 1.5, 1.4, 1.1, 0.7, 0.5]
BASE = [units(x) for x in BASE_KWH]
PUMP, WASH, HEATER = units(1.0), units(1.0), units(1.5)   # heater runs 2 hours
PUMP_WIN, WASH_WIN, HEATER_WIN = range(6, 18), range(8, 21), range(0, 19)
HEATER_HOURS = 2
FLEX = PUMP + WASH + HEATER_HOURS * HEATER

# ---- solar: clear-day output of a 5 kWp roof in November, kWh per hour ----
CLEAR_PV = [0.0] * 6 + [0.1, 0.6, 1.4, 2.1, 2.5, 2.7, 2.7, 2.5, 1.9, 1.1, 0.3] + [0.0] * 7
SKY_FACTOR = {"clear": 1.0, "partly cloudy": 0.6, "overcast": 0.25}

RUNS = list(itertools.product((0, 1), repeat=3))    # (pump, washer, heater) this hour
assert len(BASE) == len(CLEAR_PV) == HOURS


def pv_forecast(sky):
    """sky: 24 labels from the sky-camera CNN -> expected solar, in units per hour."""
    return [units(CLEAR_PV[h] * SKY_FACTOR[sky[h]]) for h in range(HOURS)]


def battery_moves(soc, residual):
    """Battery options for one hour; residual = demand - solar (negative = surplus)."""
    room, avail = min(RATE, CAP - soc), min(RATE, soc - MIN)
    moves = {"hold": 0}
    if residual > 0:
        cover = min(residual, avail)
        if cover > 0:
            moves["auto"] = -cover
        for k in range(STEP, cover, STEP):          # partial cover
            moves[f"part {k * E:.1f}"] = -k
    elif residual < 0:
        absorb = min(-residual, room)
        if absorb > 0:
            moves["auto"] = absorb
    for k in range(STEP, room + 1, STEP):           # deliberate charging
        if k not in moves.values():
            moves[f"charge {k * E:.1f}"] = k
    if room > 0 and room not in moves.values():     # top up to full
        moves["fill"] = room
    return moves


def flows(h, residual, move):
    """Units bought from EDL and the generator, unserved, wasted, and the cost in $."""
    need = residual + move
    wasted = max(-need, 0)
    need = max(need, 0)
    edl = min(need, EDL_CAP) if EDL_ON[h] else 0
    gen = min(need - edl, GEN_CAP)
    unserved = need - edl - gen
    discharge = max(-move, 0)
    cost = E * (edl * P_EDL + gen * P_GEN + unserved * P_UNSERVED + discharge * WEAR)
    return cost, edl, gen, unserved, wasted


def hours_left(win, h):
    """Hours of a load's window still open after hour h."""
    return max(0, win.stop - max(h + 1, win.start))


def successors(state, pv):
    h, soc, pump, wash, heat = state
    for run in RUNS:
        p, w, q = run
        if (p and (pump or h not in PUMP_WIN)) or (w and (wash or h not in WASH_WIN)):
            continue
        if q and (heat >= HEATER_HOURS or h not in HEATER_WIN):
            continue
        n_pump, n_wash, n_heat = pump or bool(p), wash or bool(w), heat + q
        # prune plans that can no longer finish a load inside its window
        if (not n_pump and hours_left(PUMP_WIN, h) < 1) or (not n_wash and hours_left(WASH_WIN, h) < 1):
            continue
        if HEATER_HOURS - n_heat > hours_left(HEATER_WIN, h):
            continue
        residual = BASE[h] + p * PUMP + w * WASH + q * HEATER - pv[h]
        for mode, move in battery_moves(soc, residual).items():
            n_soc = soc + move
            if n_soc + RATE * (HOURS - h - 1) < START:   # can't get back by midnight
                continue
            cost = flows(h, residual, move)[0]
            yield (h + 1, n_soc, n_pump, n_wash, n_heat), cost, (run, mode, move)


def is_goal(state):
    h, soc, pump, wash, heat = state
    return h == HOURS and pump and wash and heat == HEATER_HOURS and soc >= START


def make_heuristic(pv):
    rem_base = [sum(BASE[h:]) for h in range(HOURS + 1)]
    rem_pv = [sum(pv[h:]) for h in range(HOURS + 1)]
    cheapest = [min([P_GEN] + [P_EDL for k in range(h, HOURS) if EDL_ON[k]])
                for h in range(HOURS + 1)]

    def h_fn(state):
        h, soc, pump, wash, heat = state
        if h == HOURS:
            return 0.0
        flex_left = (not pump) * PUMP + (not wash) * WASH + (HEATER_HOURS - heat) * HEATER
        must_buy = rem_base[h] + flex_left - rem_pv[h] - (soc - START)
        return cheapest[h] * max(0, must_buy) * E

    return h_fn


def search(kind, pv):
    """BFS, DFS, UCS or A*. Returns (plan, cost, states expanded, seconds)."""
    start = (0, START, False, False, 0)
    parent = {start: None}
    expanded = 0
    t0 = time.perf_counter()

    def rebuild(goal):
        plan, s = [], goal
        while parent[s] is not None:
            s, act = parent[s]
            plan.append(act)
        return plan[::-1]

    if kind in ("BFS", "DFS"):
        frontier = deque([(start, 0.0)])
        while frontier:
            state, g = frontier.popleft() if kind == "BFS" else frontier.pop()
            expanded += 1
            if is_goal(state):
                return rebuild(state), g, expanded, time.perf_counter() - t0
            for nxt, cost, act in successors(state, pv):
                if nxt not in parent:
                    parent[nxt] = (state, act)
                    frontier.append((nxt, g + cost))
        return None, float("inf"), expanded, time.perf_counter() - t0

    h_fn = make_heuristic(pv) if kind == "A*" else (lambda s: 0.0)
    tie = itertools.count()
    frontier = [(h_fn(start), 0.0, next(tie), start)]
    best_g = {start: 0.0}
    closed = set()
    while frontier:
        _, g, _, state = heapq.heappop(frontier)
        if state in closed:
            continue
        closed.add(state)
        expanded += 1
        if is_goal(state):
            return rebuild(state), g, expanded, time.perf_counter() - t0
        for nxt, cost, act in successors(state, pv):
            ng = g + cost
            if nxt not in closed and ng < best_g.get(nxt, float("inf")) - 1e-12:
                best_g[nxt] = ng
                parent[nxt] = (state, act)
                heapq.heappush(frontier, (ng + h_fn(nxt), ng, next(tie), nxt))
    return None, float("inf"), expanded, time.perf_counter() - t0


def replay(plan, pv):
    """Totals (kWh and $) and an hourly log for a plan found by search."""
    soc, log = START, []
    tot = dict(cost=0.0, edl=0.0, gen=0.0, unserved=0.0, wasted=0.0)
    for h, (run, mode, move) in enumerate(plan):
        residual = BASE[h] + run[0] * PUMP + run[1] * WASH + run[2] * HEATER - pv[h]
        cost, edl, gen, uns, wst = flows(h, residual, move)
        soc += move
        tot["cost"] += cost
        for k, v in zip(("edl", "gen", "unserved", "wasted"), (edl, gen, uns, wst)):
            tot[k] += v * E
        log.append((h, pv[h] * E, mode, move * E, soc * E, edl * E, gen * E, run))
    return tot, log


def default_rule(pv):
    """A typical inverter set-up with no planning.

    Habits: heater 6-8 am, pump at 7 am, washing machine at 7 pm.
    Solar first; surplus charges the battery. With EDL on, EDL serves the load
    and also charges the battery. Otherwise the battery covers the load down to
    2 kWh, then the generator, then load goes unserved.
    """
    soc = START
    tot = dict(cost=0.0, edl=0.0, gen=0.0, unserved=0.0, wasted=0.0)
    for h in range(HOURS):
        run = (h == 7, h == 19, h in (6, 7))
        net = BASE[h] + run[0] * PUMP + run[1] * WASH + run[2] * HEATER - pv[h]
        edl = gen = discharge = charge = 0
        if net < 0:
            charge = min(-net, RATE, CAP - soc)
            tot["wasted"] += (-net - charge) * E
            net = 0
        if EDL_ON[h]:
            edl = min(net, EDL_CAP)
            net -= edl
            grid_charge = max(0, min(RATE - charge, CAP - soc - charge, EDL_CAP - edl))
            edl += grid_charge
            charge += grid_charge
        if net > 0:
            discharge = min(net, RATE, soc + charge - MIN)
            net -= discharge
            gen = min(net, GEN_CAP)
            tot["unserved"] += (net - gen) * E
        soc += charge - discharge
        tot["edl"] += edl * E
        tot["gen"] += gen * E
        tot["cost"] += E * (edl * P_EDL + gen * P_GEN + discharge * WEAR)
    tot["cost"] += tot["unserved"] * P_UNSERVED
    # finish at the same battery level as SunPilot: a shortfall is bought from
    # the generator tonight; any extra is credited at the cheapest price
    gap = (START - soc) * E
    tot["cost"] += gap * P_GEN if gap > 0 else gap * P_EDL
    tot["end_soc"] = soc * E
    return tot


def fmt_run(run):
    return ", ".join(n for n, r in zip(("pump", "washer", "heater"), run) if r)


def main():
    scenarios = {
        "Clear day": ["clear"] * HOURS,
        "Clouds after 11:00 (CNN says overcast)": ["clear"] * 11 + ["overcast"] * 6 + ["clear"] * 7,
    }
    for name, sky in scenarios.items():
        pv = pv_forecast(sky)
        print(f"\n=== {name}: solar forecast {sum(pv) * E:.1f} kWh, "
              f"demand {(sum(BASE) + FLEX) * E:.1f} kWh ===")
        rows, astar_log = [], None
        for kind in ("BFS", "DFS", "UCS", "A*"):
            plan, cost, expanded, secs = search(kind, pv)
            tot, log = replay(plan, pv)
            assert abs(tot["cost"] - cost) < 1e-9
            rows.append((kind, cost, expanded, secs, tot))
            if kind == "A*":
                astar_log = log
        base = default_rule(pv)
        print(f"{'Method':<14}{'Cost $':>8}{'States expanded':>17}{'Time s':>8}"
              f"{'Gen kWh':>9}{'EDL kWh':>9}{'Wasted kWh':>11}")
        for kind, cost, expanded, secs, tot in rows:
            print(f"{kind:<14}{cost:>8.2f}{expanded:>17,}{secs:>8.2f}"
                  f"{tot['gen']:>9.2f}{tot['edl']:>9.2f}{tot['wasted']:>11.2f}")
        print(f"{'Default rule':<14}{base['cost']:>8.2f}{'-':>17}{'-':>8}"
              f"{base['gen']:>9.2f}{base['edl']:>9.2f}{base['wasted']:>11.2f}"
              f"   (ends at {base['end_soc']:.2f} kWh)")
        ucs, astar = rows[2], rows[3]
        assert abs(ucs[1] - astar[1]) < 1e-9, "A* must match UCS"
        change = (1 - astar[1] / base["cost"]) * 100
        print(f"A* = UCS cost (optimal); A* expanded {astar[2]:,} states vs {ucs[2]:,} for UCS.")
        print(f"SunPilot ${astar[1]:.2f} vs default rule ${base['cost']:.2f}: "
              f"{abs(change):.0f}% {'cheaper' if change >= 0 else 'dearer'} on this one assumed day.")
        print("\nA* plan, hour by hour (battery: + charge, - discharge; level after the hour)")
        print(f"{'Hour':<6}{'Solar':>6}  {'Mode':<11}{'Battery':>8}{'Level':>7}{'EDL':>6}{'Gen':>6}  Runs")
        for h, pvh, mode, d, lvl, edl, gen, run in astar_log:
            print(f"{h:02d}:00{pvh:>6.2f}  {mode:<11}{d:>+8.2f}{lvl:>7.2f}{edl:>6.2f}{gen:>6.2f}  {fmt_run(run)}")


if __name__ == "__main__":
    main()
