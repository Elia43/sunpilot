"""Section C: BFS, DFS, UCS and A* over the home energy states.

Every search returns Result(plan, cost, expanded, seconds). A state counts as
expanded when it is taken from the frontier.
See them compared: python -m src.planner.comparison
"""
import heapq
import itertools
import time
from collections import deque, namedtuple

from src import config as c
from src.planner.energy import START_STATE, is_goal, successors

Result = namedtuple("Result", "plan cost expanded seconds")


def rebuild(parent, state):
    """Walk the parent links back from the goal to get the list of actions."""
    plan = []
    while parent[state] is not None:
        state, action = parent[state]
        plan.append(action)
    return plan[::-1]


def blind_search(pv, start, newest_first):
    """BFS and DFS: the same loop, except for which end of the frontier is taken."""
    t0 = time.perf_counter()
    parent, frontier, expanded = {start: None}, deque([(start, 0.0)]), 0
    while frontier:
        # KEY: DFS takes the newest state (a stack), BFS takes the oldest (a queue)
        state, g = frontier.pop() if newest_first else frontier.popleft()
        expanded += 1
        if is_goal(state):
            return Result(rebuild(parent, state), g, expanded, time.perf_counter() - t0)
        for nxt, cost, action in successors(state, pv):
            # KEY: a state already reached is skipped, even if this path to it is cheaper
            if nxt not in parent:
                parent[nxt] = (state, action)
                frontier.append((nxt, g + cost))
    return Result(None, float("inf"), expanded, time.perf_counter() - t0)


def best_first(pv, start, h):
    """UCS and A*: always expand the frontier state with the smallest f = g + h.

    g = cost paid so far, h = estimated cost still to pay (0 for UCS).
    """
    t0 = time.perf_counter()
    order = itertools.count()                     # breaks ties in first-in order
    frontier = [(h(start), next(order), 0.0, start)]
    parent, best_g, closed = {start: None}, {start: 0.0}, set()
    while frontier:
        # KEY: take the state with the smallest f = g + h from the priority queue
        _, _, g, state = heapq.heappop(frontier)
        if state in closed:                       # an older, dearer copy
            continue
        closed.add(state)
        # KEY: test the goal when a state is taken out, not when it is put in
        if is_goal(state):
            return Result(rebuild(parent, state), g, len(closed), time.perf_counter() - t0)
        for nxt, cost, action in successors(state, pv):
            new_g = g + cost
            # KEY: keep a path only if it is the cheapest one found so far to this state
            if nxt not in closed and new_g < best_g.get(nxt, float("inf")):
                best_g[nxt], parent[nxt] = new_g, (state, action)
                heapq.heappush(frontier, (new_g + h(nxt), next(order), new_g, nxt))
    return Result(None, float("inf"), len(closed), time.perf_counter() - t0)


def make_heuristic(pv):
    """h(s) = cheapest price left today x max(0, energy the home must still buy).

    must buy = demand left - solar left - (battery level - start level).
    Admissible: it assumes no solar is wasted and every kWh is bought at the best price.
    """
    base_left = [sum(c.BASE[h:]) for h in range(c.HOURS + 1)]
    pv_left = [sum(pv[h:]) for h in range(c.HOURS + 1)]
    cheapest = [min([c.P_GEN] + [c.P_EDL for k in range(h, c.HOURS) if c.EDL_ON[k]])
                for h in range(c.HOURS + 1)]

    def h(state):
        hour, level, pump_done, wash_done, heat_done = state
        flexible_left = ((not pump_done) * c.PUMP + (not wash_done) * c.WASH
                         + (c.HEATER_HOURS - heat_done) * c.HEATER)
        # KEY: energy that must still be bought, even with perfect timing and no waste
        must_buy = (base_left[hour] + flexible_left - pv_left[hour]
                    - (level - c.BATTERY_START))
        # KEY: price it at the cheapest tariff still available today, so h never overestimates
        return cheapest[hour] * max(0, must_buy) * c.KWH_PER_UNIT

    return h


def bfs(pv, start=START_STATE):
    """Breadth-first search: oldest state first, ignores cost."""
    return blind_search(pv, start, newest_first=False)


def dfs(pv, start=START_STATE):
    """Depth-first search: newest state first, ignores cost."""
    return blind_search(pv, start, newest_first=True)


def ucs(pv, start=START_STATE):
    """Uniform-cost search: f = g."""
    # KEY: UCS is A* with a heuristic of 0
    return best_first(pv, start, lambda state: 0.0)


def astar(pv, start=START_STATE):
    """A* search: f = g + h with the admissible heuristic above."""
    return best_first(pv, start, make_heuristic(pv))
