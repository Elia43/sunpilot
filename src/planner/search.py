"""Section C: BFS, DFS, UCS and A* over the home energy states.

Every search returns Result(plan, cost, expanded, seconds). A state counts as
expanded when it is taken from the frontier.
See them compared: python -m src.planner.comparison
"""
import heapq  # heapq: a heap, used as the priority queue
import itertools  # itertools.count gives increasing numbers to break ties
import time  # time: to measure how long each search takes
from collections import deque, namedtuple  # deque: a queue we can take from either end; namedtuple for Result

from src import config as c  # c holds the prices, tariffs and system sizes
from src.planner.energy import START_STATE, is_goal, successors  # the start state, the goal test and the transition model

Result = namedtuple("Result", "plan cost expanded seconds")  # what every search returns: plan, cost, states expanded, seconds


def rebuild(parent, state):  # rebuild the plan: list of actions from start to this state
    """Walk the parent links back from the goal to get the list of actions."""
    plan = []  # start with an empty list of actions
    while parent[state] is not None:  # go on until we reach the start state, which has no parent
        state, action = parent[state]  # step back to the parent state and the action that led here
        plan.append(action)  # collect the action, going from the goal back to the start
    return plan[::-1]  # reverse the list, so the plan runs from start to goal


def blind_search(pv, start, newest_first):  # BFS or DFS: the choice is newest_first, costs are not used
    """BFS and DFS: the same loop, except for which end of the frontier is taken."""
    t0 = time.perf_counter()  # start the clock
    parent, frontier, expanded = {start: None}, deque([(start, 0.0)]), 0  # parent links, frontier with the start (g = 0), and expanded = 0
    while frontier:  # go on while the frontier still holds states
        # KEY: DFS takes the newest state (a stack), BFS takes the oldest (a queue)
        state, g = frontier.pop() if newest_first else frontier.popleft()
        expanded += 1  # one more state taken from the frontier
        if is_goal(state):  # goal test, done when the state is taken out
            return Result(rebuild(parent, state), g, expanded, time.perf_counter() - t0)  # return the plan, its cost g, states expanded and seconds used
        for nxt, cost, action in successors(state, pv):  # try every action from this state: next state, step cost, action
            # KEY: a state already reached is skipped, even if this path to it is cheaper
            if nxt not in parent:
                parent[nxt] = (state, action)  # remember how we reached nxt: its parent state and the action
                frontier.append((nxt, g + cost))  # add nxt to the frontier with the cost of the path so far
    return Result(None, float("inf"), expanded, time.perf_counter() - t0)  # frontier is empty and no goal was found: no plan, infinite cost


def best_first(pv, start, h):  # UCS or A*: the choice is the heuristic h
    """UCS and A*: always expand the frontier state with the smallest f = g + h.

    g = cost paid so far, h = estimated cost still to pay (0 for UCS).
    """
    t0 = time.perf_counter()  # start the clock
    order = itertools.count()                     # breaks ties in first-in order
    frontier = [(h(start), next(order), 0.0, start)]  # priority queue (heap) of (f, tie-break, g, state), starting with f = h(start)
    parent, best_g, closed = {start: None}, {start: 0.0}, set()  # parent links, cheapest g found for each state, and the closed set
    while frontier:  # go on while the frontier still holds states
        # KEY: take the state with the smallest f = g + h from the priority queue
        _, _, g, state = heapq.heappop(frontier)
        if state in closed:                       # an older, dearer copy
            continue  # skip it and take the next state
        closed.add(state)  # mark the state as expanded (closed)
        # KEY: test the goal when a state is taken out, not when it is put in
        if is_goal(state):
            return Result(rebuild(parent, state), g, len(closed), time.perf_counter() - t0)  # return the plan, cost g, closed states count and seconds used
        for nxt, cost, action in successors(state, pv):  # try every action from this state: next state, step cost, action
            new_g = g + cost  # cost of the path to the next state through this one
            # KEY: keep a path only if it is the cheapest one found so far to this state
            if nxt not in closed and new_g < best_g.get(nxt, float("inf")):
                best_g[nxt], parent[nxt] = new_g, (state, action)  # remember the cheaper path: its g and its parent state and action
                heapq.heappush(frontier, (new_g + h(nxt), next(order), new_g, nxt))  # put nxt in the priority queue with f = new_g + h(nxt)
    return Result(None, float("inf"), len(closed), time.perf_counter() - t0)  # frontier is empty and no goal was found: no plan, infinite cost


def make_heuristic(pv):  # build the heuristic h for one day's solar forecast pv
    """h(s) = cheapest price left today x max(0, energy the home must still buy).

    must buy = demand left - solar left - (battery level - start level).
    Admissible: it assumes no solar is wasted and every kWh is bought at the best price.
    """
    base_left = [sum(c.BASE[h:]) for h in range(c.HOURS + 1)]  # base load from hour h to the end of the day, in units
    pv_left = [sum(pv[h:]) for h in range(c.HOURS + 1)]  # solar still to come from hour h to the end of the day
    cheapest = [min([c.P_GEN] + [c.P_EDL for k in range(h, c.HOURS) if c.EDL_ON[k]])  # cheapest price per kWh still available from hour h on
                for h in range(c.HOURS + 1)]  # one value for every hour h from 0 to 24

    def h(state):  # h(state): estimated cost still to pay from this state
        hour, level, pump_done, wash_done, heat_done = state  # unpack the state into its five parts
        flexible_left = ((not pump_done) * c.PUMP + (not wash_done) * c.WASH  # energy of the pump and washer, if they are not done yet
                         + (c.HEATER_HOURS - heat_done) * c.HEATER)  # plus the heater hours still to run, times the heater energy
        # KEY: energy that must still be bought, even with perfect timing and no waste
        must_buy = (base_left[hour] + flexible_left - pv_left[hour]
                    - (level - c.BATTERY_START))
        # KEY: price it at the cheapest tariff still available today, so h never overestimates
        return cheapest[hour] * max(0, must_buy) * c.KWH_PER_UNIT

    return h  # return the function h itself, not a number


def bfs(pv, start=START_STATE):  # BFS: take the oldest state first
    """Breadth-first search: oldest state first, ignores cost."""
    return blind_search(pv, start, newest_first=False)  # newest_first=False: take from the left end, a queue


def dfs(pv, start=START_STATE):  # DFS: take the newest state first
    """Depth-first search: newest state first, ignores cost."""
    return blind_search(pv, start, newest_first=True)  # newest_first=True: take from the right end, a stack


def ucs(pv, start=START_STATE):  # UCS: always expand the state with the smallest g
    """Uniform-cost search: f = g."""
    # KEY: UCS is A* with a heuristic of 0
    return best_first(pv, start, lambda state: 0.0)


def astar(pv, start=START_STATE):  # A*: always expand the state with the smallest g + h
    """A* search: f = g + h with the admissible heuristic above."""
    return best_first(pv, start, make_heuristic(pv))  # same loop as UCS, but with the admissible heuristic
