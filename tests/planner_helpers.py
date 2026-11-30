"""Shared by the planner tests: the days, the searches and sampled states."""
import random

from src import config as c
from src.planner.energy import START_STATE, is_goal, successors
from src.planner.search import astar, bfs, dfs, ucs

DAY_NAMES = ["clear", "clouds after 11:00", "overcast"]
SEARCHES = {"BFS": bfs, "DFS": dfs, "UCS": ucs, "A*": astar}


def sample_states(pv, walks=12, seed=0):
    """Reachable states, collected by random walks from midnight with a fixed seed."""
    rng, found = random.Random(seed), {START_STATE}
    for _ in range(walks):
        state = START_STATE
        while not is_goal(state):
            options = list(successors(state, pv))
            if not options:
                break
            state = rng.choice(options)[0]
            found.add(state)
    return sorted(found)


def check_levels(levels):
    assert all(c.BATTERY_MIN <= level <= c.BATTERY_CAP for level in levels)
    assert all(abs(b - a) <= c.BATTERY_RATE for a, b in zip(levels, levels[1:]))
