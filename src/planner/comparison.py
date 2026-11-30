"""Section C results: the four searches and the inverter rule on three days.

Writes results/planner_comparison.csv. Run: python -m src.planner.comparison
"""
import time
from pathlib import Path

import pandas as pd

from src.planner.energy import pv_forecast
from src.planner.rule import inverter_rule, replay
from src.planner.search import astar, bfs, dfs, ucs

OUT = Path(__file__).resolve().parents[2] / "results" / "planner_comparison.csv"

DAYS = {
    "clear": ["clear"] * 24,
    "clouds after 11:00": ["clear"] * 11 + ["overcast"] * 13,
    "overcast": ["overcast"] * 24,
}
SEARCHES = {"BFS": bfs, "DFS": dfs, "UCS": ucs, "A*": astar}


def row(day, method, cost, expanded, seconds, tot):
    """One line of the table; the inverter rule has no states to expand."""
    return dict(day=day, method=method, cost_usd=round(cost, 4), states_expanded=expanded,
                run_time_s=round(seconds, 5), edl_kwh=round(tot["edl"], 2),
                gen_kwh=round(tot["gen"], 2), wasted_kwh=round(tot["wasted"], 2),
                unserved_kwh=round(tot["unserved"], 2))


def compare():
    """Run every method on every day. Returns a table of 3 days x 5 methods = 15 rows."""
    rows = []
    for day, sky in DAYS.items():
        pv = pv_forecast(sky)
        for name, search in SEARCHES.items():
            result = search(pv)
            tot, _ = replay(result.plan, pv)
            rows.append(row(day, name, result.cost, result.expanded, result.seconds, tot))
        t0 = time.perf_counter()
        tot, _ = inverter_rule(pv)
        rows.append(row(day, "inverter rule", tot["cost"], None, time.perf_counter() - t0, tot))
    table = pd.DataFrame(rows)
    table["states_expanded"] = table["states_expanded"].astype("Int64")   # whole numbers, blank for the rule
    return table


def main():
    """Write and print the comparison table."""
    table = compare()
    table.to_csv(OUT, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
