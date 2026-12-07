"""Section C results: the four searches and the inverter rule on three days.

Writes results/planner_comparison.csv. Run: python -m src.planner.comparison
"""
import time  # time: to time the inverter rule
from pathlib import Path  # Path: for the file path of the csv file

import pandas as pd  # pandas: builds and saves the table

from src.planner.energy import pv_forecast  # the solar forecast made from a list of sky labels
from src.planner.rule import inverter_rule, replay  # the inverter rule, and the replay of a plan
from src.planner.search import astar, bfs, dfs, ucs  # the four searches

OUT = Path(__file__).resolve().parents[2] / "results" / "planner_comparison.csv"  # the csv file that is written

DAYS = {  # three days, each given as 24 sky labels, one for each hour
    "clear": ["clear"] * 24,  # clear all day
    "clouds after 11:00": ["clear"] * 11 + ["overcast"] * 13,  # clear for 11 hours, then overcast for 13 hours
    "overcast": ["overcast"] * 24,  # overcast all day
}
SEARCHES = {"BFS": bfs, "DFS": dfs, "UCS": ucs, "A*": astar}  # the four searches, by name


def row(day, method, cost, expanded, seconds, tot):  # one table row for one method on one day
    """One line of the table; the inverter rule has no states to expand."""
    return dict(day=day, method=method, cost_usd=round(cost, 4), states_expanded=expanded,  # day, method, cost and the number of states expanded,
                run_time_s=round(seconds, 5), edl_kwh=round(tot["edl"], 2),  # run time and the energy bought from EDL,
                gen_kwh=round(tot["gen"], 2), wasted_kwh=round(tot["wasted"], 2),  # the energy from the generator and the wasted solar,
                unserved_kwh=round(tot["unserved"], 2))  # and the energy left unserved


def compare():  # run every method on every day
    """Run every method on every day. Returns a table of 3 days x 5 methods = 15 rows."""
    rows = []  # an empty list of rows
    for day, sky in DAYS.items():  # for each of the three days
        pv = pv_forecast(sky)  # the solar forecast of this day
        for name, search in SEARCHES.items():  # for each search method
            result = search(pv)  # run the search
            tot, _ = replay(result.plan, pv)  # replay its plan to get the energy totals
            rows.append(row(day, name, result.cost, result.expanded, result.seconds, tot))  # add the row of this method
        t0 = time.perf_counter()  # start the clock for the inverter rule
        tot, _ = inverter_rule(pv)  # the inverter rule on the same solar
        rows.append(row(day, "inverter rule", tot["cost"], None, time.perf_counter() - t0, tot))  # add its row, with no states expanded
    table = pd.DataFrame(rows)  # make the table from the rows
    table["states_expanded"] = table["states_expanded"].astype("Int64")   # whole numbers, blank for the rule
    return table  # return the table


def main():  # write and print the comparison table
    """Write and print the comparison table."""
    table = compare()  # build the table
    table.to_csv(OUT, index=False)  # write the table to results/planner_comparison.csv
    print(table.to_string(index=False))  # print the table


if __name__ == "__main__":  # run main only when the file is started directly
    main()  # call main
