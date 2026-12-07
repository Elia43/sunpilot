"""Section D results: nodes visited by minimax and by alpha-beta at every depth.

Writes results/alphabeta_nodes.csv. Run: python -m src.game.results
"""
import math  # math.inf: the open alpha-beta window
from pathlib import Path  # Path: for the file path of the csv file

import pandas as pd  # pandas: builds and saves the table

from src.game.bargaining import LAST_TURN, START  # the opening position and the number of turns
from src.game.search import Counter, alphabeta, minimax  # the two searches and the node counter

OUT = Path(__file__).resolve().parents[2] / "results" / "alphabeta_nodes.csv"  # the csv file that is written
# Depth 1 is left out: every reply to the root must be looked at once, so nothing can be pruned.
DEPTHS = range(2, LAST_TURN + 1)  # depths from 2 to the last turn


def node_table():  # build the table of node counts
    """One row per depth: value, move and nodes for both searches."""
    rows = []  # list of rows
    for depth in DEPTHS:  # one row for each depth
        plain, pruned = Counter(), Counter()  # a fresh node counter for each search
        value, move = minimax(START, depth, plain)  # plain minimax down to this depth
        ab_value, ab_move = alphabeta(START, depth, -math.inf, math.inf, pruned)  # alpha-beta down to this depth, with a wide open window
        rows.append(dict(depth=depth, minimax_nodes=plain.nodes, alphabeta_nodes=pruned.nodes,  # one row: depth and the nodes of both searches,
                         saved_pct=round(100 * (1 - pruned.nodes / plain.nodes), 1),  # the share of nodes saved by pruning, in percent,
                         minimax_value=value, alphabeta_value=ab_value,  # the values the two searches give,
                         minimax_move=move, alphabeta_move=ab_move))  # and the moves the two searches choose
    return pd.DataFrame(rows)  # return the rows as a table


def main():  # write and print the node table
    """Write and print the node table."""
    table = node_table()  # build the node table
    table.to_csv(OUT, index=False, float_format="%.4f")  # write the table to results/alphabeta_nodes.csv
    print(table.to_string(index=False))  # print the table


if __name__ == "__main__":  # run main only when the file is started directly
    main()  # call main
