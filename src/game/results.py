"""Section D results: nodes visited by minimax and by alpha-beta at every depth.

Writes results/alphabeta_nodes.csv. Run: python -m src.game.results
"""
import math
from pathlib import Path

import pandas as pd

from src.game.bargaining import LAST_TURN, START
from src.game.search import Counter, alphabeta, minimax

OUT = Path(__file__).resolve().parents[2] / "results" / "alphabeta_nodes.csv"
# Depth 1 is left out: every reply to the root must be looked at once, so nothing can be pruned.
DEPTHS = range(2, LAST_TURN + 1)


def node_table():
    """One row per depth: value, move and nodes for both searches."""
    rows = []
    for depth in DEPTHS:
        plain, pruned = Counter(), Counter()
        value, move = minimax(START, depth, plain)
        ab_value, ab_move = alphabeta(START, depth, -math.inf, math.inf, pruned)
        rows.append(dict(depth=depth, minimax_nodes=plain.nodes, alphabeta_nodes=pruned.nodes,
                         saved_pct=round(100 * (1 - pruned.nodes / plain.nodes), 1),
                         minimax_value=value, alphabeta_value=ab_value,
                         minimax_move=move, alphabeta_move=ab_move))
    return pd.DataFrame(rows)


def main():
    """Write and print the node table."""
    table = node_table()
    table.to_csv(OUT, index=False, float_format="%.4f")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
