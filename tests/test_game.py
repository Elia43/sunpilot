"""Section D: minimax, alpha-beta and the node counts."""
import math

import pytest

from game_helpers import every_state
from src import config as c
from src.game import bargaining as game
from src.game.results import DEPTHS, node_table
from src.game.search import Counter, alphabeta, best_move, minimax

MAX_DEPTH = 2 * c.GAME_ROUNDS          # both players speak once per round
ALL_DEPTHS = range(1, MAX_DEPTH + 1)


def test_evaluation_is_used_only_where_the_search_stops_early():
    for state in every_state(limit=3):
        if game.is_terminal(state):
            assert minimax(state, 0, Counter())[0] == game.utility(state)
        else:
            assert minimax(state, 0, Counter())[0] == game.evaluate(state)


# ---- minimax against an independent yardstick ----------------------------------
def test_full_depth_minimax_matches_plain_recursion():
    def value(state):
        if game.is_terminal(state):
            return game.utility(state)
        options = [value(game.result(state, m)) for m in game.moves(state)]
        return max(options) if game.player(state) == "MAX" else min(options)

    late = game.State(turn=MAX_DEPTH - 4, seller=35, buyer=20, accepted=False)
    assert minimax(late, MAX_DEPTH, Counter())[0] == pytest.approx(value(late))


def test_the_seller_can_guarantee_something():
    """At full depth minimax gives the seller a positive amount against the toughest buyer."""
    value, _ = alphabeta(game.START, MAX_DEPTH, -math.inf, math.inf, Counter())
    assert value > 0


# ---- alpha-beta ------------------------------------------------------------------
@pytest.mark.parametrize("depth", ALL_DEPTHS)
def test_alphabeta_returns_the_same_value_and_move_as_minimax(depth):
    plain = minimax(game.START, depth, Counter())
    pruned = alphabeta(game.START, depth, -math.inf, math.inf, Counter())
    assert pruned == plain


@pytest.mark.parametrize("depth", range(1, 5))
def test_alphabeta_agrees_from_other_positions_too(depth):
    """Both as seller and as buyer, with a standing offer."""
    for state in every_state(limit=2):
        if not game.is_terminal(state):
            plain = minimax(state, depth, Counter())
            assert alphabeta(state, depth, -math.inf, math.inf, Counter()) == plain


def test_best_move_is_a_legal_move():
    assert best_move(game.START, 4) in game.moves(game.START)


# ---- results table -----------------------------------------------------------------
def test_node_table_shows_fewer_nodes_with_pruning_at_every_depth():
    table = node_table()
    assert list(table["depth"]) == list(DEPTHS) and len(table) >= 4
    assert (table["alphabeta_nodes"] < table["minimax_nodes"]).all()
    assert (table["minimax_value"] == table["alphabeta_value"]).all()
    assert (table["minimax_move"] == table["alphabeta_move"]).all()


def test_node_counts_at_full_depth():
    """Each position counts once; a weaker pruning rule or a double count changes these."""
    last = node_table().iloc[-1]
    assert (last["minimax_nodes"], last["alphabeta_nodes"]) == (1259, 312)


def test_best_move_is_the_full_depth_minimax_move():
    """In every position near the start, for the seller and the buyer."""
    for state in every_state(limit=3):
        if not game.is_terminal(state):
            assert best_move(state) == minimax(state, MAX_DEPTH, Counter())[1]
