"""Section D: minimax, and minimax with alpha-beta pruning, both counting nodes.

Both return (value, best move). Value = dollars for the seller.
Run this file to see the two on the opening position: python -m src.game.search
"""
import math

from src.game.bargaining import START, LAST_TURN, evaluate, is_terminal, moves, player, result, utility


class Counter:
    """Counts the positions a search visits."""
    nodes = 0


def leaf_value(state):
    """utility(s) if the game is over, otherwise the evaluation function."""
    # KEY: a finished game has a real value; a search cut off early uses the estimate
    return utility(state) if is_terminal(state) else evaluate(state)


def minimax(state, depth, counter):
    """value(s) = max over moves for MAX, min over moves for MIN, down to the given depth."""
    counter.nodes += 1
    if depth == 0 or is_terminal(state):
        return leaf_value(state), None
    best, choice = (-math.inf if player(state) == "MAX" else math.inf), None
    for move in moves(state):
        value, _ = minimax(result(state, move), depth - 1, counter)
        # KEY: the seller keeps the highest value, the buyer the lowest
        better = value > best if player(state) == "MAX" else value < best
        if better:
            best, choice = value, move
    return best, choice


def alphabeta(state, depth, alpha, beta, counter):
    """Minimax that skips moves which cannot change the answer.

    alpha = best value MAX is already sure of, beta = best value MIN is already sure of.
    """
    counter.nodes += 1
    if depth == 0 or is_terminal(state):
        return leaf_value(state), None
    best, choice = (-math.inf if player(state) == "MAX" else math.inf), None
    for move in moves(state):
        # KEY: the window (alpha, beta) is passed down to the next position
        value, _ = alphabeta(result(state, move), depth - 1, alpha, beta, counter)
        better = value > best if player(state) == "MAX" else value < best
        if better:
            best, choice = value, move
        # KEY: MAX raises alpha, MIN lowers beta
        if player(state) == "MAX":
            alpha = max(alpha, best)
        else:
            beta = min(beta, best)
        # KEY: prune: the other player would never let the game reach this position
        if alpha >= beta:
            break
    return best, choice


def best_move(state, depth=LAST_TURN):
    """The move alpha-beta recommends. The default depth looks all the way to sunset."""
    # KEY: at the root the window starts wide open
    return alphabeta(state, depth, -math.inf, math.inf, Counter())[1]


def main():
    """Compare the two searches on the opening position, down to sunset."""
    plain, pruned = Counter(), Counter()
    value, move = minimax(START, LAST_TURN, plain)
    print(f"minimax:    the seller can guarantee ${value:.2f}, opens at {move} cents, "
          f"{plain.nodes:,} nodes")
    value, move = alphabeta(START, LAST_TURN, -math.inf, math.inf, pruned)
    print(f"alpha-beta: the seller can guarantee ${value:.2f}, opens at {move} cents, "
          f"{pruned.nodes:,} nodes")


if __name__ == "__main__":
    main()
