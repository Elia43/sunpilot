"""Section D: minimax, and minimax with alpha-beta pruning, both counting nodes.

Both return (value, best move). Value = dollars for the seller.
Run this file to see the two on the opening position: python -m src.game.search
"""
import math  # math.inf is used as plus or minus infinity

from src.game.bargaining import START, LAST_TURN, evaluate, is_terminal, moves, player, result, utility  # the game: start, last turn, evaluation, terminal test, moves, result, utility


class Counter:  # a small class that counts the positions visited
    """Counts the positions a search visits."""
    nodes = 0  # number of positions visited so far


def leaf_value(state):  # value of a position where the search stops
    """utility(s) if the game is over, otherwise the evaluation function."""
    # KEY: a finished game has a real value; a search cut off early uses the estimate
    return utility(state) if is_terminal(state) else evaluate(state)


def minimax(state, depth, counter):  # plain minimax down to the given depth
    """value(s) = max over moves for MAX, min over moves for MIN, down to the given depth."""
    counter.nodes += 1  # count this position as one node
    if depth == 0 or is_terminal(state):  # stop at the depth limit or when the game is over
        return leaf_value(state), None  # return the value of this leaf and no move
    best, choice = (-math.inf if player(state) == "MAX" else math.inf), None  # best starts at -infinity for MAX (seller) and +infinity for MIN (buyer)
    for move in moves(state):  # try every legal move
        value, _ = minimax(result(state, move), depth - 1, counter)  # value of the position after this move, one level deeper
        # KEY: the seller keeps the highest value, the buyer the lowest
        better = value > best if player(state) == "MAX" else value < best
        if better:  # if this move is better than the best so far...
            best, choice = value, move  # ...remember its value and the move
    return best, choice  # return the best value and the move that gives it


def alphabeta(state, depth, alpha, beta, counter):  # same answer as minimax, but skips moves that cannot matter
    """Minimax that skips moves which cannot change the answer.

    alpha = best value MAX is already sure of, beta = best value MIN is already sure of.
    """
    counter.nodes += 1  # count this position as one node
    if depth == 0 or is_terminal(state):  # stop at the depth limit or when the game is over
        return leaf_value(state), None  # return the value of this leaf and no move
    best, choice = (-math.inf if player(state) == "MAX" else math.inf), None  # best starts at -infinity for MAX (seller) and +infinity for MIN (buyer)
    for move in moves(state):  # try every legal move
        # KEY: the window (alpha, beta) is passed down to the next position
        value, _ = alphabeta(result(state, move), depth - 1, alpha, beta, counter)
        better = value > best if player(state) == "MAX" else value < best  # better means higher for MAX and lower for MIN
        if better:  # if this move is better than the best so far...
            best, choice = value, move  # ...remember its value and the move
        # KEY: MAX raises alpha, MIN lowers beta
        if player(state) == "MAX":
            alpha = max(alpha, best)  # MAX raises alpha to its best value so far
        else:  # otherwise it is MIN's turn
            beta = min(beta, best)  # MIN lowers beta to its best value so far
        # KEY: prune: the other player would never let the game reach this position
        if alpha >= beta:
            break  # pruning: skip the remaining moves of this position
    return best, choice  # return the best value and the move that gives it


def best_move(state, depth=LAST_TURN):  # the move to play; the default depth is LAST_TURN
    """The move alpha-beta recommends. The default depth looks all the way to sunset."""
    # KEY: at the root the window starts wide open
    return alphabeta(state, depth, -math.inf, math.inf, Counter())[1]


def main():  # compare the two searches on the opening position
    """Compare the two searches on the opening position, down to sunset."""
    plain, pruned = Counter(), Counter()  # one node counter for each search
    value, move = minimax(START, LAST_TURN, plain)  # plain minimax from the opening position down to sunset
    print(f"minimax:    the seller can guarantee ${value:.2f}, opens at {move} cents, "  # print the value for the seller and the opening price in cents
          f"{plain.nodes:,} nodes")  # and the number of nodes minimax visited
    value, move = alphabeta(START, LAST_TURN, -math.inf, math.inf, pruned)  # alpha-beta on the same position, with a wide open window
    print(f"alpha-beta: the seller can guarantee ${value:.2f}, opens at {move} cents, "  # print the value for the seller and the opening price in cents
          f"{pruned.nodes:,} nodes")  # and the number of nodes alpha-beta visited


if __name__ == "__main__":  # run main only when the file is started directly
    main()  # call main
