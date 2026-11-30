"""Shared by the game tests."""
from src.game import bargaining as game


def every_state(state=None, limit=4):
    """Every position up to `limit` moves from the start."""
    state = state or game.START
    yield state
    if limit and not game.is_terminal(state):
        for move in game.moves(state):
            yield from every_state(game.result(state, move), limit - 1)
