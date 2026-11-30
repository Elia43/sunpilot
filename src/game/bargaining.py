"""Section D: the bargaining game over spare noon solar.

MAX (the seller, SunPilot) and MIN (the buyer, the neighbour) take turns. A player
accepts the other side's standing offer or makes a new one, and must concede: the
seller comes down, the buyer goes up. With no price left in between, a player may refuse
and end the talks. Every turn the sun sinks and there is less energy
to sell. After the last turn it is sunset: no deal, and the seller earns nothing.

It is not strictly zero-sum: a missed deal hurts both. Minimax here means the amount the
seller can guarantee against the toughest buyer, one who only wants the seller to earn less.
Future-ready: Law 318/2023 allows direct sale to an adjacent property only, and no trading
system runs yet.
"""
from collections import namedtuple

from src import config as c

LAST_TURN = 2 * c.GAME_ROUNDS          # sunset: each round is one seller and one buyer turn

# seller, buyer: the latest offer of each side in cents per kWh (None before the first)
State = namedtuple("State", "turn seller buyer accepted")
START = State(turn=0, seller=None, buyer=None, accepted=False)


def player(state):
    """Whose turn it is: the seller on even turns, the buyer on odd ones."""
    # KEY: the seller (MAX) speaks on even turns, the buyer (MIN) on odd turns
    return "MAX" if state.turn % 2 == 0 else "MIN"


def moves(state):
    """Legal moves: "accept", an offer (cents) that concedes, or "refuse" if no offer is left."""
    low, high = state.buyer or 0, state.seller or float("inf")
    # KEY: each side must concede, so a new offer lies strictly between the two standing offers
    offers = [price for price in c.GAME_PRICES if low < price < high]
    if player(state) == "MAX":
        offers.reverse()               # the seller considers its highest price first
    # KEY: you can accept only if the other side has made an offer
    can_accept = state.buyer if player(state) == "MAX" else state.seller
    if not can_accept:
        return offers
    # KEY: nobody is forced into a deal: with no offer left, a player may refuse and end the talks
    return ["accept"] + (offers or ["refuse"])


def result(state, move):
    """The state after a move. Accepting ends the game at the current turn."""
    if move == "accept":
        return state._replace(accepted=True)
    if move == "refuse":
        return state._replace(turn=LAST_TURN)
    if player(state) == "MAX":
        return State(state.turn + 1, move, state.buyer, False)
    return State(state.turn + 1, state.seller, move, False)


def is_terminal(state):
    """The game ends with a deal or at sunset."""
    # KEY: a deal or sunset ends the game
    return state.accepted or state.turn >= LAST_TURN


def spare_kwh(state):
    """Energy left to sell: spare(turn) = spare at noon x (1 - turn / last turn)."""
    # KEY: waiting costs energy, because the sun goes down while they argue
    return c.GAME_SPARE_KWH * (1 - state.turn / LAST_TURN)


def deal_price(state):
    """Price of an accepted deal in cents: the offer of the side that did not accept."""
    return state.seller if player(state) == "MIN" else state.buyer


def utility(state):
    """What the seller earns, in dollars: price x energy left, or 0 without a deal."""
    if not state.accepted:
        return 0.0
    # KEY: MAX wants this number high, MIN wants it low
    return deal_price(state) / 100 * spare_kwh(state)


def buyer_saving(state):
    """What the buyer saves compared with the generator: (P_GEN - price) x energy left."""
    if not state.accepted:
        return 0.0
    return (c.P_GEN - deal_price(state) / 100) * spare_kwh(state)


def evaluate(state):
    """Estimate for a position where the search stops early.

    It guesses a deal halfway between the two standing offers, at today's energy left:
    e(s) = (seller offer + buyer offer) / 2 x spare(turn)
    """
    seller = state.seller or max(c.GAME_PRICES)
    buyer = state.buyer or min(c.GAME_PRICES)
    # KEY: guess a deal at the midpoint of the two standing offers
    return (seller + buyer) / 2 / 100 * spare_kwh(state)
