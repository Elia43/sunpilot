"""Section D: the bargaining game over spare daytime solar.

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
from collections import namedtuple  # namedtuple: a small class with named fields

from src import config as c  # c holds the prices, tariffs and system sizes

LAST_TURN = 2 * c.GAME_ROUNDS          # sunset: each round is one seller and one buyer turn

# seller, buyer: the latest offer of each side in cents per kWh (None before the first)
State = namedtuple("State", "turn seller buyer accepted")  # State: turn, the two standing offers, and whether a deal was accepted
START = State(turn=0, seller=None, buyer=None, accepted=False)  # START: turn 0, no offers yet, no deal


def player(state):  # whose turn it is
    """Whose turn it is: the seller on even turns, the buyer on odd ones."""
    # KEY: the seller (MAX) speaks on even turns, the buyer (MIN) on odd turns
    return "MAX" if state.turn % 2 == 0 else "MIN"


def moves(state):  # the legal moves in this state
    """Legal moves: "accept", an offer (cents) that concedes, or "refuse" if no offer is left."""
    low, high = state.buyer or 0, state.seller or float("inf")  # low = buyer's offer or 0, high = seller's offer or infinity
    # KEY: each side must concede, so a new offer lies strictly between the two standing offers
    offers = [price for price in c.GAME_PRICES if low < price < high]
    if player(state) == "MAX":  # if it is the seller's turn...
        offers.reverse()               # the seller considers its highest price first
    # KEY: you can accept only if the other side has made an offer
    can_accept = state.buyer if player(state) == "MAX" else state.seller
    if not can_accept:  # if the other side has made no offer, accept is not possible...
        return offers  # ...so return only the new offers
    # KEY: nobody is forced into a deal: with no offer left, a player may refuse and end the talks
    return ["accept"] + (offers or ["refuse"])


def result(state, move):  # the state after a move
    """The state after a move. Accepting ends the game at the current turn."""
    if move == "accept":  # accept: the game ends with a deal...
        return state._replace(accepted=True)  # ...so mark the state as accepted
    if move == "refuse":  # refuse: the talks end...
        return state._replace(turn=LAST_TURN)  # ...by jumping to the last turn
    if player(state) == "MAX":  # otherwise the move is a new offer: the seller's turn...
        return State(state.turn + 1, move, state.buyer, False)  # ...the next turn with the new seller offer
    return State(state.turn + 1, state.seller, move, False)  # the buyer's turn: the next turn with the new buyer offer


def is_terminal(state):  # is the game over?
    """The game ends with a deal or at sunset."""
    # KEY: a deal or sunset ends the game
    return state.accepted or state.turn >= LAST_TURN


def spare_kwh(state):  # the energy that is left to sell
    """Energy left to sell: spare(turn) = spare at the start x (1 - turn / last turn)."""
    # KEY: waiting costs energy, because the sun goes down while they argue
    return c.GAME_SPARE_KWH * (1 - state.turn / LAST_TURN)


def deal_price(state):  # the price of the deal, in cents
    """Price of an accepted deal in cents: the offer of the side that did not accept."""
    return state.seller if player(state) == "MIN" else state.buyer  # the offer of the side that did not accept


def utility(state):  # what the seller earns
    """What the seller earns, in dollars: price x energy left, or 0 without a deal."""
    if not state.accepted:  # if there is no deal...
        return 0.0  # ...the seller earns nothing
    # KEY: MAX wants this number high, MIN wants it low
    return deal_price(state) / 100 * spare_kwh(state)


def buyer_saving(state):  # what the buyer saves
    """What the buyer saves compared with the generator: (P_GEN - price) x energy left."""
    if not state.accepted:  # if there is no deal...
        return 0.0  # ...the buyer saves nothing
    return (c.P_GEN - deal_price(state) / 100) * spare_kwh(state)  # generator price minus deal price, times the kWh left to buy


def evaluate(state):  # an estimate for a position where the search stops early
    """Estimate for a position where the search stops early.

    It guesses a deal halfway between the two standing offers, at today's energy left:
    e(s) = (seller offer + buyer offer) / 2 x spare(turn)
    """
    seller = state.seller or max(c.GAME_PRICES)  # the seller's offer, or the highest price if there is none yet
    buyer = state.buyer or min(c.GAME_PRICES)  # the buyer's offer, or the lowest price if there is none yet
    # KEY: guess a deal at the midpoint of the two standing offers
    return (seller + buyer) / 2 / 100 * spare_kwh(state)
