"""Section D: the rules of the bargaining game, and playing it."""
import math

import pytest

from game_helpers import every_state
from src import config as c
from src.game import bargaining as game

MAX_DEPTH = 2 * c.GAME_ROUNDS          # both players speak once per round


# ---- rules -------------------------------------------------------------------
def test_seller_speaks_first_and_turns_alternate():
    assert game.player(game.START) == "MAX"
    after = game.result(game.START, max(game.moves(game.START)))
    assert game.player(after) == "MIN"


def test_first_mover_has_nothing_to_accept():
    assert "accept" not in game.moves(game.START)
    assert all(price in c.GAME_PRICES for price in game.moves(game.START))


def test_the_listener_can_accept_the_standing_offer():
    after = game.result(game.START, 20)
    assert "accept" in game.moves(after)
    done = game.result(after, "accept")
    assert game.is_terminal(done)


def test_sunset_without_a_deal_gives_the_seller_nothing():
    state = game.START
    while not game.is_terminal(state):
        offers = [m for m in game.moves(state) if m != "accept"]
        state = game.result(state, offers[0])
    assert game.utility(state) == 0


def test_the_game_never_lasts_longer_than_its_rounds():
    for state in every_state(limit=3):
        assert state.turn <= MAX_DEPTH


def test_a_higher_price_is_better_for_the_seller():
    values = [game.utility(game.result(game.result(game.START, p), "accept"))
              for p in c.GAME_PRICES]
    assert values == sorted(values) and len(set(values)) == len(values)


def test_spare_solar_loses_value_each_round():
    """The same price later in the day sells less energy: waiting has a cost."""
    early = game.State(turn=1, seller=20, buyer=None, accepted=True)
    late = game.State(turn=MAX_DEPTH - 1, seller=20, buyer=15, accepted=True)
    assert game.utility(late) < game.utility(early)


def test_no_deal_hurts_both_sides_so_it_is_not_zero_sum():
    deal = game.State(turn=1, seller=20, buyer=None, accepted=True)
    assert game.utility(deal) > 0 and game.buyer_saving(deal) > 0


def test_evaluation_stays_between_the_worst_and_best_real_outcome():
    best = max(c.GAME_PRICES) / 100 * c.GAME_SPARE_KWH
    for state in every_state(limit=3):
        assert 0 <= game.evaluate(state) <= best + 1e-9


def test_each_side_must_concede_and_offers_never_cross():
    """The seller only comes down, the buyer only goes up, and the seller stays above the buyer."""
    for state in every_state(limit=4):
        if game.is_terminal(state):
            continue
        for price in game.moves(state):
            if price in ("accept", "refuse"):
                continue
            if game.player(state) == "MAX":
                assert price < (state.seller or math.inf) and price > (state.buyer or 0)
            else:
                assert price > (state.buyer or 0) and price < state.seller


def test_nobody_is_forced_to_accept():
    """With no offer left, refusing is legal, ends the talks and earns the seller nothing."""
    boxed_in = game.State(turn=3, seller=15, buyer=10, accepted=False)
    assert game.moves(boxed_in) == ["accept", "refuse"]
    end = game.result(boxed_in, "refuse")
    assert game.is_terminal(end) and game.utility(end) == 0
    assert "refuse" not in game.moves(game.State(turn=3, seller=20, buyer=10, accepted=False))


def test_the_price_of_a_deal_is_the_offer_that_was_accepted():
    """MIN accepts the seller's offer; MAX accepts the buyer's offer."""
    share = lambda turn: 1 - turn / MAX_DEPTH
    by_buyer = game.State(turn=1, seller=40, buyer=None, accepted=True)
    by_seller = game.State(turn=2, seller=40, buyer=20, accepted=True)
    assert game.utility(by_buyer) == pytest.approx(0.40 * c.GAME_SPARE_KWH * share(1))
    assert game.utility(by_seller) == pytest.approx(0.20 * c.GAME_SPARE_KWH * share(2))


# ---- playing it in the terminal ------------------------------------------------------
def test_a_person_can_play_the_buyer(capsys):
    """Scripted professor: a wrong entry, a counter-offer, then accept."""
    from src.game.play import play
    answers = iter(["hello", "999", str(min(c.GAME_PRICES)), "accept", "accept", "accept"])
    final = play(read=lambda prompt: next(answers))
    assert game.is_terminal(final)
    assert "not a legal move" in capsys.readouterr().out


def test_the_person_is_the_buyer_and_odd_input_is_refused():
    """SunPilot opens at 50; the person offers 10 after two bad entries; SunPilot accepts."""
    from src.game.play import play
    answers = iter(["²", "", "10"])
    assert play(read=lambda prompt: next(answers)) == game.State(2, 50, 10, True)


# ---- worked by hand ----------------------------------------------------------
def test_evaluation_by_hand():
    """Midpoint of 40 and 20 = 30 cents, with 4.7 x (1 - 2/8) = 3.525 kWh left."""
    assert game.evaluate(game.State(2, 40, 20, False)) == pytest.approx(0.30 * 3.525)


def test_buyer_saving_by_hand():
    """At 20 cents the buyer saves the generator price minus 20 cents on 4.7 x 7/8 = 4.1125 kWh."""
    saving = game.buyer_saving(game.State(1, 20, None, True))
    assert saving == pytest.approx((52840 / 89700 - 0.20) * 4.1125)


def test_the_spare_energy_is_what_the_a_star_clear_day_plan_wastes():
    from src.planner.comparison import DAYS
    from src.planner.energy import pv_forecast
    from src.planner.rule import replay
    from src.planner.search import astar
    pv = pv_forecast(DAYS["clear"])
    assert c.GAME_SPARE_KWH == pytest.approx(replay(astar(pv).plan, pv)[0]["wasted"])
