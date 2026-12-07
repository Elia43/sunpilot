"""Section D: play the bargaining game in the terminal. You are the buyer.

Run: python -m src.game.play
"""
from src import config as c  # c holds the prices, tariffs and system sizes
from src.game.bargaining import (LAST_TURN, START, buyer_saving, deal_price, is_terminal,  # the game rules, state and values from bargaining.py
                                 moves, player, result, spare_kwh, utility)  # continued: more names from bargaining.py
from src.game.search import best_move  # best_move: the seller's alpha-beta move


def ask(state, read):  # ask the person for a move
    """Ask the person for a move until it is a legal one."""
    while True:  # keep asking until the move is legal
        text = read("Your move (accept or cents per kWh): ").strip().lower()  # read the text typed by the person, cleaned up
        move = int(text) if text.isdecimal() else text  # a number of cents becomes an int; other text stays text
        if move in moves(state):  # if the move is legal...
            return move  # ...return it
        print(f"'{text}' is not a legal move. Legal: {', '.join(map(str, moves(state)))}")  # otherwise say it is illegal and list the legal moves


def show(state):  # print the state of the game
    """Print the clock, the energy left and the standing offers."""
    print(f"\nTurn {state.turn + 1} of {LAST_TURN}, {spare_kwh(state):.2f} kWh left to sell. "  # print the turn number and the energy left to sell
          f"Seller: {state.seller or '-'} cents, you: {state.buyer or '-'} cents.")  # and the standing offers of both sides


def play(read=input):  # play one game; read is input() by default
    """Seller = alpha-beta, buyer = the person. Returns the final state."""
    print(f"SunPilot has {c.GAME_SPARE_KWH} kWh of spare daytime solar to sell. You are the buyer.")  # print how much energy the seller has to sell
    print(f"Without a deal you pay the generator {c.P_GEN * 100:.1f} cents per kWh.")  # print the generator price the buyer pays without a deal
    state = START  # start from the opening position
    while not is_terminal(state):  # play until there is a deal or sunset
        show(state)  # print the clock and the standing offers
        if player(state) == "MAX":  # the seller (MAX) moves on even turns
            move = best_move(state)  # the seller's move comes from alpha-beta search
            print("SunPilot accepts your offer." if move == "accept"  # print what SunPilot does:
                  else "SunPilot ends the talks." if move == "refuse" else f"SunPilot asks {move} cents.")  # accept, end the talks, or ask a price in cents
        else:  # otherwise it is the buyer's turn
            move = ask(state, read)  # ask the person for a move
        state = result(state, move)  # apply the move to get the next state
    finish(state)  # print how the game ended
    return state  # return the final state


def finish(state):  # print how the game ended for both sides
    """Print how the game ended for both sides."""
    if not state.accepted:  # if the game ended without a deal...
        print("\nNo deal. The spare solar is wasted, so both sides lose.")  # ...say that both sides lose...
        return  # ...and stop here
    print(f"\nDeal at {deal_price(state)} cents for {spare_kwh(state):.2f} kWh: "  # print the deal: its price, the energy and the seller's earnings
          f"the seller earns ${utility(state):.2f}, you save ${buyer_saving(state):.2f} "  # and the buyer's saving
          f"compared with the generator.")  # compared with the generator (end of the message)


if __name__ == "__main__":  # run play only when the file is started directly
    play()  # call play
