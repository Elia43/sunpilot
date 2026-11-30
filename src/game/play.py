"""Section D: play the bargaining game in the terminal. You are the buyer.

Run: python -m src.game.play
"""
from src import config as c
from src.game.bargaining import (LAST_TURN, START, buyer_saving, deal_price, is_terminal,
                                 moves, player, result, spare_kwh, utility)
from src.game.search import best_move


def ask(state, read):
    """Ask the person for a move until it is a legal one."""
    while True:
        text = read("Your move (accept or cents per kWh): ").strip().lower()
        move = int(text) if text.isdecimal() else text
        if move in moves(state):
            return move
        print(f"'{text}' is not a legal move. Legal: {', '.join(map(str, moves(state)))}")


def show(state):
    """Print the clock, the energy left and the standing offers."""
    print(f"\nTurn {state.turn + 1} of {LAST_TURN}, {spare_kwh(state):.2f} kWh left to sell. "
          f"Seller: {state.seller or '-'} cents, you: {state.buyer or '-'} cents.")


def play(read=input):
    """Seller = alpha-beta, buyer = the person. Returns the final state."""
    print(f"SunPilot has {c.GAME_SPARE_KWH} kWh of spare noon solar to sell. You are the buyer.")
    print(f"Without a deal you pay the generator {c.P_GEN * 100:.1f} cents per kWh.")
    state = START
    while not is_terminal(state):
        show(state)
        if player(state) == "MAX":
            move = best_move(state)
            print("SunPilot accepts your offer." if move == "accept"
                  else "SunPilot ends the talks." if move == "refuse" else f"SunPilot asks {move} cents.")
        else:
            move = ask(state, read)
        state = result(state, move)
    finish(state)
    return state


def finish(state):
    """Print how the game ended for both sides."""
    if not state.accepted:
        print("\nNo deal. The spare solar is wasted, so both sides lose.")
        return
    print(f"\nDeal at {deal_price(state)} cents for {spare_kwh(state):.2f} kWh: "
          f"the seller earns ${utility(state):.2f}, you save ${buyer_saving(state):.2f} "
          f"compared with the generator.")


if __name__ == "__main__":
    play()
