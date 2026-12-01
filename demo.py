"""Terminal demo: an hour-by-hour replay of two test days, then the bargaining game.

Run: python demo.py (add --no-game to stop after the replay). It loads the saved CNN, never trains.
"""
import sys

from src import config as c
from src.agent import agent
from src.agent.days import clearest, load_days, mean_k, most_changing
from src.agent.results import cnn_reader
from src.data.labels import CLASSES
from src.game.play import play
from src.planner.rule import inverter_rule


def hour_line(row):
    """One hour: time, the CNN's label, A*'s decision, the hour's solar, battery and cost."""
    sky = CLASSES[row["label"]] if row["photo"] else f"no photo ({CLASSES[row['label']]})"
    loads = " + ".join(row["runs"]) or "-"
    return (f"{row['hour']:02d}:00  {sky:24} {row['mode']:11} {loads:16} "
            f"{row['pv'] * c.KWH_PER_UNIT:4.2f} kWh  {row['level'] * c.KWH_PER_UNIT:5.2f} kWh  ${row['cost']:.2f}")


def replay_day(title, day, read_sky):
    """Replay one test day, printing each hour as it goes, then compare the four strategies."""
    print(f"\n{title}: {day.date} (mean k {mean_k(day):.2f})")
    print(f"time   {'CNN label':24} {'battery':11} {'appliances':16} solar     level      cost")
    tot, _ = agent.sunpilot(day, read_sky, show=lambda row: print(hour_line(row), flush=True))
    print(f"Day's cost: SunPilot ${tot['cost']:.2f}, "
          f"midnight plan ${agent.midnight_plan(day)[0]['cost']:.2f}, "
          f"perfect forecast ${agent.perfect_forecast(day)[0]['cost']:.2f}, "
          f"inverter rule ${inverter_rule(day.solar)[0]['cost']:.2f}")


def main(args):
    """Replay the clearest and the most changing test day, then play the game as the buyer."""
    read_sky, test_days = cnn_reader(), load_days()
    replay_day("Clearest test day", clearest(test_days), read_sky)
    replay_day("Most changing test day", most_changing(test_days), read_sky)
    if "--no-game" not in args:
        print()
        play()


if __name__ == "__main__":
    main(sys.argv[1:])
