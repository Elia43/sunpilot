"""Terminal demo: an hour-by-hour replay of two test days, then the bargaining game.

Run: python demo.py. Options: --day YYYY-MM-DD replays that one test day, --no-game stops after the
replay. It loads the saved CNN and never trains.
"""
import argparse
import sys

from src import config as c
from src.agent import agent
from src.agent.days import clearest, load_days, mean_k
from src.agent.results import cnn_reader
from src.data.labels import CLASSES
from src.game.play import play
from src.planner.rule import inverter_rule

# Picked by hand to illustrate a day where re-planning helps. It is not evidence: SunPilot loses on
# some days. The evidence is the table of all 20 test days, results/agent_replay.csv.
CLOUDY_DAY = "2019-10-19"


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


def choose(test_days, date):
    """[(title, day)] to replay: the --day date, or the clearest day and CLOUDY_DAY."""
    by_date = {day.date: day for day in test_days}
    if date:
        return [("Test day", by_date[date])]
    return [("Clearest test day", clearest(test_days)), ("A cloudy test day", by_date[CLOUDY_DAY])]


def main(args):
    """Replay the chosen test days, then play the game as the buyer."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--day", metavar="YYYY-MM-DD", help="replay this test day only")
    parser.add_argument("--no-game", action="store_true", help="stop after the replay")
    options = parser.parse_args(args)
    test_days = load_days()
    dates = [day.date for day in test_days]
    if options.day and options.day not in dates:
        parser.error(f"{options.day} is not a test day. Test days: {', '.join(dates)}")
    read_sky = cnn_reader()
    for title, day in choose(test_days, options.day):
        replay_day(title, day, read_sky)
    if not options.no_game:
        print()
        play()


if __name__ == "__main__":
    main(sys.argv[1:])
