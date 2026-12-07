"""Terminal demo: an hour-by-hour replay of two test days, then the bargaining game.

Run: python demo.py. Options: --day YYYY-MM-DD replays that one test day, --no-game stops after the
replay. It loads the saved CNN and never trains.
"""
import argparse  # argparse reads the command line options
import sys  # sys gives the command line arguments

from src import config as c  # c holds the prices, tariffs and system sizes
from src.agent import agent  # the agent loop and the other strategies
from src.agent.days import clearest, load_days, mean_k  # the test days, the clearest day and the mean k
from src.agent.results import cnn_reader  # the reader that gives the CNN label of a photo
from src.data.labels import CLASSES  # CLASSES: the label names
from src.game.play import play  # the bargaining game, played in the terminal
from src.planner.rule import inverter_rule  # the inverter rule: the strategy with no planning

# Picked by hand to illustrate a day where re-planning helps. It is not evidence: SunPilot loses on
# some days. The evidence is the table of all 20 test days, results/agent_replay.csv.
CLOUDY_DAY = "2019-10-19"  # the date of the cloudy day that the demo shows


def hour_line(row):  # make the text line for one hour
    """One hour: time, the CNN's label, A*'s decision, the hour's solar, battery and cost."""
    sky = CLASSES[row["label"]] if row["photo"] else f"no photo ({CLASSES[row['label']]})"  # label name, or the last label if this hour has no photo
    loads = " + ".join(row["runs"]) or "-"  # the appliances that run, joined with +, or - if none
    return (f"{row['hour']:02d}:00  {sky:24} {row['mode']:11} {loads:16} "  # return: time, label, battery mode, appliances,
            f"{row['pv'] * c.KWH_PER_UNIT:4.2f} kWh  {row['level'] * c.KWH_PER_UNIT:5.2f} kWh  ${row['cost']:.2f}")  # solar, battery level and cost, in kWh and dollars


def replay_day(title, day, read_sky):  # replay one test day, hour by hour
    """Replay one test day, printing each hour as it goes, then compare the four strategies."""
    print(f"\n{title}: {day.date} (mean k {mean_k(day):.2f})")  # print the date and the mean k of the day
    print(f"time   {'CNN label':24} {'battery':11} {'appliances':16} solar     level      cost")  # print the column headings
    tot, _ = agent.sunpilot(day, read_sky, show=lambda row: print(hour_line(row), flush=True))  # run the agent; show prints each hour as it is decided
    print(f"Day's cost: SunPilot ${tot['cost']:.2f}, "  # print the day's cost for SunPilot,
          f"midnight plan ${agent.midnight_plan(day)[0]['cost']:.2f}, "  # the midnight plan,
          f"perfect forecast ${agent.perfect_forecast(day)[0]['cost']:.2f}, "  # the perfect forecast,
          f"inverter rule ${inverter_rule(day.solar)[0]['cost']:.2f}")  # and the inverter rule


def choose(test_days, date):  # choose which days to replay
    """[(title, day)] to replay: the --day date, or the clearest day and CLOUDY_DAY."""
    by_date = {day.date: day for day in test_days}  # the test days, found by their date
    if date:  # if a date was given...
        return [("Test day", by_date[date])]  # ...replay only that day
    return [("Clearest test day", clearest(test_days)), ("A cloudy test day", by_date[CLOUDY_DAY])]  # otherwise the clearest day and the cloudy day


def main(args):  # read the options, replay the days, then play the game
    """Replay the chosen test days, then play the game as the buyer."""
    parser = argparse.ArgumentParser()  # a reader for the command line options
    parser.add_argument("--day", metavar="YYYY-MM-DD", help="replay this test day only")  # option --day: replay one test day only
    parser.add_argument("--no-game", action="store_true", help="stop after the replay")  # option --no-game: stop after the replay
    options = parser.parse_args(args)  # read the options that were given
    test_days = load_days()  # load the test days
    dates = [day.date for day in test_days]  # the dates of all the test days
    if options.day and options.day not in dates:  # if the day asked for is not a test day...
        parser.error(f"{options.day} is not a test day. Test days: {', '.join(dates)}")  # ...stop with a message that lists the test days
    read_sky = cnn_reader()  # load the saved CNN as the sky reader
    for title, day in choose(test_days, options.day):  # for each day that was chosen...
        replay_day(title, day, read_sky)  # ...replay it hour by hour
    if not options.no_game:  # unless --no-game was given...
        print()  # ...print an empty line...
        play()  # ...and play the bargaining game


if __name__ == "__main__":  # run main only when the file is started directly
    main(sys.argv[1:])  # pass the options that come after the script name
