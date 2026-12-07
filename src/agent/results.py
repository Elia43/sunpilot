"""What each of the 20 official test days costs with SunPilot and with three other strategies.

Writes results/agent_replay.csv. Run: python -m src.agent.results (after the CNN has been trained).
"""
import pandas as pd  # pandas: builds and saves the results table

from src.agent import agent  # agent: the SunPilot loop and the other strategies
from src.agent.days import load_days, mean_k  # load the test days and compute their mean k
from src.learning.plots import RESULTS  # RESULTS: the results folder
from src.planner.rule import inverter_rule  # the inverter rule: the strategy with no planning
from src.vision import cnn  # cnn: the trained sky network

OUT = RESULTS / "agent_replay.csv"  # the table that is written: results/agent_replay.csv
STRATEGIES = ["sunpilot", "midnight_plan", "perfect_forecast", "inverter_rule"]  # the four strategies, used as column names


def cnn_reader():  # make a function that reads the sky label of a photo with the CNN
    """read_sky(photo) with the saved CNN: one photo (64, 64, 3) -> its label 0, 1 or 2."""
    model = cnn.load_model()  # load the trained CNN from the models folder
    return lambda photo: int(cnn.predict(model, photo[None])[0])  # photo[None] makes a batch of one; return its predicted label


def day_row(day, read_sky):  # one table row for one test day
    """One line of the table: the day's cost in dollars for the four strategies."""
    # KEY: all four strategies face the same real solar
    runs = [agent.sunpilot(day, read_sky), agent.midnight_plan(day),
            agent.perfect_forecast(day), inverter_rule(day.solar)]
    costs = {name: round(tot["cost"], 4) for name, (tot, _) in zip(STRATEGIES, runs)}  # cost of each strategy, rounded to 4 decimals, named by strategy
    return dict(day=day.date, mean_k=round(mean_k(day), 3), **costs)  # the row: date, mean k and the four costs


def add_total(rows):  # the table with a total row added
    """The table with a last line that adds up the costs of all the days."""
    table = pd.DataFrame(rows)  # table made from the list of rows
    sums = table.drop(columns=["day", "mean_k"]).sum().round(4).to_dict()  # add up each cost column over all the days
    table.loc[len(table)] = dict(day="total", mean_k=float("nan"), **sums)  # append a last row called total with those sums
    return table  # return the table


def main():  # write and print the table
    """Write and print the table."""
    read_sky = cnn_reader()  # load the saved CNN as the sky reader
    table = add_total([day_row(day, read_sky) for day in load_days()])  # one row for each test day, then the total row
    table.to_csv(OUT, index=False)  # write the table to results/agent_replay.csv
    print(table.to_string(index=False))  # print the table


if __name__ == "__main__":  # run main only when the file is started directly
    main()  # call main
