"""What each of the 20 official test days costs with SunPilot and with three other strategies.

Writes results/agent_replay.csv. Run: python -m src.agent.results (after the CNN has been trained).
"""
import pandas as pd

from src.agent import agent
from src.agent.days import load_days, mean_k
from src.learning.plots import RESULTS
from src.planner.rule import inverter_rule
from src.vision import cnn

OUT = RESULTS / "agent_replay.csv"
STRATEGIES = ["sunpilot", "midnight_plan", "perfect_forecast", "inverter_rule"]


def cnn_reader():
    """read_sky(photo) with the saved CNN: one photo (64, 64, 3) -> its label 0, 1 or 2."""
    model = cnn.load_model()
    return lambda photo: int(cnn.predict(model, photo[None])[0])


def day_row(day, read_sky):
    """One line of the table: the day's cost in dollars for the four strategies."""
    # KEY: all four strategies face the same real solar
    runs = [agent.sunpilot(day, read_sky), agent.midnight_plan(day),
            agent.perfect_forecast(day), inverter_rule(day.solar)]
    costs = {name: round(tot["cost"], 4) for name, (tot, _) in zip(STRATEGIES, runs)}
    return dict(day=day.date, mean_k=round(mean_k(day), 3), **costs)


def add_total(rows):
    """The table with a last line that adds up the costs of all the days."""
    table = pd.DataFrame(rows)
    sums = table.drop(columns=["day", "mean_k"]).sum().round(4).to_dict()
    table.loc[len(table)] = dict(day="total", mean_k=float("nan"), **sums)
    return table


def main():
    """Write and print the table."""
    read_sky = cnn_reader()
    table = add_total([day_row(day, read_sky) for day in load_days()])
    table.to_csv(OUT, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
