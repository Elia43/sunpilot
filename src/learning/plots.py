"""Shared figure style: colours checked for colour-blind readers, quiet axes."""
from pathlib import Path  # Path: for the file path of the results folder

import matplotlib  # matplotlib: the plotting library
matplotlib.use("Agg")  # Agg: draw into files, with no window
import matplotlib.pyplot as plt  # pyplot: the plotting commands

RESULTS = Path(__file__).resolve().parents[2] / "results"  # the results folder
BLUE, ORANGE, AQUA, RED, GREY = "#257de0", "#f47230", "#00b894", "#ec4647", "#666666"  # the colors used in the figures
CLASS_COLORS = [GREY, ORANGE, BLUE]            # overcast, partly cloudy, clear


def new_axes(columns=1, width=6.4, height=4.6, **options):  # a figure with one row of plots
    """A figure with one row of axes without a top or right border."""
    fig, axes = plt.subplots(1, columns, figsize=(width * columns, height), layout="constrained", **options)  # make the figure and its axes with a constrained layout
    for ax in (axes if columns > 1 else [axes]):  # for each plot
        ax.spines[["top", "right"]].set_visible(False)  # hide the top and right borders
        ax.grid(color="#e7e7e7", linewidth=0.8)  # a light grey grid
        ax.set_axisbelow(True)  # draw the grid behind the data
    return fig, axes  # return the figure and the axes


def save(fig, name):  # save a figure in the results folder
    """Write a figure into results/ and close it."""
    fig.savefig(RESULTS / name, dpi=130)  # save the figure in the results folder
    plt.close(fig)  # close the figure
    print(f"saved results/{name}")  # print the file name that was saved
