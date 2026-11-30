"""Shared figure style: colours checked for colour-blind readers, quiet axes."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parents[2] / "results"
BLUE, ORANGE, AQUA, RED, GREY = "#257de0", "#f47230", "#00b894", "#ec4647", "#666666"
CLASS_COLORS = [GREY, ORANGE, BLUE]            # overcast, partly cloudy, clear


def new_axes(columns=1, width=6.4, height=4.6, **options):
    """A figure with one row of axes without a top or right border."""
    fig, axes = plt.subplots(1, columns, figsize=(width * columns, height), layout="constrained", **options)
    for ax in (axes if columns > 1 else [axes]):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
    return fig, axes


def save(fig, name):
    """Write a figure into results/ and close it."""
    fig.savefig(RESULTS / name, dpi=130)
    plt.close(fig)
    print(f"saved results/{name}")
