"""The data step's two figures: sample images per class and the histogram of k."""
from pathlib import Path  # Path: for the file path of the results folder

import matplotlib  # matplotlib: the plotting library
matplotlib.use("Agg")  # Agg: draw into files, with no window
import matplotlib.pyplot as plt  # pyplot: the plotting commands
import numpy as np  # NumPy does the array maths

from src.data.labels import CLASSES, THRESHOLDS  # the class names and the two k thresholds

RESULTS = Path(__file__).resolve().parents[2] / "results"  # the results folder
SEED = 0  # fixed seed, so the same images are chosen every run


def save_samples(part, columns=8):  # save a grid of sample images for each class
    """Save 8 random images per class with their index k and time, for checking by eye."""
    rng = np.random.default_rng(SEED)  # random generator with a fixed seed
    fig, axes = plt.subplots(3, columns, figsize=(1.6 * columns, 5.6), layout="constrained")  # a grid with one row for each class
    for row, name in zip(axes, CLASSES):  # one row of the grid for each class
        chosen = rng.choice(np.flatnonzero(part.labels == CLASSES.index(name)), columns, replace=False)  # pick random images of this class
        for ax, i in zip(row, chosen):  # one image for each cell of the row
            ax.imshow(part.images[i])  # show the image
            ax.set_title(f"k = {part.k[i]:.2f}\n{str(part.times[i])[5:16].replace('T', ' ')}", fontsize=8)  # title: the k and the time of the image
            ax.set_xticks([]), ax.set_yticks([])  # hide the axis ticks
        row[0].set_ylabel(name, fontsize=11)  # the class name at the left of the row
    fig.suptitle("Training images by label (local time, k = clear-sky index)")  # title of the whole figure
    fig.savefig(RESULTS / "label_samples.png", dpi=110)  # save the figure in the results folder
    plt.close(fig)  # close the figure


def save_histogram(part):  # draw the histogram of k
    """Histogram of k on the training images, with the two class thresholds drawn."""
    fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")  # one figure with one set of axes
    ax.hist(part.k, bins=np.arange(0, 1.41, 0.02), color="#257de0")  # histogram of k, in bins of width 0.02
    for limit in THRESHOLDS:  # for each of the two thresholds
        ax.axvline(limit, color="#191919", linestyle="--")  # draw a dashed vertical line at the threshold
        ax.annotate(f"{limit:.2f}", (limit, 0.94), xycoords=("data", "axes fraction"),  # write the threshold value next to the line
                    xytext=(-4, 0), textcoords="offset points", ha="right")  # move the text a little to the left of the line
    ax.set(xlabel="clear-sky index k", ylabel="training images",  # axis labels
           title="k of the training images: overcast | partly cloudy | clear")  # the title lists the three classes
    fig.savefig(RESULTS / "k_histogram.png", dpi=130)  # save the figure in the results folder
    plt.close(fig)  # close the figure
