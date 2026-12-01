"""The data step's two figures: sample images per class and the histogram of k."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.labels import CLASSES, THRESHOLDS

RESULTS = Path(__file__).resolve().parents[2] / "results"
SEED = 0


def save_samples(part, columns=8):
    """Save 8 random images per class with their index k and time, for checking by eye."""
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(3, columns, figsize=(1.6 * columns, 5.6), layout="constrained")
    for row, name in zip(axes, CLASSES):
        chosen = rng.choice(np.flatnonzero(part.labels == CLASSES.index(name)), columns, replace=False)
        for ax, i in zip(row, chosen):
            ax.imshow(part.images[i])
            ax.set_title(f"k = {part.k[i]:.2f}\n{str(part.times[i])[5:16].replace('T', ' ')}", fontsize=8)
            ax.set_xticks([]), ax.set_yticks([])
        row[0].set_ylabel(name, fontsize=11)
    fig.suptitle("Training images by label (local time, k = clear-sky index)")
    fig.savefig(RESULTS / "label_samples.png", dpi=110)
    plt.close(fig)


def save_histogram(part):
    """Histogram of k on the training images, with the two class thresholds drawn."""
    fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
    ax.hist(part.k, bins=np.arange(0, 1.41, 0.02), color="#257de0")
    for limit in THRESHOLDS:
        ax.axvline(limit, color="#191919", linestyle="--")
        ax.annotate(f"{limit:.2f}", (limit, 0.94), xycoords=("data", "axes fraction"),
                    xytext=(-4, 0), textcoords="offset points", ha="right")
    ax.set(xlabel="clear-sky index k", ylabel="training images",
           title="k of the training images: overcast | partly cloudy | clear")
    fig.savefig(RESULTS / "k_histogram.png", dpi=130)
    plt.close(fig)
