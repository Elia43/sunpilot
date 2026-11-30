"""Build train, validation and test sets; split by whole days, so no day is shared.

Run this file to print the check and the class counts, and to save
results/label_samples.png: python -m src.data.dataset
"""
from collections import namedtuple
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.labels import CLASSES, clear_sky_index, label_from_index
from src.data.load import load_subset

OUT = Path(__file__).resolve().parents[2] / "results" / "label_samples.png"
SEED = 0
VAL_SHARE = 0.20                      # share of the trainval days kept for validation

Part = namedtuple("Part", "images labels k pv times")


def split_by_day(times):
    """Choose 20% of the days for validation. Returns two boolean masks (train, val)."""
    days = times.astype("datetime64[D]")
    unique = np.unique(days)
    # KEY: shuffle and split DAYS, not images: pictures minutes apart are near-duplicates
    rng = np.random.default_rng(SEED)
    val_days = rng.choice(unique, size=round(VAL_SHARE * len(unique)), replace=False)
    # KEY: every image of a validation day goes to validation, all the others to training
    val = np.isin(days, val_days)
    return ~val, val


@lru_cache(maxsize=1)                # the file is read once, however many modules use it
def load_dataset():
    """Return {"train", "val", "test"}, each a Part of images, labels, k, pv and times."""
    arrays = load_subset()
    all_times, all_pv = arrays["trainval_all_times"], arrays["trainval_all_pv"]
    parts = {}
    for name in ("trainval", "test"):
        times, pv = arrays[f"{name}_times"], arrays[f"{name}_pv"]
        k = clear_sky_index(pv, times, all_times, all_pv)
        parts[name] = Part(arrays[f"{name}_images"], label_from_index(k), k, pv, times)
    train, val = split_by_day(parts["trainval"].times)
    pick = lambda mask: Part(*(array[mask] for array in parts["trainval"]))
    return {"train": pick(train), "val": pick(val), "test": parts["test"]}


def print_check(data):
    """Print the days shared by any two parts (must be 0) and the class counts."""
    days = {name: set(part.times.astype("datetime64[D]").tolist()) for name, part in data.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        print(f"days in both {a} and {b}: {len(days[a] & days[b])}")
    for name, part in data.items():
        counts = np.bincount(part.labels, minlength=3)
        text = ", ".join(f"{c} {n} ({n / counts.sum():.0%})" for c, n in zip(CLASSES, counts))
        print(f"{name:5} {len(days[name])} days, {counts.sum()} images: {text}")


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
    fig.savefig(OUT, dpi=110)
    plt.close(fig)


def main():
    """Print the day check and the counts, and save the sample images."""
    data = load_dataset()
    print_check(data)
    save_samples(data["train"])
    print(f"saved {OUT.name}")


if __name__ == "__main__":
    main()
