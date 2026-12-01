"""Build train, validation and test sets; split by whole days, so no day is shared.

Run this file to print the check and the class counts, and to save
label_samples.png and k_histogram.png in results/: python -m src.data.dataset
"""
from collections import namedtuple
from functools import lru_cache

import numpy as np

from src.data import figures
from src.data.labels import CLASSES, MIN_CLEAR_SKY_KW, clear_sky_index, clear_sky_pv, label_from_index
from src.data.load import load_subset

SEED = 0
VAL_SHARE = 0.20                      # share of the trainval days kept for validation

Part = namedtuple("Part", "images labels k pv times clear_pv")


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


def load_all():
    """{"train", "val", "test"}: each a Part with every image, before the low-sun cut."""
    arrays = load_subset()
    all_times, all_pv = arrays["trainval_all_times"], arrays["trainval_all_pv"]
    parts = {}
    for name in ("trainval", "test"):
        times, pv = arrays[f"{name}_times"], arrays[f"{name}_pv"]
        clear_pv = clear_sky_pv(times, all_times, all_pv)
        k = clear_sky_index(pv, clear_pv)
        parts[name] = Part(arrays[f"{name}_images"], label_from_index(k), k, pv, times, clear_pv)
    train, val = split_by_day(parts["trainval"].times)
    pick = lambda mask: Part(*(array[mask] for array in parts["trainval"]))
    return {"train": pick(train), "val": pick(val), "test": parts["test"]}


def drop_low_sun(part):
    """Keep the images whose clear-sky PV is at least 5 kW; every array loses the same rows."""
    # KEY: near the horizon k divides two tiny numbers, so those labels can't be trusted
    keep = part.clear_pv >= MIN_CLEAR_SKY_KW
    return Part(*(array[keep] for array in part))


@lru_cache(maxsize=1)                # the file is read once, however many modules use it
def load_dataset():
    """The three parts every model uses: load_all() without the low-sun images."""
    return {name: drop_low_sun(part) for name, part in load_all().items()}


def print_cut(before, data):
    """Print how many images the low-sun cut removed from each part."""
    for name, part in data.items():
        total, kept = len(before[name].k), len(part.k)
        print(f"{name:5} low-sun cut (clear-sky PV < {MIN_CLEAR_SKY_KW:g} kW): "
              f"{total} images, {total - kept} removed ({1 - kept / total:.0%}), {kept} left")


def print_check(data):
    """Print the days shared by any two parts (must be 0), the class counts and each class's mean k."""
    days = {name: set(part.times.astype("datetime64[D]").tolist()) for name, part in data.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        print(f"days in both {a} and {b}: {len(days[a] & days[b])}")
    for name, part in data.items():
        counts = np.bincount(part.labels, minlength=3)
        text = ", ".join(f"{c} {n} ({n / counts.sum():.0%})" for c, n in zip(CLASSES, counts))
        print(f"{name:5} {len(days[name])} days, {counts.sum()} images: {text}")
    train = data["train"]
    means = [f"{c} {train.k[train.labels == i].mean():.2f}" for i, c in enumerate(CLASSES)]
    print("mean k of each class on the training images (SKY_FACTOR in src/config.py): " + ", ".join(means))


def main():
    """Print the cut, the day check and the counts; save the sample images and the histogram."""
    data = load_dataset()
    print_cut(load_all(), data)
    print_check(data)
    figures.save_samples(data["train"])
    figures.save_histogram(data["train"])
    print("saved label_samples.png and k_histogram.png")


if __name__ == "__main__":
    main()
