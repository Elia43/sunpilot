"""Build train, validation and test sets; split by whole days, so no day is shared.

Run this file to print the check and the class counts, and to save
label_samples.png and k_histogram.png in results/: python -m src.data.dataset
"""
from collections import namedtuple  # namedtuple: a small class with named fields
from functools import lru_cache  # lru_cache: remember the result, so the file is read once

import numpy as np  # NumPy does the array maths

from src.data import figures  # figures: the sample images and the histogram
from src.data.labels import CLASSES, MIN_CLEAR_SKY_KW, clear_sky_index, clear_sky_pv, label_from_index  # the class names, the low-sun limit and the label functions
from src.data.load import load_subset  # load_subset: read the data file, in RGB order

SEED = 0  # fixed seed for the day split
VAL_SHARE = 0.20                      # share of the trainval days kept for validation

Part = namedtuple("Part", "images labels k pv times clear_pv")  # Part: the arrays of one part of the data, row by row


def split_by_day(times):  # split the days into train and validation
    """Choose 20% of the days for validation. Returns two boolean masks (train, val)."""
    days = times.astype("datetime64[D]")  # the calendar day of every image
    unique = np.unique(days)  # the list of different days
    # KEY: shuffle and split DAYS, not images: pictures minutes apart are near-duplicates
    rng = np.random.default_rng(SEED)
    val_days = rng.choice(unique, size=round(VAL_SHARE * len(unique)), replace=False)  # pick the validation days at random, VAL_SHARE of all days
    # KEY: every image of a validation day goes to validation, all the others to training
    val = np.isin(days, val_days)
    return ~val, val  # return the train mask and the validation mask


def load_all():  # build the train, validation and test parts
    """{"train", "val", "test"}: each a Part with every image, before the low-sun cut."""
    arrays = load_subset()  # the arrays from the data file
    all_times, all_pv = arrays["trainval_all_times"], arrays["trainval_all_pv"]  # the full trainval series, used to find clear-sky PV
    parts = {}  # an empty dict for the parts
    for name in ("trainval", "test"):  # once for the trainval data and once for the test data
        times, pv = arrays[f"{name}_times"], arrays[f"{name}_pv"]  # times and PV output of this part
        clear_pv = clear_sky_pv(times, all_times, all_pv)  # clear-sky PV of each image, from the surrounding days
        k = clear_sky_index(pv, clear_pv)  # clear-sky index k = PV / clear-sky PV
        parts[name] = Part(arrays[f"{name}_images"], label_from_index(k), k, pv, times, clear_pv)  # build the Part: images, labels, k, PV, times and clear-sky PV
    train, val = split_by_day(parts["trainval"].times)  # split trainval into train days and validation days
    pick = lambda mask: Part(*(array[mask] for array in parts["trainval"]))  # pick: keep the rows of every array where the mask is True
    return {"train": pick(train), "val": pick(val), "test": parts["test"]}  # return the train, validation and test parts


def drop_low_sun(part):  # remove the images taken at low sun
    """Keep the images whose clear-sky PV is at least 5 kW; every array loses the same rows."""
    # KEY: near the horizon k divides two tiny numbers, so those labels can't be trusted
    keep = part.clear_pv >= MIN_CLEAR_SKY_KW
    return Part(*(array[keep] for array in part))  # keep the same rows in every array


@lru_cache(maxsize=1)                # the file is read once, however many modules use it
def load_dataset():  # the data that every model uses
    """The three parts every model uses: load_all() without the low-sun images."""
    return {name: drop_low_sun(part) for name, part in load_all().items()}  # drop the low-sun images from each part


def print_cut(before, data):  # print what the low-sun cut removed
    """Print how many images the low-sun cut removed from each part."""
    for name, part in data.items():  # for each part
        total, kept = len(before[name].k), len(part.k)  # images before the cut, and images kept
        print(f"{name:5} low-sun cut (clear-sky PV < {MIN_CLEAR_SKY_KW:g} kW): "  # print the part name and the low-sun limit
              f"{total} images, {total - kept} removed ({1 - kept / total:.0%}), {kept} left")  # print images before, removed (share) and left


def print_check(data):  # print the day check, the class counts and the mean k
    """Print the days shared by any two parts (must be 0), the class counts and each class's mean k."""
    days = {name: set(part.times.astype("datetime64[D]").tolist()) for name, part in data.items()}  # the set of days of each part
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):  # each pair of parts
        print(f"days in both {a} and {b}: {len(days[a] & days[b])}")  # print how many days they share, it must be 0
    for name, part in data.items():  # for each part
        counts = np.bincount(part.labels, minlength=3)  # number of images of each class
        text = ", ".join(f"{c} {n} ({n / counts.sum():.0%})" for c, n in zip(CLASSES, counts))  # text with each class name, its count and its share
        print(f"{name:5} {len(days[name])} days, {counts.sum()} images: {text}")  # print the number of days, the number of images and the text
    train = data["train"]  # the training part
    means = [f"{c} {train.k[train.labels == i].mean():.2f}" for i, c in enumerate(CLASSES)]  # mean k of each class on the training images
    print("mean k of each class on the training images (SKY_FACTOR in src/config.py): " + ", ".join(means))  # print the mean k of each class


def main():  # run the whole data step
    """Print the cut, the day check and the counts; save the sample images and the histogram."""
    data = load_dataset()  # load the data after the low-sun cut
    print_cut(load_all(), data)  # print how many images the cut removed
    print_check(data)  # print the day check, the counts and the mean k
    figures.save_samples(data["train"])  # save the sample images of the training part
    figures.save_histogram(data["train"])  # save the histogram of k of the training part
    print("saved label_samples.png and k_histogram.png")  # print what was saved


if __name__ == "__main__":  # run main only when the file is started directly
    main()  # call main
