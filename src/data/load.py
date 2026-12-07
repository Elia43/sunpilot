"""Load the SKIPP'D subset built in Colab. Images are returned in RGB order."""
from pathlib import Path  # Path: for the file path of the data file

import numpy as np  # NumPy reads the data file

FILE = Path(__file__).resolve().parents[2] / "data" / "processed" / "skippd_subset.npz"  # the data file: data/processed/skippd_subset.npz


def to_rgb(images):  # swap the colour order from BGR to RGB
    """BGR to RGB: reverse the last axis. (n, 64, 64, 3) -> (n, 64, 64, 3)."""
    # KEY: the file stores blue, green, red; reversing the channels gives red, green, blue
    return images[..., ::-1]


def load_subset():  # read the data file into a dictionary of arrays
    """The file's arrays as a dictionary, with both image arrays in RGB.

    *_images (n, 64, 64, 3) uint8, *_pv (n,) kW, *_times (n,) datetime64[s].
    """
    with np.load(FILE) as file:  # open the data file; it closes by itself
        arrays = {key: file[key] for key in file.files}  # copy every array into a dictionary
    for key in ("trainval_images", "test_images"):  # for the two image arrays
        arrays[key] = to_rgb(arrays[key])  # swap their colour order to RGB
    return arrays  # return the dictionary
