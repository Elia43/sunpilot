"""Load the SKIPP'D subset built in Colab. Images are returned in RGB order."""
from pathlib import Path

import numpy as np

FILE = Path(__file__).resolve().parents[2] / "data" / "processed" / "skippd_subset.npz"


def to_rgb(images):
    """BGR to RGB: reverse the last axis. (n, 64, 64, 3) -> (n, 64, 64, 3)."""
    # KEY: the file stores blue, green, red; reversing the channels gives red, green, blue
    return images[..., ::-1]


def load_subset():
    """The file's arrays as a dictionary, with both image arrays in RGB.

    *_images (n, 64, 64, 3) uint8, *_pv (n,) kW, *_times (n,) datetime64[s].
    """
    with np.load(FILE) as file:
        arrays = {key: file[key] for key in file.files}
    for key in ("trainval_images", "test_images"):
        arrays[key] = to_rgb(arrays[key])
    return arrays
