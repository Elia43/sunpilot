"""Shared by the CNN tests: made-up images."""
from types import SimpleNamespace

import numpy as np


def fake_images(n=90, seed=0):
    """Three easy classes: grey, half white half blue, all blue (64x64 RGB uint8)."""
    rng = np.random.default_rng(seed)
    labels = np.arange(n) % 3
    images = np.zeros((n, 64, 64, 3), np.uint8)
    images[labels == 0] = [140, 140, 140]
    images[labels == 1, :32] = [230, 230, 230]
    images[labels == 1, 32:] = [40, 90, 220]
    images[labels == 2] = [40, 90, 220]
    noise = rng.integers(0, 20, images.shape)
    return (images.astype(int) + noise).clip(0, 255).astype(np.uint8), labels


def fake_parts():
    """Three different datasets with few images, as load_dataset() would return them."""
    return {name: SimpleNamespace(images=fake_images(n, seed)[0], labels=fake_images(n, seed)[1],
                                  times=np.datetime64("2018-06-01", "s") + np.arange(n) * np.timedelta64(86400, "s"))
            for name, n, seed in (("train", 12, 1), ("val", 6, 2), ("test", 9, 3))}
