"""Shared by the neural network tests."""
import numpy as np


def small_problem(n=12, inputs=5, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, inputs)), rng.integers(0, 3, n)
