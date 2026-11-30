"""Section G: training the NumPy network, and its inputs."""
import numpy as np
import pytest

from nn_helpers import small_problem
from src.learning import nn_numpy as nn


# ---- training --------------------------------------------------------------------
def test_training_lowers_the_loss_and_fits_a_curved_boundary():
    """Points inside or outside a circle: no straight line can do this, a hidden layer can."""
    rng = np.random.default_rng(1)
    X = rng.uniform(-2, 2, (600, 2))
    y = (np.hypot(*X.T) < 1.2).astype(int)
    params = nn.init_params(2, 32, 2)
    before = nn.accuracy(params, X, y)
    params, history = nn.train(params, X, y, lr=0.3, epochs=60)
    assert history[-1] < 0.5 * history[0]
    assert nn.accuracy(params, X, y) > max(0.95, before)


def test_training_repeats_exactly_and_does_not_touch_the_start():
    X, y = small_problem(n=60)
    start = nn.init_params(5, 8, 3)
    copy = {k: v.copy() for k, v in start.items()}
    first, _ = nn.train(start, X, y, epochs=5)
    second, _ = nn.train(start, X, y, epochs=5)
    assert all((first[k] == second[k]).all() for k in first)
    assert all((start[k] == copy[k]).all() for k in start)


def test_training_uses_every_image_once_per_epoch_in_a_new_order(monkeypatch):
    """Record the rows handed to the backward pass; column 0 of X holds the row number."""
    X, y = small_problem(n=50)
    X[:, 0] = np.arange(50)
    seen, original = [], nn.backward
    monkeypatch.setattr(nn, "backward", lambda p, c, X, y: (seen.append(X[:, 0].astype(int)), original(p, c, X, y))[1])
    nn.train(nn.init_params(5, 8, 3), X, y, lr=1e-4, epochs=2, batch_size=16)
    assert [len(rows) for rows in seen] == [16, 16, 16, 2] * 2
    first, second = np.concatenate(seen[:4]), np.concatenate(seen[4:])
    assert sorted(first) == sorted(second) == list(range(50))
    assert list(first) != list(range(50)) and list(first) != list(second)


def test_init_params_depends_on_its_seed_and_only_on_it():
    a, b, other = nn.init_params(5, 8, 3, seed=1), nn.init_params(5, 8, 3, seed=1), nn.init_params(5, 8, 3, seed=2)
    assert all((a[k] == b[k]).all() for k in a)
    assert not (a["W1"] == other["W1"]).all()


def test_train_adds_the_penalty_gradient_and_calls_watch_every_epoch():
    X, y = small_problem(n=40)
    start, calls = nn.init_params(5, 8, 3), []
    plain, _ = nn.train(start, X, y, epochs=3)
    punished, _ = nn.train(start, X, y, epochs=3, watch=lambda p: calls.append(p["W1"].copy()),
                           penalty_gradient=lambda p: {"W1": p["W1"]})
    assert len(calls) == 3 and (calls[-1] == punished["W1"]).all()
    assert np.abs(punished["W1"]).sum() < np.abs(plain["W1"]).sum()


# ---- the real images ---------------------------------------------------------------
def test_shrink_averages_blocks_of_4x4_pixels():
    image = np.zeros((1, 64, 64, 3), np.uint8)
    image[0, :4, :4, 0] = 255
    small = nn.shrink(image)
    assert small.shape == (1, 16 * 16 * 3)
    assert small[0, 0] == pytest.approx(1.0) and small[0, 1:].max() == 0


def test_shrink_takes_the_mean_of_a_block():
    """One bright pixel out of 16 in the block: 255 / 16 / 255."""
    image = np.zeros((1, 64, 64, 3), np.uint8)
    image[0, 0, 0, 0] = 255
    assert nn.shrink(image)[0, 0] == pytest.approx(1 / 16)


def test_sky_inputs_use_only_the_training_mean(monkeypatch):
    from types import SimpleNamespace as Part
    from src.learning import features
    rng = np.random.default_rng(0)
    images = {n: rng.integers(0, 256, (k, 64, 64, 3)).astype(np.uint8) for n, k in (("train", 6), ("val", 4), ("test", 4))}
    parts = {n: Part(images=v, labels=np.arange(len(v)) % 3) for n, v in images.items()}
    monkeypatch.setattr(features, "load_dataset", lambda: parts)
    X_train, y_train, X_val, y_val = features.sky_inputs()
    mean = nn.shrink(images["train"]).mean(axis=0)
    assert X_train == pytest.approx(nn.shrink(images["train"]) - mean)
    assert X_val == pytest.approx(nn.shrink(images["val"]) - mean)
    assert len(y_train) == 6 and len(y_val) == 4
